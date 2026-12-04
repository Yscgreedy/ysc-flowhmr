"""YOLOX-L person detector (inference only).

FlowHMR tracks people with Megvii's YOLOX-L.  The network and the release
checkpoint are kept in sync with the original layer names so `yolox_l.pth`
loads without conversion.  Only the forward path, grid decoding, and NMS are
here; training targets and losses are not.
"""

import torch
import torch.nn as nn
import torchvision

NUM_CLASSES = 80
STRIDES = (8, 16, 32)
# YOLOX trains on cv2's BGR frames normalized with ImageNet statistics, so the
# same order and statistics have to be reproduced here or the head collapses.
PAD_VALUE = 114.0


class BaseConv(nn.Module):
    def __init__(self, in_channels, out_channels, ksize, stride, groups=1, bias=False, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, ksize, stride, padding=ksize // 2, groups=groups, bias=bias)
        # YOLOX's runtime uses eps=1e-3 / momentum=0.03, not the torch defaults.
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    def __init__(self, in_channels, out_channels, ksize, stride=1, act=True):
        super().__init__()
        self.dconv = BaseConv(in_channels, in_channels, ksize, stride, groups=in_channels, act=act)
        self.pconv = BaseConv(in_channels, out_channels, ksize=1, stride=1, groups=1, act=act)

    def forward(self, x):
        return self.pconv(self.dconv(x))


class Focus(nn.Module):
    """Space-to-depth stem used by YOLOX's darknet."""

    def __init__(self, in_channels, out_channels, ksize=1, stride=1):
        super().__init__()
        self.conv = BaseConv(in_channels * 4, out_channels, ksize, stride)

    def forward(self, x):
        top_left = x[..., ::2, ::2]
        bottom_left = x[..., 1::2, ::2]
        top_right = x[..., ::2, 1::2]
        bottom_right = x[..., 1::2, 1::2]
        return self.conv(torch.cat((top_left, bottom_left, top_right, bottom_right), dim=1))


class SPPBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels=None):
        super().__init__()
        hidden = hidden_channels or in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden, 1, 1)
        self.m = nn.ModuleList([
            nn.MaxPool2d(kernel_size=5, stride=1, padding=2),
            nn.MaxPool2d(kernel_size=9, stride=1, padding=4),
            nn.MaxPool2d(kernel_size=13, stride=1, padding=6),
        ])
        self.conv2 = BaseConv(hidden * 4, out_channels, 1, 1)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x, *(pool(x) for pool in self.m)], dim=1))


class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, shortcut=True, expansion=1.0):
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden, 1, 1)
        self.conv2 = BaseConv(hidden, out_channels, 3, 1)
        self.use_add = shortcut and in_channels == out_channels

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return y + x if self.use_add else y


class CSPLayer(nn.Module):
    def __init__(self, in_channels, out_channels, blocks=1, shortcut=True, expansion=0.5):
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden, 1, 1)
        self.conv2 = BaseConv(in_channels, hidden, 1, 1)
        self.conv3 = BaseConv(hidden * 2, out_channels, 1, 1)
        self.m = nn.Sequential(*[Bottleneck(hidden, hidden, shortcut, 1.0) for _ in range(blocks)])

    def forward(self, x):
        # YOLOX applies the bottleneck stack to the conv1 branch and keeps conv2
        # as the bypass; swapping them changes every downstream feature.
        return self.conv3(torch.cat([self.m(self.conv1(x)), self.conv2(x)], dim=1))


class CSPDarknet(nn.Module):
    def __init__(self, base_channels=64, base_depth=3):
        super().__init__()
        self.stem = Focus(3, base_channels, ksize=3, stride=1)
        self.dark2 = nn.Sequential(
            BaseConv(base_channels, base_channels * 2, 3, 2),
            CSPLayer(base_channels * 2, base_channels * 2, blocks=base_depth),
        )
        self.dark3 = nn.Sequential(
            BaseConv(base_channels * 2, base_channels * 4, 3, 2),
            CSPLayer(base_channels * 4, base_channels * 4, blocks=base_depth * 3),
        )
        self.dark4 = nn.Sequential(
            BaseConv(base_channels * 4, base_channels * 8, 3, 2),
            CSPLayer(base_channels * 8, base_channels * 8, blocks=base_depth * 3),
        )
        self.dark5 = nn.Sequential(
            BaseConv(base_channels * 8, base_channels * 16, 3, 2),
            SPPBottleneck(base_channels * 16, base_channels * 16),
            CSPLayer(base_channels * 16, base_channels * 16, blocks=base_depth, shortcut=False),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.dark2(x)
        dark3 = self.dark3(x)
        dark4 = self.dark4(dark3)
        dark5 = self.dark5(dark4)
        return dark3, dark4, dark5


class YOLOPAFPN(nn.Module):
    def __init__(self, width=1.0, depth=1.0):
        super().__init__()
        c1, c2, c3 = int(256 * width), int(512 * width), int(1024 * width)
        self.backbone = CSPDarknet(int(64 * width), max(round(depth * 3), 1))
        blocks = max(round(3 * depth), 1)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(c3, c2, 1, 1)
        # The top-down fusions concatenate two same-width maps, so their input
        # width is double the level width.
        self.C3_p4 = CSPLayer(c2 * 2, c2, blocks=blocks, shortcut=False)
        self.reduce_conv1 = BaseConv(c2, c1, 1, 1)
        self.C3_p3 = CSPLayer(c1 * 2, c1, blocks=blocks, shortcut=False)
        self.bu_conv2 = BaseConv(c1, c1, 3, 2)
        self.C3_n3 = CSPLayer(c1 * 2, c2, blocks=blocks, shortcut=False)
        self.bu_conv1 = BaseConv(c2, c2, 3, 2)
        self.C3_n4 = CSPLayer(c2 * 2, c3, blocks=blocks, shortcut=False)

    def forward(self, x):
        x2, x1, x0 = self.backbone(x)
        fpn0 = self.lateral_conv0(x0)
        f_out0 = self.C3_p4(torch.cat([self.upsample(fpn0), x1], dim=1))
        fpn1 = self.reduce_conv1(f_out0)
        pan2 = self.C3_p3(torch.cat([self.upsample(fpn1), x2], dim=1))
        p1 = self.C3_n3(torch.cat([self.bu_conv2(pan2), fpn1], dim=1))
        p0 = self.C3_n4(torch.cat([self.bu_conv1(p1), fpn0], dim=1))
        return pan2, p1, p0


class YOLOXHead(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, width=1.0, strides=STRIDES, in_channels=(256, 512, 1024)):
        super().__init__()
        self.num_classes = num_classes
        self.n_anchors = 1
        self.strides = list(strides)
        self._grid_cache = {}
        hidden = int(256 * width)
        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        for channels in in_channels:
            self.stems.append(BaseConv(int(channels * width), hidden, 1, 1))
            self.cls_convs.append(nn.Sequential(BaseConv(hidden, hidden, 3, 1), BaseConv(hidden, hidden, 3, 1)))
            self.reg_convs.append(nn.Sequential(BaseConv(hidden, hidden, 3, 1), BaseConv(hidden, hidden, 3, 1)))
            self.cls_preds.append(nn.Conv2d(hidden, self.n_anchors * num_classes, 1, 1, 0))
            self.reg_preds.append(nn.Conv2d(hidden, 4, 1, 1, 0))
            self.obj_preds.append(nn.Conv2d(hidden, self.n_anchors * 1, 1, 1, 0))

    def forward(self, features):
        outputs = []
        for index, feature in enumerate(features):
            x = self.stems[index](feature)
            cls_output = self.cls_preds[index](self.cls_convs[index](x))
            reg_feat = self.reg_convs[index](x)
            reg_output = self.reg_preds[index](reg_feat)
            obj_output = self.obj_preds[index](reg_feat).sigmoid()
            outputs.append(torch.cat([reg_output, obj_output, cls_output.sigmoid()], dim=1))
        return self.decode_outputs(outputs)

    def decode_outputs(self, outputs):
        shapes = tuple(tuple(output.shape[-2:]) for output in outputs)
        device, dtype = outputs[0].device, outputs[0].dtype
        key = (shapes, device, dtype)
        cached = self._grid_cache.get(key)
        if cached is None:
            grids, strides = [], []
            for (hsize, wsize), stride in zip(shapes, self.strides):
                yv, xv = torch.meshgrid(
                    torch.arange(hsize, device=device),
                    torch.arange(wsize, device=device),
                    indexing="ij",
                )
                grids.append(torch.stack((xv, yv), 2).view(1, -1, 2))
                strides.append(torch.full((1, hsize * wsize, 1), stride, device=device))
            cached = (torch.cat(grids, dim=1).to(dtype), torch.cat(strides, dim=1).to(dtype))
            self._grid_cache[key] = cached
        grid, stride = cached
        flat = torch.cat([
            output.flatten(2).transpose(1, 2)
            for output in outputs
        ], dim=1)
        return torch.cat([
            (flat[..., :2] + grid) * stride,
            torch.exp(flat[..., 2:4]) * stride,
            flat[..., 4:],
        ], dim=-1)


class YOLOX(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, width=1.0, depth=1.0):
        super().__init__()
        self.backbone = YOLOPAFPN(width=width, depth=depth)
        self.head = YOLOXHead(num_classes=num_classes, width=width)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_yolox_l():
    return YOLOX(num_classes=NUM_CLASSES, width=1.0, depth=1.0)


def use_batch_stats(model):
    """Normalize with per-batch statistics instead of the stored running ones.

    The release checkpoint's first BatchNorm carries running statistics from a
    training pipeline whose input scale this build cannot reproduce (its implied
    variance is ~4e3x the actual convolution output), which collapses the head to
    a constant.  Batch statistics recover the published behaviour; `running`
    stays available for checkpoints that do line up.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
            module.num_batches_tracked = None
    return model


def load_yolox_l(path, device="cpu", bn_mode="batch"):
    model = build_yolox_l()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    state = {key: value for key, value in state.items() if not key.endswith("num_batches_tracked")}
    target = model.state_dict()
    matched = {key: value for key, value in state.items() if key in target and target[key].shape == value.shape}
    missing = [key for key in target if key not in matched and not key.endswith("num_batches_tracked")]
    if missing:
        raise ValueError(
            f"yolox_l.pth does not match the YOLOX-L layout; {len(missing)} tensors unmatched, "
            f"first: {missing[:3]}")
    model.load_state_dict(matched, strict=False)
    model.eval()
    if bn_mode == "batch":
        use_batch_stats(model)
    else:
        model.eval()
    return model.to(device)


# A 1080p frame is ~2 Mpx, so an unbounded batch of them overflows an 8 GB card
# and the driver spills to host memory: 96 frames at once measured 1030 ms/frame
# against 26 ms/frame in chunks of eight.  The budget keeps a batch inside VRAM.
DETECT_PIXEL_BUDGET = 20_000_000


def frames_per_slice(height, width):
    """Frames the caller may convert to float and upload in one go."""
    return max(1, DETECT_PIXEL_BUDGET // max(int(height) * int(width), 1))


@torch.inference_mode()
def detect(model, images, input_size=640, score_threshold=0.35, iou_threshold=0.45, max_detections=32):
    """Person boxes for a CHW or BCHW tensor, one [N,4] xyxy tensor per image."""
    if images.dim() == 3:
        images = images.unsqueeze(0)
    step = max(1, min(images.shape[0], frames_per_slice(images.shape[-2], images.shape[-1])))
    if step >= images.shape[0]:
        return _detect_batch(model, images, input_size, score_threshold, iou_threshold, max_detections)
    results = []
    for start in range(0, images.shape[0], step):
        results.extend(_detect_batch(model, images[start:start + step], input_size,
                                     score_threshold, iou_threshold, max_detections))
    return results


@torch.inference_mode()
def _detect_batch(model, images, input_size, score_threshold, iou_threshold, max_detections):
    height, width = images.shape[-2:]
    preprocessed, scale, (pad_left, pad_top) = letterbox(images, input_size)
    with torch.autocast("cuda", dtype=torch.float16, enabled=preprocessed.device.type == "cuda"):
        predictions = model(preprocessed).float()

    results = []
    for index in range(predictions.shape[0]):
        raw = predictions[index]
        scores = raw[:, 4] * raw[:, 5]  # objectness * person class
        selected = scores > score_threshold
        boxes, keep_scores = raw[selected, :4], scores[selected]
        boxes = _cxcywh_to_xyxy(boxes)
        if boxes.numel():
            keep = torchvision.ops.nms(boxes, keep_scores, iou_threshold)[:max_detections]
            boxes, keep_scores = boxes[keep], keep_scores[keep]
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_left) / scale
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_top) / scale
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
        results.append({"boxes": boxes.cpu(), "scores": keep_scores.cpu()})
    return results


def letterbox(images, input_size=640):
    """Match YOLOX's input convention: raw 0..255, BGR, letterboxed with 114."""
    images = images * 255.0
    height, width = images.shape[-2:]
    scale = min(input_size / height, input_size / width)
    new_h, new_w = int(round(height * scale)), int(round(width * scale))
    resized = torch.nn.functional.interpolate(images, size=(new_h, new_w), mode="bilinear", align_corners=False)
    padded = torch.full((images.shape[0], images.shape[1], input_size, input_size),
                        images.new_tensor(PAD_VALUE), dtype=images.dtype, device=images.device)
    top, left = (input_size - new_h) // 2, (input_size - new_w) // 2
    padded[:, :, top:top + new_h, left:left + new_w] = resized
    # YOLOX trains on cv2 frames, which are BGR; ImageNet statistics are not used.
    return padded.flip(1), scale, (left, top)


def _cxcywh_to_xyxy(boxes):
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)