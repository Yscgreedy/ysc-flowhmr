"""SAM 3D Body bridge.

SAM 3D Body ships as its own source tree (`third_party/sam-3d-body` upstream).
The plugin does not vendor it: point `sam3d_source` at that directory and the
adapter imports it.  Only the parts FlowHMR consumes are run - the body pass and
the two hand passes, stopping at the decoder tokens that feed the MMDiT.  The
fusion and refinement stages after the tokens are skipped.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path


import numpy as np
import torch

from . import vram
from .source_import import ensure_package

FEATURE_DIM = 3072
BODY_FRAMES = 2
# Frames per body pass batch, then the same pass one frame at a time: the batch
# axis is the only thing that can shrink without changing which frames run.
BODY_BATCHES = (BODY_FRAMES, 1)


class _HandTokensReady(Exception):
    """Control flow: the hand decoder produced its conditioning token."""


def _import_sam(source_dir):
    source = Path(source_dir).expanduser().resolve()
    if not (source / "sam_3d_body").is_dir():
        raise FileNotFoundError(
            f"sam3d_source must contain the 'sam_3d_body' package: {source}")
    package = ensure_package(source, "sam_3d_body")
    return package.SAM3DBodyEstimator, package.load_sam_3d_body


class Sam3DBody:
    """Loaded estimator plus the token-capture hooks."""

    def __init__(self, estimator, device, checkpoint=""):
        self.estimator = estimator
        self.device = torch.device(device)
        self.model = estimator.model
        # Kept for the token cache key: two checkpoints never share tokens.
        self.checkpoint = str(checkpoint)

    @property
    def transform(self):
        return self.estimator.transform

    @property
    def transform_hand(self):
        return self.estimator.transform_hand

    def hand_boxes(self, image, box, camera):
        """Body pass only: returns the left/right hand boxes for one frame."""
        return self.tokens([image], [box], [camera], hands=False)["hand_boxes"]

    def tokens(self, images, boxes, cameras, hands=True, hand_stride=1,
               progress_callback=None, return_aux=False, masks=None):
        """The module-level extract_tokens bound to this loaded model."""
        return extract_tokens(self, images, boxes, cameras, hands=hands, hand_stride=hand_stride,
                              progress_callback=progress_callback, return_aux=return_aux, masks=masks)

    def activate(self, device):
        target = torch.device(device)
        if target != self.device:
            if target.type == "cuda":
                vram.require(_weights_bytes(self.model),
                             f"SAM 3D Body weights ({os.path.basename(self.checkpoint) or 'loaded'})", target)
            self.model.to(target)
            self.estimator.device = target
            self.device = target
        return self

    def cpu(self):
        return self.activate("cpu")


class LazySam3DBody:
    """Lightweight handle for SAM 3D Body weights when a worker owns execution.

    Keeps the loader cache populated without pulling 3.5 GB into the parent
    process; falls back to eager load_sam3d() on first activate()/access if
    in-process execution is ever needed.
    """

    def __init__(self, source_dir, checkpoint, mhr_path, device="cpu"):
        self.source = str(source_dir)
        self.checkpoint = str(checkpoint)
        self.mhr = str(mhr_path)
        self.device = torch.device(device)
        self._loaded = None

    def _ensure_loaded(self):
        if self._loaded is None:
            self._loaded = load_sam3d(self.source, self.checkpoint, self.mhr, device=self.device)
        return self._loaded

    @property
    def estimator(self):
        return self._ensure_loaded().estimator

    @property
    def model(self):
        return self._ensure_loaded().model

    @property
    def transform(self):
        return self._ensure_loaded().transform

    @property
    def transform_hand(self):
        return self._ensure_loaded().transform_hand

    def hand_boxes(self, image, box, camera):
        return self._ensure_loaded().hand_boxes(image, box, camera)

    def tokens(self, images, boxes, cameras, hands=True, hand_stride=1,
               progress_callback=None, return_aux=False, masks=None):
        return self._ensure_loaded().tokens(images, boxes, cameras, hands=hands,
                                            hand_stride=hand_stride,
                                            progress_callback=progress_callback,
                                            return_aux=return_aux, masks=masks)

    def activate(self, device):
        target = torch.device(device)
        if target.type == "cpu" and self._loaded is None:
            self.device = target
            return self
        loaded = self._ensure_loaded().activate(target)
        self.device = loaded.device
        return self

    def cpu(self):
        return self.activate("cpu")


def load_sam3d(source_dir, checkpoint, mhr_path, device="cpu"):
    target = torch.device(device)
    if target.type == "cuda":
        # The checkpoint size is the floor for what the weights take; a CPU load
        # is not this module's to refuse.
        vram.require(os.path.getsize(checkpoint), f"SAM 3D Body {os.path.basename(str(checkpoint))}", target)
    SAM3DBodyEstimator, load_sam_3d_body = _import_sam(source_dir)
    # Two upstream shapes are in the wild: (model, model_cfg) and
    # (model, model_cfg, mhr_path).  Only the first two entries are used here.
    loaded = load_sam_3d_body(checkpoint_path=str(checkpoint), mhr_path=str(mhr_path), device=device)
    if isinstance(loaded, tuple) and len(loaded) >= 2:
        model, model_cfg = loaded[0], loaded[1]
    else:
        raise TypeError("load_sam_3d_body must return (model, model_cfg[, mhr_path])")
    model.eval()
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg)
    return Sam3DBody(estimator, estimator.device, checkpoint=checkpoint)


def _interpolate_rows(sampled, positions, total):
    """Linear fill of the unsampled frames; hands move little frame to frame."""
    if len(positions) >= total:
        return sampled
    if len(positions) == 1:
        return sampled.expand(total, -1)
    device = sampled.device
    idx = torch.as_tensor(positions, device=device)
    frames = torch.arange(total, device=device)
    right = torch.searchsorted(idx, frames, right=True).clamp(1, len(positions) - 1)
    left = right - 1
    span = (idx[right] - idx[left]).clamp_min(1).to(sampled.dtype)
    weight = ((frames - idx[left]).to(sampled.dtype) / span).clamp(0, 1)
    return sampled[left] * (1 - weight)[:, None] + sampled[right] * weight[:, None]


def _frame_mask(mask):
    """One frame's person mask as a (H, W) uint8 plane of 0/1.

    prepare_batch's no-mask fallback adds a trailing unit axis, but the prompt
    encoder's mask_downscaling is a Conv2d: it takes the (B, 1, H, W) the batch
    collapses to, and a (H, W, 1) plane would arrive 5D.
    """
    array = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Expected (H, W) or (H, W, 1) masks, got {array.shape}")
    return (array > 0).astype(np.uint8)


def _pin_batch(batch):
    return {
        key: value.pin_memory() if isinstance(value, torch.Tensor) and value.device.type == "cpu" else value
        for key, value in batch.items()
    }


def _to_device(batch, device):
    async_copy = device.type == "cuda"
    return {
        key: value.to(device, non_blocking=async_copy) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _body_batches(device, total):
    """Adaptive batch ladder: keep 8 GB cards at (2, 1), widen when >=10 GB VRAM is free."""
    ladder = BODY_BATCHES
    if getattr(device, "type", "cpu") == "cuda":
        try:
            if vram.info(device)["free"] >= (10 << 30):
                ladder = (4, 2, 1)
        except RuntimeError:
            pass
    return [size for size in ladder if size <= total]


def _hand_batches(device, total):
    """Multi-frame hand batching on CUDA with (2, 1) ladder; keep (1,) on CPU for caller contracts."""
    if total <= 0:
        return [1]
    if getattr(device, "type", "cpu") != "cuda":
        return [1]
    return [size for size in (2, 1) if size <= total]


@torch.inference_mode()
def extract_tokens(body_model, images, boxes, cameras, hands=True, hand_stride=1,
                   progress_callback=None, return_aux=False, masks=None):
    """RGB uint8 frames + one xyxy box and 3x3 intrinsic per frame -> tokens.

    Returns ``{"tokens": (T, 3072), "hand_boxes": (T, 2, 4), "ladder": [...]}``,
    matching the body / left hand / right hand layout the MMDiT was trained on.
    "ladder" is empty unless the body pass had to drop to a smaller batch after an
    out-of-memory, and holds the line to put in the caller's report.

    ``return_aux=True`` adds the body head's own 2D keypoints and hand logits to
    the result (``"keypoints_2d"`` (T, 70, 2) and ``"hand_logits"``).  They are
    captured from the same body pass that produced the tokens, so a caller that
    wants a visibility mask pays nothing extra at inference.  With the default
    ``False`` the returned key set is exactly the historical one, including for
    the tuple-shaped stub in tests/test_sam3d_batching.py.

    ``masks`` is one person mask per frame - a sequence of (H, W) or (H, W, 1)
    arrays, or a single (T, H, W) / (T, H, W, 1) array - and reaches the body
    pass only: the hand crops are already driven by their own boxes.  A frame
    with no foreground pixel is still handed over, with ``mask_score`` 0 so the
    prompt encoder falls back to its no-mask embedding instead of an empty
    silhouette.
    """
    from sam_3d_body.data.utils.prepare_batch import prepare_batch

    if not images or not (len(images) == len(boxes) == len(cameras)):
        raise ValueError("Expected equally sized, nonempty images, boxes and cameras")
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    cameras = torch.as_tensor(np.asarray(cameras, dtype=np.float32).reshape(-1, 3, 3))
    model = body_model.model
    device = body_model.device
    estimator = body_model.estimator
    total = len(images)
    pin = device.type == "cuda"
    if masks is not None:
        if len(masks) != total:
            raise ValueError(f"Expected {total} masks, got {len(masks)}")
        masks = [_frame_mask(mask) for mask in masks]

    body_tokens, hand_tokens = [], []
    aux_keypoints = np.full((total, 70, 2), np.nan, dtype=np.float32)
    aux_hand_logits = np.full((total, 2), np.nan, dtype=np.float32)

    def capture_body(_module, _args, output):
        body_tokens.append(output[0][:, 0].detach().clone())

    def capture_hand(_module, _args, output):
        tokens = output[0][:, 0].detach().clone()
        # Stacked multi-frame hand crops flatten (B, 2) -> (B * 2, C); split back per frame.
        hand_tokens.append(tokens.reshape(-1, 2, tokens.shape[-1]))
        raise _HandTokensReady

    context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    state_names = ("_batch_size", "_max_num_person", "_person_valid", "body_batch_idx", "hand_batch_idx")
    state = {name: getattr(model, name) for name in state_names if hasattr(model, name)}

    def prepare_frame(image, box, camera, transform, mask=None):
        if mask is None:
            batch = prepare_batch(image, transform, box[None], cam_int=camera[None])
        else:
            score = np.array([1.0 if mask.any() else 0.0], dtype=np.float32)
            batch = prepare_batch(image, transform, box[None], masks=mask[None],
                                  masks_score=score, cam_int=camera[None])
        return _pin_batch(batch) if pin else batch

    stride = max(int(hand_stride), 1)
    hand_frames = list(range(0, total, stride)) if hands else []
    if hand_frames and hand_frames[-1] != total - 1:
        # Interpolation holds the last sample past its own frame; the tail frame
        # has hands of its own, so it is worth one more pass.
        hand_frames.append(total - 1)
    progress = {"done": 0, "total": 0}

    def _tick():
        progress["done"] += 1
        if progress_callback is not None:
            progress_callback(progress["done"], progress["total"])

    hand_pairs = np.zeros((total, 2, 4), dtype=np.float32)

    def body_pass(frames_per_batch):
        """One body pass at 'frames_per_batch'; a retry after an OOM starts it over."""
        del body_tokens[:]
        if return_aux:
            aux_keypoints[:] = np.nan
            aux_hand_logits[:] = np.nan
        hand_pairs[:] = 0.0
        batches = [list(range(start, min(start + frames_per_batch, total)))
                   for start in range(0, total, frames_per_batch)]
        progress["done"], progress["total"] = 0, len(batches) + len(hand_frames)
        with context, ThreadPoolExecutor(max_workers=2) as pool:
            def _prep_body(indices):
                prepared = [prepare_frame(images[idx], boxes[idx], cameras[idx], estimator.transform,
                                          None if masks is None else masks[idx])
                            for idx in indices]
                merged = prepared[0] if len(prepared) == 1 else _merge_frames(*prepared)
                return _pin_batch(merged) if pin and len(prepared) > 1 else merged

            next_fut = pool.submit(_prep_body, batches[0])
            for b_idx, indices in enumerate(batches):
                cpu_batch = next_fut.result()
                if b_idx + 1 < len(batches):
                    next_fut = pool.submit(_prep_body, batches[b_idx + 1])
                batch = _to_device(cpu_batch, device)
                del cpu_batch
                model._initialize_batch(batch)
                body = model.forward_step(batch, decoder_type="body")
                geometry = {"affine_trans": batch["affine_trans"].flatten(0, 1).unsqueeze(0)}
                left_boxes, right_boxes = model._get_hand_box(body, geometry)
                if return_aux and isinstance(body, dict) and isinstance(body.get("mhr"), dict):
                    mhr = body["mhr"]
                    keypoints = mhr.get("pred_keypoints_2d")
                    if torch.is_tensor(keypoints):
                        rows = keypoints.detach().float().cpu().reshape(len(indices), -1, 2).numpy()
                        width = min(rows.shape[1], aux_keypoints.shape[1])
                        for offset, index in enumerate(indices):
                            aux_keypoints[index, :width] = rows[offset, :width]
                    logits = mhr.get("hand_logits")
                    if torch.is_tensor(logits):
                        rows = logits.detach().float().cpu().reshape(len(indices), -1).numpy()
                        for offset, index in enumerate(indices):
                            aux_hand_logits[index, :min(rows.shape[1], 2)] = rows[offset, :2]
                for offset, index in enumerate(indices):
                    hand_pairs[index, 0] = left_boxes[offset]
                    hand_pairs[index, 1] = right_boxes[offset]
                del body, batch
                _tick()

    body_handle = model.decoder.register_forward_hook(capture_body)
    try:
        _, _, body_notes = vram.climb("sam 3d body pass",
                                      _body_batches(device, total), body_pass)
    finally:
        body_handle.remove()
        _restore(model, state_names, state)

    body_count = sum(token.shape[0] for token in body_tokens)
    if body_count != total:
        raise RuntimeError(f"SAM produced {body_count} body tokens for {total} frames")
    body_feat = torch.cat(body_tokens, dim=0)
    if not hands:
        result = {"tokens": None, "hand_boxes": hand_pairs, "ladder": body_notes}
        if return_aux:
            result["keypoints_2d"] = aux_keypoints
            result["hand_logits"] = aux_hand_logits
        return result

    def hand_pass(frames_per_batch):
        """One hand pass at 'frames_per_batch'; stacks (frames_per_batch, 2) crops."""
        del hand_tokens[:]
        h_batches = [hand_frames[start:start + frames_per_batch]
                     for start in range(0, len(hand_frames), frames_per_batch)]
        with context, ThreadPoolExecutor(max_workers=2) as pool:
            def _prep_hand(indices):
                per_frame = []
                for index in indices:
                    image = images[index]
                    # The hand decoders are left-side models; mirror the crop.
                    left_box = hand_pairs[index, 0].copy()
                    left_box[[0, 2]] = image.shape[1] - left_box[[2, 0]] - 1
                    per_frame.append(_merge_people(
                        prepare_frame(image[:, ::-1], left_box, cameras[index], estimator.transform_hand),
                        prepare_frame(image, hand_pairs[index, 1].copy(), cameras[index], estimator.transform_hand),
                    ))
                merged = per_frame[0] if len(per_frame) == 1 else _merge_frames(*per_frame)
                return _pin_batch(merged) if pin and len(per_frame) > 1 else merged

            next_fut = pool.submit(_prep_hand, h_batches[0]) if h_batches else None
            for h_idx, indices in enumerate(h_batches):
                cpu_batch = next_fut.result()
                if h_idx + 1 < len(h_batches):
                    next_fut = pool.submit(_prep_hand, h_batches[h_idx + 1])
                batch = _to_device(cpu_batch, device)
                del cpu_batch
                model._initialize_batch(batch)
                try:
                    model.forward_step(batch, decoder_type="hand")
                except _HandTokensReady:
                    pass
                else:
                    raise RuntimeError("SAM hand decoder did not produce conditioning tokens")
                del batch
                for _ in indices:
                    _tick()

    hand_handle = model.decoder_hand.register_forward_hook(capture_hand)
    try:
        _, _, hand_notes = vram.climb("sam 3d hand pass",
                                      _hand_batches(device, len(hand_frames)), hand_pass)
        pairs = torch.cat(hand_tokens, dim=0) if hand_tokens else torch.empty((0, 2, 0), device=device)
    finally:
        hand_handle.remove()
        _restore(model, state_names, state)

    if pairs.shape[0] != len(hand_frames) or pairs.shape[1] != 2:
        raise RuntimeError(f"hand pass produced {tuple(pairs.shape)} for {len(hand_frames)} frames")
    hands_feat = torch.cat([pairs[:, 0], pairs[:, 1]], dim=-1)
    hands_feat = _interpolate_rows(hands_feat, hand_frames, total)
    tokens = torch.cat([body_feat, hands_feat.to(body_feat.dtype)], dim=-1)
    if tokens.shape != (total, FEATURE_DIM):
        raise RuntimeError(f"Unexpected SAM token shape: {tuple(tokens.shape)}")
    result = {"tokens": tokens.to(device="cpu", dtype=torch.float32), "hand_boxes": hand_pairs,
              "ladder": body_notes + hand_notes}
    if return_aux:
        result["keypoints_2d"] = aux_keypoints
        result["hand_logits"] = aux_hand_logits
    return result


def _weights_bytes(module):
    """What this module's parameters will take on the device they are moving to."""
    return sum(parameter.numel() * parameter.element_size() for parameter in module.parameters())


def _merge_people(*batches):
    """Stack two single-person batches into one frame: its left and right hand crops."""
    merged = {}
    for key, value in batches[0].items():
        if key == "img_ori":
            merged[key] = [image for batch in batches for image in batch[key]]
        elif torch.is_tensor(value) and value.dim() > 1 and value.shape[:2] == (1, 1):
            merged[key] = torch.cat([batch[key] for batch in batches], dim=1)
        else:
            merged[key] = value
    return merged


def _merge_frames(*batches):
    """Stack per-frame batches along the batch axis, as upstream's lite path does.

    Along the person axis instead would give the second frame its own crop but
    leave cam_int at (1,3,3): the model reads one intrinsic per batch row
    (sam3d_body.get_ray_condition), so every frame in the batch would be lifted
    with the first frame's camera.
    """
    merged = {}
    for key, value in batches[0].items():
        if key == "img_ori":
            merged[key] = [image for batch in batches for image in batch[key]]
        elif torch.is_tensor(value):
            merged[key] = torch.cat([batch[key] for batch in batches], dim=0)
        else:
            merged[key] = value
    return merged


def _restore(model, names, state):
    for name in names:
        if name in state:
            setattr(model, name, state[name])
        elif hasattr(model, name):
            delattr(model, name)


def body_center_crop_scale(image_size, box, expand=1.2):
    """Square crop around a person box, as SAM 3D's body pass expects."""
    height, width = image_size
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    side = max(box[2] - box[0], box[3] - box[1]) * expand
    side = min(side, min(height, width))
    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))
    left = max(0, min(left, width - int(side)))
    top = max(0, min(top, height - int(side)))
    return [left, top, left + int(side), top + int(side)]