"""HaMeR hand refinement.

FlowHMR predicts 52 SMPL-H joints, but the 30 finger joints come from SAM 3D's
hand tokens and stay coarse.  HaMeR regresses a dedicated MANO hand pose per
crop; this module runs that head on the hand boxes SAM 3D already produced and
overlays only the 15 local finger joints of each hand, keeping both wrists and
the whole body trajectory.

Ported from upstream `flowhmr/utils/runtime_hamer_worker.py`; the subprocess and
video decoding are gone because ComfyUI already holds the frames.
"""

import pickle
from pathlib import Path

import numpy as np
import torch

from .source_import import ensure_package

FINGER_JOINTS = 15
HAND_SLICES = {0: slice(22, 37), 1: slice(37, 52)}  # left, right in SMPL-H order
CROP_BORDER = 32
DEFAULT_BATCH = 8


def _read_mano(path):
    with open(path, "rb") as handle:
        data = pickle.load(handle, encoding="latin1")
    arrays = {key: data[key] for key in ("v_template", "hands_components", "kintree_table")}
    if (np.asarray(arrays["v_template"]).shape != (778, 3)
            or np.asarray(arrays["hands_components"]).shape != (45, 45)
            or np.asarray(arrays["kintree_table"]).shape != (2, 16)):
        raise ValueError(f"{Path(path).name} is not the official MANO v1.2 hand model")
    return arrays


def _cuda_autocast_dtype(device):
    if getattr(device, "type", "cpu") == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _backbone_dtype(device):
    if getattr(device, "type", "cpu") == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


class HamerModel:
    def __init__(self, backbone, head, cfg, device):
        self.backbone = backbone
        self.head = head
        self.cfg = cfg
        self.device = torch.device(device)

    def activate(self, device):
        target = torch.device(device)
        backbone_dtype = _backbone_dtype(target)
        if target != self.device:
            self.backbone.to(device=target, dtype=backbone_dtype)
            self.head.to(target)
            self.device = target
        return self

    def cpu(self):
        return self.activate("cpu")


def load_hamer(source_dir, checkpoint, config_path, mean_params, mano_right, device="cuda"):
    source = Path(source_dir).expanduser().resolve()
    if not (source / "hamer").is_dir():
        raise FileNotFoundError(f"hamer_source must contain the 'hamer' package: {source}")
    ensure_package(source, "hamer")
    from hamer.configs import get_config
    from hamer.models.backbones import create_backbone
    from hamer.models.heads import build_mano_head

    _read_mano(mano_right)  # fail early with a clear message

    cfg = get_config(str(config_path))
    cfg.defrost()
    cfg.MANO.MEAN_PARAMS = str(mean_params)
    if "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
    cfg.freeze()

    with torch.device("cpu"):
        backbone = create_backbone(cfg)
        head = build_mano_head(cfg)
    target = torch.device(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    for module, prefix, dtype in ((backbone, "backbone.", _backbone_dtype(target)),
                                  (head, "mano_head.", torch.float32)):
        module.load_state_dict({name[len(prefix):]: value for name, value in state.items()
                                if name.startswith(prefix)}, strict=True)
        module.to(device=target, dtype=dtype).eval()
    del state
    return HamerModel(backbone, head, cfg, target)


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _sample_mask(valid, stride):
    if stride == 1:
        return valid.copy()
    sampled = np.zeros_like(valid)
    for side in range(2):
        for start, stop in _runs(valid[:, side]):
            sampled[start:stop:stride, side] = True
            sampled[stop - 1, side] = True  # anchor both ends of every visible span
    return sampled


def _fill_sampled(rotations, valid, sampled):
    from scipy.spatial.transform import Rotation, Slerp
    for side in range(2):
        for start, stop in _runs(valid[:, side]):
            anchors = start + np.flatnonzero(sampled[start:stop, side])
            if not len(anchors):
                valid[start:stop, side] = False
                continue
            first, last = anchors[0], anchors[-1]
            valid[start:first, side] = False
            valid[last + 1:stop, side] = False
            missing = first + np.flatnonzero(~sampled[first:last + 1, side])
            if len(missing):
                for joint in range(rotations.shape[2]):
                    interp = Slerp(anchors, Rotation.from_matrix(rotations[anchors, side, joint]))
                    rotations[missing, side, joint] = interp(missing).as_matrix()


def _crop_hand(image, center, extent, shape, resolution, flip):
    import cv2
    # SAM 3D hand boxes already carry hand-scale padding around the palm/fingers,
    # so multiplying extent by 2 again would shrink the hand inside the 256 px crop.
    size = max(float(extent[0] * shape[1] / shape[0]), float(extent[1]), 1.0)
    sy = resolution / size
    sx = -sy if flip else sy
    cx, cy = center
    transform = np.array([[sx, 0, resolution / 2 - sx * cx],
                          [0, sy, resolution / 2 - sy * cy]], dtype=np.float32)
    return cv2.warpAffine(image, transform, (resolution, resolution), flags=cv2.INTER_LINEAR)


def _as_rgb_frames(frames, total):
    """Normalise BCHW 0..1 tensors or HWC uint8 views to an indexable uint8 sequence."""
    if torch.is_tensor(frames):
        rgb = (frames[:total].clamp(0, 1) * 255.0).round().to(torch.uint8)
        return rgb.permute(0, 2, 3, 1).cpu().numpy()
    return frames[:total]


def _hand_visibility_track(hand_visibility, frames):
    """(T, 2) float visibility in [0, 1], or None."""
    if hand_visibility is None:
        return None
    array = hand_visibility.detach().cpu().numpy() if torch.is_tensor(hand_visibility) else np.asarray(hand_visibility)
    array = np.asarray(array, dtype=np.float32).squeeze()
    if array.ndim == 0:
        array = np.full((frames, 2), float(array), dtype=np.float32)
    elif array.ndim == 1:
        array = np.repeat(array[:, None], 2, axis=1) if len(array) == frames else np.full((frames, 2), float(array[0]))
    elif array.shape[1] != 2 and array.shape[0] == 2:
        array = array.T
    if array.shape != (frames, 2):
        raise ValueError(f"hand_visibility must be (T, 2) with T={frames}, got {np.shape(hand_visibility)}")
    return np.clip(array, 0.0, 1.0).astype(np.float32, copy=False)


@torch.inference_mode()
def refine_hands(model, frames, hand_boxes, stride=1, batch_size=DEFAULT_BATCH, progress_callback=None,
                 fps=30.0, hand_visibility=None):
    """frames (BCHW 0..1 or HWC uint8 sequence) + hand_boxes (T,2,4) xyxy -> finger rotations.

    ``hand_visibility`` (T, 2) optionally drops frames whose hand is cut by the
    frame edge or covered, so a truncated hand is not refined from a crop that
    does not contain it.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    boxes = (hand_boxes.detach().cpu().numpy() if torch.is_tensor(hand_boxes)
             else np.asarray(hand_boxes)).astype(np.float32)
    if boxes.ndim != 3 or boxes.shape[1:] != (2, 4):
        raise ValueError(f"hand_boxes must be (T,2,4), got {boxes.shape}")
    total = int(min(len(frames), boxes.shape[0]))
    if total == 0:
        return np.zeros((0, 2, FINGER_JOINTS, 3, 3), dtype=np.float32), np.zeros((0, 2), dtype=bool), 0
    rgb = _as_rgb_frames(frames, total)
    height, width = int(rgb[0].shape[0]), int(rgb[0].shape[1])

    finite = np.isfinite(boxes[:total]).all(-1)
    clean = np.where(finite[..., None], boxes[:total], 0)
    size = clean[..., 2:] - clean[..., :2]
    inside = np.maximum(0, np.minimum(clean[..., 2:], [width, height]) - np.maximum(clean[..., :2], 0))
    valid = finite & (size.min(-1) > 2) & (inside.min(-1) >= 4) & (inside.prod(-1) >= 0.1 * size.prod(-1))
    visibility = _hand_visibility_track(hand_visibility, total)
    if visibility is not None:
        valid = valid & (visibility > 0.05)
    sampled = _sample_mask(valid, stride)
    rotations = np.tile(np.eye(3, dtype=np.float32), (total, 2, FINGER_JOINTS, 1, 1))
    if not sampled.any():
        return rotations, np.zeros((total, 2), dtype=bool), 0
    cfg = model.cfg
    mean = 255 * np.asarray(cfg.MODEL.IMAGE_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = 255 * np.asarray(cfg.MODEL.IMAGE_STD, dtype=np.float32).reshape(3, 1, 1)
    resolution = int(cfg.MODEL.IMAGE_SIZE)
    mirror = np.diag([-1.0, 1.0, 1.0])

    items = []
    for index in range(total):
        for side in np.flatnonzero(sampled[index]):
            box = boxes[index, side]
            center = (box[:2] + box[2:]) / 2
            crop = _crop_hand(rgb[index], center, size[index, side],
                              cfg.MODEL.BBOX_SHAPE, resolution, flip=side == 0)
            crop = crop.transpose(2, 0, 1).astype(np.float32)
            items.append((index, int(side), (crop - mean) / std))

    size_hint = max(int(batch_size), 1)
    total_batches = (len(items) + size_hint - 1) // size_hint
    for batch_idx, offset in enumerate(range(0, len(items), size_hint)):
        batch = items[offset:offset + size_hint]
        images = torch.from_numpy(np.stack([item[2] for item in batch])).to(model.device)
        with torch.autocast("cuda", dtype=_cuda_autocast_dtype(model.device),
                            enabled=model.device.type == "cuda"):
            features = model.backbone(images[..., CROP_BORDER:-CROP_BORDER])
            params, _, _ = model.head(features)
            hands = params["hand_pose"].float().cpu().numpy()
        valid_positions, valid_hands = [], []
        for (index, side, _), hand in zip(batch, hands):
            if not np.isfinite(hand).all():
                valid[index, side] = False
                continue
            if side == 0:
                hand = mirror @ hand @ mirror
            valid_positions.append((index, side))
            valid_hands.append(hand)
        if valid_hands:
            stacked = np.stack(valid_hands, axis=0)
            projected = Rotation.from_matrix(stacked.reshape(-1, 3, 3)).as_matrix().reshape(
                len(valid_hands), FINGER_JOINTS, 3, 3)
            for (index, side), mat in zip(valid_positions, projected):
                rotations[index, side] = mat
        if progress_callback is not None:
            progress_callback(batch_idx + 1, total_batches)

    if stride > 1:
        _fill_sampled(rotations, valid, sampled)

    sigma = max(0.0, float(fps) / 30.0) if fps and float(fps) > 0.0 else 0.0
    if sigma > 0.0:
        for side in range(2):
            for start, stop in _runs(valid[:, side]):
                if stop - start < 2:
                    continue
                quats = Rotation.from_matrix(rotations[start:stop, side].reshape(-1, 3, 3)).as_quat()
                quats = quats.reshape(stop - start, FINGER_JOINTS, 4)
                signs = np.where((quats[:-1] * quats[1:]).sum(axis=-1) < 0, -1, 1)
                quats[1:] *= np.cumprod(signs, axis=0)[..., None]
                smooth = gaussian_filter1d(quats, sigma=sigma, axis=0, mode="nearest", truncate=3.0)
                rotations[start:stop, side] = Rotation.from_quat(
                    smooth.reshape(-1, 4)).as_matrix().reshape(stop - start, FINGER_JOINTS, 3, 3)
    return rotations, valid, len(items)


def merge_fingers(motion, rotations, valid, fade_frames=2, hand_visibility=None):
    """Overlay the 15 local finger joints per hand; keep both wrists and the body.

    ``hand_visibility`` is an optional (T, 2) track in [0, 1].  It multiplies
    the per-frame overlay weight, so a hand that is partially out of frame
    fades back to FlowHMR's own fingers instead of being distorted by a crop
    that only saw part of it.  ``None`` keeps the historical output bit for bit.
    """
    from .motionops import blend_rot6d

    rotations = rotations.detach().cpu().numpy() if torch.is_tensor(rotations) else np.asarray(rotations)
    valid = valid.detach().cpu().numpy() if torch.is_tensor(valid) else np.asarray(valid)
    valid = valid.astype(bool, copy=False)
    pose = motion["rot6d"]
    if pose.ndim != 4 or pose.shape[2:] != (52, 6):
        raise ValueError(f"Hand refinement expects (B, T, 52, 6) SMPL-H motion, got {tuple(pose.shape)}")
    batch, frames = pose.shape[:2]
    if rotations.shape[0] != frames:
        raise ValueError(f"HaMeR returned {rotations.shape[0]} frames for a {frames} frame motion")
    if not valid.any():
        return motion, 0

    result = dict(motion)
    result["rot6d"] = pose.clone()
    written = 0
    visibility = _hand_visibility_track(hand_visibility, frames)
    for side, offset in ((0, 22), (1, 37)):
        mask = torch.from_numpy(valid[:, side]).to(device=pose.device)
        if not bool(mask.any()):
            continue
        # FlowHMR stores the first two matrix columns, interleaved as 3x2.
        hand = rotations[valid[:, side], side, :, :, :2].reshape(-1, FINGER_JOINTS, 6)
        hand_t = torch.from_numpy(hand).to(pose).unsqueeze(0).expand(batch, -1, -1, -1)
        weights = np.ones(frames, dtype=np.float32)
        if fade_frames > 0:
            for start, stop in _runs(valid[:, side]):
                span = stop - start
                f_in = min(fade_frames, span) if start > 0 else 0
                f_out = min(fade_frames, span) if stop < frames else 0
                if f_in > 0:
                    t = np.linspace(0.0, 1.0, f_in + 2, dtype=np.float32)[1:-1]
                    weights[start:start + f_in] = np.minimum(weights[start:start + f_in], t * t * (3.0 - 2.0 * t))
                if f_out > 0:
                    t = np.linspace(0.0, 1.0, f_out + 2, dtype=np.float32)[1:-1][::-1]
                    weights[stop - f_out:stop] = np.minimum(weights[stop - f_out:stop], t * t * (3.0 - 2.0 * t))
        if visibility is not None:
            weights = weights * visibility[:, side]
        if fade_frames > 0 or visibility is not None:
            alpha = torch.from_numpy(weights[valid[:, side]]).to(device=pose.device, dtype=torch.float32).view(1, -1, 1, 1)
            blended = blend_rot6d(pose[:, mask, offset:offset + FINGER_JOINTS], hand_t, alpha)
            # A zero weight means the hand is not in the frame: keep FlowHMR's
            # own rotation bit for bit instead of a round-tripped alpha=0 blend.
            hand_t = torch.where(alpha > 0.0, blended, pose[:, mask, offset:offset + FINGER_JOINTS])
        result["rot6d"][:, mask, offset:offset + FINGER_JOINTS] = hand_t
        written += int(mask.sum()) * batch
    result["root_rot6d"] = result["rot6d"][:, :, 0]
    result["body_rot6d"] = result["rot6d"][:, :, 1:]
    result.pop("local_joints_positions", None)  # derived from the old finger rotations
    return result, written