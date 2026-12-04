"""VGGT-Omega bridge for source-camera estimation.

VGGT ships as its own source tree; point `vggt_source` at the directory that
contains the `vggt_omega` package.  Only the camera path is used here, so the
depth head is dropped from the state dict and the camera head is kept off the
device while the aggregator runs - that is what makes 1B parameters fit in
8 GB alongside everything else.
"""

import math
from pathlib import Path

import torch
from PIL import Image

from . import vram
from .source_import import ensure_package

IMAGE_RESOLUTION = 512
MAX_CAMERA_FRAMES = 64
CAMERA_FRAME_BUDGETS = (MAX_CAMERA_FRAMES, 48, 32, 16)


def _import_vggt(source_dir):
    source = Path(source_dir).expanduser().resolve()
    if not (source / "vggt_omega").is_dir():
        raise FileNotFoundError(f"vggt_source must contain the 'vggt_omega' package: {source}")
    ensure_package(source, "vggt_omega")
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera
    return VGGTOmega, encoding_to_camera


class VGGTCameraModel:
    def __init__(self, model, device, compact):
        self.model = model
        self.device = torch.device(device)
        self.compact = compact

    def activate(self, device):
        target = torch.device(device)
        if target == self.device:
            return self
        if self.compact:
            if target.type == "cuda":
                dtype = _vggt_dtype(target)
                for module in self.model.aggregator.modules():
                    if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
                        module.to(device=target, dtype=dtype)
                self.model.aggregator.to(target)
                self.model.camera_head.to("cpu")
            else:
                self.model.to(target)
        else:
            self.model.to(target)
        self.device = target
        return self

    def cpu(self):
        return self.activate("cpu")


def _vggt_dtype(device):
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def load_vggt(source_dir, checkpoint, device="cpu", compact=True):
    VGGTOmega, _ = _import_vggt(source_dir)
    target = torch.device(device)
    # Build on the meta device so the 4.3 GB checkpoint is the only copy in RAM.
    with torch.device("meta"):
        model = VGGTOmega(enable_depth=False, autocast=False).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict({key: value for key, value in state.items()
                           if not key.startswith("dense_head.")}, assign=True)
    aggregator = model.aggregator
    aggregator.cached_layer_indices = {aggregator.depth - 1}
    if compact and target.type == "cuda":
        dtype = _vggt_dtype(target)
        # Only the layers autocast already runs in the lower dtype; keep the
        # normalization, residual scales and tokens in float32.
        for module in aggregator.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
                module.to(device=target, dtype=dtype)
        aggregator.to(target)
    else:
        model.to(target)
    model.cached_source = source_dir
    return VGGTCameraModel(model, target, compact)


def _preprocess_frames(frames, image_resolution=IMAGE_RESOLUTION):
    """VGGT's max_size uncropped preprocessing on in-memory uint8 frames."""
    from torchvision import transforms as TF
    from vggt_omega.utils.load_fn import _max_size_target_shape, _pad_images_to_common_size

    to_tensor = TF.ToTensor()
    images, shapes = [], set()
    arrays = frames.permute(0, 2, 3, 1).cpu().numpy()
    for array in arrays:
        image = Image.fromarray(array, mode="RGB")
        width, height = image.size
        target_h, target_w = _max_size_target_shape(height / max(width, 1), image_resolution, 16)
        image = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
        tensor = to_tensor(image)
        shapes.add((tensor.shape[1], tensor.shape[2]))
        images.append(tensor)
    if len(shapes) > 1:
        images = _pad_images_to_common_size(images, shapes)
    return torch.stack(images)


def _predict_pose(camera_model, images):
    model, device, compact = camera_model.model, camera_model.device, camera_model.compact
    dtype = _vggt_dtype(device) if device.type == "cuda" else torch.float32
    with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
        tokens, patch_start = model.aggregator(images.unsqueeze(0))
        # The camera head only reads the camera/register tokens of the last layer.
        camera_tokens = tokens[-1][:, :, :patch_start].contiguous()
    del tokens
    head = model.camera_head
    staged = compact and device.type == "cuda"
    if staged:
        torch.cuda.empty_cache()
    try:
        if staged:
            head.to(device)
        with torch.autocast(device.type, enabled=False):
            return head([camera_tokens], patch_token_start=patch_start).float().cpu()
    finally:
        if staged:
            head.to("cpu")


def _yup_rotation(extrinsic):
    """OpenCV cam<-world to the Y-up convention FlowHMR conditions on."""
    count = extrinsic.shape[0]
    matrix = torch.eye(4, dtype=extrinsic.dtype)
    matrix = matrix.unsqueeze(0).repeat(count, 1, 1)
    matrix[:, :3, :4] = extrinsic
    flip = torch.eye(4, dtype=extrinsic.dtype)
    flip[1, 1] = -1
    flip[2, 2] = -1
    return (matrix @ flip)[:, :3, :3]


def _slerp_expand(rotation, picks, total):
    """Fill sampled camera rotations with slerp instead of a staircase.

    Nearest-neighbour repeats make every unsampled frame reuse the previous
    rotation, so interval > 1 feeds the MMDiT a square-wave camera signal and
    the world trajectory jitters at every sample boundary.
    """
    if len(picks) == total:
        return rotation
    if len(picks) == 1:
        return rotation.expand(total, 3, 3)
    from scipy.spatial.transform import Rotation, Slerp

    index = torch.as_tensor(picks)
    target = torch.arange(total).clamp(min=picks[0], max=picks[-1])
    track = Slerp(index.numpy(), Rotation.from_matrix(rotation.double().numpy()))
    filled = track(target.numpy()).as_matrix()
    return torch.from_numpy(filled).to(rotation.dtype)


def _expand_intrinsics(intrinsic, picks, total, height, width):
    """Linearly interpolate sampled (N, 3, 3) intrinsics onto every clip frame."""
    if intrinsic is None or intrinsic.numel() == 0 or not picks:
        return intrinsic_from_image(torch.empty(1, height, width)).unsqueeze(0).expand(total, 3, 3).clone()
    intrinsic = intrinsic.detach().float().cpu()
    if intrinsic.ndim == 2:
        return intrinsic.unsqueeze(0).expand(total, 3, 3).clone()
    if len(picks) == total:
        return intrinsic
    if len(picks) == 1:
        return intrinsic[0:1].expand(total, 3, 3).clone()
    idx = torch.as_tensor(picks, dtype=torch.long)
    frames = torch.arange(total, dtype=torch.long).clamp(min=picks[0], max=picks[-1])
    right = torch.searchsorted(idx, frames, right=True).clamp(1, len(picks) - 1)
    left = right - 1
    span = (idx[right] - idx[left]).clamp_min(1).float()
    weight = ((frames - idx[left]).float() / span).clamp(0.0, 1.0)[:, None, None]
    return intrinsic[left] * (1.0 - weight) + intrinsic[right] * weight


def _is_static(rotation, valid=None, tolerance=1e-3):
    """True when every frame keeps the first rotation to within `tolerance` radians.

    'valid' is the mask the conditioning reads.  Once the slerp has filled the
    frames without a sample of their own that is every frame, and that is the
    track the model sees: judging only the samples would call a clip static on
    the strength of frames it no longer conditions on.
    """
    if rotation.shape[0] < 2:
        return True
    relative = rotation @ rotation[0].transpose(-1, -2)
    angle = torch.acos(((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0))
    if valid is not None:
        angle = angle[torch.as_tensor(valid).bool()]
    return angle.numel() == 0 or float(angle.max()) <= tolerance


def validate_camera(rotation):
    """Per-frame rotation check -> (valid (T,) bool, report).

    Upstream throws away a whole track whose rotations are not orthonormal with
    det +1 (multishot/camera.py).  A per-frame mask is safer here: one broken
    VGGT sample then costs that frame's camera move instead of the clip.
    """
    rotation = torch.as_tensor(rotation, dtype=torch.float32)
    if rotation.dim() != 3 or tuple(rotation.shape[1:]) != (3, 3):
        raise ValueError(f"camera rotation must be (T,3,3), got {tuple(rotation.shape)}")
    total = rotation.shape[0]
    identity = torch.eye(3, dtype=rotation.dtype, device=rotation.device)
    finite = torch.isfinite(rotation).flatten(1).all(1)
    # Feed the identity where the values are not finite so the determinant stays
    # meaningful; those frames are already failed by `finite`.
    clean = torch.where(finite.view(-1, 1, 1), rotation, identity)
    orthonormal = (clean @ clean.transpose(1, 2) - identity).abs().flatten(1).amax(1) <= 1e-5
    determinant = torch.linalg.det(clean.double())
    handed = (determinant - 1.0).abs() <= 1e-5
    valid = finite & orthonormal & handed
    reasons = []
    for index in torch.nonzero(~valid).flatten().tolist():
        if not bool(finite[index]):
            reasons.append(f"frame {index}: non-finite values")
        elif not bool(orthonormal[index]):
            error = float((clean[index] @ clean[index].T - identity).abs().amax())
            reasons.append(f"frame {index}: not orthonormal, max |R R^T - I| = {error:.2e}")
        else:
            reasons.append(f"frame {index}: det = {float(determinant[index]):.6f}, expected +1")
    summary = f"{total - int(valid.sum())}/{total} camera rotations invalid"
    if not reasons:
        return valid, summary
    return valid, summary + ": " + "; ".join(reasons[:4]) + (" ..." if len(reasons) > 4 else "")


def camera_picks(total, interval=1, budget=MAX_CAMERA_FRAMES):
    """The frames a camera pass at 'budget' samples: VGGT reads them all at once."""
    stride = max(int(interval), math.ceil(total / budget))
    picks = list(range(0, total, stride))
    if picks[-1] != total - 1:
        picks.append(total - 1)  # slerp cannot extrapolate past the last sample
    return picks


def camera_budgets(device):
    """The sample budgets a pass may use on 'device': the ladder only pays off on a card."""
    return CAMERA_FRAME_BUDGETS if torch.device(device).type == "cuda" else CAMERA_FRAME_BUDGETS[:1]


@torch.inference_mode()
def estimate_camera(camera_model, frames, interval=1, image_resolution=IMAGE_RESOLUTION,
                    sampled_frames=None, total=None, budget=None):
    """frames: BCHW uint8 -> per-frame rotation, intrinsics, validity mask, and the picks.

    Two ways in, and the result is indexed by clip frame either way.  The caller
    that holds the whole clip lets the pass pick: it walks the budget ladder here
    and samples every rung from the clip.  The caller that holds only some of the
    frames (the worker writes just the ones a pass reads) names their clip
    positions, the clip length and the budget they were picked for, and the call
    runs at that one rung - a clip that does not fit goes back to that caller,
    which samples the whole clip again one budget down.
    """
    _, encoding_to_camera = _import_vggt(camera_model.model.cached_source)
    if sampled_frames is None:
        given = list(range(int(frames.shape[0])))
        total = int(frames.shape[0])
        ladder = camera_budgets(camera_model.device)
    else:
        given = [int(value) for value in sampled_frames]
        if len(given) != int(frames.shape[0]):
            raise ValueError(f"frame_index names {len(given)} frames, {int(frames.shape[0])} arrived")
        if total is None or budget is None:
            raise ValueError("a sampled pass needs the clip length and the budget its frames came from")
        total = int(total)
        if not given or given[0] < 0 or given[-1] >= total:
            raise ValueError(f"frame_index runs {given[0]}..{given[-1]} in a clip of {total} frames")
        ladder = (int(budget),)
    height, width = int(frames.shape[-2]), int(frames.shape[-1])

    def attempt(budget):
        """One pass at 'budget', reading only the frames this call was handed."""
        if sampled_frames is None:
            picks = camera_picks(total, interval, budget)
            images = _preprocess_frames(frames[picks], image_resolution)
        else:
            picks = list(given)
            images = _preprocess_frames(frames, image_resolution)
        images = images.to(camera_model.device)
        return (picks, _predict_pose(camera_model, images),
                (int(images.shape[-2]), int(images.shape[-1])))

    # The sampled batch dies with the attempt: pose encoding reads the pose, not the images.
    budget, (picks, pose, resolution), _ = vram.climb("vggt camera pass", ladder, attempt)
    extrinsic, intrinsic = encoding_to_camera(pose, (height, width))
    extrinsic = extrinsic[0] if extrinsic.ndim == 4 else extrinsic
    intrinsic = intrinsic[0] if intrinsic.ndim == 4 else intrinsic
    rotation = _yup_rotation(extrinsic.detach().float().cpu())
    sampled_valid, sampled_report = validate_camera(rotation)
    if not bool(sampled_valid.all()):
        print(f"  [vggt] {sampled_report}")

    good = torch.nonzero(sampled_valid, as_tuple=False).flatten().tolist()
    intrinsic_cpu = intrinsic.detach().float().cpu()
    if len(good) == len(picks):
        expanded_rotation = _slerp_expand(rotation, picks, total)
        expanded_intrinsic = _expand_intrinsics(intrinsic_cpu, picks, total, height, width)
    elif len(good) >= 2:
        good_picks = [picks[i] for i in good]
        expanded_rotation = _slerp_expand(rotation[good], good_picks, total)
        expanded_intrinsic = _expand_intrinsics(intrinsic_cpu[good], good_picks, total, height, width)
    elif len(good) == 1:
        expanded_rotation = rotation[good[0]:good[0] + 1].expand(total, 3, 3).clone()
        expanded_intrinsic = _expand_intrinsics(intrinsic_cpu[good[0]:good[0] + 1], [picks[good[0]]], total, height, width)
    else:
        expanded_rotation = torch.eye(3, dtype=rotation.dtype).repeat(total, 1, 1)
        expanded_intrinsic = _expand_intrinsics(None, [], total, height, width)

    frame_index = torch.tensor(picks)
    # Which sample each frame was interpolated from.  The slerp above already gave
    # every frame a rotation, so the mask the conditioning reads is all True -
    # repeating frame 0 for a failed sample is what used to undo the
    # interpolation.  What the samples themselves looked like stays in raw_valid
    # for the report.
    nearest = (torch.searchsorted(frame_index, torch.arange(total), right=True) - 1).clamp(0, len(picks) - 1)
    raw_valid = sampled_valid[nearest]
    valid = torch.ones(total, dtype=torch.bool) if good else raw_valid
    quality = "ok" if bool(raw_valid.all()) else (
        f"{int((~raw_valid).sum())}/{total} frames carry no valid camera sample")
    return {
        "rotation": expanded_rotation,
        "intrinsic": expanded_intrinsic,
        "frame_index": frame_index,
        "sampled": rotation,
        "valid": valid,
        "raw_valid": raw_valid,
        "quality": quality,
        "frames": total,
        "budget": budget,
        "resolution": resolution,
    }


def static_camera(frames):
    """Identity rotation for every frame: the upstream default, with every frame valid.

    Frame count alone says nothing about the image, so no intrinsic is attached.
    """
    count = int(frames)
    return {"rotation": torch.eye(3).repeat(count, 1, 1),
            "frame_index": torch.arange(count),
            "valid": torch.ones(count, dtype=torch.bool)}


def camera_report(camera):
    """One-line summary of what a camera estimate actually used."""
    rotation = torch.as_tensor(camera["rotation"]).float()
    valid = camera.get("valid")
    sampled = int(camera.get("sampled", rotation).shape[0])
    parts = [f"{int(rotation.shape[0])} frames, {sampled} camera samples"]
    resolution = camera.get("resolution")
    if resolution is not None:
        height, width = (int(value) for value in resolution)
        parts.append(f"at {width}x{height}")
    intrinsic = camera.get("intrinsic")
    if intrinsic is None:
        parts.append("no intrinsic")
    else:
        intrinsic = torch.as_tensor(intrinsic).float()
        first_k = intrinsic[0] if intrinsic.ndim == 3 else intrinsic
        parts.append(f"fx={float(first_k[0, 0]):.1f} fy={float(first_k[1, 1]):.1f}")
    parts.append("static camera" if _is_static(rotation, valid) else "moving camera")
    # The frames the slerp had to cover: a failed sample costs its neighbours a
    # camera move of their own, so how many there were is what the user reads here.
    raw = camera.get("raw_valid")
    failed = 0 if raw is None else int((~torch.as_tensor(raw).bool()).sum())
    if failed:
        parts.append(f"{failed}/{int(rotation.shape[0])} frames carry no valid camera sample")
    budget = camera.get("budget")
    if budget is not None and int(budget) < MAX_CAMERA_FRAMES:
        parts.append(f"fell back to {int(budget)} samples after out of memory")
    else:
        parts.append("no fallback")
    if camera.get("gravity_R") is not None:
        parts.append(f"gravity roll={float(camera.get('roll_deg', 0.0)):+.1f} deg "
                     f"pitch={float(camera.get('pitch_deg', 0.0)):+.1f} deg")
    return ", ".join(parts)


def _fill_nearest(rotation, valid):
    """Repeat the closest frame that has a rotation, the first one when none has.

    A frame without a sample of its own would hand NaN to the attention block and
    poison the whole clip; its neighbour is the rotation it was interpolated from,
    so repeating that costs nothing but the move between the two.
    """
    good = torch.nonzero(valid, as_tuple=False).flatten()
    if good.numel() == 0:
        return rotation[0:1].expand_as(rotation).clone()
    frames = torch.arange(rotation.shape[0], device=good.device)
    right = torch.searchsorted(good, frames, right=True).clamp(0, good.numel() - 1)
    left = (right - 1).clamp_min(0)
    # Ties go to the earlier frame, as the sample a frame was filled from does.
    pick = torch.where(frames - good[left] <= good[right] - frames, left, right)
    return rotation[good[pick]]


def camera_conditioning(camera):
    """FLOWHMR_CAMERA dict -> the (T,9) camera input plus a one-line report.

    An invalid frame would hand NaN to the attention block and poison the whole
    clip, so it repeats the nearest frame that has a rotation: that only costs
    that frame's move.
    """
    rotation = torch.as_tensor(camera["rotation"]).float()
    valid = camera.get("valid")
    replaced = 0
    if valid is not None:
        valid = torch.as_tensor(valid).bool()
        replaced = int((~valid).sum())
        if replaced:
            rotation = _fill_nearest(rotation, valid)
    report = f"{rotation.shape[0]} frames, {replaced} without a sample of their own"
    return camera_feature(rotation), report


def camera_feature(rotations):
    """Rotation relative to the first frame, flattened to the 9 values the MMDiT reads.

    Absolute rotations carry whatever world axes VGGT picked; training
    conditioned on R_t @ R_0.T (compute_camera_features), so passing the raw
    matrices would hand the model a fixed offset it never saw.
    """
    rotations = rotations.float()
    relative = rotations @ rotations[0].transpose(-1, -2)
    return relative.reshape(rotations.shape[0], 9)


def intrinsic_from_image(image):
    """Default intrinsics from a frame tensor (..., H, W): diagonal focal, as upstream."""
    height, width = image.shape[-2:]
    focal = math.hypot(float(height), float(width))
    return torch.tensor([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])