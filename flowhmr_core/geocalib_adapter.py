"""GeoCalib bridge for gravity alignment on pitched or tilted cameras.

GeoCalib predicts the camera's gravity vector and roll/pitch angles in OpenCV
image space (+X right, +Y down, +Z forward).  FlowHMR decodes motion in the
frame-0 Y-up camera frame (+X right, +Y up, +Z backward), so a pitched or
tilted shot leaves the decoded person leaning and breaks contact/sole floor
assumptions.  This adapter loads the local `geocalib/pinhole.tar` checkpoint via
`ensure_package` (without mutating the module search path or downloading weights) and
produces the Y-up alignment matrix `R_align` that levels the motion upright.
"""

from pathlib import Path

import numpy as np
import torch

from .geometry import rot6d_to_rotation_matrix, rotation_matrix_to_rot6d
from .motionops import DERIVED_KEYS
from .source_import import ensure_package


def _import_geocalib(source_dir):
    source = Path(source_dir).expanduser().resolve()
    if not (source / "geocalib").is_dir():
        raise FileNotFoundError(f"geocalib_source must contain the 'geocalib' package: {source}")
    ensure_package(source, "geocalib")
    from geocalib import GeoCalib
    from geocalib.gravity import Gravity
    return GeoCalib, Gravity


class GeoCalibModel:
    def __init__(self, model, device):
        self.model = model
        self.device = torch.device(device)

    def activate(self, device):
        target = torch.device(device)
        if target != self.device:
            self.model.to(target)
            self.device = target
        return self

    def cpu(self):
        return self.activate("cpu")


def load_geocalib(source_dir, checkpoint, device="cpu"):
    """Load local GeoCalib weights without network downloads."""
    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"GeoCalib checkpoint not found: {ckpt}")
    GeoCalib, _ = _import_geocalib(source_dir)
    model = GeoCalib(weights=str(ckpt)).eval()
    target = torch.device(device)
    model.to(target)
    model.cached_source = str(source_dir)
    return GeoCalibModel(model, target)


def gravity_align_yup(roll, pitch, source_dir=None):
    """(3, 3) rotation matrix mapping frame-0 FlowHMR Y-up coords to gravity-leveled Y-up."""
    if source_dir is not None:
        _, Gravity = _import_geocalib(source_dir)
    else:
        from . import sources
        path, _ = sources.require("geocalib", "")
        _, Gravity = _import_geocalib(path)
    r_cv = Gravity.from_rp(torch.as_tensor(roll, dtype=torch.float32),
                           torch.as_tensor(pitch, dtype=torch.float32)).R
    # GeoCalib's R_cv.T levels OpenCV cam space (+X right, +Y down, +Z forward)
    # so gravity up aligns with [0, -1, 0].  Conjugating by F = diag(1, -1, -1)
    # turns that into FlowHMR's Y-up space (+X right, +Y up, +Z backward).
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32, device=r_cv.device))
    return (flip @ r_cv.transpose(-1, -2) @ flip).float()


@torch.inference_mode()
def estimate_gravity(geocalib_model, frames, stride=8, max_samples=8):
    """Estimate camera gravity alignment from sampled RGB frames.

    Accepts BCHW float/uint8 tensors or a sequence of HWC uint8 views.
    Returns dict with `R_align` (3, 3), `roll_deg`, `pitch_deg`, `vfov_deg`,
    and `samples`.
    """
    total = len(frames)
    if total == 0:
        raise ValueError("estimate_gravity requires at least one frame")
    picks = list(range(0, total, max(int(stride), 1)))
    if len(picks) > max(int(max_samples), 1):
        indices = np.linspace(0, len(picks) - 1, int(max_samples)).round().astype(int)
        picks = [picks[i] for i in indices]

    device = geocalib_model.device
    rolls, pitches, vfovs = [], [], []
    for index in picks:
        frame = frames[index]
        if torch.is_tensor(frame):
            if frame.ndim == 3 and frame.shape[0] in (1, 3, 4):
                chw = frame[:3].float()
                if float(chw.max()) > 1.5:
                    chw = chw / 255.0
            else:
                chw = frame[..., :3].permute(2, 0, 1).float()
                if float(chw.max()) > 1.5:
                    chw = chw / 255.0
        else:
            chw = torch.from_numpy(np.ascontiguousarray(frame[..., :3])).permute(2, 0, 1).float() / 255.0
        result = geocalib_model.model.calibrate(chw.clamp(0.0, 1.0).to(device), camera_model="pinhole")
        rp = result["gravity"].rp.detach().float().cpu().reshape(-1, 2)[0]
        rolls.append(float(rp[0]))
        pitches.append(float(rp[1]))
        vfovs.append(float(result["camera"].vfov.detach().float().cpu().reshape(-1)[0]))

    med_roll = float(np.median(rolls))
    med_pitch = float(np.median(pitches))
    med_vfov = float(np.median(vfovs))
    r_align = gravity_align_yup(med_roll, med_pitch, getattr(geocalib_model.model, "cached_source", None))
    return {
        "R_align": r_align.cpu(),
        "roll_deg": float(np.degrees(med_roll)),
        "pitch_deg": float(np.degrees(med_pitch)),
        "vfov_deg": float(np.degrees(med_vfov)),
        "samples": len(picks),
    }


def align_motion_gravity(motion, r_align):
    """Rotate decoded SMPL-H root orientation and world tracks into gravity-leveled Y-up space.

    Rotates around the clip's frame-0 root position so the subject stays near the
    origin while uprighting pitched or rolled camera predictions.
    """
    rot = torch.as_tensor(r_align, dtype=torch.float64).reshape(3, 3)
    if torch.allclose(rot, torch.eye(3, dtype=torch.float64), atol=1e-6):
        return motion

    result = dict(motion)
    rot6d = motion["rot6d"]
    dtype = rot6d.dtype
    device = rot6d.device
    rot_dev = rot.to(device=device)

    root_mat = rot6d_to_rotation_matrix(rot6d[:, :, 0].double())
    aligned_root = rotation_matrix_to_rot6d(rot_dev.unsqueeze(0).unsqueeze(0) @ root_mat).to(dtype)
    new_rot6d = rot6d.clone()
    new_rot6d[:, :, 0] = aligned_root
    result["rot6d"] = new_rot6d
    result["root_rot6d"] = new_rot6d[:, :, 0]
    result["body_rot6d"] = new_rot6d[:, :, 1:]

    anchor = None
    if "trans" in motion and torch.is_tensor(motion["trans"]):
        trans = motion["trans"].double()
        anchor = trans[:, 0:1, :]
        result["trans"] = (anchor + (trans - anchor) @ rot_dev.transpose(-1, -2)).to(motion["trans"].dtype)

    for key in ("pelvis_world", "smooth_root_pos"):
        if key in motion and torch.is_tensor(motion[key]):
            track = motion[key].double()
            pivot = track[:, 0:1, :] if anchor is None else anchor
            result[key] = (pivot + (track - pivot) @ rot_dev.transpose(-1, -2)).to(motion[key].dtype)

    for key in DERIVED_KEYS:
        if key not in ("pelvis_world", "smooth_root_pos"):
            result.pop(key, None)
    result.pop("ground", None)
    return result
