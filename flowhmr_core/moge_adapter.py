"""MoGe-2 monocular camera intrinsics estimator (optional, offline-only).

Uses local MoGe-2 weights (e.g. ``models/geometry_estimation/moge_2_vitl_normal_fp16.safetensors``)
to estimate pinhole camera intrinsics ``K`` (fx, fy, cx, cy) without running the 4.3 GB VGGT pass.
"""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

MOGE2_VITL_NORMAL_CONFIG = {
    "encoder": {
        "backbone": "dinov2_vitl14",
        "intermediate_layers": [5, 11, 17, 23],
        "dim_out": 1024,
    },
    "neck": {
        "dim_in": [1026, 2, 2, 2, 2],
        "dim_out": None,
        "dim_res_blocks": [1024, 256, 128, 64, 32],
        "num_res_blocks": [0, 2, 2, 2, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    },
    "points_head": {
        "dim_in": [1024, 256, 128, 64, 32],
        "dim_out": [None, None, None, None, 3],
        "dim_res_blocks": [1024, 256, 128, 64, 32],
        "num_res_blocks": [0, 1, 1, 1, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    },
    "normal_head": {
        "dim_in": [1024, 256, 128, 64, 32],
        "dim_out": [None, None, None, None, 3],
        "dim_res_blocks": [1024, 256, 128, 64, 32],
        "num_res_blocks": [0, 1, 1, 1, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    },
    "mask_head": {
        "dim_in": [1024, 256, 128, 64, 32],
        "dim_out": [None, None, None, None, 1],
        "dim_res_blocks": [1024, 256, 128, 64, 32],
        "num_res_blocks": [0, 1, 1, 1, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    },
    "scale_head": {"dims": [1024, 1024, 1024, 1]},
    "remap_output": "exp",
    "num_tokens_range": [1200, 3600],
}


class MoGe2Model:
    """Thin device-managed wrapper around MoGeModel."""

    def __init__(self, model, device):
        self.model = model
        self.device = torch.device(device)

    def activate(self, device=None):
        target = self.device if device is None else torch.device(device)
        self.model.to(target)
        self.device = target
        return self

    def cpu(self):
        return self.activate("cpu")


def _import_moge(source_dir=""):
    if source_dir and str(source_dir).strip():
        resolved = os.path.abspath(os.path.expanduser(str(source_dir).strip().strip('"')))
        if os.path.isdir(resolved) and resolved not in sys.path:
            sys.path.insert(0, resolved)
    try:
        mod = importlib.import_module("moge.model.v2")
        return mod.MoGeModel
    except ImportError as exc:
        raise ImportError(
            "MoGe-2 intrinsics mode requires the `moge` and `utils3d` packages "
            "(or a local MoGe repo path passed via `moge_source`)."
        ) from exc


def load_moge2(checkpoint, device="cpu", source_dir=""):
    """Load local MoGe-2 weights (.safetensors or .pt) without network access."""
    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"MoGe-2 checkpoint not found: {ckpt}")
    MoGeModel = _import_moge(source_dir)
    if ckpt.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        model = MoGeModel(**MOGE2_VITL_NORMAL_CONFIG)
        state = load_file(str(ckpt))
        model.load_state_dict(state, strict=False)
    else:
        payload = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        cfg = payload.get("model_config") if isinstance(payload, dict) else None
        model = MoGeModel(**(cfg or MOGE2_VITL_NORMAL_CONFIG))
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        model.load_state_dict(state, strict=False)
    target = torch.device(device)
    model.eval().to(target)
    return MoGe2Model(model, target)


def _frame_to_chw(frame):
    if torch.is_tensor(frame):
        if frame.ndim == 3 and frame.shape[0] in (1, 3, 4):
            chw = frame[:3].float()
        else:
            chw = frame[..., :3].permute(2, 0, 1).float()
        if float(chw.max()) > 1.5:
            chw = chw / 255.0
        return chw.clamp(0.0, 1.0)
    arr = np.asarray(frame)[..., :3]
    chw = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float()
    if float(chw.max()) > 1.5:
        chw = chw / 255.0
    return chw.clamp(0.0, 1.0)


@torch.inference_mode()
def estimate_intrinsics(moge_model, frames, max_samples=4, resolution_level=5):
    """Estimate a (3, 3) float32 pinhole K matrix from sampled frames."""
    total = len(frames)
    if total == 0:
        raise ValueError("estimate_intrinsics requires at least one frame")
    picks = np.linspace(0, total - 1, min(total, max(int(max_samples), 1))).round().astype(int)
    first_chw = _frame_to_chw(frames[0])
    _, height, width = first_chw.shape

    device = moge_model.device
    level = int(resolution_level)
    fxs, fys = [], []
    for index in picks:
        chw = _frame_to_chw(frames[int(index)]).to(device)
        out = moge_model.model.infer(chw, resolution_level=level)
        k_norm = out["intrinsics"].detach().float().cpu()
        fxs.append(float(k_norm[0, 0]) * width)
        fys.append(float(k_norm[1, 1]) * height)

    fx = float(np.median(fxs))
    fy = float(np.median(fys))
    return torch.tensor(
        [[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
