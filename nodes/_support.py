"""Shared helpers for the FlowHMR nodes."""

import os
from pathlib import Path

import numpy as np
import torch

import folder_paths

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
DEVICES = ("auto", "cuda", "cpu")


def torch_device(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def torch_dtype(name):
    return DTYPES[name]


def free_memory():
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except ImportError:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Progress:
    """ComfyUI ProgressBar + interrupt check with a no-op fallback outside ComfyUI."""

    def __init__(self, total):
        self.total = max(int(total), 1)
        self._bar = None
        self._mm = None
        try:
            import comfy.utils
            import comfy.model_management as mm
            self._bar = comfy.utils.ProgressBar(self.total)
            self._mm = mm
        except ImportError:
            pass

    def update(self, step=None, total=None):
        if self._mm is not None:
            self._mm.throw_exception_if_processing_interrupted()
        if self._bar is not None:
            if step is not None and total is not None:
                self._bar.update_absolute(int(step), int(total))
            else:
                self._bar.update(1)


def model_choices(folder, fallback):
    names = folder_paths.get_filename_list(folder)
    return sorted(names) or [fallback]


def resolve_model_file(folder, name, relative_default):
    """Map a combo selection back to a path without trusting the string blindly."""
    if name and name != "none":
        full = folder_paths.get_full_path(folder, name)
        if full and os.path.isfile(full):
            return full
    roots = folder_paths.get_folder_paths(folder)
    for root in roots:
        candidate = os.path.join(root, relative_default)
        if os.path.isfile(candidate):
            return candidate
    # A bare filename is common in saved workflows; accept it one level down.
    if name and name != "none":
        base = os.path.basename(name)
        for root in roots:
            found = sorted(Path(root).glob(f"*/{base}")) or sorted(Path(root).glob(f"*/*/{base}"))
            if found:
                return str(found[0])
    return None


def image_to_frames(image):
    """ComfyUI IMAGE (B,H,W,C float 0..1) -> list of HWC uint8 RGB arrays."""
    frames = []
    for index in range(image.shape[0]):
        frame = (image[index].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        frames.append(np.ascontiguousarray(frame))
    return frames


def frames_to_image(frames):
    array = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(array)


def boxes_to_xyxy(boxes, width, height):
    """Accept normalised or pixel boxes and return clamped pixel xyxy."""
    boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4).clone()
    if float(boxes.max()) <= 1.5:
        boxes[:, [0, 2]] *= width
        boxes[:, [1, 3]] *= height
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
    return boxes


def expand_box(box, scale, width, height):
    cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
    half_w = (box[2] - box[0]) * 0.5 * scale
    half_h = (box[3] - box[1]) * 0.5 * scale
    return [max(0.0, cx - half_w), max(0.0, cy - half_h),
            min(float(width), cx + half_w), min(float(height), cy + half_h)]


def require(value, message):
    if value is None:
        raise FileNotFoundError(message)
    return value