"""Shared helpers for the FlowHMR nodes."""

import collections
import os
import weakref
from pathlib import Path

import numpy as np
import torch

import folder_paths

from ..flowhmr_core import vram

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
    """Give the allocator's cached blocks back once.

    vram.soft_empty_cache is this pack's one call for that, and under ComfyUI it
    already synchronises, empties and collects the IPC blocks, so the
    torch.cuda.empty_cache this used to add behind it emptied the same allocator a
    second time.
    """
    vram.soft_empty_cache()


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


_FRAMES_KEPT = 2
_FRAME_CHUNK = 64 * 2 ** 20


class _FrameStore:
    """The last clips converted, keyed by the tensor they came from.

    ComfyUI hands the same IMAGE tensor to every node that reads it, and each of
    them used to run its own float->uint8 pass, one `.cpu()` per frame.  Keyed by
    the tensor's identity and version, so an in-place edit converts again and an
    id that torch reuses cannot hit.  Two clips deep, and the input is held
    weakly: a clip whose tensor is gone takes its converted bytes with it at the
    next conversion, so nothing here outlives the prompt that asked for it.
    """

    def __init__(self, kept=_FRAMES_KEPT):
        self.kept = kept
        self.entries = collections.OrderedDict()
        self.conversions = 0
        self.hits = 0

    @staticmethod
    def _key(image):
        return (id(image), image.data_ptr(), tuple(image.shape), image.dtype,
                image.device, image._version)

    def views(self, image):
        key = self._key(image)
        entry = self.entries.get(key)
        if entry is not None and entry[0]() is image:
            self.hits += 1
            self.entries.move_to_end(key)
            return entry[1]
        if entry is not None:
            del self.entries[key]
        views = _convert(image)
        self.entries[key] = (weakref.ref(image), views)
        self.conversions += 1
        for stale in [stale for stale, held in self.entries.items() if held[0]() is None]:
            del self.entries[stale]
        while len(self.entries) > self.kept:
            self.entries.popitem(last=False)
        return views


def _convert(image):
    """One uint8 buffer for the clip, filled a chunk at a time.

    Chunked so the float32 temporary is bounded (a 274 frame 1080p clip would
    otherwise need a 6.8 GB one), and one `.cpu()` per chunk instead of one per
    frame: each of those is a synchronising copy on a CUDA image.
    """
    count, height, width, channels = image.shape
    out = torch.empty((count, height, width, channels), dtype=torch.uint8)
    step = max(1, _FRAME_CHUNK // max(1, height * width * channels * 4))
    for start in range(0, count, step):
        stop = min(start + step, count)
        out[start:stop] = (image[start:stop].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu()
    array = out.numpy()
    views = []
    for index in range(count):
        view = array[index]
        view.flags.writeable = False
        views.append(view)
    return views


_FRAMES = _FrameStore()


def frames_view(image, start=None, stop=None):
    """ComfyUI IMAGE (B,H,W,C float 0..1) -> HWC uint8 RGB frames, as read-only views.

    The frames are slices of one buffer, so the nodes that read the same clip
    share one materialisation instead of one each, and `frames_view(image, a, b)`
    is the slice they used to build by hand.  Read-only on purpose: an in-place
    edit here would show up in every other node holding the same clip, so copy a
    frame before writing to it.
    """
    views = _FRAMES.views(image)
    if start is None and stop is None:
        return list(views)
    return list(views[start:stop])


def image_to_frames(image):
    """Every frame of one IMAGE as uint8 arrays; the same call as frames_view()."""
    return frames_view(image)


def frames_to_image(frames):
    array = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(array)


def boxes_to_xyxy(boxes, width, height, clamp=True):
    """Accept normalised or pixel boxes and return pixel xyxy.

    ``clamp=False`` still converts a normalised box to pixels but leaves
    coordinates outside the frame untouched.  Virtual full-body crops are
    deliberately out of bounds (``y2 > height`` for legs below a waist-up
    shot), and clamping them would hand SAM 3D Body the same tight half-body
    crop the extrapolation exists to avoid.  The default keeps every existing
    caller bit for bit.
    """
    boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4).clone()
    if float(boxes.max()) <= 1.5:
        boxes[:, [0, 2]] *= width
        boxes[:, [1, 3]] *= height
    if clamp:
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