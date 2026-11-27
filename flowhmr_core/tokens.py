"""The SAM 3D conditioning on disk.

SAM 3D Body cannot be quantised: the checkpoint is mixed precision (bf16
backbone, fp32 MHR head) and that head is TorchScript around a sparse matmul,
so autocast and a single-dtype cast both fail.  Its 3.5 GB of weights dominate
a 3.68 GB peak - activations are 0.17 GB - so nothing inside the model can be
made smaller.  What can be smaller is the number of times it runs: the tokens
the MMDiT consumes are a (frames, 3072) tensor and two hand boxes per frame,
which cost 590 KB for a 48 frame shot and read back bit for bit.
"""

import hashlib
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .sam3d_adapter import FEATURE_DIM

CACHE_DIR = "flowhmr_tokens"
KEY_VERSION = b"flowhmr-tokens-2"

# The key is content-addressed, so a re-run reuses its file but a new clip never
# overwrites an old one.  Without a budget the output folder grows for as long as
# somebody keeps working, and nothing but the user ever removes a file.
MAX_CACHED_FILES = 64
MAX_CACHED_MB = 256

FIELDS = ("tokens", "hand_boxes", "frames", "fps", "source", "created")


def save(path, tokens, hand_boxes, fps=30.0, source="sam3d", index=0):
    """Write one clip's tokens plus the hand boxes that justify them.

    A batch input (B, T, 3072) is reduced to the clip at 'index': the file holds
    what a reader can use without knowing about batching.  The write goes to a
    temporary name first so a run killed mid-save leaves no half npz for the
    next prompt to trust.
    """
    tokens = _one(tokens, index, 2, "tokens")
    boxes = _one(hand_boxes, index, 3, "hand_boxes")
    if tokens.shape[-1] != FEATURE_DIM:
        raise ValueError(f"tokens must be (frames, {FEATURE_DIM}), got {tuple(tokens.shape)}")
    if boxes.shape != (tokens.shape[0], 2, 4):
        raise ValueError(f"hand_boxes must be ({tokens.shape[0]}, 2, 4), got {tuple(boxes.shape)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tokens": tokens.astype(np.float32),
        "hand_boxes": boxes.astype(np.float32),
        "frames": np.int64(tokens.shape[0]),
        "fps": np.float32(fps),
        "source": np.array(str(source)),
        "created": np.array(datetime.now().isoformat(timespec="seconds")),
    }
    temporary = path.with_name(f"{path.stem}.part.npz")
    with open(temporary, "wb") as handle:
        np.savez(handle, **payload)
    os.replace(temporary, path)
    return str(path)


def trim(root, *, keep=MAX_CACHED_FILES, max_mb=MAX_CACHED_MB):
    """Drop the oldest token files until the folder fits the file and size budget.

    Called after a save, so the folder stays bounded without a background task.
    A file another prompt is reading right now is already in memory by then.
    """
    root = Path(root)
    if not root.is_dir():
        return 0
    files = []
    for path in root.glob("*.npz"):
        if path.name.endswith(".part.npz"):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        files.append((stat.st_mtime, stat.st_size, path))
    files.sort()
    total = sum(size for _, size, _ in files)
    limit = max_mb * 1024 * 1024
    removed = 0
    while files and (len(files) > keep or total > limit):
        _, size, path = files.pop(0)
        try:
            path.unlink()
        except OSError:
            continue
        total -= size
        removed += 1
    return removed


def read(path, index=0):
    """Inverse of save: the two tensors plus a summary for the report line."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    for key in ("tokens", "hand_boxes"):
        if key not in payload:
            raise ValueError(f"{path.name} has no {key!r}: not a FlowHMR token file")
    tokens = _one(payload["tokens"], index, 2, "tokens")
    if tokens.shape[-1] != FEATURE_DIM:
        raise ValueError(f"{path.name} holds {tokens.shape[-1]} per frame, expected {FEATURE_DIM}")
    boxes = _one(payload["hand_boxes"], index, 3, "hand_boxes")
    if boxes.shape != (tokens.shape[0], 2, 4):
        raise ValueError(f"{path.name} hand_boxes are {tuple(boxes.shape)} for {tokens.shape[0]} frames")
    info = {
        "file": path.name,
        "path": str(path),
        "frames": int(tokens.shape[0]),
        "fps": float(payload["fps"]) if "fps" in payload else 0.0,
        "source": str(payload["source"]) if "source" in payload else "",
        "created": str(payload["created"]) if "created" in payload else "",
        "keys": sorted(payload),
        "size_kb": round(path.stat().st_size / 1024.0),
    }
    return {
        "tokens": torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.float32)),
        "hand_boxes": torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)),
    }, info


def digest(frames, boxes, camera, checkpoint, hand_stride, salt=""):
    """128 bit key over everything that changes the token values.

    Samples up to 8 evenly spaced frames, the person boxes, the intrinsics,
    the weights filename+size, and the hand stride.
    """
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(KEY_VERSION)
    total = len(frames)
    hasher.update(np.int64(total).tobytes())
    sample_count = min(total, 8)
    indices = sorted(set(np.linspace(0, total - 1, sample_count).round().astype(int).tolist())) if total else []
    for index in indices:
        frame = np.ascontiguousarray(frames[index], dtype=np.uint8)
        hasher.update(np.int64(index).tobytes())
        hasher.update(np.int64(frame.size).tobytes())
        hasher.update(frame.tobytes())
    hasher.update(np.ascontiguousarray(boxes, dtype=np.float32).tobytes())
    hasher.update(np.ascontiguousarray(camera, dtype=np.float32).tobytes())
    hasher.update(np.int64(int(hand_stride)).tobytes())
    hasher.update(str(salt).encode("utf-8"))
    hasher.update(_weights(checkpoint))
    return hasher.hexdigest()


def _weights(checkpoint):
    """Filename plus size: moving the model root keeps cache hits, re-downloading invalidates."""
    if not checkpoint:
        return b"|unresolved"
    path = os.path.abspath(str(checkpoint))
    name = os.path.basename(path)
    try:
        return f"{name}|{os.stat(path).st_size}".encode("utf-8")
    except OSError:
        return name.encode("utf-8")


def _one(value, index, rows, name):
    """One clip out of a batch, or the array itself when it is not batched."""
    array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    if array.ndim == rows:
        return array
    if array.ndim == rows + 1:
        return array[min(max(int(index), 0), array.shape[0] - 1)]
    raise ValueError(f"{name} must be {rows} dimensional, got {tuple(array.shape)}")
