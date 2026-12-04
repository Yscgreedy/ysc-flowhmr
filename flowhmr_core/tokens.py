"""The SAM 3D conditioning on disk.

SAM 3D Body cannot be quantised: the checkpoint is mixed precision (bf16
backbone, fp32 MHR head) and that head is TorchScript around a sparse matmul,
so autocast and a single-dtype cast both fail.  Its 3.5 GB of weights dominate
a 3.68 GB peak - activations are 0.17 GB - so nothing inside the model can be
made smaller.  What can be smaller is the number of times it runs: the tokens
the MMDiT consumes are a (frames, 3072) tensor and two hand boxes per frame,
which cost 590 KB for a 48 frame shot and read back bit for bit.

A file's name is a key, and the key has to answer one question: would this run
produce these numbers?  The inputs alone cannot - two builds of one release with
a patched decode take the same inputs to different tokens - so the build itself
(flowhmr_core.identity) is part of every key, and a miss says which of the three
things happened: nobody has run this clip, another build did, or its file is
broken.
"""

import hashlib
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from . import identity
from .sam3d_adapter import FEATURE_DIM

CACHE_DIR = "flowhmr_tokens"
INDEX_FILE = "index.json"
# Bumped by hand when the fields or their order change, or when a file this module
# wrote stops being readable by it.  3 folds the build into the key: a patched
# decode no longer reads the tokens the previous one wrote.
KEY_VERSION = b"flowhmr-tokens-3"
# What the release before this one hashed the inputs under.  'inputs' is hashed
# with it, so that hex is exactly the name the previous release gave the same clip
# - which is how a miss tells "another build ran this" from "nobody did".
PREVIOUS_VERSION = b"flowhmr-tokens-2"

# The key is content-addressed, so a re-run reuses its file but a new clip never
# overwrites an old one.  Without a budget the output folder grows for as long as
# somebody keeps working, and nothing but the user ever removes a file.
MAX_CACHED_FILES = 64
MAX_CACHED_MB = 256

# What save() writes.  key/identity/inputs are the provenance a later run reads
# back to explain a miss; a file from the previous release has only the first six.
FIELDS = ("tokens", "hand_boxes", "frames", "fps", "source", "created",
          "key", "identity", "inputs")


def _load_index(root):
    """Map of {key: inputs} from index.json, or {} when absent or unreadable."""
    path = Path(root) / INDEX_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}


def _write_index(root, index):
    """Write index.json atomically so a killed save never corrupts the lookup table."""
    root = Path(root)
    path = root / INDEX_FILE
    temporary = root / f"{INDEX_FILE}.part"
    try:
        temporary.write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass


def save(path, tokens, hand_boxes, fps=30.0, source="sam3d", index=0, names=None):
    """Write one clip's tokens plus the hand boxes that justify them.

    A batch input (B, T, 3072) is reduced to the clip at 'index': the file holds
    what a reader can use without knowing about batching.  The write goes to a
    temporary name first so a run killed mid-save leaves no half npz for the
    next prompt to trust.

    'names' is what keys() returned for this clip.  Recording it is what lets a
    later run say why a file it found is not a hit; a caller that has no key - the
    export node writes a copy the user named - leaves it out.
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
    if names:
        payload["key"] = np.array(str(names["key"]))
        payload["identity"] = np.array(str(names["identity"]))
        payload["inputs"] = np.array(str(names["inputs"]))
    temporary = path.with_name(f"{path.stem}.part.npz")
    with open(temporary, "wb") as handle:
        np.savez(handle, **payload)
    os.replace(temporary, path)
    if names:
        entries = _load_index(path.parent)
        entries[str(names["key"])] = str(names["inputs"])
        _write_index(path.parent, entries)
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
    evicted = []
    while files and (len(files) > keep or total > limit):
        _, size, path = files.pop(0)
        try:
            path.unlink()
        except OSError:
            continue
        total -= size
        removed += 1
        evicted.append(path.stem)
    if evicted and (root / INDEX_FILE).is_file():
        entries = _load_index(root)
        changed = False
        for stem in evicted:
            if stem in entries:
                del entries[stem]
                changed = True
        if changed:
            _write_index(root, entries)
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
        "identity": str(payload["identity"]) if "identity" in payload else "",
        "inputs": str(payload["inputs"]) if "inputs" in payload else "",
        "keys": sorted(payload),
        "size_kb": round(path.stat().st_size / 1024.0),
    }
    return {
        "tokens": torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.float32)),
        "hand_boxes": torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)),
    }, info


def keys(frames, boxes, camera, checkpoint, hand_stride, salt=""):
    """The three hexes a cache decision reads, from one pass over the frames.

    key       the file this build reads or writes: the inputs plus the build
    identity  the build itself, flowhmr_core.identity.digest()
    inputs    the clip alone - sampled frames, boxes, intrinsics, weights, hand
              stride, salt - hashed the way the previous release hashed it
    """
    clip = hashlib.blake2b(digest_size=16)
    clip.update(PREVIOUS_VERSION)
    for chunk in _inputs(frames, boxes, camera, checkpoint, hand_stride, salt):
        clip.update(chunk)
    inputs = clip.hexdigest()
    build = identity.digest()
    key = hashlib.blake2b(digest_size=16)
    key.update(KEY_VERSION)
    key.update(bytes.fromhex(build))
    key.update(bytes.fromhex(inputs))
    return {"key": key.hexdigest(), "identity": build, "inputs": inputs}


def why_miss(root, names):
    """Why a key that is not on disk is a miss: 'identity-changed' or 'absent'.

    'identity-changed': this clip has been tokenised before, so a file for it is
    still in the folder under the name another build gave it, and reading it would
    hand back numbers this build would not compute.  The previous release's file is
    found by its own name; a file this build wrote is looked up in index.json
    first so a miss does not decompress up to 64 .npz archives, falling back to
    scanning only unindexed .npz files.
    'absent': nothing for this clip has run.
    """
    root = Path(root)
    if (root / f"{names['inputs']}.npz").is_file():
        return "identity-changed"
    indexed = _load_index(root)
    for key, recorded_inputs in indexed.items():
        if recorded_inputs == names["inputs"] and (root / f"{key}.npz").is_file():
            return "identity-changed"
    for path in root.glob("*.npz"):
        if path.name.endswith(".part.npz") or path.stem in indexed:
            continue
        try:
            with np.load(path, allow_pickle=False) as archive:
                if "inputs" in archive.files and str(archive["inputs"]) == names["inputs"]:
                    return "identity-changed"
        except (OSError, ValueError, zipfile.BadZipFile):
            continue        # a neighbour that cannot be read is not a reason to fail the run
    return "absent"


def _inputs(frames, boxes, camera, checkpoint, hand_stride, salt):
    """The fields that decide the token values, in the order they are hashed.

    Samples up to 8 evenly spaced frames: a clip that differs only outside them
    keys the same on purpose, and a 274 frame shot stays cheap to key.
    """
    total = len(frames)
    yield np.int64(total).tobytes()
    sample_count = min(total, 8)
    indices = sorted(set(np.linspace(0, total - 1, sample_count).round().astype(int).tolist())) if total else []
    for index in indices:
        frame = np.ascontiguousarray(frames[index], dtype=np.uint8)
        yield np.int64(index).tobytes()
        yield np.int64(frame.size).tobytes()
        yield frame.tobytes()
    yield np.ascontiguousarray(boxes, dtype=np.float32).tobytes()
    yield np.ascontiguousarray(camera, dtype=np.float32).tobytes()
    yield np.int64(int(hand_stride)).tobytes()
    yield str(salt).encode("utf-8")
    yield _weights(checkpoint)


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
