"""What one job is: the arrays a stage reads, and where it writes its result.

A job is JSON (docs/contracts/worker.md), so frames, boxes and intrinsics cross
via SharedMemory when available and fall back to one npz beside it.  Each
builder is a context manager: the directory and any shared-memory segment it
made are removed on the way out, so a cancelled or failed job leaves nothing
behind.

The two read-back functions are the parent's half of the boundary.  They check
what came back against the shapes the result event declared - and, for the token
pass, that the child used the weights this process is holding - so a stage that
answered with the wrong numbers is refused where it is read.
"""

import contextlib
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

from .. import paths as core_paths, sam3d_adapter, sources, vggt_adapter
from . import camera_wire, payload, protocol, runner
from .child import WorkerUnavailable

WORKER_DIRECTORY = "flowhmr-worker-"


@contextlib.contextmanager
def sam3d(handle, frames, boxes, camera, hand_stride=1, offload=False, device=None, masks=None):
    """A token job for one clip, with its frames staged for the child.

    'handle' is the loaded SAM 3D Body the node holds: the child needs the same
    weights and target device, not the object.  The caller evicts that copy first
    - two of them do not fit on an 8 GB card - which moves 'handle' to cpu, so
    it passes the device the child should run on explicitly.
    """
    spec = _sam3d_spec(handle, device=device)
    arrays = {"frames": np.stack(frames).astype(np.uint8, copy=False),
              "boxes": np.ascontiguousarray(boxes, dtype=np.float32),
              "camera": np.ascontiguousarray(camera, dtype=np.float32)}
    if masks is not None:
        arrays["masks"] = np.ascontiguousarray(
            np.stack([sam3d_adapter._frame_mask(mask) for mask in masks]), dtype=np.uint8)
    with _directory(arrays) as job:
        job.update({"stage": runner.SAM3D_TOKENS, "model": spec,
                    "hand_stride": int(hand_stride), "offload": bool(offload)})
        yield job


@contextlib.contextmanager
def vggt(frames, source, checkpoint, device, compact=True, interval=1, budget=None,
         resolution=None, offload=False):
    """A camera job for one clip, carrying only the frames its pass samples.

    VGGT reads all of its samples at once, so a clip is sampled down to 'budget'
    at 'interval' before anything is written: the full clip at resolution was a
    gigabyte of disk for pixels the child then inflated to float32 to throw away.
    'frame_index' says where each written frame sat, and 'total' how long the clip
    is - a pass that does not fit is re-sampled by the caller from the whole clip,
    one budget down, never from the frames this job happened to carry.
    """
    total = int(len(frames))
    budget = int(budget or vggt_adapter.MAX_CAMERA_FRAMES)
    picks = vggt_adapter.camera_picks(total, int(interval), budget)
    arrays = {"frames": np.stack([frames[index] for index in picks]).astype(np.uint8, copy=False),
              "frame_index": np.asarray(picks, dtype=np.int64)}
    with _directory(arrays) as job:
        job.update({"stage": runner.VGGT_CAMERA,
                    "model": {"source": str(source), "checkpoint": os.path.abspath(str(checkpoint)),
                              "device": str(device), "compact": bool(compact)},
                    "total": total, "budget": budget, "offload": bool(offload)})
        if resolution is not None:
            job["resolution"] = int(resolution)
        yield job


@contextlib.contextmanager
def _directory(arrays):
    """One job plus its output directory and input payload; cleaned up on exit."""
    directory = tempfile.mkdtemp(prefix=WORKER_DIRECTORY)
    shm = None
    try:
        inputs = None
        if payload.shm_enabled():
            try:
                shm, descriptor, shapes = payload.write_shm(arrays)
                inputs = {"shm": descriptor, "arrays": shapes}
            except (OSError, ValueError):
                payload.close_shm(shm)
                shm = None
        if inputs is None:
            path, shapes = payload.write(directory, "inputs", arrays)
            inputs = {"path": path, "arrays": shapes}
        yield {"inputs": inputs, "output": {"dir": directory}}
    finally:
        payload.close_shm(shm)
        shutil.rmtree(directory, ignore_errors=True)


def sam3d_result(event, checkpoint=""):
    """A finished token job as the nodes read it: tokens, hand boxes, ladder.

    The shape sam3d_adapter.extract_tokens returns, so the two paths are
    interchangeable at the call site: a CPU float32 tensor and the (T, 2, 4)
    numpy array the nodes hand to torch.from_numpy.
    """
    loaded = event.get("checkpoint")
    if checkpoint and loaded and os.path.abspath(str(checkpoint)) != loaded:
        raise WorkerUnavailable(f"the child loaded {loaded}, this process holds {checkpoint}")
    arrays = payload.read(event["path"], event["arrays"])
    return {"tokens": torch.from_numpy(np.ascontiguousarray(arrays["tokens"], dtype=np.float32)),
            "hand_boxes": np.ascontiguousarray(arrays["hand_boxes"], dtype=np.float32),
            "ladder": list(event.get("ladder") or ())}


def vggt_result(event):
    """A finished camera job as the nodes read it: the dict camera_report takes."""
    if not event.get("fits"):
        raise ValueError(f"this camera job has no result: no pass at budget "
                         f"{event.get('budget')} fit")
    return camera_wire.restore(payload.read(event["path"], event["arrays"]),
                               event.get("camera") or {})


def progress(on_progress):
    """An on_event feeding one (step, total) callback, the way the nodes count."""
    if on_progress is None:
        return None

    def handle(event):
        if event.kind == protocol.PROGRESS:
            on_progress(event.payload.get("step"), event.payload.get("total"))

    return handle


def _sam3d_spec(handle, device=None):
    """The weights the child loads: the ones this handle holds, and their home.

    The tree comes from the package this process actually imported, not from the
    input string the loader was given, so the child runs the same source the
    tokens in front of it came from.
    """
    source = getattr(handle, "source", None) or _loaded_tree("sam_3d_body")
    if source is None:
        source = sources.resolve("sam3d", os.environ.get("FLOWHMR_SAM3D_SOURCE", ""))[0]
    if source is None:
        raise FileNotFoundError("no sam_3d_body package: point sam3d_source at one, "
                                f"or copy it to {sources.BUNDLED / 'sam-3d-body'}")
    checkpoint = getattr(handle, "checkpoint", "")
    if not checkpoint:
        raise FileNotFoundError("the SAM 3D Body handle records no checkpoint to load")
    root = core_paths.find_dir(core_paths.SAM3D_ROOT, (core_paths.FOLDER_PERCEPTION,))
    mhr = os.path.join(os.path.dirname(str(checkpoint)), "assets", "mhr_model.pt")
    if not os.path.isfile(mhr) and root is not None:
        mhr = os.path.join(str(root), "assets", "mhr_model.pt")
    if not os.path.isfile(mhr):
        raise FileNotFoundError(f"assets/mhr_model.pt next to {checkpoint} is required")
    target = handle.device if device is None else device
    return {"source": str(source), "checkpoint": os.path.abspath(str(checkpoint)),
            "mhr": os.path.abspath(mhr), "device": str(target)}


def _loaded_tree(package):
    """The directory an imported source package came from, or None."""
    module = sys.modules.get(package)
    origin = getattr(module, "__file__", None) if module is not None else None
    return os.path.dirname(os.path.dirname(os.path.abspath(origin))) if origin else None
