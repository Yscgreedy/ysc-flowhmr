"""The two heavy stages, and the models they keep loaded between jobs.

Both live in one process on purpose: SAM 3D Body is 3.5 GB of weights and VGGT is
4.3 GB, and a stage that re-created them per job would spend the 19.9 s load on
every prompt - which is the reason the worker is resident at all.  The cache
below is the whole of that residency: the first job of a process loads, later
jobs reuse, and the process exits after its idle timeout (child.py) taking the
weights with it.

A job carries descriptors, never raw arrays (payload.py), so a stage reads its
inputs from SharedMemory or an npz and writes its result atomically.  Only the
arrays their in-process counterparts return cross back.

Contract: docs/contracts/worker.md.
"""

import gc
import time

import numpy as np
import torch

from .. import sam3d_adapter, vram, vggt_adapter
from . import camera_wire, payload, protocol, runner

# One model per stage on CUDA at a time: SAM 3D Body (3.5 GB) and VGGT (4.3 GB)
# live in one resident perception process and exclude each other on GPU.
_MODELS = {}


def _array(value, dtype=np.float32):
    array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    return np.ascontiguousarray(array, dtype=dtype)


def _evict_other_gpu_models(keep_prefix, device):
    """Move any other stage's cached model off CUDA before loading/activating another."""
    if not str(device).startswith("cuda"):
        return
    moved = False
    for key, model in list(_MODELS.items()):
        if key[0] != keep_prefix:
            model_device = getattr(model, "device", None)
            if model_device is not None and str(model_device) != "cpu":
                model.cpu()
                moved = True
    if moved:
        gc.collect()
        vram.soft_empty_cache()


def offload(scope=None):
    """Move resident models back to CPU without ending this worker process."""
    moved = False
    for key, model in list(_MODELS.items()):
        if scope is None or key[0] == scope:
            model_device = getattr(model, "device", None)
            if model_device is None or str(model_device) != "cpu":
                model.cpu()
                moved = True
    if moved:
        gc.collect()
        vram.soft_empty_cache()
    return moved


def _keep(key, model):
    """Put 'model' in the cache, sending whatever else held that stage to the CPU."""
    for stale in [name for name in _MODELS if name[0] == key[0] and name != key]:
        _MODELS.pop(stale).cpu()
    _MODELS[key] = model
    return model


def _sam3d(spec):
    """The loaded body model for this job, and what loading it cost this time."""
    _evict_other_gpu_models("sam3d", spec["device"])
    key = ("sam3d", spec["source"], spec["checkpoint"], spec["mhr"], spec["device"])
    model = _MODELS.get(key)
    if model is not None:
        model.activate(spec["device"])
        return model, {"loaded": False, "seconds": 0.0}
    started = time.perf_counter()
    model = sam3d_adapter.load_sam3d(spec["source"], spec["checkpoint"], spec["mhr"],
                                     device=spec["device"])
    seconds = round(time.perf_counter() - started, 3)
    return _keep(key, model), {"loaded": True, "seconds": seconds}


def _vggt(spec):
    """The loaded camera model for this job, and what loading it cost this time."""
    _evict_other_gpu_models("vggt", spec["device"])
    key = ("vggt", spec["source"], spec["checkpoint"], spec["device"], bool(spec["compact"]))
    model = _MODELS.get(key)
    if model is not None:
        model.activate(spec["device"])
        return model, {"loaded": False, "seconds": 0.0}
    started = time.perf_counter()
    model = vggt_adapter.load_vggt(spec["source"], spec["checkpoint"],
                                  device=spec["device"], compact=bool(spec["compact"]))
    seconds = round(time.perf_counter() - started, 3)
    return _keep(key, model), {"loaded": True, "seconds": seconds}


@runner.stage(runner.SAM3D_TOKENS)
def sam3d_tokens(job, emit, cancel):
    """SAM 3D Body tokens for one clip: the pass the node layer used to run itself."""
    arrays = payload.read_inputs(job["inputs"])
    frames = arrays["frames"]
    model, load = _sam3d(job["model"])
    emit(protocol.PROGRESS, step=0, total=len(frames), message="sam3d tokens",
         loaded=load["loaded"], load_s=load["seconds"])

    def progress(done, total):
        # Between frames: the pass owns one kernel per frame, not the whole clip.
        cancel.check()
        emit(protocol.PROGRESS, step=int(done), total=int(total), message="sam3d tokens")

    masks = arrays.get("masks")
    result = sam3d_adapter.extract_tokens(model, list(frames), arrays["boxes"], arrays["camera"],
                                          hands=True, hand_stride=int(job.get("hand_stride", 1)),
                                          progress_callback=progress, masks=masks)
    cancel.check()
    tokens, boxes = _array(result["tokens"]), _array(result["hand_boxes"])
    path, shapes = payload.write(job["output"]["dir"], "result",
                                 {"tokens": tokens, "hand_boxes": boxes})
    if job.get("offload"):
        model.cpu()
    return {"path": path, "arrays": shapes, "frames": int(tokens.shape[0]),
            "ladder": [str(note) for note in result.get("ladder") or ()],
            "checkpoint": model.checkpoint, "source": job["model"]["source"], "load": load}


@runner.stage(runner.VGGT_CAMERA)
def vggt_camera(job, emit, cancel):
    """One camera estimate, from the frames to the four tensors the node reads."""
    arrays = payload.read_inputs(job["inputs"])
    cancel.check()
    model, load = _vggt(job["model"])
    emit(protocol.PROGRESS, step=0, total=1, message="vggt camera",
         loaded=load["loaded"], load_s=load["seconds"])
    # The frames are the uint8 pixels VGGT preprocesses to anyway, and only the ones
    # the pass samples; 'frame_index' says where each of them sat in the clip.
    frames = torch.from_numpy(arrays["frames"]).permute(0, 3, 1, 2)
    budget = int(job["budget"])
    try:
        camera = vggt_adapter.estimate_camera(
            model, frames, image_resolution=int(job.get("resolution", vggt_adapter.IMAGE_RESOLUTION)),
            sampled_frames=arrays["frame_index"].tolist(), total=int(job["total"]),
            budget=budget)
    except vram.Budget:
        # Not a failure: the caller samples the whole clip again, one budget down.
        # Thinning these frames instead would read a different set of frames than
        # a bare pass would have picked, which is why the rung belongs to it.
        return {"fits": False, "budget": budget}
    cancel.check()
    path, shapes = payload.write(job["output"]["dir"], "result", camera_wire.write(camera))
    if job.get("offload"):
        model.cpu()
    return {"fits": True, "path": path, "arrays": shapes,
            "camera": camera_wire.meta(camera), "load": load}
