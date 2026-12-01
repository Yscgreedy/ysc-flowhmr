"""A camera estimate on the wire: four tensors, two counts and some words.

estimate_camera returns a dict the nodes and camera_report read, so the worker
has to hand it over as something an npz can hold and rebuild it the same shape.
Only this module knows that split, because both sides need it and neither should
have to import the other: the stage writes it (stages.py), the parent reads it
back (jobs.py).  The name says wire because that is all it is: the dict, split and
rebuilt.
"""

import numpy as np
import torch

TENSORS = ("rotation", "intrinsic", "sampled")
# 'raw_valid' is the sample mask before the slerp filled the frames in: the report
# reads it to say how many frames a failed sample cost, so it travels too.
COUNTS = ("frame_index", "valid", "raw_valid")


def _array(value, dtype=np.float32):
    array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    return np.ascontiguousarray(array, dtype=dtype)


def write(camera):
    """The tensors of a camera estimate, in the dtypes the estimate carries."""
    arrays = {name: _array(camera[name]) for name in TENSORS}
    arrays["frame_index"] = _array(camera["frame_index"], np.int64)
    arrays["valid"] = _array(camera["valid"], bool)
    arrays["raw_valid"] = _array(camera["raw_valid"], bool)
    return arrays


def meta(camera):
    """What a camera estimate says in words and counts rather than tensors."""
    resolution = camera.get("resolution")
    return {"quality": str(camera.get("quality", "")), "frames": int(camera.get("frames", 0)),
            "budget": None if camera.get("budget") is None else int(camera["budget"]),
            "resolution": None if resolution is None else [int(value) for value in resolution]}


def restore(arrays, fields):
    """The dict the nodes and camera_report read, rebuilt from the files."""
    resolution = fields.get("resolution")
    camera = {name: torch.from_numpy(arrays[name]) for name in TENSORS + COUNTS}
    camera.update({
        "quality": fields.get("quality", ""),
        "frames": int(fields.get("frames", 0)),
        "budget": None if fields.get("budget") is None else int(fields["budget"]),
        "resolution": None if resolution is None else tuple(int(value) for value in resolution),
    })
    return camera
