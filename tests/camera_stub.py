"""A VGGT camera pass with no weights: the three calls it makes into the source tree.

estimate_camera asks the vendored tree for the encoder that turns a pose into a
camera, the frame preprocessing and the aggregator, so a test can drive the whole
pass with rotations it chose.  Both camera test files need that scaffolding, a
handle that looks like a loaded model, and one rotation about Y; they live here,
the way comfy_stub.py is the one place for ComfyUI's model registry.

    from camera_stub import Pass, about_y, camera
"""

import math
import types

import torch

from flowhmr_core import vggt_adapter

PATCHED = ("_import_vggt", "_preprocess_frames", "_predict_pose")


def camera(device="cpu"):
    """The handle estimate_camera reads: a device and the tree it was loaded from."""
    return types.SimpleNamespace(device=torch.device(device),
                                 model=types.SimpleNamespace(cached_source="stub"))


def about_y(angle):
    """One rotation about Y, the axis a turn on the spot keeps."""
    cos, sin = math.cos(angle), math.sin(angle)
    return torch.tensor([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])


class Pass:
    """estimate_camera with those three calls replaced; 'dtypes' notes what arrived.

    start() patches and restore() puts the module back, so a test can use a
    setUp/tearDown pair; the object is also a context manager for one-off cases.
    """

    def __init__(self, encode, predict):
        self.encode = encode
        self.predict = predict
        self.dtypes = []
        self._saved = {}

    def preprocess(self, frames, resolution):
        """VGGT's balanced preprocessing, reduced to the pixels it starts from."""
        self.dtypes.append(frames.dtype)
        return frames.float()

    def start(self):
        self._saved = {name: getattr(vggt_adapter, name) for name in PATCHED}
        vggt_adapter._import_vggt = lambda source: (None, self.encode)
        vggt_adapter._preprocess_frames = self.preprocess
        vggt_adapter._predict_pose = self.predict
        return self

    def restore(self):
        for name, value in self._saved.items():
            setattr(vggt_adapter, name, value)
        self._saved = {}

    def __enter__(self):
        return self.start()

    def __exit__(self, *error):
        self.restore()
        return False
