"""What the parameter files say about a rotation, and the pose they have to carry.

The axis-angle has a way to lose a rotation that no re-orthonormalisation shows up
in: at a half turn sin(theta) is zero and R - R^T has no antisymmetric part left, so
a Rodrigues formula has no axis to read and writes zeros.  A joint that reaches pi -
which the export's own 180 degree yaw puts the root at - came out as no rotation at
all, and the root flipped.

    python -m unittest discover -s tests -p "test_export_frame.py" -v
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


def _import_clean(*names):
    """Import 'names' with the package skeleton pinned, then put sys.modules back."""
    before = {name: module for name, module in sys.modules.items() if name.startswith("ysc_flowhmr")}
    if "ysc_flowhmr" not in sys.modules:
        _register("ysc_flowhmr", ROOT)
        _register("ysc_flowhmr.flowhmr_core", ROOT / "flowhmr_core")
    try:
        return tuple(importlib.import_module(name) for name in names)
    finally:
        for name in [name for name in sys.modules if name.startswith("ysc_flowhmr")]:
            if name not in before:
                del sys.modules[name]
        sys.modules.update(before)


export, geometry, smpl = _import_clean(
    "ysc_flowhmr.flowhmr_core.export",
    "ysc_flowhmr.flowhmr_core.geometry",
    "ysc_flowhmr.flowhmr_core.smpl")

BODY = types.SimpleNamespace(num_betas=16, variant="neutral")
FRAMES = 4


def _matrix(angle, axis):
    return geometry.angle_axis_to_rotation_matrix(
        torch.tensor([[angle * value for value in axis]], dtype=torch.float32))


def _rot6d(matrix):
    return geometry.rotation_matrix_to_rot6d(matrix)[0]


def _motion(root_matrix=None, joint=1, matrix=None):
    """A clip whose joint `joint` is `matrix` and whose root is `root_matrix`."""
    rot6d = torch.zeros(1, FRAMES, smpl.NUM_JOINTS, 6)
    # The layout geometry.py reads and writes: the two columns of the matrix
    # zipped, so an identity is (1, 0, 0, 1, 0, 0).
    rot6d[..., 0], rot6d[..., 3] = 1.0, 1.0
    if matrix is not None:
        rot6d[0, :, joint] = _rot6d(matrix)
    if root_matrix is not None:
        rot6d[0, :, 0] = _rot6d(root_matrix)
    return {"rot6d": rot6d,
            "shapes": torch.zeros(1, 1, 16),
            "trans": torch.zeros(1, FRAMES, 3),
            "fps": 30.0,
            "body_reference": "neutral"}


class HalfTurnTest(unittest.TestCase):
    """A joint at pi keeps the rotation it went in with."""

    def _assert_rotation(self, stored, matrix):
        rebuilt = geometry.angle_axis_to_rotation_matrix(torch.as_tensor(stored))
        self.assertTrue(torch.allclose(rebuilt, matrix, atol=1e-5),
                        f"{stored} rebuilds {rebuilt.tolist()}, not {matrix.tolist()}")

    def test_a_half_turn_is_written_with_the_axis_it_came_from(self):
        for axis in ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]):
            for angle in (math.pi, math.pi - 1e-7, math.pi + 1e-7):
                with self.subTest(axis=axis, angle=angle):
                    matrix = _matrix(angle, axis)
                    stored = export.smplh_params(_motion(matrix=matrix), BODY, 0)["poses"][0, 1]
                    self.assertAlmostEqual(float(np.linalg.norm(stored)), math.pi, places=5)
                    self._assert_rotation(stored, matrix)

    def test_the_root_takes_the_export_yaw_and_still_rotates(self):
        matrix = _matrix(math.pi, [0.0, 1.0, 0.0])
        stored = export.smplh_params(_motion(root_matrix=matrix), BODY, 0)["poses"][0, 0]
        self._assert_rotation(stored, export._export_rotation(matrix[None])[0])


if __name__ == "__main__":
    unittest.main()
