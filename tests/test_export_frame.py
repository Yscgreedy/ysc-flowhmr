"""What the parameter files say: one frame, and a half turn that survives it.

FlowHMR predicts in the model's own frame; the SMPL-H parameter files are written
in the desktop app's, which is the model turned 180 degrees about Y (README
4.7.1).  `rot6d` is the truth (docs/contracts/motion_schema.md), so the file has
to describe one pose twice - through `rot6d` and through `poses` - instead of
holding the root rotation in one frame and the view of it in the other.

The axis-angle has a second way to lose the same rotation: at a half turn
sin(theta) is zero and R - R^T has no antisymmetric part left, so a Rodrigues
formula has no axis to read and writes zeros.  A joint that reaches pi - which the
export's own 180 degree yaw puts the root at - came out as no rotation at all.

    python -m unittest discover -s tests -p "test_export_frame.py" -v
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import tempfile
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
    trans = torch.arange(FRAMES * 3, dtype=torch.float32).reshape(1, FRAMES, 3) * 0.1
    return {"rot6d": rot6d,
            "shapes": torch.zeros(1, 1, 16),
            "trans": trans,
            "pelvis_world": trans.clone(),
            "fps": 30.0,
            "body_reference": "neutral"}


def _archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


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


class ExportFrameTest(unittest.TestCase):
    """One file, one frame: rot6d, poses, trans and the root path all agree."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "motion.npz"
        self.motion = _motion(root_matrix=_matrix(math.pi, [0.0, 1.0, 0.0]),
                              matrix=_matrix(0.7, [0.0, 1.0, 0.0]), joint=3)
        export.save_npz(self.motion, BODY, self.path, 30.0)
        self.payload = _archive(self.path)

    def test_poses_and_rot6d_describe_the_same_pose(self):
        from_rot6d = geometry.rot6d_to_rotation_matrix(torch.as_tensor(self.payload["rot6d"]))
        from_poses = geometry.angle_axis_to_rotation_matrix(
            torch.as_tensor(self.payload["poses"]).reshape(-1, 3)).reshape(from_rot6d.shape)
        self.assertTrue(torch.allclose(from_poses, from_rot6d, atol=1e-5),
                        "the file's poses and its rot6d are 180 degrees apart")

    def test_the_root_rotation_is_the_model_rotation_yawed(self):
        model = geometry.rot6d_to_rotation_matrix(self.motion["rot6d"][0])
        stored = geometry.rot6d_to_rotation_matrix(torch.as_tensor(self.payload["rot6d"]))
        self.assertTrue(torch.allclose(stored[:, 0], export._export_rotation(model)[:, 0], atol=1e-6))
        self.assertTrue(torch.equal(stored[:, 1:], model[:, 1:]),
                        "only the root moves: the child joints are body relative")

    def test_the_root_path_travels_with_the_translation(self):
        self.assertTrue(np.array_equal(self.payload["pelvis_world"], self.payload["trans"]),
                        "a root path written in another frame than trans")

    def test_the_round_trip_gives_back_the_motion_bit_for_bit(self):
        back, info = export.read_npz(self.path)
        self.assertEqual(info["truth"], "rot6d")
        for key in ("rot6d", "trans"):
            with self.subTest(key=key):
                self.assertTrue(np.array_equal(back[key].numpy(), self.motion[key].numpy()))

    def test_a_file_in_the_older_layout_still_reads(self):
        """Layout 1 wrote the root in the model frame: it is not yawed on the way in."""
        older = dict(self.payload)
        older["rot6d"] = export._yaw_rot6d(torch.as_tensor(older["rot6d"])).numpy()
        older["schema_version"] = np.int64(1)
        path = Path(self.folder.name) / "layout_1.npz"
        np.savez(path, **older)
        back, info = export.read_npz(path)
        self.assertEqual(info["schema_version"], 1)
        self.assertTrue(np.array_equal(back["rot6d"].numpy(), self.motion["rot6d"].numpy()))


if __name__ == "__main__":
    unittest.main()
