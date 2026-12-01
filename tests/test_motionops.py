"""Motion Transform, Resample and Foot Lock: the world track and the timeline.

A heading change is not a rotation of the root joint alone: the path the body walks
has to turn with it, or the clip comes out facing one way and travelling another.
Resampling walks the rotation between two frames along its arc, not through the
chord between them, and a foot lock has to hold each item of a batch on its own.

Everything here is synthetic and needs no body model.
"""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

motionops = importlib.import_module("ysc_flowhmr.flowhmr_core.motionops")
geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")

JOINTS = 52


def _rot6d(degrees, batch=1, frames=1):
    """frames copies of one rotation about Y in the 6D layout the net writes."""
    radians = torch.tensor(float(degrees)) * torch.pi / 180.0
    cosine, sine = torch.cos(radians), torch.sin(radians)
    matrix = torch.tensor([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])
    return geometry.rotation_matrix_to_rot6d(matrix).reshape(1, 1, 1, 6).repeat(batch, frames, JOINTS, 1)


def _angle(first, second):
    """Rotation angle between two 6D rows, in degrees."""
    cosine = ((geometry.rot6d_to_rotation_matrix(first)
               * geometry.rot6d_to_rotation_matrix(second)).sum(dim=(-1, -2)) - 1.0) / 2.0
    return torch.acos(cosine.clamp(-1.0, 1.0)) * 180.0 / torch.pi


def _walk(frames=5, batch=1, step=0.1):
    """A motion that walks along +Z, which is the way its root rotation faces."""
    rot6d = geometry.rotation_matrix_to_rot6d(torch.eye(3)).reshape(1, 1, 1, 6).repeat(
        batch, frames, JOINTS, 1).clone()
    trans = torch.zeros(batch, frames, 3)
    trans[..., 2] = step * torch.arange(frames, dtype=torch.float32)
    return {
        "rot6d": rot6d,
        "root_rot6d": rot6d[:, :, 0],
        "body_rot6d": rot6d[:, :, 1:],
        "shapes": torch.zeros(batch, 1, 16),
        "trans": trans,
        "pelvis_world": trans.clone(),
        "ground": torch.zeros(batch, frames),
        "fps": 30.0,
    }


class YawTest(unittest.TestCase):
    """A heading change turns the path and the world track with the body."""

    def test_the_path_turns_with_the_heading(self):
        motion = _walk()
        turned = motionops.transform_motion(motion, 1.0, 90.0)
        travelled = turned["trans"][0, -1]
        self.assertAlmostEqual(float(travelled[0]), 0.4, places=6)
        self.assertAlmostEqual(float(travelled[2]), 0.0, places=6)

    def test_the_body_and_the_path_still_agree(self):
        turned = motionops.transform_motion(_walk(), 1.0, 90.0)
        forward = geometry.rot6d_to_rotation_matrix(turned["root_rot6d"][0, 0])[:, 2]
        travelled = turned["trans"][0, -1]
        self.assertAlmostEqual(float(forward[0]), 1.0, places=6)
        self.assertAlmostEqual(float(travelled[0] / travelled.norm()), 1.0, places=6)

    def test_the_world_joints_turn_too(self):
        turned = motionops.transform_motion(_walk(), 1.0, 90.0)
        self.assertAlmostEqual(float(turned["pelvis_world"][0, -1, 0]), 0.4, places=6)
        self.assertAlmostEqual(float(turned["pelvis_world"][0, -1, 2]), 0.0, places=6)

    def test_the_offset_lands_after_the_turn_and_the_scale(self):
        turned = motionops.transform_motion(_walk(), 2.0, 90.0, (0.0, 1.0, 0.0))
        point = turned["trans"][0, -1]
        self.assertAlmostEqual(float(point[0]), 0.8, places=6)
        self.assertAlmostEqual(float(point[1]), 1.0, places=6)
        self.assertAlmostEqual(float(point[2]), 0.0, places=6)

    def test_the_ground_track_is_a_height_and_only_scales(self):
        motion = _walk()
        motion["ground"] = torch.full((1, 5), 0.2)
        turned = motionops.transform_motion(motion, 3.0, 90.0, (0.0, 0.5, 0.0))
        self.assertAlmostEqual(float(turned["ground"][0, 0]), 0.2 * 3.0 + 0.5, places=6)

    def test_no_yaw_leaves_every_bit_where_it_was(self):
        motion = _walk()
        still = motionops.transform_motion(motion, 1.0, 0.0)
        for key in ("rot6d", "trans", "pelvis_world"):
            self.assertTrue(torch.equal(still[key], motion[key]), key)


class ResampleTest(unittest.TestCase):
    """A frame between two decoded ones sits on the arc, at a constant rate."""

    def _turned(self, degrees):
        motion = _walk(frames=len(degrees))
        rot6d = torch.cat([_rot6d(value) for value in degrees], dim=1)
        motion["rot6d"] = rot6d
        motion["root_rot6d"] = rot6d[:, :, 0]
        motion["body_rot6d"] = rot6d[:, :, 1:]
        return motion

    def test_the_steps_are_equal(self):
        # A quarter of the way across a 170 degree step is 42.5 degrees; the chord
        # between the two rotations arrives at 35.8 and catches up by the middle.
        out = motionops.resample_motion(self._turned([0.0, 170.0]), 5)
        origin = _rot6d(0.0)[0, 0, 0]
        angles = [float(_angle(out["rot6d"][0, frame, 0], origin)) for frame in range(5)]
        for frame, want in enumerate((0.0, 42.5, 85.0, 127.5, 170.0)):
            self.assertAlmostEqual(angles[frame], want, delta=0.1,
                                   msg=f"frame {frame} is {angles[frame]:.2f} deg round, not {want}")

    def test_a_step_across_the_wrap_stays_on_the_short_arc(self):
        out = motionops.resample_motion(self._turned([-170.0, 170.0]), 3)
        middle = _angle(out["rot6d"][0, 1, 0], _rot6d(180.0)[0, 0, 0])
        self.assertAlmostEqual(float(middle), 0.0, delta=0.5)


class FootLockTest(unittest.TestCase):
    """The root height is held while a foot is planted, for every item of a batch."""

    HEIGHTS = (0.1, 0.2, 0.3, 0.2, 0.1, 0.0)

    def _locked(self, batch=2, planted_items=(0,)):
        motion = _walk(frames=6, batch=batch)
        motion["trans"][:, :, 1] = torch.tensor(self.HEIGHTS).expand(batch, 6)
        joints = torch.zeros(batch, 6, JOINTS, 3)
        contacts = torch.zeros(batch, 6, 4)
        for item in planted_items:
            contacts[item] = 1.0
        motion["foot_contacts"] = contacts
        return motion, motionops.foot_lock(motion, joints, 0.5, 0.6)

    def test_a_batch_is_held_item_by_item(self):
        motion, out = self._locked()
        self.assertTrue(torch.equal(out["trans"][1], motion["trans"][1]),
                        "an item with nothing planted moved")
        self.assertFalse(torch.equal(out["trans"][0], motion["trans"][0]),
                         "a planted item was not held")

    def test_the_hold_is_still_the_same_recurrence(self):
        motion, out = self._locked(planted_items=(0, 1))
        self.assertAlmostEqual(float(out["trans"][0, 1, 1]), 0.2 * 0.4 + 0.1 * 0.6, places=6)
        self.assertAlmostEqual(float(out["trans"][0, 2, 1]),
                               0.3 * 0.4 + (0.2 * 0.4 + 0.1 * 0.6) * 0.6, places=6)


if __name__ == "__main__":
    unittest.main()
