"""Floor align: the support plane, the ground track, and the frames in the air.

The per-frame shift has to come from the ground track, not from the lowest
skinned sample.  Sole height jitters by a centimetre at every step, so feeding
that straight into the root track is what made the body twitch vertically, and
forcing every frame onto the floor pressed jumps back down.  The track moves
with the body, so aligning to target_height 0 lands the sole on y=0.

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

JOINTS = 52


def _motion(frames):
    """One body standing still: root at the origin, identity rotations."""
    rot6d = torch.zeros(1, frames, JOINTS, 6)
    rot6d[..., 0] = 1.0
    return {
        "rot6d": rot6d,
        "root_rot6d": rot6d[:, :, 0],
        "body_rot6d": rot6d[:, :, 1:],
        "shapes": torch.zeros(1, 1, 16),
        "trans": torch.zeros(1, frames, 3),
        "fps": 30.0,
    }


def _joints(sole):
    """One joint at `sole` per frame; the rest sit 5 cm above it."""
    joints = torch.zeros(1, len(sole), JOINTS, 3)
    joints[:, :, 0, 1] = sole
    joints[:, :, 1:, 1] = sole.unsqueeze(-1) + 0.05
    return joints


class FloorAlignTest(unittest.TestCase):
    """The series shift is the ground track, and airborne frames keep their height."""

    def test_series_aligns_planted_ground_to_target_and_updates_ground_key(self):
        motion = _motion(6)
        ground = torch.linspace(-0.02, -0.01, 6).reshape(1, 6)
        motion["ground"] = ground
        result, info = motionops.align_floor(motion, _joints(ground[0]), 0.0, "series", ground)
        planted = result["trans"][0, :, 1] + ground[0]
        self.assertTrue(torch.allclose(planted, torch.zeros_like(planted), atol=1e-6),
                        f"planted sole sits at {planted.tolist()}, not 0")
        self.assertTrue(torch.equal(result["ground"], torch.zeros_like(ground)))
        self.assertEqual(info["mode"], "series")

    def test_series_preserves_airborne_jump_height(self):
        motion = _motion(5)
        ground = torch.full((1, 5), -0.015)
        motion["ground"] = ground
        sole = torch.full((5,), -0.015)
        sole[2] += 0.20
        result, _ = motionops.align_floor(motion, None, 0.0, "series", ground)
        heights = result["trans"][0, :, 1] + sole
        self.assertAlmostEqual(float(heights[2] - result["ground"][0, 2]), 0.20, places=6)
        self.assertAlmostEqual(float(heights[0]), 0.0, places=6)

    def test_series_does_not_inject_per_frame_lowest_jitter(self):
        motion = _motion(6)
        ground = torch.full((1, 6), -0.015)
        motion["ground"] = ground
        sole = torch.full((6,), -0.015)
        sole[3] += 0.02  # a swinging foot's lowest sample jumps, the track does not
        result, _ = motionops.align_floor(motion, _joints(sole), 0.0, "series", ground)
        steps = result["trans"][0, 1:, 1] - result["trans"][0, :-1, 1]
        self.assertEqual(float(steps.abs().max()), 0.0,
                         f"root height steps by {float(steps.abs().max()):.6f} m on a flat track")
        self.assertAlmostEqual(float(result["trans"][0, 0, 1]), 0.015, places=6)

    def test_min_and_median_shift_ground_track_consistently(self):
        ground = torch.linspace(-0.04, -0.02, 5).reshape(1, 5)
        sole = ground[0].clone()
        sole[0] += 0.01
        for mode in ("min", "median"):
            motion = _motion(5)
            motion["ground"] = ground.clone()
            motion["trans"][..., 1] = torch.linspace(0.9, 0.95, 5)
            joints = _joints(sole)
            result, info = motionops.align_floor(motion, joints, 0.0, mode, ground)
            self.assertTrue(torch.equal(result["ground"], ground + info["shift"]),
                            f"{mode} left the ground track behind")
            moved = result["trans"][0, :, 1] - motion["trans"][0, :, 1]
            self.assertTrue(torch.allclose(moved, torch.full_like(moved, info["shift"])),
                            f"{mode} did not move the body by one constant shift")
            measured = sole.min() if mode == "min" else motionops.floor_offset(joints)[1]
            self.assertAlmostEqual(float(measured + info["shift"]), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
