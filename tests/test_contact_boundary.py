"""The frames where a plant starts and ends, and the hole between two of them.

contact.py turns a confidence track into plants and then pins the leg on them.  Two
things at that boundary are easy to get wrong and invisible on a picture: the hole
between two plants, which may only be closed when the geometry gate is happy with
every frame of it, and the first and last frame of a plant, where switching the
solved pose on and off in one frame is a jolt the IK did not ask for.

Everything here is synthetic, so a failure names the property rather than the
picture, and none of it needs a body model or a GPU.
"""

import importlib
import importlib.util
import os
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

contact = importlib.import_module("ysc_flowhmr.flowhmr_core.contact")
geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")

FRAMES = 12
BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")
NO_BODY = "neutral SMPL-H model not found: set FLOWHMR_MODELS_ROOT to the models folder"


def _body_file():
    """Neutral SMPL-H next to the pack, or wherever FLOWHMR_MODELS_ROOT points."""
    roots = [Path(item) for item in os.environ.get("FLOWHMR_MODELS_ROOT", "").split(os.pathsep)
             if item.strip()]
    roots.append(ROOT.parents[1] / "models")
    for root in roots:
        for relative in BODY_FILES:
            path = root / relative
            if path.is_file():
                return path
    return None


BODY = None if _body_file() is None else smpl.load_body(_body_file())


def _turn(degrees):
    """One rotation about Z in the 6D layout the net writes, as a (1, 1, 6) row."""
    radians = torch.tensor(float(degrees)) * torch.pi / 180.0
    cosine, sine = torch.cos(radians), torch.sin(radians)
    matrix = torch.tensor([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    return geometry.rotation_matrix_to_rot6d(matrix).reshape(1, 1, 6)


def _angle(first, second):
    """Rotation angle between two 6D rows, in degrees."""
    cosine = ((geometry.rot6d_to_rotation_matrix(first)
               * geometry.rot6d_to_rotation_matrix(second)).sum(dim=(-1, -2)) - 1.0) / 2.0
    return torch.acos(cosine.clamp(-1.0, 1.0)) * 180.0 / torch.pi


def _mask(runs, frames=FRAMES):
    """One channel of (1, frames, 1) with the given half open runs set."""
    flags = torch.zeros(1, frames, 1, dtype=torch.bool)
    for start, end in runs:
        flags[0, start:end, 0] = True
    return flags


class BridgeTest(unittest.TestCase):
    """A dropout is bridged only when the geometry gate allows every frame of it."""

    def test_a_dropout_the_gate_allows_is_bridged(self):
        contact_mask = _mask([(0, 3), (5, 9)])
        gate = torch.ones(1, FRAMES, 1, dtype=torch.bool)
        got = contact._morph(contact_mask, gate, 2, 3)
        self.assertTrue(bool(got[0, 0:9, 0].all()), "a clean dropout was left open")

    def test_one_frame_of_the_hole_outside_the_gate_keeps_the_plants_apart(self):
        # The gate is what says the foot was on the ground; a frame it rejects is
        # the foot in the air, and bridging it would pin a swing frame.
        contact_mask = _mask([(0, 3), (5, 9)])
        gate = torch.ones(1, FRAMES, 1, dtype=torch.bool)
        gate[0, 4, 0] = False
        got = contact._morph(contact_mask, gate, 2, 3)
        self.assertFalse(bool(got[0, 3:5, 0].any()), "a hole the gate rejects was bridged")

    def test_a_hole_wider_than_the_gap_is_not_bridged(self):
        contact_mask = _mask([(0, 3), (8, 11)])
        gate = torch.ones(1, FRAMES, 1, dtype=torch.bool)
        got = contact._morph(contact_mask, gate, 2, 3)
        self.assertFalse(bool(got[0, 3:8, 0].any()))

    def test_a_plant_shorter_than_the_minimum_is_dropped(self):
        contact_mask = _mask([(2, 3)])
        gate = torch.ones(1, FRAMES, 1, dtype=torch.bool)
        self.assertFalse(bool(contact._morph(contact_mask, gate, 2, 3).any()))


def _stance(frames=40, flight=(18, 22)):
    """A rest pose that stands, lifts both feet for a moment, and stands again.

    The channels drop over the flight while the geometry still agrees with them, so
    the mask has two plants with a hole too wide for the bridge: the frames in
    between are the ones no pass may touch.
    """
    rot6d = torch.zeros(1, frames, 52, 6)
    rot6d[..., 0] = 1.0
    rot6d[..., 3] = 1.0
    contacts = torch.ones(1, frames, 4)
    contacts[:, flight[0]:flight[1]] = 0.0
    return {"rot6d": rot6d, "shapes": torch.zeros(1, 1, 16),
            "trans": torch.zeros(1, frames, 3), "foot_contacts": contacts, "fps": 30.0}


class IkBitsTest(unittest.TestCase):
    """What the solve may and may not touch, on a motion whose plants are known."""

    @unittest.skipIf(BODY is None, NO_BODY)
    def test_a_frame_outside_every_plant_keeps_the_prediction_bit_for_bit(self):
        motion = _stance()
        result, report = contact.apply_contact_ik(motion, BODY)
        self.assertGreater(report["ik_frames"], 0, "the clip has no plant to correct")
        self.assertLess(report["ik_frames"], 40, "the flight was counted as a plant")
        self.assertTrue(torch.equal(result["rot6d"][:, 18:22], motion["rot6d"][:, 18:22]),
                        "a flight frame was rewritten")
        self.assertTrue(torch.equal(result["trans"][:, 18:22], motion["trans"][:, 18:22]),
                        "the root moved on a flight frame")

    @unittest.skipIf(BODY is None, NO_BODY)
    def test_a_zero_strength_returns_the_input_bit_for_bit(self):
        motion = _stance()
        result, _ = contact.apply_contact_ik(motion, BODY, strength=0.0, pelvis_drop=-0.04)
        for key in ("rot6d", "trans"):
            self.assertTrue(torch.equal(result[key], motion[key]), f"{key} moved at zero strength")

    @unittest.skipIf(BODY is None, NO_BODY)
    def test_the_strength_scales_the_pelvis_drop(self):
        motion = _stance()
        half, half_report = contact.apply_contact_ik(motion, BODY, strength=0.5, pelvis_drop=-0.04)
        full, full_report = contact.apply_contact_ik(motion, BODY, strength=1.0, pelvis_drop=-0.04)
        sunk = [float((motion["trans"][..., 1] - out["trans"][..., 1]).mean()) for out in (half, full)]
        self.assertAlmostEqual(sunk[0] / sunk[1], 0.5, places=6,
                               msg=f"half a strength sank the root {sunk[0]:.4f} of {sunk[1]:.4f} m")
        self.assertAlmostEqual(half_report["pelvis_drop_max_mm"], full_report["pelvis_drop_max_mm"] * 0.5,
                               places=3)


class RateTest(unittest.TestCase):
    """The contact thresholds are written in seconds, so a rate does not move them."""

    def test_the_seconds_are_the_frames_thirty_fps_used_to_get(self):
        self.assertEqual(contact._frames(contact.MIN_SEGMENT_SECONDS, 30.0), 2)
        self.assertEqual(contact._frames(contact.MAX_GAP_SECONDS, 30.0), 3)
        self.assertEqual(contact._frames(contact.FLOOR_WINDOW_SECONDS, 30.0), 15)
        self.assertAlmostEqual(contact.FLOOR_SLOW_SPEED / 30.0, 0.005, places=12)

    def test_a_hundred_milliseconds_of_dropout_is_bridged_at_any_rate(self):
        frames, start = 40, 12
        for fps in (24.0, 30.0, 60.0):
            with self.subTest(fps=fps):
                hole = max(1, round(0.1 * fps))
                joints = torch.zeros(1, frames, 52, 3, dtype=torch.float64)
                contacts = torch.ones(1, frames, 4)
                contacts[:, start:start + hole] = 0.0
                _, mask = contact.contact_probability(joints, contacts, fps)
                feet = mask.reshape(1, frames, 2, 2).any(dim=-1)
                self.assertTrue(bool(feet[0, start:start + hole].all()),
                                f"a {hole} frame dropout at {fps} fps was left open")


class FadeTest(unittest.TestCase):
    """Planted frames stay locked; exits decay smoothly into the adjacent swing."""

    def _pose(self, degrees, frames=20):
        rot6d = torch.zeros(1, frames, 52, 6)
        rot6d[..., 0] = 1.0
        rot6d[..., 3] = 1.0
        for joint in (1, 4, 7):
            rot6d[:, :, joint] = _turn(degrees)
        return rot6d

    def test_planted_frames_publish_the_solved_pose_bit_for_bit(self):
        predicted = self._pose(0.0)
        solved = self._pose(40.0)
        active = torch.zeros(1, 20, 2, dtype=torch.bool)
        active[0, 4:14, 0] = True
        published = contact.publish_legs(predicted, solved, active, fade=3)
        self.assertTrue(torch.equal(published[:, 4:14, 7], solved[:, 4:14, 7]),
                        "a planted frame was faded off the anchor")

    def test_a_clip_end_plant_does_not_fade_out(self):
        predicted = self._pose(0.0)
        solved = self._pose(40.0)
        active = torch.zeros(1, 20, 2, dtype=torch.bool)
        active[0, 10:20, 0] = True
        published = contact.publish_legs(predicted, solved, active, fade=3)
        self.assertTrue(torch.equal(published[:, 10:20, 7], solved[:, 10:20, 7]),
                        "a plant running to the clip end was faded out")

    def test_a_frame_outside_the_fade_window_keeps_the_prediction_bit_for_bit(self):
        predicted = self._pose(0.0)
        solved = self._pose(40.0)
        active = torch.zeros(1, 20, 2, dtype=torch.bool)
        active[0, 4:10, 0] = True
        published = contact.publish_legs(predicted, solved, active, fade=3)
        self.assertTrue(torch.equal(published[:, :4, 7], predicted[:, :4, 7]))
        self.assertTrue(torch.equal(published[:, 13:, 7], predicted[:, 13:, 7]))
        self.assertTrue(torch.equal(published[:, :, 8], predicted[:, :, 8]))

    def test_the_exit_decays_smoothly_across_the_adjacent_swing(self):
        predicted = self._pose(0.0)
        solved = self._pose(40.0)
        active = torch.zeros(1, 20, 2, dtype=torch.bool)
        active[0, 4:10, 0] = True
        published = contact.publish_legs(predicted, solved, active, fade=3)
        angles = [float(_angle(predicted[0, frame:frame + 1, 7], published[0, frame:frame + 1, 7]))
                  for frame in range(10, 13)]
        self.assertGreater(angles[0], 25.0)
        self.assertGreater(angles[0], angles[1])
        self.assertGreater(angles[1], angles[2])
        self.assertGreater(angles[2], 1.0)


if __name__ == "__main__":
    unittest.main()
