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

FRAMES = 12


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


class FadeTest(unittest.TestCase):
    """A plant is entered and left over a smoothstep instead of in one frame."""

    def _plant(self, frames=20, runs=((4, 14),), fade=3):
        active = torch.zeros(1, frames, 2, dtype=torch.bool)
        for start, end in runs:
            active[0, start:end, 0] = True
        return active, contact._fade(active, fade)

    def test_the_weight_is_a_smoothstep_over_each_end(self):
        _, weight = self._plant()
        ramp = weight[0, 4:14, 0]
        self.assertEqual(float(ramp[3]), 1.0)
        self.assertEqual(float(ramp[6]), 1.0)
        for left, right in ((0, 9), (1, 8), (2, 7), (3, 6)):
            self.assertAlmostEqual(float(ramp[left]), float(ramp[right]), places=12)
        self.assertGreater(float(ramp[1]), float(ramp[0]))
        self.assertLess(float(ramp[0]), 0.5)
        self.assertGreater(float(ramp[2]), 0.5)

    def test_a_frame_outside_every_plant_carries_no_weight(self):
        _, weight = self._plant()
        self.assertEqual(float(weight[0, :4, 0].abs().max()), 0.0)
        self.assertEqual(float(weight[0, 14:, 0].abs().max()), 0.0)
        self.assertEqual(float(weight[0, :, 1].abs().max()), 0.0)

    def test_a_locked_frame_publishes_the_solved_pose_bit_for_bit(self):
        predicted, solved = _turn(0.0), _turn(40.0)
        weight = torch.tensor([[[1.0]]])
        self.assertTrue(torch.equal(contact._mix(predicted, solved, weight), solved))

    def test_a_frame_with_no_weight_publishes_the_prediction_bit_for_bit(self):
        predicted, solved = _turn(0.0), _turn(40.0)
        weight = torch.tensor([[[0.0]]])
        self.assertTrue(torch.equal(contact._mix(predicted, solved, weight), predicted))

    def test_the_ramp_is_a_rotation_between_the_two(self):
        predicted, solved = _turn(0.0), _turn(40.0)
        weight = torch.tensor([[[0.5]]])
        mixed = contact._mix(predicted, solved, weight)
        self.assertAlmostEqual(float(_angle(predicted, mixed)), 20.0, delta=0.2)
        self.assertAlmostEqual(float(_angle(mixed, solved)), 20.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
