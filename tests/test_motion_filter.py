"""Motion Filter's protect_contact handover: weights that ramp, not switch.

The filter holds the planted side of the body by weighting joints to zero, and a
zero that appears in one frame is a step of its own - the filtered pose starts
mid-air and the root stops in place.  The weight is feathered over a tenth of a
second instead, so a plant is entered and left the way the contact it protects
was.  Everything here is synthetic and needs no body model.
"""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import comfy_stub
import torch
from scipy.ndimage import gaussian_filter1d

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

geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
motionops = importlib.import_module("ysc_flowhmr.flowhmr_core.motionops")
postprocess = importlib.import_module("ysc_flowhmr.nodes.postprocess")

JOINTS = 52
FPS = 30.0


def _motion(frames=40, batch=1, noise=0.0):
    """A clip that turns a little on every frame, with optional alternating noise."""
    angles = torch.linspace(0.0, 30.0, frames, dtype=torch.float64) * torch.pi / 180.0
    cosine, sine = torch.cos(angles), torch.sin(angles)
    matrix = torch.zeros(frames, 3, 3, dtype=torch.float64)
    matrix[:, 0, 0] = cosine
    matrix[:, 0, 2] = sine
    matrix[:, 1, 1] = 1.0
    matrix[:, 2, 0] = -sine
    matrix[:, 2, 2] = cosine
    rot6d = geometry.rotation_matrix_to_rot6d(matrix).to(torch.float32)
    rot6d = rot6d.reshape(1, frames, 1, 6).repeat(batch, 1, JOINTS, 1).clone()
    trans = torch.zeros(batch, frames, 3)
    trans[..., 2] = 0.01 * torch.arange(frames, dtype=torch.float32)
    if noise:
        trans[..., 2] += torch.where(torch.arange(frames) % 2 == 0, 1.0, -1.0) * noise
    return {"rot6d": rot6d, "root_rot6d": rot6d[:, :, 0], "body_rot6d": rot6d[:, :, 1:],
            "shapes": torch.zeros(batch, 1, 16), "trans": trans, "fps": FPS}


def _all_joints(weight):
    """A (B, T) weight as the (B, T, joints) keep a motion-wide hold needs."""
    return weight[..., None].repeat(1, 1, JOINTS)


def _third_diff(values):
    """Mean magnitude of the third difference: jitter, with the ramp taken out."""
    return float((values[:, 3:] - 3.0 * values[:, 2:-1] + 3.0 * values[:, 1:-2]
                  - values[:, :-3]).abs().mean())


class HeldFramesTest(unittest.TestCase):
    """Weight 0 has to give back the frame's own pose and place, not a blend."""

    def test_zero_weight_frames_stay_exact(self):
        motion = _motion(frames=40)
        keep = torch.ones(1, 40, JOINTS)
        keep[:, 12:20] = 0.0
        out = motionops.smooth_motion(motion, 2.0, keep=keep)

        self.assertLess(float((out["rot6d"][:, 12:20] - motion["rot6d"][:, 12:20]).abs().max()), 1e-6)
        self.assertLess(float((out["trans"][:, 12:20] - motion["trans"][:, 12:20]).abs().max()), 1e-6)
        # the rest of the clip did move, or the check above proves nothing
        self.assertGreater(float((out["trans"][:, :12] - motion["trans"][:, :12]).abs().max()), 1e-3)


class FeatherJitterTest(unittest.TestCase):
    """A feathered hold is not the hard 0/1 mask: its boundary does not jump."""

    def test_feather_beats_both_the_noise_and_the_hard_step(self):
        frames = 90
        motion = _motion(frames=frames)
        index = torch.arange(frames, dtype=torch.float32)
        # A root that sways while it walks, shakes in the swing, and settles on the
        # plant.  A hard mask answers with the raw pose on the plant and the
        # filtered one right after it, which is a step; the feather ramps.
        shake = torch.where(torch.arange(frames) % 2 == 0, 1.0, -1.0) * 0.002
        shake[40:52] = 0.0
        motion["trans"][..., 2] = 0.5 * torch.sin(2.0 * torch.pi * index / 40.0) + shake
        held = torch.zeros(1, frames, dtype=torch.bool)
        held[:, 40:52] = True
        feather = postprocess._feather_keep(held, 3)
        soft = motionops.smooth_motion(motion, 5.0, keep=_all_joints(feather))["trans"][..., 2:]
        hard = motionops.smooth_motion(motion, 5.0,
                                      keep=_all_joints(1.0 - held.float()))["trans"][..., 2:]

        raw_jitter = _third_diff(motion["trans"][..., 2:])
        soft_jitter = _third_diff(soft)
        hard_jitter = _third_diff(hard)
        self.assertLess(soft_jitter, raw_jitter)
        self.assertLess(soft_jitter * 2.0, hard_jitter)


class FeatherWeightTest(unittest.TestCase):
    """The weight itself: 0 on a plant, monotone over the fade, 1 beyond it."""

    def test_ramp_is_zero_inside_and_one_past_the_fade(self):
        held = torch.zeros(1, 12, dtype=torch.bool)
        held[0, 4:6] = True
        keep = postprocess._feather_keep(held, 3)

        self.assertEqual(float(keep[0, 4]), 0.0)
        self.assertEqual(float(keep[0, 5]), 0.0)
        ramp = [float(keep[0, index]) for index in (6, 7, 8, 9)]
        self.assertTrue(all(0.0 < value < 1.0 for value in ramp[:3]))
        self.assertLess(ramp[0], ramp[1])
        self.assertLess(ramp[1], ramp[2])
        self.assertEqual(ramp[3], 1.0)
        # the fade is symmetric: the same ramp walking back from the plant
        self.assertAlmostEqual(float(keep[0, 3]), ramp[0])
        self.assertAlmostEqual(float(keep[0, 2]), ramp[1])
        self.assertEqual(float(keep[0, 0]), 1.0)
        self.assertTrue(bool(((keep >= 0.0) & (keep <= 1.0)).all()))


class GaussianTest(unittest.TestCase):
    """Without a weight the filter is still the plain gaussian it always was."""

    def test_no_keep_matches_standard_gaussian(self):
        motion = _motion(frames=40, noise=0.004)
        out = motionops.smooth_motion(motion, 1.0)["trans"]
        expected = gaussian_filter1d(motion["trans"].numpy().astype("float32")[0],
                                     1.0, axis=0, mode="nearest")
        self.assertLess(float((out[0] - torch.as_tensor(expected)).abs().max()), 1e-6)
        # and a weight of one is that same full smoothing
        full = motionops.smooth_motion(motion, 1.0, keep=_all_joints(torch.ones(1, 40)))["trans"]
        self.assertLess(float((full - out).abs().max()), 1e-6)


class _StandingBody:
    """A body model whose feet sit still on the floor: the geometric gates pass."""

    def to(self, device):
        return self

    def joints(self, rot6d, shapes, trans):
        return torch.zeros(rot6d.shape[0], rot6d.shape[1], JOINTS, 3)


class ContactKeepTest(unittest.TestCase):
    """_contact_keep hands continuous weights to the filter, not a 0/1 mask."""

    def test_channels_are_feathered(self):
        motion = _motion(frames=45)
        contacts = torch.zeros(1, 45, 4)
        contacts[:, 15:30] = 1.0
        keep, note = postprocess._contact_keep(dict(motion, foot_contacts=contacts), None, True, 0.5)

        self.assertIn("contact channels", note)
        self.assertEqual(float(keep[0, 20, 0]), 0.0)
        self.assertEqual(float(keep[0, 5, 0]), 1.0)
        self.assertTrue(0.0 < float(keep[0, 14, 0]) < 1.0)

    def test_body_mask_is_feathered(self):
        motion = _motion(frames=45)
        contacts = torch.zeros(1, 45, 4)
        contacts[:, 15:30] = 1.0
        keep, note = postprocess._contact_keep(dict(motion, foot_contacts=contacts),
                                               _StandingBody(), True, 0.5)

        self.assertIn("feathered contact mask", note)
        values = keep[0, :, 0]
        self.assertIn(0.0, values.tolist())
        self.assertIn(1.0, values.tolist())
        self.assertTrue(bool(((values > 0.0) & (values < 1.0)).any()))


if __name__ == "__main__":
    unittest.main()
