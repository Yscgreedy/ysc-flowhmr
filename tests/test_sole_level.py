"""Sole leveling: the residual pitch is applied once, and the guard keeps the plant.

level_soles turns a planted ankle so its skinned sole lies on the ground, then adds
a residual pitch for the heel-toe gap the rigid target leaves behind.  Both passes
blend back toward the input by a smoothstep weight over the span, and a weight that
is applied twice is the same pitch squared: half a weight becomes a quarter of the
correction, which reads as a sole that is levelled on the ramp and tilted in the
middle.  The guard is the other half of the claim - the extra pitch may not change
which frames are planted, or the whole span is handed back to the input.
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

sole = importlib.import_module("ysc_flowhmr.flowhmr_core.sole")
geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")

JOINTS = 52
ANKLES = (7, 8)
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


def _identity(joints=JOINTS):
    rot6d = torch.zeros(1, joints, 6, dtype=torch.float64)
    rot6d[..., 0] = 1.0
    rot6d[..., 3] = 1.0
    return rot6d


def _pitch(degrees):
    """One rotation about X in the 6D layout the net writes."""
    radians = torch.tensor(float(degrees)) * torch.pi / 180.0
    cosine, sine = torch.cos(radians), torch.sin(radians)
    matrix = torch.tensor([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    return geometry.rotation_matrix_to_rot6d(matrix).reshape(1, 6)


def _angle(first, second):
    """Rotation angle between two 6D rows, in degrees."""
    cosine = ((geometry.rot6d_to_rotation_matrix(first)
               * geometry.rot6d_to_rotation_matrix(second)).sum(dim=(-1, -2)) - 1.0) / 2.0
    return torch.acos(cosine.clamp(-1.0, 1.0)) * 180.0 / torch.pi


class ResidualWeightTest(unittest.TestCase):
    """The residual pitch is weighted once, by the blend that lands it."""

    def _residual(self, weight):
        heel = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float64)
        fore = torch.tensor([[[0.12, 0.03, 0.0], [0.12, 0.03, 0.0]]], dtype=torch.float64)
        world = torch.eye(3, dtype=torch.float64).expand(1, JOINTS, 3, 3).clone()
        return sole._residual(_identity(), heel, fore, world,
                              torch.full((1, 2), weight, dtype=torch.float64), 30.0)

    def test_half_a_weight_is_half_the_pitch(self):
        quarter = _angle(_identity()[0, 7], self._residual(0.25)[0, 7])
        half = _angle(_identity()[0, 7], self._residual(0.5)[0, 7])
        whole = _angle(_identity()[0, 7], self._residual(1.0)[0, 7])
        self.assertGreater(float(whole), 5.0, "the residual did not turn the ankle at all")
        self.assertAlmostEqual(float(half / whole), 0.5, places=2,
                               msg=f"half a weight turned the ankle {float(half / whole):.3f} of it")
        self.assertAlmostEqual(float(quarter / whole), 0.25, places=2)

    def test_the_correction_is_capped(self):
        capped = self._residual(1.0)
        limited = sole._residual(_identity(), torch.zeros(1, 2, 3, dtype=torch.float64),
                                 torch.tensor([[[0.12, 0.30, 0.0], [0.12, 0.30, 0.0]]],
                                              dtype=torch.float64),
                                 torch.eye(3, dtype=torch.float64).expand(1, JOINTS, 3, 3).clone(),
                                 torch.ones(1, 2, dtype=torch.float64), 6.0)
        self.assertGreater(float(_angle(_identity()[0, 7], capped[0, 7])), 6.5)
        self.assertLessEqual(float(_angle(_identity()[0, 7], limited[0, 7])), 6.0 + 1e-3)


def _pitched(frames=24, degrees=12.0):
    """A stand whose ankles are pitched, so the sole has a heel-toe gap to take out."""
    rot6d = torch.zeros(1, frames, JOINTS, 6)
    rot6d[..., 0] = 1.0
    rot6d[..., 3] = 1.0
    for ankle in ANKLES:
        rot6d[:, :, ankle] = _pitch(degrees)
    return {"rot6d": rot6d, "shapes": torch.zeros(1, 1, 16), "trans": torch.zeros(1, frames, 3),
            "foot_contacts": torch.ones(1, frames, 4), "fps": 30.0}


class GuardTest(unittest.TestCase):
    """A stronger residual may not change the mask the guard reads."""

    @unittest.skipIf(BODY is None, NO_BODY)
    def test_the_span_survives_the_residual(self):
        motion = _pitched()
        leveled, metrics = sole.level_soles(motion, BODY, strength=1.0)
        self.assertGreater(metrics["spans"], 0, "the clip has no support span to level")
        self.assertEqual(metrics["reverted"], 0, metrics["revert_reason"])
        self.assertLess(metrics["normal_p95_after"], metrics["normal_p95_before"],
                        "the sole normal did not come up")
        self.assertGreater(float((leveled["rot6d"] - motion["rot6d"]).abs().max()), 0.0)

    @unittest.skipIf(BODY is None, NO_BODY)
    def test_a_frame_no_foot_stands_on_is_not_touched(self):
        motion = _pitched()
        motion["foot_contacts"][:, 12:] = 0.0
        leveled, _ = sole.level_soles(motion, BODY, strength=1.0)
        self.assertTrue(torch.equal(leveled["rot6d"][:, 12:], motion["rot6d"][:, 12:]),
                        "a frame with no support foot was rewritten")


if __name__ == "__main__":
    unittest.main()
