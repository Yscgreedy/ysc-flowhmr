"""Body Height and Body Scale: the measured span of the body, not of its skeleton.

The crown and the soles are vertices, so a joint skeleton reads about 1.50 m for a
1.717 m body: the head joint sits under the crown and the ankle joints leave the
foot below them out.  Resizing the body has to work on that same crown-to-sole
span, or a scale of 1.1 leaves the body the size it was, and the resize has to be
able to carry the root path with it or the stride stops matching the leg length.

Everything except the last class is synthetic, so the expected height is exact.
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

motionops = importlib.import_module("ysc_flowhmr.flowhmr_core.motionops")
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")

BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")
NO_BODY = "neutral SMPL-H model not found: set FLOWHMR_MODELS_ROOT to the models folder"

VERTS = 8
JOINTS = 52
BETAS = 16
# The synthetic body is a box: soles at y=0, crown at 1.8.  One mode raises the
# crown by 0.2 per beta, so the wanted height names the beta that reaches it.
CROWN = 1.8
CROWN_PER_BETA = 0.2
# Its joints only run 0.1..1.6, so a joint span would answer a shorter body.
JOINT_FLOOR = 0.1
JOINT_TOP = 1.6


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


class _BoxBody:
    """A rest mesh and a joint skeleton that disagree about how tall the body is."""

    num_betas = BETAS

    def __init__(self):
        corners = [(x, y, z) for y in (0.0, CROWN) for x in (-0.1, 0.1) for z in (-0.1, 0.1)]
        self.v_template = torch.tensor(corners, dtype=torch.float32)
        self.shapedirs = torch.zeros(VERTS, 3, BETAS)
        self.shapedirs[self.v_template[:, 1] > 0.0, 1, 0] = CROWN_PER_BETA
        self.j_template = torch.tensor(
            [[0.0, JOINT_FLOOR + (JOINT_TOP - JOINT_FLOOR) * index / (JOINTS - 1), 0.0]
             for index in range(JOINTS)], dtype=torch.float32)
        self.j_shapedirs = torch.zeros(JOINTS, 3, BETAS)
        self.j_shapedirs[:, 1, 0] = torch.linspace(0.0, 0.05, JOINTS)


def _motion(betas=0.0, frames=4):
    """One clip at a fixed height, walking on a floor at 0.4 with a 1 m stride."""
    trans = torch.zeros(1, frames, 3)
    trans[0, :, 1] = 1.0
    trans[0, :, 2] = torch.arange(frames, dtype=torch.float32)
    shapes = torch.zeros(1, 1, BETAS)
    shapes[0, 0, 0] = betas
    return {
        "rot6d": torch.zeros(1, frames, JOINTS, 6),
        "shapes": shapes,
        "trans": trans,
        "pelvis_world": trans.clone(),
        "ground": torch.full((1, frames), 0.4),
        "fps": 30.0,
    }


class SyntheticHeightTest(unittest.TestCase):
    """The height is measured on the mesh, and the mesh is what gets resized."""

    def test_the_crown_and_the_soles_are_what_is_measured(self):
        self.assertAlmostEqual(motionops.body_height(_motion(), _BoxBody()), CROWN, places=4)

    def test_a_beta_that_moves_the_mesh_moves_the_height(self):
        height = motionops.body_height(_motion(betas=0.5), _BoxBody())
        self.assertAlmostEqual(height, CROWN + CROWN_PER_BETA * 0.5, places=4)
        self.assertGreater(height, JOINT_TOP - JOINT_FLOOR + 0.3,
                           "the height came from the joints, not the mesh")

    def test_scale_reaches_the_wanted_height(self):
        body = _BoxBody()
        before = motionops.body_height(_motion(), body)
        after = motionops.body_height(motionops.scale_body(_motion(), body, 1.10), body)
        self.assertAlmostEqual(after, before * 1.10, delta=1e-3)

    def test_scale_leaves_the_path_where_the_caller_put_it(self):
        body = _BoxBody()
        motion = _motion()
        scaled = motionops.scale_body(motion, body, 1.10)
        self.assertTrue(torch.equal(scaled["trans"], motion["trans"]), "the root path moved")
        self.assertTrue(torch.equal(scaled[motionops.GROUND_KEY], motion[motionops.GROUND_KEY]),
                        "the floor moved")
        self.assertNotIn("pelvis_world", scaled)

    def test_scale_translation_carries_the_path_and_the_floor(self):
        body = _BoxBody()
        motion = _motion()
        scaled = motionops.scale_body(motion, body, 1.10, scale_translation=True)
        self.assertTrue(torch.allclose(scaled["trans"], motion["trans"] * 1.10, atol=1e-6))
        self.assertTrue(torch.allclose(scaled[motionops.GROUND_KEY],
                                       motion[motionops.GROUND_KEY] * 1.10, atol=1e-6))
        # Stride to height is what the opt-in is for: it has to survive the resize.
        self.assertAlmostEqual(float(scaled["trans"][0, 2, 2] / motionops.body_height(scaled, body)),
                               float(motion["trans"][0, 2, 2] / motionops.body_height(motion, body)),
                               places=4)


class RealBodyTest(unittest.TestCase):
    """A neutral SMPL-H at betas=0 stands 1.717 m, and the resize keeps that ratio."""

    @unittest.skipIf(BODY is None, NO_BODY)
    def test_the_neutral_body_is_a_standing_person(self):
        self.assertAlmostEqual(motionops.body_height(_motion(), BODY), 1.717, delta=0.02)
        # The joint span is what this used to report, and it is most of a head short.
        self.assertLess(float(BODY.j_template[:, 1].max() - BODY.j_template[:, 1].min()), 1.55)

    @unittest.skipIf(BODY is None, NO_BODY)
    def test_a_real_body_scales_by_the_requested_factor(self):
        before = motionops.body_height(_motion(), BODY)
        after = motionops.body_height(motionops.scale_body(_motion(), BODY, 1.05), BODY)
        self.assertAlmostEqual(after, before * 1.05, delta=2e-3)


if __name__ == "__main__":
    unittest.main()
