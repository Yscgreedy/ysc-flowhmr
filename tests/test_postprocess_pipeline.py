"""Motion Postprocess Pipeline: one node for the chain, and the nodes it replaced.

The chain is filter -> contact IK -> sole level -> finger limits -> floor align,
and every stage is the call its own node makes, so this file pins the two things
a wrapper can get wrong: which stages ran (the report says so, in that order),
and what each switch means when it is off (nothing is touched, nothing is
smoothed, nothing is planted).

The full chain needs the SMPL-H body - the IK, the sole probes and the floor all
skin against it - and skips, saying what it needs, on a checkout without the
weights.  Everything else is synthetic.

    python -m unittest discover -s tests -p "test_postprocess_pipeline.py" -v
"""

import importlib
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]
BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")
NO_BODY = "neutral SMPL-H model not found: set FLOWHMR_MODELS_ROOT to the models folder"
JOINTS = 52
STAGES = ("filter |", "contact IK |", "sole level |", "finger limits |", "floor align |")


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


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


comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
motionops = importlib.import_module("ysc_flowhmr.flowhmr_core.motionops")
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")
postprocess = importlib.import_module("ysc_flowhmr.nodes.postprocess")


def _motion(frames=24):
    """One body standing still at the origin: identity rotations, flat soles."""
    rot6d = torch.zeros(1, frames, JOINTS, 6)
    rot6d[..., 0] = 1.0
    rot6d[..., 3] = 1.0
    return {
        "rot6d": rot6d,
        "root_rot6d": rot6d[:, :, 0],
        "body_rot6d": rot6d[:, :, 1:],
        "shapes": torch.zeros(1, 1, 16),
        "trans": torch.zeros(1, frames, 3),
        "foot_contacts": torch.ones(1, frames, 4),
        "fps": 30.0,
    }


def _turned(degrees):
    """One rotation about X in the interleaved 6D layout the net writes."""
    radians = math.radians(float(degrees))
    return torch.tensor([1.0, 0.0, 0.0, math.cos(radians), 0.0, math.sin(radians)])


def _angle(row):
    """Rotation angle of one 6D row, in degrees."""
    cosine = (geometry.rot6d_to_rotation_matrix(row).trace() - 1.0) / 2.0
    return torch.acos(cosine.clamp(-1.0, 1.0)) * 180.0 / torch.pi


class OffTest(unittest.TestCase):
    """Every switch off is a pass-through: the chain may not nudge the clip."""

    def test_every_pass_off_returns_the_motion_untouched(self):
        motion = _motion(6)
        result, report = postprocess.FlowHMRPostprocess.execute(
            motion, None, filter_sigma_seconds=0.0, contact_ik=False, sole_level=False,
            finger_limits=False, floor_mode="off").args
        self.assertEqual(sorted(result), sorted(motion), "a channel was added or dropped")
        for key, value in motion.items():
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(result[key], value), f"{key} moved with every pass off")
            else:
                self.assertEqual(result[key], value, f"{key} moved with every pass off")
        self.assertIn("untouched", report)


class FilterAndFingersTest(unittest.TestCase):
    """Both passes of the cheap end of the chain run, and both report."""

    def test_filter_and_finger_limits_run_and_report_both(self):
        motion = _motion(24)
        motion["rot6d"][:, :, motionops.FINGER_START] = _turned(140.0)[None, None, :]
        turned = float(_angle(motion["rot6d"][0, 0, motionops.FINGER_START]))
        result, report = postprocess.FlowHMRPostprocess.execute(
            motion, None, contact_ik=False, sole_level=False, floor_mode="off").args
        lines = report.splitlines()
        self.assertEqual(len(lines), 2, f"expected one line per stage, got:\n{report}")
        self.assertTrue(lines[0].startswith("filter |"), report)
        self.assertTrue(lines[1].startswith("finger limits |"), report)
        clamped = float(_angle(result["rot6d"][0, 0, motionops.FINGER_START]))
        self.assertAlmostEqual(turned, 140.0, delta=0.1, msg="the fixture finger never left its limit")
        self.assertAlmostEqual(clamped, 100.0, delta=1.0,
                               msg=f"a {turned:.1f} deg finger came out at {clamped:.1f} deg")
        self.assertTrue(torch.equal(result["rot6d"][:, :, :motionops.FINGER_START],
                                    motion["rot6d"][:, :, :motionops.FINGER_START]),
                        "a body joint moved on a finger-only pass")


class SchemaTest(unittest.TestCase):
    """The node reads like the chain it wraps, and the chain is the default."""

    def test_the_defaults_are_the_proven_chain(self):
        schema = postprocess.FlowHMRPostprocess.GET_SCHEMA()
        self.assertEqual(schema.node_id, "FlowHMRPostprocess")
        self.assertEqual(schema.display_name, "Motion Postprocess Pipeline")
        spec = {item.id: item.as_dict() for item in schema.inputs}
        self.assertEqual(list(spec)[:2], ["motion", "body"], "motion and body are the wires")
        self.assertEqual(spec["filter_sigma_seconds"]["default"], 0.12)
        self.assertTrue(spec["contact_ik"]["default"])
        self.assertEqual(spec["contact_adv"]["default"], "off")
        self.assertTrue(spec["sole_level"]["default"])
        self.assertTrue(spec["finger_limits"]["default"])
        self.assertEqual(spec["floor_mode"]["default"], "series")
        self.assertEqual(list(spec["floor_mode"]["options"]), ["series", "min", "median", "off"])
        self.assertEqual(spec["target_height"]["default"], 0.0)
        self.assertEqual([item.id for item in schema.outputs], ["motion", "report"])


class RemovedNodesTest(unittest.TestCase):
    """Foot Lock and the segment table are gone, and nothing named them back."""

    def test_the_obsolete_nodes_are_not_declared(self):
        source = (ROOT / "nodes" / "postprocess.py").read_text(encoding="utf-8")
        for name in ("FlowHMRFootLock", "FlowHMRMotionSegments"):
            self.assertNotIn(f"class {name}", source)
            self.assertNotIn(f'node_id="{name}"', source)
            self.assertFalse(hasattr(postprocess, name), f"{name} is still importable")

    def test_the_atomic_nodes_remain(self):
        for name in ("FlowHMRMotionFilter", "FlowHMRFloorAlign", "FlowHMRFingerLimits"):
            self.assertTrue(hasattr(postprocess, name), f"{name} was removed with them")


class FullChainTest(unittest.TestCase):
    """The whole chain on a real body: it runs, and the floor comes out at zero."""

    @classmethod
    def setUpClass(cls):
        path = _body_file()
        if path is None:
            raise unittest.SkipTest(NO_BODY)
        cls.body = smpl.load_body(path)

    def test_the_full_chain_lands_the_ground_on_zero(self):
        motion = _motion(24)
        result, report = postprocess.FlowHMRPostprocess.execute(
            motion, self.body, filter_sigma_seconds=0.12, contact_ik=True, sole_level=True,
            finger_limits=True, floor_mode="series", target_height=0.0).args
        order = [report.index(stage) for stage in STAGES]
        self.assertEqual(order, sorted(order), f"the stages ran out of order:\n{report}")
        self.assertLess(float(result["ground"].abs().max()), 1e-6,
                        f"the ground track ends at {result['ground'].abs().max():.3e} m")
        self.assertEqual(result["rot6d"].shape, motion["rot6d"].shape)
        self.assertTrue(torch.isfinite(result["rot6d"]).all(), "the chain wrote a NaN")


if __name__ == "__main__":
    unittest.main()
