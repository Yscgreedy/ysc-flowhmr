"""The body model and the motion do not have to sit on the same device.

SMPLHBodyLoader writes `device` into the body it hands out and offers "cpu", so
cpu body under a cuda decode is a graph a user can build; nodes/body.py has
always answered it with `body.to(rot6d.device)`.  flowhmr_core.metrics.summarize
does not answer it - it adds what it is handed, which is the point of it - so an
entry point that forgets the move dies in blend_shapes with

    RuntimeError: Expected all tensors to be on the same device

(G2 section 8, P3: the first S2 run went down on exactly that).

Every combination is pinned here, in both directions, because the node layer
owns this: whichever side the body was loaded on, the report comes out.

    python -m unittest discover -s tests -p "test_device_boundary.py" -v
    python tests/test_device_boundary.py -v
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]
BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    sys.modules[name] = importlib.util.module_from_spec(spec)


def _body_file():
    """Neutral SMPL-H next to the pack, or wherever FLOWHMR_MODELS_ROOT points."""
    roots = [Path(item) for item in os.environ.get("FLOWHMR_MODELS_ROOT", "").split(os.pathsep)
             if item.strip()]
    roots.append(ROOT.parents[1] / "models")  # custom_nodes/../models of this install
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

smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")
metrics_node = importlib.import_module("ysc_flowhmr.nodes.metrics")
postprocess = importlib.import_module("ysc_flowhmr.nodes.postprocess")

BODY_FILE = _body_file()
BODY = None if BODY_FILE is None else smpl.load_body(BODY_FILE)
NO_BODY = "neutral SMPL-H model not found: set FLOWHMR_MODELS_ROOT to the models folder"

# A checkout without a card still has the cpu/cpu row, which is the one the gate
# has always run; the cross-device rows need a second device to be cross with.
DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def _motion(device, frames=6):
    """A short clip with a non-zero shape vector, so the shape blend really runs."""
    rot6d = torch.zeros(1, frames, smpl.NUM_JOINTS, 6, device=device)
    rot6d[..., 0] = 1.0
    rot6d[..., 3] = 1.0
    rot6d[..., 0] += 0.05
    return {
        "rot6d": rot6d,
        "shapes": torch.linspace(-0.4, 0.4, 16, device=device).reshape(1, 1, 16),
        "trans": torch.zeros(1, frames, 3, device=device),
        "fps": 30.0,
        "foot_contacts": torch.full((1, frames, 4), 0.3, device=device),
        "segment_bounds": [[0, 3], [3, 6]],
        "segment_index": 1,
        "take_id": 0,
    }


@unittest.skipIf(BODY is None, NO_BODY)
class DeviceBoundaryTest(unittest.TestCase):
    """body on one device, motion on the other, both entry points."""

    def test_metrics_measures_whichever_device_the_body_was_loaded_on(self):
        for body_device in DEVICES:
            body = BODY.to(body_device)
            for motion_device in DEVICES:
                with self.subTest(body=body_device, motion=motion_device):
                    report = metrics_node.FlowHMRMotionMetrics.execute(
                        _motion(motion_device), body).args[0]
                    self.assertIn("FlowHMR motion metrics | 1x6 frames", report)

    def test_floor_align_measures_whichever_device_the_body_was_loaded_on(self):
        for body_device in DEVICES:
            body = BODY.to(body_device)
            for motion_device in DEVICES:
                with self.subTest(body=body_device, motion=motion_device):
                    aligned, _, report = postprocess.FlowHMRFloorAlign.execute(
                        _motion(motion_device), body, 0.0).args
                    self.assertIn("floor align | 6 frames on 6 samples", report)
                    self.assertEqual(aligned["trans"].device.type, motion_device,
                                     "the shift is applied where the motion lives")

    def test_postprocess_pipeline_runs_whichever_device_the_body_was_loaded_on(self):
        for body_device in DEVICES:
            body = BODY.to(body_device)
            for motion_device in DEVICES:
                with self.subTest(body=body_device, motion=motion_device):
                    result, report = postprocess.FlowHMRPostprocess.execute(
                        _motion(motion_device), body).args
                    self.assertIn("sole level |", report)
                    self.assertIn("floor align |", report)
                    self.assertEqual(result["trans"].device.type, motion_device,
                                     "the pipeline keeps the motion on its input device")


if __name__ == "__main__":
    unittest.main()
