"""What the camera node hands the child at each rung of its budget ladder.

The sampling moved out of the pass and into the caller, and the whole point of
moving it is that a fallback reads the same frames the pass would have picked by
itself.  So the picks this node writes are compared here against the ladder
formula the pass used before the move - written out below rather than imported,
or the test would agree with any mistake the two sides shared.

    python tests/test_camera_ladder.py
"""

import contextlib
import importlib
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import comfy_stub
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

perception = importlib.import_module("ysc_flowhmr.nodes.perception")
vggt_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.vggt_adapter")
worker_jobs = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.jobs")
camera_wire = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.camera_wire")
payload = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.payload")
vram = importlib.import_module("ysc_flowhmr.flowhmr_core.vram")


def old_picks(total, interval, budget):
    """The rung the pass walked by itself before the sampling moved out of it."""
    stride = max(int(interval), math.ceil(total / budget))
    picks = list(range(0, total, stride))
    if picks[-1] != total - 1:
        picks.append(total - 1)
    return picks


def camera_dict(frames=200, failed=1):
    """A camera estimate as estimate_camera would leave it, one sample failed."""
    rotation = torch.eye(3).repeat(frames, 1, 1)
    raw_valid = torch.ones(frames, dtype=torch.bool)
    raw_valid[failed] = False
    return {"rotation": rotation, "intrinsic": torch.eye(3), "sampled": rotation,
            "frame_index": torch.tensor([0, frames - 1]),
            "valid": torch.ones(frames, dtype=torch.bool), "raw_valid": raw_valid,
            "quality": f"{int((~raw_valid).sum())}/{frames} frames carry no valid camera sample",
            "frames": frames, "budget": 48, "resolution": (8, 8)}


class Ladder(unittest.TestCase):
    """200 frames, interval 1: one budget down is where the old code re-picked."""

    total = 200

    def setUp(self):
        self.image = torch.rand(self.total, 8, 8, 3)

    def _run(self, answers):
        """The node's worker branch with a child answering 'answers' per rung."""
        self.written = []

        def worker_run(job, cancel=None):
            arrays = payload.read_inputs(job["inputs"])
            budget = int(job["budget"])
            self.written.append((budget, arrays["frame_index"].tolist()))
            answer = answers[budget]
            if answer is None:
                return {"fits": False, "budget": budget}
            path, shapes = payload.write(job["output"]["dir"], "result",
                                         camera_wire.write(answer))
            return {"fits": True, "path": path, "arrays": shapes,
                    "camera": camera_wire.meta(answer), "load": {"loaded": False}}

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(perception, "worker_enabled", lambda: True))
            stack.enter_context(mock.patch.object(perception, "worker_run", worker_run))
            stack.enter_context(mock.patch.object(perception.sources, "require",
                                                  lambda kind, value: ("stub", None)))
            stack.enter_context(mock.patch.object(perception._support, "torch_device",
                                                  lambda name: torch.device("cuda")))
            stack.enter_context(mock.patch.object(perception._support, "resolve_model_file",
                                                  lambda *args: "stub.ckpt"))
            stack.enter_context(mock.patch.object(perception._support, "require",
                                                  lambda value, message: value))
            return perception.FlowHMRVGGTCamera.execute(
                self.image, "", "checkpoint.ckpt", 1, 512, True, "auto")

    def test_each_rung_is_sampled_from_the_whole_clip(self):
        with self.assertRaises(vram.Budget):
            self._run({budget: None for budget in vggt_adapter.CAMERA_FRAME_BUDGETS})
        self.assertEqual([budget for budget, _ in self.written],
                         list(vggt_adapter.CAMERA_FRAME_BUDGETS))

    def test_a_fallback_reads_the_frames_the_pass_would_have_picked_itself(self):
        with self.assertRaises(vram.Budget):
            self._run({budget: None for budget in vggt_adapter.CAMERA_FRAME_BUDGETS})
        for budget, picks in self.written:
            self.assertEqual(picks, old_picks(self.total, 1, budget), f"budget {budget}")
            self.assertLessEqual(len(picks), budget + 1, "no rung reads past its budget")

    def test_the_first_rung_that_fits_is_the_one_used(self):
        camera = camera_dict()
        output = self._run({64: None, 48: camera, 32: camera, 16: camera})
        self.assertEqual([budget for budget, _ in self.written], [64, 48])
        self.assertEqual(int(output.args[0]["frames"]), self.total)

    def test_the_failed_sample_count_crosses_the_wire(self):
        """raw_valid is the only place the count lives: without it the worker path is blind."""
        camera = camera_dict(frames=8, failed=3)   # frame 3 is the sample that failed
        with tempfile.TemporaryDirectory() as directory:
            path, shapes = payload.write(directory, "result", camera_wire.write(camera))
            restored = camera_wire.restore(payload.read(path, shapes), camera_wire.meta(camera))
        self.assertTrue(torch.equal(restored["raw_valid"], camera["raw_valid"]))
        self.assertIn("1/8 frames carry no valid camera sample", vggt_adapter.camera_report(restored))

    def test_the_frames_without_a_sample_still_show_up_in_the_report(self):
        """raw_valid crosses the wire, so the default path can say what it cost."""
        camera = camera_dict()
        output = self._run({budget: camera for budget in vggt_adapter.CAMERA_FRAME_BUDGETS})
        self.assertIn("1/200 frames carry no valid camera sample", output.args[1])


if __name__ == "__main__":
    unittest.main()
