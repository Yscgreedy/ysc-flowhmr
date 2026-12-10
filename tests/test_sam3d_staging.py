"""What the SAM 3D nodes move onto the card before the worker child runs.

Both token nodes activated the 3.5 GB of weights and the seam sent them straight
back to the CPU, so every worker prompt paid a move up and a move down for a pass
the child computes from its own copy.  Only the in-process fallback stages them.

    python tests/test_sam3d_staging.py
"""

import contextlib
import importlib
import importlib.util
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
adapters = importlib.import_module("ysc_flowhmr.flowhmr_core.sam3d_adapter")


class _Handle:
    """The loaded SAM 3D Body: where it sits and every move it was asked to make."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.checkpoint = "sam3d.ckpt"
        self.moves = []

    def activate(self, device):
        self.moves.append(torch.device(device))
        self.device = torch.device(device)
        return self

    def cpu(self):
        return self.activate("cpu")


def _tokens(*_args, **_kwargs):
    return {"tokens": torch.zeros(2, adapters.FEATURE_DIM),
            "hand_boxes": np.zeros((2, 2, 4), np.float32)}


@contextlib.contextmanager
def _job(*_args, **_kwargs):
    yield {}


class Staging(unittest.TestCase):

    def setUp(self):
        self.frame = torch.rand(2, 8, 8, 3)
        self.boxes = torch.tensor([[1.0, 1.0, 6.0, 6.0]] * 2)

    def _patched(self, stack, worker):
        """The seam with a child that answers, and 'auto' resolving to a card."""
        stack.enter_context(mock.patch.object(perception, "worker_enabled", lambda: worker))
        stack.enter_context(mock.patch.object(perception, "worker_run", lambda *_a, **_k: {}))
        stack.enter_context(mock.patch.object(perception.worker_jobs, "sam3d", _job))
        stack.enter_context(mock.patch.object(perception.worker_jobs, "sam3d_result",
                                              lambda *_a, **_k: _tokens()))
        stack.enter_context(mock.patch.object(perception, "extract_tokens", _tokens))
        stack.enter_context(mock.patch.object(perception._support, "torch_device",
                                              lambda name: torch.device("cuda")))

    def test_the_token_node_leaves_the_weights_where_the_loader_put_them(self):
        handle = _Handle()
        with contextlib.ExitStack() as stack:
            self._patched(stack, worker=True)
            stack.enter_context(mock.patch.object(perception, "_load_sam3d", return_value=handle))
            perception.SAM3DFeatureExtract.execute(
                self.frame, self.boxes, "model.ckpt", "auto", hand_stride=1, cache_mode="off")
        self.assertEqual([str(move) for move in handle.moves], ["cpu"], "none goes to the card")

    def test_the_token_node_stages_them_when_the_pass_runs_here(self):
        handle = _Handle()
        with contextlib.ExitStack() as stack:
            self._patched(stack, worker=False)
            stack.enter_context(mock.patch.object(perception, "_load_sam3d", return_value=handle))
            perception.SAM3DFeatureExtract.execute(
                self.frame, self.boxes, "model.ckpt", "auto", hand_stride=1, cache_mode="off")
        self.assertEqual(handle.moves, [torch.device("cuda")])

    def test_the_token_cache_mode_is_the_same_seam(self):
        handle = _Handle()
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.ExitStack() as stack:
                self._patched(stack, worker=True)
                stack.enter_context(mock.patch.object(perception, "_load_sam3d", return_value=handle))
                stack.enter_context(mock.patch.object(perception.folder_paths,
                                                      "get_output_directory",
                                                      lambda: directory))
                perception.SAM3DFeatureExtract.execute(
                    self.frame, self.boxes, "model.ckpt", "auto", 1, cache_mode="auto")
        self.assertEqual([str(move) for move in handle.moves], ["cpu"], "none goes to the card")

    def test_the_worker_job_receives_the_target_device_even_after_evicting_the_handle(self):
        handle = _Handle()
        seen = {}

        def capture_run(job, *_args, **_kwargs):
            seen["device"] = job["model"]["device"]
            return {}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ckpt = root / "sam3d.ckpt"
            ckpt.write_bytes(b"ckpt")
            (root / "assets").mkdir()
            (root / "assets" / "mhr_model.pt").write_bytes(b"mhr")
            handle.checkpoint = str(ckpt)
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(perception, "worker_enabled", lambda: True))
                stack.enter_context(mock.patch.object(perception, "worker_run", capture_run))
                stack.enter_context(mock.patch.object(perception.worker_jobs, "sam3d_result",
                                                      lambda *_a, **_k: _tokens()))
                stack.enter_context(mock.patch.object(perception.worker_jobs, "_loaded_tree",
                                                      lambda _pkg: str(ROOT / "third_party" / "sam-3d-body")))
                stack.enter_context(mock.patch.object(perception, "_load_sam3d",
                                                      return_value=handle))
                stack.enter_context(mock.patch.object(perception._support, "torch_device",
                                                      lambda name: torch.device("cuda")))
                perception.SAM3DFeatureExtract.execute(
                    self.frame, self.boxes, "model.ckpt", "auto", hand_stride=1, cache_mode="off")
        self.assertEqual(seen["device"], "cuda")
        self.assertEqual(str(handle.device), "cpu")


if __name__ == "__main__":
    unittest.main()
