"""Issue #38: MoGe-2 monocular camera intrinsics mode on FlowHMRIntrinsics.

Synthetic unit tests (no model weights or GPU required).

    python tests/test_moge2_intrinsics.py
"""

import importlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

moge_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.moge_adapter")
perception = importlib.import_module("ysc_flowhmr.nodes.perception")


class _StubMoGeInner:
    def __init__(self, norm_fx, norm_fy):
        self.norm_fx = norm_fx
        self.norm_fy = norm_fy
        self.calls = 0
        self.resolution_levels = []

    def infer(self, chw, resolution_level=9):
        self.calls += 1
        self.resolution_levels.append(resolution_level)
        assert chw.ndim == 3 and chw.shape[0] == 3
        k = torch.tensor(
            [[self.norm_fx, 0.0, 0.5], [0.0, self.norm_fy, 0.5], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        return {"intrinsics": k}


class _StubMoGeModel:
    def __init__(self, norm_fx=0.72, norm_fy=1.28):
        self.model = _StubMoGeInner(norm_fx, norm_fy)
        self.device = torch.device("cpu")
        self.moves = []

    def activate(self, device=None):
        self.device = torch.device("cpu" if device is None else device)
        self.moves.append(str(self.device))
        return self

    def cpu(self):
        return self.activate("cpu")


class MoGeAdapterTests(unittest.TestCase):
    def test_estimate_intrinsics_scales_normalized_focal_to_pixels(self):
        stub = _StubMoGeModel(norm_fx=0.75, norm_fy=1.25)
        frames = torch.rand(12, 480, 640, 3)
        k = moge_adapter.estimate_intrinsics(stub, frames)
        self.assertEqual(tuple(k.shape), (3, 3))
        self.assertEqual(k.dtype, torch.float32)
        self.assertEqual(stub.model.calls, 4)
        self.assertEqual(stub.model.resolution_levels, [5, 5, 5, 5])
        self.assertAlmostEqual(float(k[0, 0]), 0.75 * 640.0, places=3)
        self.assertAlmostEqual(float(k[1, 1]), 1.25 * 480.0, places=3)
        self.assertAlmostEqual(float(k[0, 2]), 320.0, places=3)
        self.assertAlmostEqual(float(k[1, 2]), 240.0, places=3)


class IntrinsicsNodeMoGe2Tests(unittest.TestCase):
    def test_moge2_mode_caches_and_offloads_when_requested(self):
        stub = _StubMoGeModel(norm_fx=0.80, norm_fy=1.40)
        image = torch.rand(4, 240, 320, 3)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "moge_2_vitl_normal_fp16.safetensors"
            ckpt.write_bytes(b"stub")
            perception._cache._CACHE.clear()
            self.addCleanup(perception._cache._CACHE.clear)
            with (
                mock.patch.object(perception._support, "resolve_model_file", return_value=str(ckpt)),
                mock.patch.object(perception._support, "torch_device", return_value=torch.device("cpu")),
                mock.patch.object(perception.moge_adapter, "load_moge2", return_value=stub) as loader,
            ):
                k = perception.FlowHMRIntrinsics.execute(
                    image, mode="moge2", horizontal_fov=60.0, offload_after=True
                ).args[0]
            loader.assert_called_once()
        self.assertEqual(tuple(k.shape), (3, 3))
        self.assertAlmostEqual(float(k[0, 0]), 0.80 * 320.0, places=3)
        self.assertAlmostEqual(float(k[1, 1]), 1.40 * 240.0, places=3)
        self.assertEqual(stub.moves[-1], "cpu")

    def test_wired_camera_intrinsic_takes_precedence_over_moge2(self):
        image = torch.rand(3, 240, 320, 3)
        cam_k = torch.eye(3, dtype=torch.float32) * 500.0
        cam_k[2, 2] = 1.0
        with mock.patch.object(perception.moge_adapter, "load_moge2") as loader:
            out = perception.FlowHMRIntrinsics.execute(
                image, mode="moge2", horizontal_fov=60.0, camera={"intrinsic": cam_k}
            ).args[0]
        loader.assert_not_called()
        self.assertEqual(tuple(out.shape), (3, 3, 3))


if __name__ == "__main__":
    unittest.main()
