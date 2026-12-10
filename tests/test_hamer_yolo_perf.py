"""Issue #5 P0 checks for HaMeR and YOLOX inference paths."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import comfy_stub
import numpy as np
import torch
from yacs.config import CfgNode

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

hamer_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.hamer_adapter")
yolo = importlib.import_module("ysc_flowhmr.flowhmr_core.yolo")
_support = importlib.import_module("ysc_flowhmr.nodes._support")


class _FakeHamerModel:
    def __init__(self, image_size=256):
        cfg = CfgNode()
        cfg.MODEL = CfgNode()
        cfg.MODEL.IMAGE_MEAN = [0.485, 0.456, 0.406]
        cfg.MODEL.IMAGE_STD = [0.229, 0.224, 0.225]
        cfg.MODEL.IMAGE_SIZE = image_size
        cfg.MODEL.BBOX_SHAPE = [192, 256]
        self.cfg = cfg
        self.device = torch.device("cpu")
        self.seen_inputs = []

    def backbone(self, x):
        self.seen_inputs.append(x.clone())
        return x

    def head(self, features):
        batch = features.shape[0]
        # Build non-orthonormal 3x3 blocks (with one non-finite sample when batch >= 3)
        base = torch.eye(3).view(1, 1, 3, 3).repeat(batch, hamer_adapter.FINGER_JOINTS, 1, 1)
        base = base + 0.05 * torch.linspace(-1.0, 1.0, batch).view(batch, 1, 1, 1)
        if batch >= 3:
            base[1, 0, 0, 0] = float("nan")
        return {"hand_pose": base}, None, None


class HamerPerfTest(unittest.TestCase):
    def test_uint8_views_match_float_tensor_and_project_valid_batch(self):
        image = torch.rand(3, 128, 128, 3, dtype=torch.float32)
        tensor_in = image.permute(0, 3, 1, 2).float()
        views_in = _support.frames_view(image)

        boxes = np.array([
            [[20, 20, 80, 80], [40, 40, 100, 100]],
            [[24, 24, 84, 84], [44, 44, 104, 104]],
            [[28, 28, 88, 88], [48, 48, 108, 108]],
        ], dtype=np.float32)

        model_a = _FakeHamerModel()
        rot_a, val_a, crops_a = hamer_adapter.refine_hands(model_a, tensor_in, boxes, batch_size=3)

        model_b = _FakeHamerModel()
        rot_b, val_b, crops_b = hamer_adapter.refine_hands(model_b, views_in, boxes, batch_size=3)

        self.assertEqual(crops_a, crops_b)
        self.assertTrue(np.array_equal(val_a, val_b))
        np.testing.assert_allclose(rot_a, rot_b, atol=1e-6)
        self.assertTrue(torch.equal(model_a.seen_inputs[0], model_b.seen_inputs[0]))
        # Item 1 (frame 0 right hand) had NaN in fake head output and must be invalidated.
        self.assertFalse(bool(val_b[0, 1]))
        self.assertTrue(bool(val_b[0, 0]))

    def test_hamer_model_activate_switches_backbone_dtype(self):
        from unittest import mock
        backbone = torch.nn.Linear(4, 4)
        head = torch.nn.Linear(4, 4)
        model = hamer_adapter.HamerModel(backbone, head, None, "cpu")
        self.assertEqual(next(model.backbone.parameters()).dtype, torch.float32)
        with mock.patch.object(hamer_adapter.torch.cuda, "is_bf16_supported", return_value=True), \
             mock.patch.object(model.backbone, "to", wraps=model.backbone.to) as bb_to, \
             mock.patch.object(model.head, "to", wraps=model.head.to):
            # Simulate CUDA target dtype check via _backbone_dtype / _cuda_autocast_dtype
            cuda_dev = torch.device("cuda:0")
            self.assertEqual(hamer_adapter._backbone_dtype(cuda_dev), torch.bfloat16)
            self.assertEqual(hamer_adapter._cuda_autocast_dtype(cuda_dev), torch.bfloat16)
            self.assertEqual(hamer_adapter._backbone_dtype(torch.device("cpu")), torch.float32)
            bb_to.assert_not_called()


class YoloPerfTest(unittest.TestCase):
    def test_decode_outputs_caches_grid_and_stride(self):
        head = yolo.YOLOXHead(num_classes=1, width=0.25)
        outputs = [
            torch.randn(2, 6, 8, 8),
            torch.randn(2, 6, 4, 4),
            torch.randn(2, 6, 2, 2),
        ]
        first = head.decode_outputs(outputs)
        self.assertEqual(len(head._grid_cache), 1)
        cached_pair = next(iter(head._grid_cache.values()))
        second = head.decode_outputs(outputs)
        self.assertEqual(len(head._grid_cache), 1)
        self.assertIs(next(iter(head._grid_cache.values())), cached_pair)
        self.assertTrue(torch.equal(first, second))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for YOLOX autocast check")
    def test_detect_runs_cleanly_on_cuda(self):
        model = yolo.YOLOX(num_classes=1, width=0.25).cuda().eval()
        images = torch.rand(2, 3, 128, 160, device="cuda")
        results = yolo.detect(model, images, input_size=128)
        self.assertEqual(len(results), 2)
        for item in results:
            self.assertEqual(item["boxes"].device.type, "cpu")
            self.assertEqual(item["scores"].device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
