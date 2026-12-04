"""Unit tests for Issue #6/#17 optimizations:
- SAM 3D LazySam3DBody worker handle and adaptive batch ladders
- Single resident perception worker mutual exclusion & offload command
- SAM 2.1 anchor==0 forward-only, per-frame mask cache, and concurrent staging
"""

import importlib
import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import comfy_stub
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

sam2_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.sam2_adapter")
sam3d_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.sam3d_adapter")
vram = importlib.import_module("ysc_flowhmr.flowhmr_core.vram")
worker = importlib.import_module("ysc_flowhmr.flowhmr_core.worker")
worker_child = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.child")
worker_jobs = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.jobs")
worker_runner = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.runner")
worker_stages = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.stages")

try:
    perception = importlib.import_module("ysc_flowhmr.nodes.perception")
    motion_nodes = importlib.import_module("ysc_flowhmr.nodes.motion")
except ImportError:
    perception = None
    motion_nodes = None


class LazySam3DHandleTests(unittest.TestCase):
    def test_lazy_handle_cpu_is_noop_and_activate_loads_once(self):
        loaded_obj = mock.MagicMock()
        loaded_obj.device = torch.device("cpu")
        loaded_obj.activate.return_value = loaded_obj
        with mock.patch.object(sam3d_adapter, "load_sam3d", return_value=loaded_obj) as load_fn:
            handle = sam3d_adapter.LazySam3DBody("/src/sam3d", "/ckpt/model.ckpt", "/ckpt/mhr.pt", device="cuda")
            self.assertEqual(handle.device, torch.device("cuda"))
            self.assertEqual(load_fn.call_count, 0)
            handle.cpu()
            self.assertEqual(handle.device, torch.device("cpu"))
            self.assertEqual(load_fn.call_count, 0)
            handle.activate("cuda")
            self.assertEqual(load_fn.call_count, 1)
            handle.activate("cuda")
            self.assertEqual(load_fn.call_count, 1)

    def test_sam3d_spec_reads_source_from_lazy_handle_without_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "sam3d"
            (ckpt_dir / "assets").mkdir(parents=True)
            ckpt = ckpt_dir / "model.ckpt"
            mhr = ckpt_dir / "assets" / "mhr_model.pt"
            ckpt.write_bytes(b"ckpt")
            mhr.write_bytes(b"mhr")
            handle = sam3d_adapter.LazySam3DBody(tmp, str(ckpt), str(mhr), device="cpu")
            with mock.patch.object(worker_jobs, "_loaded_tree", return_value=None):
                spec = worker_jobs._sam3d_spec(handle, device="cuda:0")
            self.assertEqual(Path(spec["source"]).resolve(), Path(tmp).resolve())
            self.assertEqual(Path(spec["checkpoint"]).resolve(), ckpt.resolve())
            self.assertEqual(Path(spec["mhr"]).resolve(), mhr.resolve())
            self.assertEqual(spec["device"], "cuda:0")

    def test_sam3d_loader_returns_lazy_handle_when_worker_enabled(self):
        if perception is None:
            self.skipTest("comfy_api not importable")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "sam-3d-body-dinov3"
            (ckpt_dir / "assets").mkdir(parents=True)
            ckpt = ckpt_dir / "model.ckpt"
            mhr = ckpt_dir / "assets" / "mhr_model.pt"
            ckpt.write_bytes(b"ckpt")
            mhr.write_bytes(b"mhr")
            cache = perception._cache._CACHE
            cache.clear()
            self.addCleanup(cache.clear)
            with mock.patch.object(perception.sources, "require", return_value=(tmp, "test")), \
                 mock.patch.object(perception._support, "resolve_model_file", return_value=str(ckpt)), \
                 mock.patch.object(perception._support, "torch_device", return_value=torch.device("cpu")), \
                 mock.patch.object(perception, "worker_enabled", return_value=True), \
                 mock.patch.object(perception, "load_sam3d") as eager_load:
                out = perception.SAM3DLoader.execute("", "model.ckpt", "auto").args[0]
            self.assertIsInstance(out, sam3d_adapter.LazySam3DBody)
            eager_load.assert_not_called()


class PerceptionWorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="flowhmr-perc-worker-")
        self.stage_file = Path(self.root) / "perc_stage.py"
        self.stage_file.write_text(
            "import os\n"
            "from flowhmr_core.worker import runner\n"
            "_HELD = {'cuda': True}\n"
            "def offload(scope=None):\n"
            "    _HELD['cuda'] = False\n"
            "    return True\n"
            "@runner.stage('perc_a')\n"
            "def stage_a(job, emit, cancel):\n"
            "    return {'pid': os.getpid(), 'cuda': _HELD['cuda']}\n"
            "@runner.stage('perc_b')\n"
            "def stage_b(job, emit, cancel):\n"
            "    return {'pid': os.getpid(), 'cuda': _HELD['cuda']}\n",
            encoding="utf-8",
        )
        worker.shutdown()

    def tearDown(self):
        worker.shutdown()
        shutil.rmtree(self.root, ignore_errors=True)

    def test_grouped_perception_stages_share_one_child_and_support_offload(self):
        with mock.patch.dict(worker_child.STAGE_GROUPS, {"perc_a": "perception", "perc_b": "perception"}):
            out_dir = Path(self.root) / "out"
            out_dir.mkdir()
            res_a = worker.run({"stage": "perc_a", "output": {"dir": str(out_dir)}},
                               stages=(str(self.stage_file),))
            res_b = worker.run({"stage": "perc_b", "output": {"dir": str(out_dir)}},
                               stages=(str(self.stage_file),))
            self.assertEqual(res_a["pid"], res_b["pid"])
            self.assertTrue(res_b["cuda"])
            self.assertTrue(worker.offload("perception"))
            res_c = worker.run({"stage": "perc_a", "output": {"dir": str(out_dir)}},
                               stages=(str(self.stage_file),))
            self.assertEqual(res_c["pid"], res_a["pid"], "offload must keep resident worker alive")
            self.assertFalse(res_c["cuda"], "offload must clear CUDA residency inside worker")

    def test_stage_mutual_exclusion_evicts_other_gpu_model_and_offload_clears_all(self):
        sam3d_mock = mock.MagicMock()
        sam3d_mock.device = torch.device("cuda:0")
        vggt_mock = mock.MagicMock()
        vggt_mock.device = torch.device("cuda:0")
        saved = dict(worker_stages._MODELS)
        worker_stages._MODELS.clear()
        try:
            worker_stages._MODELS[("vggt", "src", "ckpt", "cuda:0", True)] = vggt_mock
            worker_stages._MODELS[("sam3d", "src", "ckpt", "mhr", "cuda:0")] = sam3d_mock
            with mock.patch.object(worker_stages.vram, "soft_empty_cache"):
                worker_stages._evict_other_gpu_models("sam3d", "cuda:0")
            vggt_mock.cpu.assert_called_once()
            sam3d_mock.cpu.assert_not_called()
            with mock.patch.object(worker_stages.vram, "soft_empty_cache"):
                worker_stages.offload()
            sam3d_mock.cpu.assert_called_once()
        finally:
            worker_stages._MODELS.clear()
            worker_stages._MODELS.update(saved)

    def test_motion_sampler_offloads_perception_worker_before_cuda_activate(self):
        if motion_nodes is None:
            self.skipTest("comfy_api not importable")
        fake_model = mock.MagicMock()
        fake_model.device = torch.device("cpu")
        fake_model.max_frame = 360
        fake_model.fps = 30.0
        fake_model.parameters.return_value = []
        feature = {"feature": torch.zeros(1, 8, 3072), "camera_R": torch.zeros(1, 8, 9)}
        fake_model.timebase.return_value = (feature, {
            "source_fps": 30.0, "effective_fps": 30.0, "fps_basis": "model",
            "frames": 8, "kept": 8, "note": "",
        })
        fake_model.sample.return_value = torch.zeros(1, 8, 491)
        events = []
        fake_model.activate.side_effect = lambda dev: events.append(("activate", str(dev)))
        with mock.patch.object(motion_nodes._support, "torch_device", return_value=torch.device("cuda:0")), \
             mock.patch.object(motion_nodes, "worker_enabled", return_value=True), \
             mock.patch.object(motion_nodes, "worker_offload",
                               side_effect=lambda scope=None: events.append(("offload", scope))) as off, \
             mock.patch.object(motion_nodes.vram, "require"):
            motion_nodes.FlowHMRMotionSampler.execute(fake_model, feature, 4, "euler", 1.0, 0)
        off.assert_called_once_with("perception")
        self.assertEqual(events[0], ("offload", "perception"))
        self.assertEqual(events[1], ("activate", "cuda:0"))


class Sam2AndSam3dOptTests(unittest.TestCase):
    def test_sam2_anchor_zero_skips_reverse_pass_and_guard_caches_masks(self):
        calls = []

        class _Pred:
            device = torch.device("cpu")
            def init_state(self, video_path, offload_video_to_cpu=False, offload_state_to_cpu=False):
                return {"path": video_path}
            def add_new_points_or_box(self, state, frame_idx, obj_id, box):
                pass
            def propagate_in_video(self, state, start_frame_idx, reverse=False):
                calls.append(reverse)
                order = range(start_frame_idx - 1, -1, -1) if reverse else range(start_frame_idx, 3)
                for fr in order:
                    m = torch.ones((1, 1, 16, 16), dtype=torch.float32)
                    yield fr, [1], [m]
            def reset_state(self, state):
                pass

        frames = [np.full((16, 16, 3), 120, dtype=np.uint8) for _ in range(3)]
        boxes = np.array([[1.0, 1.0, 10.0, 10.0]], dtype=np.float32)
        sam2_adapter.segment(_Pred(), frames, 0, boxes, precision="float32")
        self.assertEqual(calls, [False])
        calls.clear()
        sam2_adapter.segment(_Pred(), frames, 1, boxes, precision="float32")
        self.assertEqual(calls, [False, True])

        # Mask cache in guard_collisions: 3 people overlapping on 2 frames -> at most 3 unpacks/frame = 6 total
        seg = {
            "packed": np.ones((3, 2, (16 * 16 + 7) // 8), dtype=np.uint8),
            "mask_boxes": np.tile(np.array([0.0, 0.0, 8.0, 8.0], dtype=np.float32), (3, 2, 1)),
            "areas": np.full((3, 2), 64, dtype=np.int64),
            "width": 16, "height": 16,
        }
        orig_frame_mask = sam2_adapter.frame_mask
        with mock.patch.object(sam2_adapter, "frame_mask", side_effect=orig_frame_mask) as fm:
            sam2_adapter.guard_collisions(seg, min_iou=0.99, min_cover=0.99, consecutive=5)
        self.assertEqual(fm.call_count, 6)

    def test_sam3d_adaptive_ladders(self):
        self.assertEqual(sam3d_adapter._body_batches(torch.device("cpu"), 8), [2, 1])
        self.assertEqual(sam3d_adapter._hand_batches(torch.device("cpu"), 8), [1])
        with mock.patch.object(vram, "info", return_value={"free": 14 << 30}):
            self.assertEqual(sam3d_adapter._body_batches(torch.device("cuda"), 8), [4, 2, 1])
        with mock.patch.object(vram, "info", return_value={"free": 6 << 30}):
            self.assertEqual(sam3d_adapter._body_batches(torch.device("cuda"), 8), [2, 1])
        self.assertEqual(sam3d_adapter._hand_batches(torch.device("cuda"), 8), [2, 1])


if __name__ == "__main__":
    unittest.main()
