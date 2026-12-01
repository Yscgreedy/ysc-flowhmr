"""The budget: one answer about room, one ladder, and a refusal a user can act on.

ComfyUI already tracks VRAM, so none of this needs a card: vram.info and
vram.soft_empty_cache are replaced with numbers and the stage helpers are asked
what they do with them.  The 12 GiB case is the point of the lane - a stage that
asks first turns that into a sentence instead of a torch out-of-memory trace, and
one that can trade something walks a rung down instead of failing.

    python tests/test_vram_budget.py
"""

import contextlib
import importlib
import importlib.util
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

vram = importlib.import_module("ysc_flowhmr.flowhmr_core.vram")
sam3d_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.sam3d_adapter")
vggt_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.vggt_adapter")
loader = importlib.import_module("ysc_flowhmr.nodes.loading")
motion = importlib.import_module("ysc_flowhmr.nodes.motion")

GIB = 2 ** 30
ROOM = {"total": 8 * GIB, "torch_free": 6 * GIB, "torch": torch.__version__,
        "source": "comfy", "device": "cuda:0"}


def offering(free, after_drop=None):
    """A vram.info() that answers `free`, then `after_drop` once the cache is gone."""
    seen = {"calls": 0}

    def fake(device=None):
        seen["calls"] += 1
        now = free if seen["calls"] == 1 or after_drop is None else after_drop
        return {**ROOM, "free": now}

    return fake


class Space(unittest.TestCase):

    def setUp(self):
        self.drops = 0
        self._info, self._drop = vram.info, vram.soft_empty_cache
        vram.soft_empty_cache = self._count_drop

    def tearDown(self):
        vram.info, vram.soft_empty_cache = self._info, self._drop

    def _count_drop(self):
        self.drops += 1

    def test_reserve_answers_yes_without_touching_the_cache(self):
        vram.info = offering(8 * GIB)
        self.assertTrue(vram.reserve(3 * GIB))
        self.assertEqual(self.drops, 0)

    def test_reserve_drops_the_cache_once_and_asks_again(self):
        vram.info = offering(1 * GIB, after_drop=8 * GIB)
        self.assertTrue(vram.reserve(3 * GIB))
        self.assertEqual(self.drops, 1)

    def test_a_refusal_is_false_and_not_an_exception(self):
        vram.info = offering(1 * GIB)
        self.assertFalse(vram.reserve(12 * GIB))
        self.assertEqual(self.drops, 1, "one drop, not a loop of them")

    def test_nothing_to_reserve_fits_anywhere(self):
        vram.info = offering(0)
        self.assertTrue(vram.reserve(0))
        self.assertTrue(vram.reserve(-5))
        self.assertEqual(self.drops, 0)

    def test_require_names_the_number_the_device_and_the_way_out(self):
        vram.info = offering(1 * GIB)
        with self.assertRaises(vram.Budget) as caught:
            vram.require(12 * GIB, "the FlowHMR checkpoint")
        message = str(caught.exception)
        for part in ("12.00 GiB", "cuda:0", "FlowHMR Model Unload", "the FlowHMR checkpoint"):
            self.assertIn(part, message)

    def test_a_budget_refusal_is_not_a_runtime_error(self):
        # SAM 2.1 retries a pass on RuntimeError; a budget answer is not that retry.
        self.assertFalse(issubclass(vram.Budget, RuntimeError))


class Ladders(unittest.TestCase):

    def setUp(self):
        self._info, self._drop = vram.info, vram.soft_empty_cache
        vram.soft_empty_cache = lambda: None

    def tearDown(self):
        vram.info, vram.soft_empty_cache = self._info, self._drop

    def test_plan_walks_down_to_the_first_rung_that_fits(self):
        vram.info = offering(3 * GIB)
        need = {8: 6 * GIB, 4: 2 * GIB, 1: 1 * GIB}
        self.assertEqual(list(vram.plan((8, 4, 1), need.__getitem__)), [(8, False), (4, True)])

    def test_plan_without_an_estimate_is_not_an_admission(self):
        vram.info = offering(8 * GIB)
        self.assertEqual(list(vram.plan((4, 2), lambda level: None)), [(4, False), (2, False)])

    def test_climb_takes_the_roomiest_rung_that_fits(self):
        vram.info = offering(8 * GIB)
        tried = []

        def run(level):
            tried.append(level)
            return level

        self.assertEqual(vram.climb("test", (8, 4, 1), run, measure=lambda level: level * GIB),
                         (8, 8, []))
        self.assertEqual(tried, [8])

    def test_climb_does_not_try_a_rung_that_cannot_fit(self):
        vram.info = offering(2 * GIB)
        tried = []

        def run(level):
            tried.append(level)
            return level

        with contextlib.redirect_stdout(io.StringIO()):
            level, result, notes = vram.climb("test", (8, 4, 1), run,
                                              measure=lambda level: level * GIB)
        self.assertEqual((level, result, tried), (1, 1, [1]))
        self.assertEqual(len(notes), 2, "every rung it skipped is reported")

    def test_climb_steps_down_after_an_out_of_memory(self):
        vram.info = offering(8 * GIB)
        tried = []

        def run(level):
            tried.append(level)
            if level > 2:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return level

        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            level, result, notes = vram.climb("test batch", (8, 4, 2, 1), run)
        self.assertEqual((level, result, tried), (2, 2, [8, 4, 2]))
        self.assertEqual(notes, ["at 8: out of memory", "at 4: out of memory"])
        log = printed.getvalue()
        self.assertIn("[test batch] at 8: out of memory", log)
        self.assertIn("[test batch] at 4: out of memory", log)
        self.assertIn("ran", log.splitlines()[-1])

    def test_climb_refuses_in_words_when_no_rung_survives(self):
        vram.info = offering(8 * GIB)

        def run(level):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(vram.Budget) as caught:
                vram.climb("test batch", (8, 1), run)
        self.assertIn("(8, 1)", str(caught.exception))

    def test_a_cancel_is_not_a_budget_answer(self):
        vram.info = offering(8 * GIB)

        def run(level):
            raise RuntimeError("processing interrupted")

        with self.assertRaises(RuntimeError):
            vram.climb("test", (8, 4), run)


class Stages(unittest.TestCase):

    def setUp(self):
        self._info = vram.info
        vram.soft_empty_cache = lambda: None

    def tearDown(self):
        vram.info = self._info

    def test_motion_halves_a_batch_down_to_one(self):
        self.assertEqual(motion._halving(8), [8, 4, 2, 1])
        self.assertEqual(motion._halving(3), [3, 1])
        self.assertEqual(motion._halving(1), [1])
        self.assertEqual(motion._halving(0), [1])

    def test_sam3d_tries_two_frames_then_one(self):
        self.assertEqual(sam3d_adapter.BODY_BATCHES, (2, 1))

    def test_a_loader_asks_before_the_weights_are_mapped(self):
        with tempfile.NamedTemporaryFile(suffix=".ckpt") as handle:
            handle.write(b"x" * 4096)
            handle.flush()
            vram.info = offering(3000)
            loader._admit(handle.name, "bfloat16", torch.device("cuda"))       # 2048 bytes fit
            with self.assertRaises(vram.Budget):
                loader._admit(handle.name, "float32", torch.device("cuda"))   # 4096 do not

    def test_a_cpu_load_never_asks(self):
        vram.info = offering(0)
        # A path that does not exist: asking would stat it, and a CPU load never asks.
        loader._admit("/no/such/checkpoint.ckpt", "float32", torch.device("cpu"))


class Camera(unittest.TestCase):

    def setUp(self):
        self._info, self._drop = vram.info, vram.soft_empty_cache
        vram.info = offering(8 * GIB)
        vram.soft_empty_cache = lambda: None
        self.calls = []
        self.fail_first = True
        self._saved = {name: getattr(vggt_adapter, name)
                       for name in ("_import_vggt", "_preprocess_frames", "_predict_pose")}
        vggt_adapter._import_vggt = lambda source: (None, self._encode)
        # Skip the real .to(cuda) move so this runs on CPU-only builds too.
        vggt_adapter._preprocess_frames = lambda frames, resolution: types.SimpleNamespace(
            to=lambda device: frames)
        vggt_adapter._predict_pose = self._predict

    def tearDown(self):
        vram.info, vram.soft_empty_cache = self._info, self._drop
        for name, value in self._saved.items():
            setattr(vggt_adapter, name, value)

    def _encode(self, pose, size):
        """Identity cameras for however many samples the pass asked about."""
        count = int(pose.shape[0])
        extrinsic = torch.zeros(count, 3, 4)
        extrinsic[:, :3, :3] = torch.eye(3)
        return extrinsic, torch.eye(3).repeat(count, 1, 1)

    def _predict(self, camera_model, images):
        self.calls.append(int(images.shape[0]))
        if self.fail_first and len(self.calls) == 1:
            raise torch.cuda.OutOfMemoryError("injected: no room for the whole budget")
        return torch.zeros(int(images.shape[0]), 1, 9)

    def _camera(self):
        return types.SimpleNamespace(device=torch.device("cuda"),
                                     model=types.SimpleNamespace(cached_source="stub"))

    def test_a_camera_pass_out_of_memory_steps_down_one_budget(self):
        with contextlib.redirect_stdout(io.StringIO()):
            camera = vggt_adapter.estimate_camera(self._camera(), torch.zeros(96, 3, 32, 32), interval=1)
        self.assertEqual(len(self.calls), 2, "one attempt per rung, no more")
        self.assertEqual(camera["budget"], vggt_adapter.CAMERA_FRAME_BUDGETS[1])
        self.assertIn("fell back to 48 samples", vggt_adapter.camera_report(camera))
        self.assertEqual(int(camera["frames"]), 96)

    def test_the_first_budget_is_used_when_it_fits(self):
        self.fail_first = False
        camera = vggt_adapter.estimate_camera(self._camera(), torch.zeros(20, 3, 32, 32), interval=1)
        self.assertEqual(self.calls, [20])
        self.assertEqual(camera["budget"], vggt_adapter.CAMERA_FRAME_BUDGETS[0])
        self.assertIn("no fallback", vggt_adapter.camera_report(camera))


if __name__ == "__main__":
    unittest.main()
