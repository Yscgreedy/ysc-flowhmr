"""The camera pass reads its own samples: the clip in, the same frames out.

The worker writes only the frames the pass samples, and a sampled pass runs at the
one budget its frames were picked for, so a clip that does not fit goes back to the
caller.  That is only worth anything if the sampled call lands on exactly the same
numbers as one handed the whole clip.

    python tests/test_camera_frames.py
"""

import importlib
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowhmr_core import vram, vggt_adapter
from flowhmr_core.worker import jobs, payload, runner

import camera_stub


def old_picks(total, interval, budget):
    """The rung the pass walked by itself before the sampling moved out of it."""
    stride = max(int(interval), math.ceil(total / budget))
    picks = list(range(0, total, stride))
    if picks[-1] != total - 1:
        picks.append(total - 1)
    return picks


class Picks(unittest.TestCase):

    def test_the_stride_is_whichever_of_the_interval_and_the_budget_is_coarser(self):
        self.assertEqual(vggt_adapter.camera_picks(8, 1), list(range(8)))
        self.assertEqual(vggt_adapter.camera_picks(8, 4), [0, 4, 7])
        self.assertEqual(vggt_adapter.camera_picks(200, 1)[:3], [0, 4, 8])
        self.assertEqual(vggt_adapter.camera_picks(200, 1)[-1], 199, "the last frame is a sample")

    def test_the_ladder_steps_down_only_on_a_card(self):
        self.assertEqual(vggt_adapter.camera_budgets("cuda"), vggt_adapter.CAMERA_FRAME_BUDGETS)
        self.assertEqual(vggt_adapter.camera_budgets(torch.device("cpu")), (64,))


class Estimate(unittest.TestCase):
    """A clip of 96 frames at interval 2, handed over whole and handed over sampled."""

    total = 96

    def setUp(self):
        self.stub = camera_stub.Pass(self._encode, self._predict).start()

    def tearDown(self):
        self.stub.restore()

    @staticmethod
    def _clip():
        """One constant pixel value per frame, so a swapped frame changes the pose."""
        clip = torch.zeros(96, 3, 8, 8, dtype=torch.uint8)
        for index in range(96):
            clip[index] = (index * 7) % 251
        return clip

    @staticmethod
    def _predict(camera_model, images):
        """One pose per sample, carrying that sample's own pixels."""
        return images.reshape(int(images.shape[0]), -1).mean(1).reshape(-1, 1, 1)

    @staticmethod
    def _encode(pose, size):
        """A turn whose angle is the pose value, so a frame's identity survives."""
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
        turn = torch.stack([camera_stub.about_y(float(angle)) for angle in pose[:, 0, 0].float()])
        extrinsic = torch.zeros(int(pose.shape[0]), 3, 4)
        # _yup_rotation flips Y and Z on the way out, so undo that flip here.
        extrinsic[:, :3, :3] = turn @ flip
        return extrinsic, torch.eye(3).repeat(int(pose.shape[0]), 1, 1)

    def test_a_sampled_pass_matches_one_handed_the_clip(self):
        clip = self._clip()
        whole = vggt_adapter.estimate_camera(camera_stub.camera(), clip, interval=2)
        picks = vggt_adapter.camera_picks(self.total, 2)
        sampled = vggt_adapter.estimate_camera(camera_stub.camera(), clip[picks], sampled_frames=picks,
                                               total=self.total,
                                               budget=vggt_adapter.MAX_CAMERA_FRAMES)
        self.assertEqual(sampled["frame_index"].tolist(), whole["frame_index"].tolist())
        self.assertEqual(int(sampled["frames"]), self.total, "the slerp still fills the clip")
        self.assertTrue(torch.equal(sampled["rotation"], whole["rotation"]))
        self.assertTrue(torch.equal(sampled["intrinsic"], whole["intrinsic"]))
        self.assertTrue(torch.equal(sampled["valid"], whole["valid"]))
        self.assertEqual(sampled["quality"], whole["quality"])
        self.assertEqual(sampled["budget"], whole["budget"])
        self.assertEqual(self.stub.dtypes, [torch.uint8, torch.uint8], "pixels reach it already quantised")

    def test_a_sampled_pass_does_not_thin_its_frames_again(self):
        """The one rung it was given is the one it runs: a thinner pass is the caller's job."""
        clip = self._clip()
        picks = vggt_adapter.camera_picks(self.total, 2, 16)
        camera = vggt_adapter.estimate_camera(camera_stub.camera(), clip[picks], sampled_frames=picks,
                                              total=self.total, budget=16)
        self.assertEqual(camera["frame_index"].tolist(), picks)
        self.assertEqual(camera["budget"], 16)

    def test_a_sampled_pass_needs_the_clip_length_and_its_budget(self):
        picks = [0, 2]
        for missing in ({"sampled_frames": picks},
                        {"sampled_frames": picks, "total": self.total}):
            with self.assertRaises(ValueError):
                vggt_adapter.estimate_camera(camera_stub.camera(), self._clip()[:2], **missing)

    def test_samples_outside_the_clip_are_refused(self):
        with self.assertRaises(ValueError):
            vggt_adapter.estimate_camera(camera_stub.camera(), self._clip()[:2], sampled_frames=[0, 96],
                                         total=self.total, budget=64)
        with self.assertRaises(ValueError):
            vggt_adapter.estimate_camera(camera_stub.camera(), self._clip()[:2], sampled_frames=[-1, 3],
                                         total=self.total, budget=64)

    def test_samples_that_do_not_match_the_frames_are_refused(self):
        with self.assertRaises(ValueError):
            vggt_adapter.estimate_camera(camera_stub.camera(), self._clip()[:4], sampled_frames=[0, 2, 4],
                                         total=self.total, budget=64)


class Job(unittest.TestCase):

    @staticmethod
    def _frames(count):
        return [np.full((8, 8, 3), index, np.uint8) for index in range(count)]

    def test_each_rung_writes_the_frames_the_pass_itself_would_have_picked(self):
        frames = self._frames(200)
        for budget in vggt_adapter.CAMERA_FRAME_BUDGETS:
            with jobs.vggt(frames, "src", "ckpt", "cpu", interval=1, budget=budget) as job:
                arrays = payload.read_inputs(job["inputs"])
                picks = arrays["frame_index"].tolist()
            self.assertEqual(picks, old_picks(200, 1, budget), f"budget {budget}")
            self.assertLessEqual(len(picks), budget + 1, "no rung reads more than its budget")
            self.assertEqual(job["total"], 200)
            self.assertEqual(job["budget"], budget)

    def test_the_stage_hands_the_pass_those_frames_uninflated(self):
        frames = self._frames(96)
        seen = {}

        def estimate(model, images, image_resolution=None, sampled_frames=None, total=None,
                     budget=None):
            seen.update(frames=images, index=list(sampled_frames), total=total, budget=budget)
            count = int(images.shape[0])
            rotation = torch.eye(3).repeat(count, 1, 1)
            return {"rotation": rotation, "intrinsic": torch.eye(3), "sampled": rotation,
                    "frame_index": torch.tensor(sampled_frames),
                    "valid": torch.ones(count, dtype=torch.bool), "raw_valid": torch.ones(count, dtype=torch.bool),
                    "quality": "ok", "frames": int(total), "budget": budget, "resolution": (8, 8)}

        # Imported here, not at module scope: importing the stages registers them
        # in runner.STAGES, and test_worker_protocol needs that dict empty.
        stages = importlib.import_module("flowhmr_core.worker.stages")
        self.addCleanup(runner.STAGES.pop, runner.SAM3D_TOKENS, None)
        self.addCleanup(runner.STAGES.pop, runner.VGGT_CAMERA, None)
        picks = vggt_adapter.camera_picks(96, 2)
        with jobs.vggt(frames, "src", "ckpt", "cpu", interval=2) as job:
            with mock.patch.object(stages, "_vggt",
                                   lambda spec: (object(), {"loaded": False, "seconds": 0.0})), \
                    mock.patch.object(stages.vggt_adapter, "estimate_camera", estimate):
                result = stages.vggt_camera(job, lambda *args, **kwargs: None, runner.CancelFlag())
        self.assertEqual(seen["index"], picks)
        self.assertEqual(seen["total"], 96)
        self.assertEqual(seen["budget"], vggt_adapter.MAX_CAMERA_FRAMES)
        self.assertEqual(seen["frames"].dtype, torch.uint8, "no float32 copy of the clip")
        self.assertEqual(tuple(seen["frames"].shape), (len(picks), 3, 8, 8))
        self.assertTrue(result["fits"])
        self.assertEqual(result["camera"]["frames"], 96)

    def test_a_pass_that_does_not_fit_answers_instead_of_failing(self):
        def over_budget(*args, **kwargs):
            raise vram.Budget("injected: no room for these samples")

        stages = importlib.import_module("flowhmr_core.worker.stages")
        self.addCleanup(runner.STAGES.pop, runner.VGGT_CAMERA, None)
        with jobs.vggt(self._frames(96), "src", "ckpt", "cpu", interval=2, budget=48) as job:
            with mock.patch.object(stages, "_vggt",
                                   lambda spec: (object(), {"loaded": False, "seconds": 0.0})), \
                    mock.patch.object(stages.vggt_adapter, "estimate_camera", over_budget):
                result = stages.vggt_camera(job, lambda *args, **kwargs: None, runner.CancelFlag())
        self.assertEqual(result, {"fits": False, "budget": 48})


if __name__ == "__main__":
    unittest.main()
