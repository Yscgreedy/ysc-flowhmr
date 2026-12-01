"""The camera pass reads its own samples: the clip in, the same frames out.

The worker wrote every frame of a clip at full resolution, and the child turned
that whole array into float32, while the pass attends over camera_picks() of them
at once.  Sampling before the write is only safe if a call handed those frames and
their clip positions lands on exactly the numbers a call handed the clip does.

    python tests/test_camera_frames.py
"""

import importlib
import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowhmr_core import vggt_adapter
from flowhmr_core.worker import jobs, runner


def _about_y(angle):
    """One rotation about Y, the axis a turn on the spot keeps."""
    cos, sin = math.cos(angle), math.sin(angle)
    return torch.tensor([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])


class Picks(unittest.TestCase):

    def test_the_stride_is_whichever_of_the_interval_and_the_budget_is_coarser(self):
        self.assertEqual(vggt_adapter.camera_picks(8, 1), list(range(8)))
        self.assertEqual(vggt_adapter.camera_picks(8, 4), [0, 4, 7])
        self.assertEqual(vggt_adapter.camera_picks(200, 1)[:3], [0, 4, 8])
        self.assertEqual(vggt_adapter.camera_picks(200, 1)[-1], 199, "the last frame is a sample")


class Estimate(unittest.TestCase):
    """A clip of 96 frames at interval 2, handed over whole and handed over sampled."""

    total = 96

    def setUp(self):
        self._saved = {name: getattr(vggt_adapter, name)
                       for name in ("_import_vggt", "_preprocess_frames", "_predict_pose")}
        self.dtypes = []

        def preprocess(frames, resolution):
            self.dtypes.append(frames.dtype)
            return frames.float()

        vggt_adapter._import_vggt = lambda source: (None, self._encode)
        vggt_adapter._preprocess_frames = preprocess
        vggt_adapter._predict_pose = self._predict

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(vggt_adapter, name, value)

    @staticmethod
    def _camera():
        return types.SimpleNamespace(device=torch.device("cpu"),
                                     model=types.SimpleNamespace(cached_source="stub"))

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
        turn = torch.stack([_about_y(float(angle)) for angle in pose[:, 0, 0].float()])
        extrinsic = torch.zeros(int(pose.shape[0]), 3, 4)
        # _yup_rotation flips Y and Z on the way out, so undo that flip here.
        extrinsic[:, :3, :3] = turn @ flip
        return extrinsic, torch.eye(3).repeat(int(pose.shape[0]), 1, 1)

    def test_a_sampled_pass_matches_one_handed_the_clip(self):
        clip = self._clip()
        whole = vggt_adapter.estimate_camera(self._camera(), clip, interval=2)
        picks = vggt_adapter.camera_picks(self.total, 2)
        sampled = vggt_adapter.estimate_camera(self._camera(), clip[picks], frame_index=picks)
        self.assertEqual(sampled["frame_index"].tolist(), whole["frame_index"].tolist())
        self.assertEqual(int(sampled["frames"]), self.total, "the slerp still fills the clip")
        self.assertTrue(torch.equal(sampled["rotation"], whole["rotation"]))
        self.assertTrue(torch.equal(sampled["intrinsic"], whole["intrinsic"]))
        self.assertTrue(torch.equal(sampled["valid"], whole["valid"]))
        self.assertEqual(sampled["quality"], whole["quality"])
        self.assertEqual(sampled["budget"], whole["budget"])
        self.assertEqual(self.dtypes, [torch.uint8, torch.uint8], "pixels reach it already quantised")

    def test_a_frame_index_that_does_not_match_the_frames_is_refused(self):
        with self.assertRaises(ValueError):
            vggt_adapter.estimate_camera(self._camera(), self._clip()[:4], frame_index=[0, 2, 4])


class Job(unittest.TestCase):

    def test_the_job_carries_the_sampled_frames_and_where_they_sat(self):
        frames = [np.full((8, 8, 3), index, np.uint8) for index in range(96)]
        with jobs.vggt(frames, "src", "ckpt", "cpu", interval=2) as job:
            arrays = np.load(job["inputs"]["path"])
            picks = vggt_adapter.camera_picks(96, 2)
            self.assertEqual(arrays["frames"].shape, (len(picks), 8, 8, 3))
            self.assertEqual(arrays["frame_index"].tolist(), picks)
            self.assertEqual(int(arrays["frames"][1, 0, 0, 0]), picks[1])

    def test_the_stage_hands_the_pass_those_frames_uninflated(self):
        frames = [np.full((8, 8, 3), index, np.uint8) for index in range(96)]
        seen = {}

        def estimate(model, images, image_resolution=None, frame_index=None):
            seen["frames"], seen["index"] = images, list(frame_index)
            count = int(images.shape[0])
            rotation = torch.eye(3).repeat(count, 1, 1)
            return {"rotation": rotation, "intrinsic": torch.eye(3), "sampled": rotation,
                    "frame_index": torch.tensor(frame_index),
                    "valid": torch.ones(count, dtype=torch.bool), "quality": "ok",
                    "frames": 96, "budget": 64, "resolution": (8, 8)}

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
        self.assertEqual(seen["frames"].dtype, torch.uint8, "no float32 copy of the clip")
        self.assertEqual(tuple(seen["frames"].shape), (len(picks), 3, 8, 8))
        self.assertEqual(result["camera"]["frames"], 96)


if __name__ == "__main__":
    unittest.main()
