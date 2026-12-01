"""The camera mask after the slerp, and what the conditioning does with it.

estimate_camera interpolates the frames between two samples, but the mask it
returned was the sample mask, so every frame that inherited a rotation was then
replaced by frame 0 in the conditioning - a staircase again, and the smooth track
was thrown away.  No weights, no GPU: the pass is fed poses and the frames are
whatever the stub preprocessing returns.

    python -m unittest tests.test_camera_fill
"""

import contextlib
import io
import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowhmr_core import vggt_adapter

import camera_stub


def _angle(one, other):
    """The rotation angle between two 3x3 rotations, in radians."""
    relative = one @ other.transpose(-1, -2)
    return float(torch.acos(((relative.diagonal().sum() - 1.0) * 0.5).clamp(-1.0, 1.0)))


class Estimate(unittest.TestCase):
    """A clip of eight frames where sample 3 fails the rotation check."""

    total = 8
    broken = (3,)

    def setUp(self):
        self.stub = camera_stub.Pass(self._encode, self._predict).start()

    def tearDown(self):
        self.stub.restore()

    @staticmethod
    def _predict(camera_model, images):
        return torch.zeros(int(images.shape[0]), 1, 9)

    def _encode(self, pose, size):
        """A uniform turn, with the failed samples scaled off the rotation group."""
        count = int(pose.shape[0])
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
        turn = torch.stack([camera_stub.about_y(index * math.pi / 18) for index in range(count)])
        turn[self.broken] *= 1.5
        extrinsic = torch.zeros(count, 3, 4)
        # _yup_rotation flips Y and Z on the way out, so undo that flip here.
        extrinsic[:, :3, :3] = turn @ flip
        return extrinsic, torch.eye(3).repeat(count, 1, 1)

    def _estimate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return vggt_adapter.estimate_camera(camera_stub.camera(),
                                               torch.zeros(self.total, 3, 8, 8))

    def test_the_frame_after_a_failed_sample_keeps_its_interpolated_rotation(self):
        camera = self._estimate()
        self.assertEqual(int(camera["frames"]), self.total)
        self.assertEqual(camera["frame_index"].tolist(), list(range(self.total)))
        self.assertFalse(bool(camera["raw_valid"][3]), "the sample mask records the failure")
        self.assertEqual(int((~camera["raw_valid"]).sum()), 1)
        self.assertTrue(bool(camera["valid"].all()), "the conditioning mask covers every frame")
        self.assertFalse(torch.allclose(camera["rotation"][3], camera["rotation"][0]))

    def test_the_track_stays_even_across_the_filled_frame(self):
        rotation = self._estimate()["rotation"]
        steps = [_angle(rotation[index], rotation[index + 1]) for index in range(self.total - 1)]
        self.assertAlmostEqual(steps[0], math.pi / 18, places=4)
        for step in steps[1:]:
            self.assertAlmostEqual(step, steps[0], places=4)

    def test_the_report_counts_the_frames_without_a_sample(self):
        camera = self._estimate()
        report = vggt_adapter.camera_report(camera)
        self.assertIn("1/8 frames carry no valid camera sample", report)
        self.assertIn("moving camera", report, "the filled track still turns")

    def test_a_static_clip_with_a_failed_sample_is_still_static(self):
        """The mask the conditioning reads covers the whole track, the fill included."""
        rotation = torch.eye(3).repeat(self.total, 1, 1)
        valid = torch.ones(self.total, dtype=torch.bool)
        self.assertTrue(vggt_adapter._is_static(rotation, valid))
        report = vggt_adapter.camera_report({"rotation": rotation, "valid": valid,
                                             "raw_valid": valid, "frames": self.total})
        self.assertIn("static camera", report)

    def test_a_track_no_sample_survived_reports_every_frame(self):
        """Nothing to interpolate from: identity rotations, and the mask says so."""
        self.broken = list(range(self.total))
        camera = self._estimate()
        self.assertFalse(bool(camera["valid"].any()), "no frame has a rotation of its own")
        self.assertEqual(int((~camera["raw_valid"]).sum()), self.total)
        self.assertTrue(torch.equal(camera["rotation"], torch.eye(3).repeat(self.total, 1, 1)))
        report = vggt_adapter.camera_report(camera)
        self.assertIn(f"{self.total}/{self.total} frames carry no valid camera sample", report)
        feature, said = vggt_adapter.camera_conditioning(camera)
        self.assertTrue(torch.allclose(feature, torch.eye(3).reshape(1, 9).repeat(self.total, 1)))
        self.assertIn(f"{self.total} without a sample of their own", said)


class Conditioning(unittest.TestCase):

    def setUp(self):
        self.rotation = torch.stack([camera_stub.about_y(index * math.pi / 18)
                                     for index in range(6)])

    def test_an_invalid_frame_repeats_its_nearest_neighbour(self):
        camera = {"rotation": self.rotation,
                  "valid": torch.tensor([True, True, False, True, False, True])}
        feature, report = vggt_adapter.camera_conditioning(camera)
        self.assertTrue(torch.allclose(feature[2], feature[1]))
        self.assertTrue(torch.allclose(feature[4], feature[3]))
        self.assertFalse(torch.allclose(feature[2], feature[0]))
        self.assertIn("2 without a sample of their own", report)

    def test_the_nearest_frame_is_used_and_the_first_only_when_none_is_valid(self):
        valid = torch.tensor([False, False, True, True, False])
        filled = vggt_adapter._fill_nearest(self.rotation[:5], valid)
        self.assertTrue(torch.equal(filled[0], self.rotation[2]))
        self.assertTrue(torch.equal(filled[1], self.rotation[2]))
        self.assertTrue(torch.equal(filled[2], self.rotation[2]))
        self.assertTrue(torch.equal(filled[4], self.rotation[3]))
        none = vggt_adapter._fill_nearest(self.rotation[:5], torch.zeros(5, dtype=torch.bool))
        self.assertTrue(torch.equal(none, self.rotation[0].expand(5, 3, 3)))


if __name__ == "__main__":
    unittest.main()