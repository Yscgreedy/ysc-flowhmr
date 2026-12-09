"""Static-shot check: hard cuts and dancing side performers.

The verdict used to come from p95 of the drift and one person box.  A cut is a
single frame, so a p95 over the clip never sees it (s3_pose goes full shot to
waist-up at f=53 and 1.4% of the clip moves), and in a group dance the sampled
background is full of performers' corners, so the floor they cover reads as
camera motion.  Everything here is synthetic: no weights, no GPU.
"""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import comfy_stub
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

static_check = importlib.import_module("ysc_flowhmr.flowhmr_core.static_check")

HEIGHT, WIDTH = 240, 360


def texture(height, width, seed, cell=1, amplitude=128.0):
    """A still: random blobs ``cell`` pixels across, mid grey +/- ``amplitude``.

    ``cell=1`` is pixel noise - corner rich, and nothing survives a cut to
    another seed, so a shot change is unmistakable.  A fine, low contrast field
    (``cell=3, amplitude=20``) keeps the frame mean inside the cut threshold
    while a 20 px pan stays trackable on both sides of the frame.
    """
    rng = np.random.default_rng(seed)
    field = rng.random((height // cell + 2, width // cell + 2)).astype(np.float32)
    field = cv2.resize(field, (width + 2 * cell, height + 2 * cell), interpolation=cv2.INTER_CUBIC)
    field = field[:height, :width]
    field = (field - field.min()) / max(float(field.max() - field.min()), 1e-6)
    gray = np.clip(128.0 + (field - 0.5) * 2.0 * amplitude, 0, 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


class StaticShot(unittest.TestCase):
    """A shot that stands still, one that cuts, one that pans, one with dancers."""

    def test_static_textured_background_reports_static(self):
        frames = np.stack([texture(HEIGHT, WIDTH, 11)] * 10)
        shift = static_check.background_shift(frames)
        self.assertEqual(shift["status"], "ok")
        self.assertTrue(shift["is_static"])
        self.assertFalse(shift["has_cut"])
        self.assertEqual(shift["cut_frames"], [])
        self.assertLess(shift["p95_px"], 0.5)

    def test_single_frame_hard_cut_is_detected_and_marks_non_static(self):
        full_shot = texture(HEIGHT, WIDTH, 21)
        close_up = texture(HEIGHT, WIDTH, 22)
        frames = np.stack([full_shot] * 20 + [close_up] * 10)
        shift = static_check.background_shift(frames)
        self.assertEqual(shift["status"], "ok")
        self.assertTrue(shift["has_cut"])
        self.assertEqual(shift["cut_frames"], [20])
        self.assertFalse(shift["is_static"])
        self.assertGreaterEqual(shift["max_frame_diff"], static_check.CUT_DIFF_THRESHOLD)
        # The jump itself must not land in the drift statistics.
        self.assertLess(shift["p95_px"], 0.5)

    def test_detections_masks_out_multiple_moving_people(self):
        background = texture(HEIGHT, WIDTH, 41, cell=8, amplitude=25.0)
        left = texture(96, 96, 51)
        right = texture(96, 96, 52)
        actor = [148.0, 96.0, 212.0, 240.0]
        # Two side performers swaying 12 px either way: they cover the floor the
        # background is sampled from.
        offsets = [0, 6, 12, 6, 0, -6, -12, -6, 0, 6]
        frames, detections = [], []
        for dx in offsets:
            frame = background.copy()
            frame[72:168, 20 + dx:116 + dx] = left
            frame[72:168, 240 + dx:336 + dx] = right
            frames.append(frame)
            detections.append({"boxes": np.array(
                [actor,
                 [20.0 + dx, 72.0, 116.0 + dx, 168.0],
                 [240.0 + dx, 72.0, 336.0 + dx, 168.0]], dtype=np.float32)})
        frames = np.stack(frames)

        subject_only = static_check.background_shift(frames, box=np.array(actor, dtype=np.float32))
        self.assertFalse(subject_only["is_static"])
        self.assertGreater(subject_only["p95_px"], 3.0)

        all_bodies = static_check.background_shift(frames, detections=detections)
        self.assertEqual(all_bodies["status"], "ok")
        self.assertTrue(all_bodies["is_static"])
        self.assertFalse(all_bodies["has_cut"])
        self.assertLess(all_bodies["median_px"], 0.5)

    def test_moving_camera_without_cut_is_detected(self):
        stride = 20
        still = texture(HEIGHT, WIDTH + stride * 9, 31, cell=3, amplitude=20.0)
        frames = np.stack([still[:, stride * index:stride * index + WIDTH] for index in range(10)])
        shift = static_check.background_shift(frames)
        self.assertEqual(shift["status"], "ok")
        self.assertFalse(shift["has_cut"])
        self.assertEqual(shift["cut_frames"], [])
        self.assertFalse(shift["is_static"])
        self.assertGreater(shift["p95_px"], 15.0)


class CutReport(unittest.TestCase):
    """The node has to say where it cuts: a fixed-camera user reads only the text."""

    def test_the_report_names_the_cut_frames(self):
        import torch

        perception = importlib.import_module("ysc_flowhmr.nodes.perception")
        full_shot = texture(HEIGHT, WIDTH, 61)
        close_up = texture(HEIGHT, WIDTH, 62)
        image = np.stack([full_shot] * 4 + [close_up] * 4) / 255.0
        is_static, _, report, first_cut = perception.FlowHMRStaticCameraCheck.execute(
            torch.from_numpy(image).float()).args
        self.assertFalse(is_static)
        self.assertEqual(first_cut, 4)
        self.assertIn("scene cut at frames [4]", report)


if __name__ == "__main__":
    unittest.main()
