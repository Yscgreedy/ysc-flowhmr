"""What SAM 2.1 is prompted with: a tracked subject's boxes, or the all-person detections.

Person Tracker hands this node a per-frame box track for the one subject a shot
is about.  Wiring that track has to prompt SAM 2.1 with that single box at the
anchor frame instead of re-picking people left to right, which in a 7-11 dancer
scene segments whoever the sort landed on and pays for every person it does not
need.  The detections path is the historical behaviour and stays as it was; one
of the two is required.

Every predictor here is stubbed: the adapter call is patched out, so these
checks measure the prompt the node builds and nothing else.  No weights, no GPU.

    python tests/test_sam2_boxes_prompt.py            # what discover runs
"""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

sam2_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.sam2_adapter")
segmentation = importlib.import_module("ysc_flowhmr.nodes.segmentation")

FRAMES, HEIGHT, WIDTH = 6, 64, 96


def clip():
    """The IMAGE tensor the node reads its frame count and size from."""
    return torch.zeros(FRAMES, HEIGHT, WIDTH, 3, dtype=torch.float32)


class StubSAM2:
    """A loaded predictor with the weights taken out: the adapter call is patched."""

    device = torch.device("cpu")

    def __init__(self):
        self.moves = []

    def to(self, device):
        self.moves.append(device)
        return self


def fake_segments(anchor, people, frames=FRAMES, height=HEIGHT, width=WIDTH):
    """What segment_with_fallback returns, in the shape the node and its report read."""
    return {"packed": np.zeros((people, frames, (width * height + 7) // 8), dtype=np.uint8),
            "mask_boxes": np.full((people, frames, 4), np.nan, dtype=np.float32),
            "areas": np.full((people, frames), 400, dtype=np.int64),
            "width": width, "height": height, "anchor": anchor, "frames": frames,
            "precision": "bfloat16", "frame_source": "png", "frame_bytes": 0}


def guard(frames=FRAMES):
    return {"frames": frames, "worst_iou": 0.0, "worst_cover": 0.0}


def body_segments(frame_count=8, height=HEIGHT, width=WIDTH,
                  box=(30.0, 6.0, 46.0, 58.0)):
    """One person's rectangular body per frame, bit-packed the way the adapter returns it."""
    left, top, right, bottom = [int(round(value)) for value in box]
    packed = np.zeros((1, frame_count, (width * height + 7) // 8), dtype=np.uint8)
    mask_boxes = np.full((1, frame_count, 4), np.nan, dtype=np.float32)
    areas = np.zeros((1, frame_count), dtype=np.int64)
    for frame in range(frame_count):
        mask = np.zeros((height, width), dtype=bool)
        mask[top:bottom, left:right] = True
        packed[0, frame] = np.packbits(mask.reshape(-1))
        mask_boxes[0, frame] = [left, top, right, bottom]
        areas[0, frame] = int(mask.sum())
    return {"packed": packed, "mask_boxes": mask_boxes, "areas": areas,
            "width": width, "height": height, "anchor": 0, "frames": frame_count,
            "precision": "float32", "frame_source": "png", "frame_bytes": 0}


class BoxesPromptTest(unittest.TestCase):
    """A wired box track is the whole prompt."""

    def _run(self, anchor_frame, tracks, segments):
        sam2 = StubSAM2()
        with (mock.patch.object(segmentation, "_load_sam2", return_value=sam2),
              mock.patch.object(sam2_adapter, "segment_with_fallback", return_value=segments) as segment,
              mock.patch.object(sam2_adapter, "guard_collisions", return_value=guard())):
            result = segmentation.FlowHMRSAM2Segment.execute(
                clip(), "sam2.1_hiera_small.pt", "auto", anchor_frame=anchor_frame, people=0,
                precision="bfloat16", boxes=torch.from_numpy(np.asarray(tracks, dtype=np.float32)))
        return result.args, segment.call_args.args

    def test_a_tracked_box_is_the_only_prompt(self):
        tracks = np.asarray([[8.0, 10.0, 28.0, 60.0],
                             [10.0, 10.0, 30.0, 60.0]], dtype=np.float32)
        (segments, report, mask), (predictor, frames, anchor, prompts, precision) = \
            self._run(-1, tracks, fake_segments(0, 1))
        self.assertEqual(tuple(mask.shape), (FRAMES, HEIGHT, WIDTH))
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(anchor, 0, "-1 starts the propagation on the opening frame")
        self.assertEqual(len(frames), FRAMES)
        self.assertEqual(precision, "bfloat16")
        self.assertEqual(tuple(prompts.shape), (1, 4))
        self.assertEqual(prompts.tolist(), [[8.0, 10.0, 28.0, 60.0]])
        self.assertIn("people 1", report)
        self.assertTrue(np.array_equal(segments["detection_boxes"], prompts))

    def test_an_explicit_anchor_frame_takes_that_row_of_the_track(self):
        tracks = np.asarray([[0.0 + frame, 10.0, 18.0 + frame, 60.0] for frame in range(FRAMES)],
                            dtype=np.float32)
        (segments, report, _mask), (_predictor, _frames, anchor, prompts, _precision) = \
            self._run(3, tracks, fake_segments(3, 1))
        self.assertEqual(anchor, 3)
        self.assertEqual(prompts.tolist(), [[3.0, 10.0, 21.0, 60.0]])
        self.assertEqual(prompts.dtype, np.float32)
        self.assertTrue(np.array_equal(segments["detection_boxes"], prompts))
        self.assertIn("anchor 3", report)

    def test_a_box_track_may_be_one_box(self):
        (segments, _report, _mask), (_predictor, _frames, anchor, prompts, _precision) = \
            self._run(-1, [[8.0, 10.0, 28.0, 60.0]], fake_segments(0, 1))
        self.assertEqual(anchor, 0)
        self.assertEqual(prompts.tolist(), [[8.0, 10.0, 28.0, 60.0]])


class DetectionsPromptTest(unittest.TestCase):
    """Without a box track the historical all-person prompt is unchanged."""

    def test_detections_still_prompt_every_person_left_to_right(self):
        boxes = torch.tensor([[60.0, 10.0, 84.0, 62.0],
                              [12.0, 8.0, 36.0, 60.0],
                              [36.0, 10.0, 60.0, 62.0]])
        detections = [{"boxes": boxes} for _ in range(FRAMES)]
        with (mock.patch.object(segmentation, "_load_sam2", return_value=StubSAM2()),
              mock.patch.object(sam2_adapter, "segment_with_fallback",
                                return_value=fake_segments(0, 3)) as segment,
              mock.patch.object(sam2_adapter, "guard_collisions", return_value=guard())):
            segments, report, _mask = segmentation.FlowHMRSAM2Segment.execute(
                clip(), "sam2.1_hiera_small.pt", "auto", detections=detections, anchor_frame=-1,
                people=0, precision="bfloat16").args
        _predictor, _frames, anchor, prompts, _precision = segment.call_args.args
        self.assertEqual(anchor, 0)
        self.assertEqual(tuple(prompts.shape), (3, 4))
        self.assertEqual(prompts[:, 0].tolist(), [12.0, 36.0, 60.0],
                         "prompts are sorted by their left edge")
        self.assertTrue(np.array_equal(segments["detection_boxes"], boxes.numpy()),
                        "the raw anchor-frame detections are kept for body boxes")
        self.assertIn("people 3", report)

    def test_detections_are_ignored_when_a_box_track_is_wired(self):
        boxes = torch.tensor([[60.0, 10.0, 84.0, 62.0], [12.0, 8.0, 36.0, 60.0]])
        detections = [{"boxes": boxes} for _ in range(FRAMES)]
        with (mock.patch.object(segmentation, "_load_sam2", return_value=StubSAM2()),
              mock.patch.object(sam2_adapter, "segment_with_fallback",
                                return_value=fake_segments(0, 1)) as segment,
              mock.patch.object(sam2_adapter, "guard_collisions", return_value=guard())):
            segmentation.FlowHMRSAM2Segment.execute(
                clip(), "sam2.1_hiera_small.pt", "auto", detections=detections, anchor_frame=-1,
                people=0, precision="bfloat16", boxes=torch.tensor([[8.0, 10.0, 28.0, 60.0]]))
        prompts = segment.call_args.args[3]
        self.assertEqual(prompts.tolist(), [[8.0, 10.0, 28.0, 60.0]])


class MissingPromptTest(unittest.TestCase):

    def test_one_of_the_two_prompt_inputs_is_required(self):
        with self.assertRaisesRegex(ValueError, "needs either boxes .* or detections"):
            segmentation.FlowHMRSAM2Segment.execute(
                clip(), "sam2.1_hiera_small.pt", "auto", anchor_frame=-1, people=0, precision="bfloat16")


class BodyBoxesOnTheTrackedSubjectTest(unittest.TestCase):

    def test_a_single_person_segments_hands_back_boxes_a_report_and_the_mask(self):
        segments = body_segments()
        boxes, report, mask = segmentation.FlowHMRMaskBodyBoxes.execute(segments, 0).args
        self.assertEqual(tuple(boxes.shape), (8, 4))
        self.assertEqual(tuple(mask.shape), (8, HEIGHT, WIDTH))
        self.assertTrue(torch.isfinite(boxes).all())
        self.assertIn("anchor 0", report)


if __name__ == "__main__":
    unittest.main()
