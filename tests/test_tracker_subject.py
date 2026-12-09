"""Subject selection by frame position, and a box path one bad frame cannot jump.

"longest" hands the clip to whoever was visible most, which on a wide frame is
the dancer at the edge rather than the person standing in the middle.  These
cases pin center_tallest to the centered standing subject, keep "longest"
unchanged, and check that the optional smoothing suppresses a one-frame
detection jump without lagging a clean path.  Synthetic boxes only: no
detections, no weights, no GPU.

    python tests/test_tracker_subject.py
"""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)

tracker = importlib.import_module("ysc_flowhmr.flowhmr_core.tracker")

FRAMES = 70
FRAME_WIDTH = 1420.0


def _box(center_x, height, width=300.0):
    return [center_x - width * 0.5, 200.0, center_x + width * 0.5, 200.0 + height]


def _track(track_id, boxes):
    entries = [None if box is None else torch.tensor(box, dtype=torch.float32) for box in boxes]
    latest = next(entry for entry in reversed(entries) if entry is not None)
    return tracker.Track(track_id, latest.clone(), 0.9, boxes=entries, scores=[0.9] * len(entries))


def _subjects():
    """A centered standing subject seen 66/70 frames and an edge dancer seen 70/70."""
    centered = _track(0, [_box(720.0, 760.0)] * 66 + [None] * 4)
    dancer = _track(1, [_box(155.0, 656.0, width=250.0)] * FRAMES)
    return [centered, dancer]


class CenterTallestTest(unittest.TestCase):
    def test_centered_standing_subject_beats_the_edge_dancer(self):
        boxes, track_id, report = tracker.pick(
            _subjects(), FRAMES, "center_tallest", frame_width=FRAME_WIDTH)
        self.assertEqual(track_id, 0)
        self.assertEqual(tuple(boxes.shape), (FRAMES, 4))
        self.assertEqual(set(report), {"track_id", "seen", "frames", "active_span", "tracks", "all"})
        self.assertEqual(report["seen"], 66)
        self.assertEqual(report["frames"], FRAMES)
        self.assertEqual(report["active_span"], [0, 66])
        self.assertEqual(report["all"], [(0, 66), (1, FRAMES)])

    def test_center_tallest_works_without_a_frame_width(self):
        # No width supplied: the estimate comes from the furthest right edge, so
        # the centered subject still wins by height.
        _, track_id, _ = tracker.pick(_subjects(), FRAMES, "center_tallest")
        self.assertEqual(track_id, 0)

    def test_longest_still_picks_the_most_seen_track(self):
        boxes, track_id, report = tracker.pick(_subjects(), FRAMES)
        self.assertEqual(track_id, 1)
        self.assertEqual(report["seen"], FRAMES)
        self.assertTrue(torch.equal(boxes[0], boxes[-1]))


class SmoothBoxesTest(unittest.TestCase):
    def test_single_frame_jump_goes_and_a_clean_ramp_stays(self):
        steps = torch.arange(24, dtype=torch.float32)
        clean = torch.stack([
            100.0 + 2.0 * steps,
            torch.full_like(steps, 200.0),
            400.0 + 2.0 * steps,
            torch.full_like(steps, 900.0),
        ], dim=1)
        stable = tracker.smooth_boxes(clean)
        # Interior frames of a linear ramp are untouched; only the clip ends move.
        self.assertLess(float((stable - clean).abs().max()), 3.0)

        spiked = clean.clone()
        spiked[11, 0] += 120.0
        spiked[11, 2] += 120.0
        smoothed = tracker.smooth_boxes(spiked)
        self.assertLess(float((smoothed - clean).abs().max()), 5.0)
        jump = float((smoothed[1:, 0] - smoothed[:-1, 0]).abs().max())
        self.assertLess(jump, 10.0)

    def test_kernel_below_three_returns_the_same_boxes(self):
        boxes = torch.tensor([[0.0, 0.0, 10.0, 20.0], [50.0, 0.0, 60.0, 20.0], [1.0, 0.0, 11.0, 20.0]])
        self.assertTrue(torch.equal(tracker.smooth_boxes(boxes, kernel=1), boxes))
        self.assertFalse(tracker.smooth_boxes(boxes, kernel=1) is boxes)


class PickSmoothingTest(unittest.TestCase):
    def test_smooth_kernel_zero_returns_the_raw_path_bit_for_bit(self):
        entries = [[10.0 + 5.0 * index, 20.0, 110.0 + 5.0 * index, 220.0]
                   if index not in (4, 5) else None for index in range(12)]
        tracks = [_track(7, entries)]
        raw, track_id, _ = tracker.pick(tracks, 12)
        zero, zero_id, _ = tracker.pick(tracks, 12, smooth_kernel=0)
        self.assertEqual(track_id, 7)
        self.assertEqual(zero_id, 7)
        self.assertTrue(torch.equal(raw, zero))
        self.assertTrue(torch.equal(raw, tracker.paths(tracks, 12)[0]))
        smoothed, _, _ = tracker.pick(tracks, 12, smooth_kernel=3)
        self.assertTrue(torch.equal(smoothed, tracker.smooth_boxes(raw, kernel=3)))


if __name__ == "__main__":
    unittest.main()
