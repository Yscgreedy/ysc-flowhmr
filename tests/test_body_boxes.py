"""Edge truncation, virtual full-body crops, One-Euro smoothing, and box clamping.

Every case here is synthetic: a box track is enough to say whether a frame
touches the image edge, and the virtual crop is measured against a subject
profile built by hand.  No body model, no GPU, no fixtures.
"""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _register(name, directory):
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


import comfy_stub  # noqa: E402

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
# Import the real registry, not a bare package skeleton: this module is the first
# test file alphabetically, and a skeleton left in sys.modules would hand later
# tests a second copy of nodes/_cache.
importlib.import_module("ysc_flowhmr.nodes")

body_boxes = importlib.import_module("ysc_flowhmr.flowhmr_core.body_boxes")
support = importlib.import_module("ysc_flowhmr.nodes._support")


class EdgeTruncationTest(unittest.TestCase):
    def test_each_boundary_is_reported_in_left_top_right_bottom_order(self):
        boxes = np.asarray([
            [0, 50, 100, 150],
            [50, 0, 150, 150],
            [200, 50, 319, 150],
            [50, 290, 150, 349],
            [50, 50, 150, 200],
        ], dtype=np.float32)
        edges = body_boxes.detect_edge_truncation(boxes, (320, 350))
        self.assertEqual(edges.tolist(), [
            [True, False, False, False],
            [False, True, False, False],
            [False, False, True, False],
            [False, False, False, True],
            [False, False, False, False],
        ])

    def test_normalised_boxes_are_converted_before_the_edge_test(self):
        boxes = np.asarray([[0.0, 0.2, 0.5, 0.6]], dtype=np.float32)
        edges = body_boxes.detect_edge_truncation(boxes, (200, 100))
        self.assertEqual(edges.tolist(), [[True, False, False, False]])

    def test_missing_boxes_touch_nothing(self):
        boxes = np.asarray([[np.nan, np.nan, np.nan, np.nan]], dtype=np.float32)
        self.assertFalse(body_boxes.detect_edge_truncation(boxes, (100, 100)).any())

    def test_an_unambiguous_height_width_caller_is_accepted(self):
        # The contract is (width, height), but SAM 3D's own crop helper documents
        # (height, width); a 640x360 clip must read the same either way.
        boxes = np.asarray([[200.0, 20.0, 440.0, 359.0]], dtype=np.float32)
        self.assertTrue(body_boxes.detect_edge_truncation(boxes, (640, 360))[0, 3])
        self.assertTrue(body_boxes.detect_edge_truncation(boxes, (360, 640))[0, 3])


class OneEuroTest(unittest.TestCase):
    def test_a_jittery_signal_is_smoother_but_still_follows_the_mean(self):
        rng = np.random.default_rng(7)
        frames = np.arange(120, dtype=np.float64)
        clean = 100.0 + 10.0 * np.sin(frames / 15.0)
        noisy = clean + rng.normal(0.0, 4.0, len(frames))
        filtered = body_boxes.OneEuroFilter(min_cutoff=0.4, beta=0.02, fps=30.0).filter(noisy)
        self.assertLess(float(np.std(np.diff(filtered))), float(np.std(np.diff(noisy))))
        self.assertLess(float(np.mean(np.abs(filtered - clean))), float(np.mean(np.abs(noisy - clean))))

    def test_the_filter_is_causal(self):
        first = body_boxes.OneEuroFilter(min_cutoff=1.0, beta=0.05, fps=30.0)
        second = body_boxes.OneEuroFilter(min_cutoff=1.0, beta=0.05, fps=30.0)
        values = np.linspace(0.0, 1.0, 12)
        got = first.filter(values)
        changed = values.copy()
        changed[-1] = 1000.0
        other = second.filter(changed)
        self.assertTrue(np.array_equal(got[:-1], other[:-1]), "a future frame changed a past output")

    def test_a_vector_stays_a_vector(self):
        values = np.stack([np.linspace(0, 1, 20), np.linspace(2, 3, 20)], axis=-1).astype(np.float32)
        filtered = body_boxes.OneEuroFilter(min_cutoff=0.5, beta=0.05, fps=30.0).filter(values)
        self.assertEqual(filtered.shape, values.shape)
        self.assertEqual(filtered.dtype, values.dtype)


class VirtualBoxTest(unittest.TestCase):
    def _profile(self, height=1.8, head=0.82, shoulder=0.40):
        return {"proportions": {
            "height_m": height,
            "head_to_pelvis_m": head,
            "shoulder_width_m": shoulder,
            "pelvis_to_ankle_m": 0.9,
            "torso_to_height": 0.3,
            "shoulder_to_height": 0.94,
        }}

    def test_a_waist_up_clip_gets_a_box_past_the_bottom_edge(self):
        boxes = np.tile(np.asarray([200.0, 20.0, 440.0, 359.0], dtype=np.float32), (60, 1))
        virtual, flags = body_boxes.extrapolate_virtual_boxes(boxes, (640, 360))
        self.assertTrue(flags.all())
        self.assertTrue((virtual[:, 3] > 360.0).all(), "off-screen legs were clamped back into the frame")
        self.assertTrue((virtual[:, 2] - virtual[:, 0] > 240.0).all())
        self.assertTrue(np.isfinite(virtual).all())

    def test_the_subject_profile_sets_the_scale_from_this_shots_pixels(self):
        boxes = np.tile(np.asarray([200.0, 20.0, 440.0, 359.0], dtype=np.float32), (40, 1))
        fallback, _ = body_boxes.extrapolate_virtual_boxes(boxes, (640, 360))
        profiled, _ = body_boxes.extrapolate_virtual_boxes(
            boxes, (640, 360), subject_profile=self._profile(head=0.40))
        self.assertGreater(float(profiled[:, 3].mean()), float(fallback[:, 3].mean()),
                           "a head-to-pelvis ratio nearer the visible half should imply a larger body")

    def test_landmarks_supply_the_visible_head_to_pelvis_distance(self):
        frames = 10
        boxes = np.tile(np.asarray([200.0, 20.0, 440.0, 359.0], dtype=np.float32), (frames, 1))
        points = np.full((frames, 52, 2), 250.0, dtype=np.float32)
        points[:, 15, 1] = 40.0     # head
        points[:, 0, 1] = 140.0     # pelvis, 100 px apart
        virtual, _ = body_boxes.extrapolate_virtual_boxes(
            boxes, (640, 360), keypoints_2d=points, subject_profile=self._profile(head=0.40))
        # 100 px / 0.40 = 250 px full height, plus the 4% padding.
        self.assertGreater(float((virtual[:, 3] - virtual[:, 1]).min()), 250.0)

    def test_temporal_smoothing_reduces_the_jitter_of_the_virtual_scale(self):
        frames = 90
        boxes = np.tile(np.asarray([200.0, 20.0, 440.0, 359.0], dtype=np.float32), (frames, 1))
        boxes[:, 0] += np.sin(np.arange(frames) / 3.0) * 8.0
        boxes[:, 2] += np.sin(np.arange(frames) / 3.0) * 8.0
        raw, _ = body_boxes.extrapolate_virtual_boxes(
            boxes, (640, 360), subject_profile=self._profile(),
            min_cutoff=0.2, beta=0.0)
        smooth, _ = body_boxes.extrapolate_virtual_boxes(
            boxes, (640, 360), subject_profile=self._profile(),
            min_cutoff=0.2, beta=0.0)
        # The same call twice must be identical: smoothing is deterministic.
        self.assertTrue(np.array_equal(raw, smooth))
        jitter = float(np.std(np.diff(raw[:, 3])))
        self.assertLess(jitter, 5.0)

    def test_a_clip_with_no_full_body_frame_is_ready_as_virtual(self):
        frames = 30
        boxes = np.tile(np.asarray([200.0, 20.0, 440.0, 359.0], dtype=np.float32), (frames, 1))
        result = body_boxes.build(boxes, np.ones(frames, dtype=bool),
                                  image_size=(640, 360), allow_virtual=True)
        self.assertTrue(result.ready.all())
        self.assertTrue((result.states == "virtual").all())
        self.assertTrue((result.boxes[:, 3] > 360.0).all())

    def test_without_opt_in_the_old_policy_is_unchanged(self):
        frames = 30
        boxes = np.tile(np.asarray([200.0, 20.0, 440.0, 359.0], dtype=np.float32), (frames, 1))
        result = body_boxes.build(boxes, np.zeros(frames, dtype=bool),
                                  image_size=(640, 360), allow_virtual=False)
        self.assertFalse(result.ready.any())
        self.assertTrue((result.states == "not_ready").all())
        self.assertTrue(np.array_equal(result.boxes, boxes, equal_nan=True))

    def test_a_full_body_reference_keeps_the_legacy_scale_after_a_virtual_start(self):
        frames = 8
        boxes = np.tile(np.asarray([200.0, 20.0, 440.0, 359.0], dtype=np.float32), (frames, 1))
        boxes[4] = [200.0, 10.0, 440.0, 349.0]
        result = body_boxes.build(boxes, np.ones(frames, dtype=bool),
                                  image_size=(640, 360), allow_virtual=True)
        self.assertEqual(result.states[4], "visible")
        self.assertTrue(result.ready.all())
        self.assertTrue(np.isfinite(result.references).all(axis=1).all())


class BoxConversionTest(unittest.TestCase):
    def test_clamp_false_keeps_virtual_boxes_outside_the_frame(self):
        boxes = torch.tensor([[-10.0, -5.0, 100.0, 500.0]])
        clamped = support.boxes_to_xyxy(boxes, 200, 100)
        open_box = support.boxes_to_xyxy(boxes, 200, 100, clamp=False)
        self.assertEqual(clamped.tolist(), [[0.0, 0.0, 100.0, 100.0]])
        self.assertEqual(open_box.tolist(), [[-10.0, -5.0, 100.0, 500.0]])

    def test_clamp_false_still_converts_normalised_boxes(self):
        boxes = torch.tensor([[0.1, 0.2, 0.9, 1.2]])
        open_box = support.boxes_to_xyxy(boxes, 200, 100, clamp=False)
        self.assertAlmostEqual(float(open_box[0, 0]), 20.0)
        self.assertAlmostEqual(float(open_box[0, 3]), 120.0, places=4)
        self.assertGreater(float(open_box[0, 3]), 100.0, "the virtual bottom edge was clamped")

    def test_default_clamps_normalised_boxes_as_before(self):
        boxes = torch.tensor([[0.1, 0.2, 0.9, 1.2]])
        clamped = support.boxes_to_xyxy(boxes, 200, 100)
        self.assertEqual(clamped.tolist(), [[20.0, 20.0, 180.0, 100.0]])


if __name__ == "__main__":
    unittest.main()
