"""The cut and the seam: how a long shot is sliced, and how two slices are joined.

Planning is integers and needs nothing.  The seam runs on tensors and needs no
model either: two slices of one motion, with the second shifted to stand in for a
decode that chose its own root path, are enough to say whether the join steps.
The real fixture under ComfyUI/output/flowhmr/ is used where a p95 of
frame-to-frame steps means something; everything else is synthetic, so a failure
names the property rather than the picture.

The long shot the plan is checked against is five shots of one take joined end to
end.  All 24 are h264 1920x1080 30 fps, so the join is a stream copy:

    cd <shots dir>
    ls shot19a_*.mp4 shot19b_*.mp4 shot19c_*.mp4 shot20_*.mp4 shot21_*.mp4 \
        | sed "s|^|file '<shots dir>/|; s|$|'|" \
        > list.txt
    ffmpeg -f concat -safe 0 -i list.txt -c copy -y joined.mp4

which is 1105 frames / 36.833 s at 30 fps: four segments of 360 with a 12 frame
overlap, three seams, and a joined length of 1105 - a hard cut would carry the
36 shared frames twice and run 1.2 s long.  The frames a seam is measured on
need a decode, so the motion there is the recorded fixture; the plan and the
length are the real shot.
"""

import contextlib
import importlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT.parents[1] / "output" / "flowhmr" / "rose_stage4_contact.npz"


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
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

segment = importlib.import_module("ysc_flowhmr.flowhmr_core.segment")
seam = importlib.import_module("ysc_flowhmr.flowhmr_core.seam")
motionops = importlib.import_module("ysc_flowhmr.flowhmr_core.motionops")
geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
postprocess = importlib.import_module("ysc_flowhmr.nodes.postprocess")


def _invariant(test, cuts, frames, max_frame):
    """What any plan has to be: in bounds, equal strides, covering, duplicated only at the seams."""
    test.assertEqual(cuts[0][0], 0, "a plan starts at the first frame")
    test.assertEqual(cuts[-1][1], frames, "a plan reaches the last frame")
    for start, stop in cuts:
        test.assertLessEqual(stop - start, max_frame, "a segment is longer than the checkpoint decodes")
        test.assertGreater(stop - start, 0, "an empty segment")
    strides = [cuts[index + 1][0] - cuts[index][0] for index in range(len(cuts) - 1)]
    test.assertLessEqual(len(set(strides)), 1, f"starts are not equally spaced: {strides}")
    for index in range(1, len(cuts)):
        test.assertLessEqual(cuts[index][0], cuts[index - 1][1], "the segments do not overlap")
        test.assertGreater(cuts[index][1], cuts[index - 1][1], "a segment adds no frame")


def _rotation(angle_deg, frames, batch=1, joints=1):
    """frames copies of one rotation about Z, in the 6D layout the net writes."""
    radians = torch.tensor(float(angle_deg)) * torch.pi / 180.0
    cosine, sine = torch.cos(radians), torch.sin(radians)
    matrix = torch.tensor([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    return geometry.rotation_matrix_to_rot6d(matrix).reshape(1, 1, 1, 6).repeat(batch, frames, joints, 1)


def _steps(rot6d):
    """The rotation angle between consecutive frames, in degrees."""
    cosines = ((geometry.rot6d_to_rotation_matrix(rot6d[:, 1:])
                * geometry.rot6d_to_rotation_matrix(rot6d[:, :-1])).sum(dim=(-1, -2)) - 1.0) / 2.0
    return torch.acos(cosines.clamp(-1.0, 1.0)) * 180.0 / torch.pi


def _clip(frames, batch=1, joints=5):
    """A motion the seam can join: identity rotations, a straight root path, a ground track."""
    rot6d = torch.zeros(batch, frames, joints, 6)
    rot6d[..., 0] = 1.0
    rot6d[..., 3] = 1.0
    trans = torch.zeros(batch, frames, 3)
    trans[..., 0] = torch.arange(frames, dtype=torch.float32) * 0.01
    return {
        "rot6d": rot6d,
        "root_rot6d": rot6d[:, :, 0],
        "body_rot6d": rot6d[:, :, 1:],
        "shapes": torch.zeros(batch, 1, 10),
        "trans": trans,
        "ground": torch.zeros(batch, frames),
        "fps": 30.0,
    }


def _cut(motion, start, stop):
    out = dict(motion)
    for key, value in motion.items():
        if torch.is_tensor(value) and value.dim() >= 2 and value.shape[1] == motion["rot6d"].shape[1]:
            out[key] = value[:, start:stop].clone()
    return out


def _join(first, second, **kwargs):
    """Run Motion Concat and hand back the motion plus the console line it printed."""
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        joined, = postprocess.FlowHMRMotionConcat.execute(first, second, **kwargs).args
    return joined, stream.getvalue()


class PlanTest(unittest.TestCase):
    def test_a_single_frame_is_one_segment(self):
        self.assertEqual(segment.plan(1, 360), [(0, 1)])

    def test_a_shot_that_fits_is_not_cut(self):
        self.assertEqual(segment.plan(360, 360), [(0, 360)])
        self.assertEqual(segment.plan(48, 360), [(0, 48)])

    def test_one_frame_over_starts_a_second_segment(self):
        cuts = segment.plan(361, 360)
        _invariant(self, cuts, 361, 360)
        self.assertEqual(len(cuts), 2)

    def test_more_than_double_is_three_segments(self):
        cuts = segment.plan(900, 360)
        _invariant(self, cuts, 900, 360)
        self.assertEqual(cuts, [(0, 360), (348, 708), (696, 900)])

    def test_a_tail_that_only_repeats_the_overlap_is_merged_back(self):
        # 696 is the third start; four more frames would be a segment of 4, all
        # of them already inside the second one.
        cuts = segment.plan(700, 360)
        _invariant(self, cuts, 700, 360)
        self.assertEqual(cuts, [(0, 360), (348, 700)])

    def test_the_overlap_has_a_floor_of_eight_frames(self):
        cuts = segment.plan(600, 360, overlap=2)
        self.assertEqual(cuts[0][1] - cuts[1][0], segment.MIN_OVERLAP)

    def test_the_overlap_stops_one_frame_short_of_a_segment(self):
        cuts = segment.plan(3000, 360, overlap=400)
        self.assertEqual(cuts[0][1] - cuts[1][0], 359)
        _invariant(self, cuts, 3000, 360)

    def test_the_s2_shots_plan_without_a_decode(self):
        self.assertEqual(segment.plan(274, 360), [(0, 274)])
        self.assertEqual(segment.plan(600, 360), [(0, 360), (348, 600)])
        cuts = segment.plan(1200, 360)
        self.assertEqual(len(cuts), 4)
        _invariant(self, cuts, 1200, 360)

    def test_a_shot_without_frames_is_refused(self):
        with self.assertRaises(ValueError):
            segment.plan(0, 360)
        with self.assertRaises(ValueError):
            segment.plan(600, 0)

    def test_a_stub_tail_belongs_to_the_slice_before_it(self):
        # 712 frames: the arithmetic third slice starts at 696 and adds four frames
        # of its own, so it would be decoded with sixteen frames of context.  The
        # slice before it takes that stretch and moves back to a full window.
        cuts = segment.plan(712, 360)
        self.assertEqual(cuts, [(0, 360), (352, 712)])
        _invariant(self, cuts, 712, 360)
        self.assertGreaterEqual(cuts[0][1] - cuts[1][0], segment.MIN_OVERLAP)

    def test_a_stub_tail_that_cannot_keep_a_seam_is_left_alone(self):
        # 719 frames: pulling the start back to a full window would leave a one
        # frame seam, which is worse than a short last slice.
        self.assertEqual(segment.plan(719, 360), [(0, 360), (348, 708), (696, 719)])

    def test_a_tail_with_frames_of_its_own_is_not_merged(self):
        self.assertEqual(segment.plan(900, 360), [(0, 360), (348, 708), (696, 900)])

    def test_a_sweep_of_tails_stays_on_plan(self):
        for frames in range(700, 761):
            with self.subTest(frames=frames):
                cuts = segment.plan(frames, 360)
                _invariant(self, cuts, frames, 360)
                self.assertGreater(cuts[-1][1] - cuts[-1][0], segment.MIN_OVERLAP)

    def test_explain_names_the_cut(self):
        line = segment.explain(segment.plan(600, 360))
        self.assertIn("2 segment(s)", line)
        self.assertIn("600 frames", line)
        self.assertIn("overlap 12", line)
        self.assertIn("new 360/240", line)
        self.assertIn("[0,360) [348,600)", line)
        with self.assertRaises(ValueError):
            segment.explain([])


class RotationSeamTest(unittest.TestCase):
    def test_the_overlap_turns_at_a_constant_rate(self):
        first, second = _rotation(0.0, 6), _rotation(160.0, 6)
        joined = seam.blend_channel(first, second, 4, "rotation")
        steps = _steps(joined[:, 2:6]).flatten()
        self.assertEqual(joined.shape[1], 8)
        self.assertAlmostEqual(float(steps.mean()), 32.0, places=2)
        self.assertLess(float(steps.max() - steps.min()), 1e-3, "the blend is not a slerp")

    def test_a_normalised_blend_would_not_be_constant(self):
        # What the seam would do if it fed the ramp straight to blend_rot6d.
        first, second = _rotation(0.0, 6), _rotation(160.0, 6)
        weight = seam._ramp(4, first).view(1, 4, 1, 1)
        plain = motionops.blend_rot6d(first[:, -4:], second[:, :4], weight)
        steps = _steps(plain).flatten()
        self.assertGreater(float(steps.max() - steps.min()), 1.0)

    def test_the_batch_axis_and_the_frame_count_survive(self):
        first, second = _rotation(0.0, 5, batch=2), _rotation(90.0, 7, batch=2)
        joined = seam.blend_channel(first, second, 3, "rotation")
        self.assertEqual(tuple(joined.shape), (2, 9, 1, 6))
        self.assertEqual(joined.dtype, first.dtype)

    def test_a_seam_between_equal_poses_adds_no_jitter(self):
        first, second = _rotation(35.0, 6), _rotation(35.0, 6)
        joined = seam.blend_channel(first, second, 4, "rotation")
        worst = float((joined - _rotation(35.0, 8)).abs().max())
        self.assertLess(worst, 1e-5)


class RootSeamTest(unittest.TestCase):
    def test_both_ends_of_the_seam_sit_on_the_first_segment(self):
        first, second = _clip(8), _clip(8)
        second["trans"] = second["trans"] + torch.tensor([0.4, 0.02, -0.3]).view(1, 1, 3)
        joined = seam.blend_channel(first["trans"], second["trans"], 4, "root")
        self.assertLess(float((joined[:, 4:5] - first["trans"][:, 4:5]).abs().max()), 1e-6)
        self.assertLess(float((joined[:, 7:8] - first["trans"][:, 7:8]).abs().max()), 1e-6)

    def test_both_velocities_are_kept(self):
        first, second = _clip(8), _clip(8)
        second["trans"] = second["trans"] * 1.7 + torch.tensor([0.4, 0.02, -0.3]).view(1, 1, 3)
        joined = seam.blend_channel(first["trans"], second["trans"], 4, "root")
        into = joined[:, 4] - joined[:, 3]
        out_of = joined[:, 8] - joined[:, 7]
        self.assertLess(float((into - (first["trans"][:, 4] - first["trans"][:, 3])).abs().max()), 1e-6)
        self.assertLess(float((out_of - (second["trans"][:, 4] - second["trans"][:, 3])).abs().max()), 1e-5)

    def test_the_crossfade_mode_does_not_move_the_second_segment(self):
        first, second = _clip(8), _clip(8)
        second["trans"] = second["trans"] + torch.tensor([0.4, 0.0, 0.0]).view(1, 1, 3)
        joined = seam.blend_channel(first["trans"], second["trans"], 4, "root", "crossfade")
        self.assertEqual(float((joined[:, 8:] - second["trans"][:, 4:]).abs().max()), 0.0)

    def test_a_single_frame_overlap_is_the_first_segments_frame(self):
        first, second = _clip(4), _clip(4)
        second["trans"] = second["trans"] + 0.5
        joined = seam.blend_channel(first["trans"], second["trans"], 1, "root")
        self.assertEqual(joined.shape[1], 7)
        self.assertLess(float((joined[:, 3:4] - first["trans"][:, 3:4]).abs().max()), 1e-6)


class RealOverlapTest(unittest.TestCase):
    """The seam two takes really have, not the one the widget asks for."""

    @staticmethod
    def _slices(frames=712, max_frame=360):
        """The takes segment.plan hands out, each carrying the span it was cut from."""
        motion = _clip(frames)
        return [dict(_cut(motion, start, stop), segment_bounds=[[start, stop]])
                for start, stop in segment.plan(frames, max_frame)]

    def test_a_seam_longer_than_the_shared_stretch_is_shortened(self):
        first, second = self._slices()
        joined, printed = _join(first, second, segment_policy="auto", seam_blend=12)
        self.assertEqual(joined["rot6d"].shape[1], 712,
                         "frames were dropped or counted twice at the seam")
        self.assertIn("the two takes share 8 frames, not 12", printed)

    def test_the_heading_is_aligned_across_the_seam_that_is_there(self):
        first, second = self._slices()
        with mock.patch.object(seam, "align_heading", wraps=seam.align_heading) as aligned:
            _join(first, second, segment_policy="auto", seam_blend=12)
        self.assertEqual(aligned.call_args[0][2], 8,
                         "the heading pass was handed the widget's number")

    def test_the_spans_are_the_plan_the_shot_was_cut_with(self):
        first, second = self._slices()
        joined, _ = _join(first, second, segment_policy="auto", seam_blend=12)
        self.assertEqual([tuple(pair) for pair in joined["segment_bounds"]],
                         segment.plan(712, 360))

    def test_a_seam_the_takes_can_fill_is_left_alone(self):
        motion = _clip(600)
        takes = [dict(_cut(motion, start, stop), segment_bounds=[[start, stop]])
                 for start, stop in segment.plan(600, 360)]
        joined, printed = _join(takes[0], takes[1], segment_policy="auto", seam_blend=12)
        self.assertEqual(joined["rot6d"].shape[1], 600)
        self.assertNotIn("share", printed)

    def test_takes_that_carry_no_span_keep_the_number_asked_for(self):
        joined, printed = _join(_clip(9), _clip(7), segment_policy="auto", seam_blend=4)
        self.assertEqual(joined["rot6d"].shape[1], 12)
        self.assertNotIn("share", printed)


class TrimProvenanceTest(unittest.TestCase):
    """Motion Trim says which stretch of the shot it cut, and the join reads it."""

    @staticmethod
    def _trim(motion, start, length=0):
        return postprocess.FlowHMRMotionTrim.execute(motion, start, length).args[0]

    def test_a_trim_records_the_window_it_cut(self):
        trimmed = self._trim(_clip(32), 10, 20)
        self.assertEqual(tuple(trimmed["source_span"]), (10, 30))
        self.assertEqual(trimmed["rot6d"].shape[1], 20)
        # A trim of a trim adds its own window to the one it was handed.
        again = self._trim(trimmed, 4, 8)
        self.assertEqual(tuple(again["source_span"]), (14, 22))

    def test_a_trim_that_returns_the_clip_whole_records_nothing(self):
        trimmed = self._trim(_clip(24), 0, 0)
        self.assertEqual(trimmed["rot6d"].shape[1], 24)
        self.assertNotIn("source_span", trimmed)

    def test_the_seam_is_read_from_where_the_takes_were_cut(self):
        motion = _clip(712)
        first, second = self._trim(motion, 0, 360), self._trim(motion, 352)
        joined, printed = _join(first, second, segment_policy="auto", seam_blend=12)
        self.assertEqual(joined["rot6d"].shape[1], 712, "frames were dropped or counted twice")
        self.assertIn("the two takes share 8 frames, not 12", printed)

    def test_trims_of_unrelated_stretches_keep_the_number_asked_for(self):
        motion = _clip(1100)
        first, second = self._trim(motion, 0, 360), self._trim(motion, 900, 100)
        joined, printed = _join(first, second, segment_policy="auto", seam_blend=12)
        self.assertEqual(joined["rot6d"].shape[1], 360 + 100 - 12)
        self.assertNotIn("share", printed)
        self.assertNotIn("source_span", joined)

    def test_a_three_take_join_reads_the_accumulated_span(self):
        motion = _clip(150)
        first = self._trim(motion, 0, 60)
        second = self._trim(motion, 48, 60)   # shares 12 with first -> covers (0, 108)
        third = self._trim(motion, 100, 50)   # shares 8 with second -> covers (0, 150)
        joined = postprocess.FlowHMRMotionConcat.execute(
            first, second, segments=3, motion_c=third, segment_policy="auto", seam_blend=12,
        ).args[0]
        self.assertEqual(joined["rot6d"].shape[1], 150)
        self.assertEqual(tuple(joined["source_span"]), (0, 150))


def _angle_to(first, second):
    """Rotation angle between two 6D rows, in degrees."""
    cosine = ((geometry.rot6d_to_rotation_matrix(first)
               * geometry.rot6d_to_rotation_matrix(second)).sum(dim=(-1, -2)) - 1.0) / 2.0
    return torch.acos(cosine.clamp(-1.0, 1.0)) * 180.0 / torch.pi


class HeadingSeamTest(unittest.TestCase):
    """Two decodes of one moment disagree on which way the body faces, too."""

    def _turn(self, motion, degrees):
        return motionops.transform_motion(motion, 1.0, degrees)

    def test_the_following_segment_is_turned_onto_the_first(self):
        first = _clip(9)
        second = self._turn(_clip(7), 40.0)
        joined = seam.blend(first, second, 4)
        straight = geometry.rotation_matrix_to_rot6d(torch.eye(3)).reshape(1, 6)
        worst = float(_angle_to(joined["rot6d"][:, 8:, 0], straight).max())
        self.assertLess(worst, 0.1, f"the joined clip still faces {worst:.1f} deg off after the seam")

    def test_the_path_turns_with_the_heading(self):
        first = _clip(9)
        second = self._turn(_clip(7), 40.0)
        joined = seam.blend(first, second, 4)
        step = (joined["trans"][:, 9] - joined["trans"][:, 8])[0]
        self.assertGreater(float(step[0]), 0.0)
        self.assertLess(abs(float(step[2])), 0.1 * abs(float(step[0])),
                        f"the path still walks {float(step[2]) / float(step[0]):.2f} sideways per step")

    def test_two_segments_that_agree_are_left_alone(self):
        first, second = _clip(9), _clip(7)
        self.assertIs(seam.align_heading(first, second, 4), second)

    def test_the_ground_track_follows_the_plane_of_the_first_segment(self):
        first = _clip(9)
        second = _clip(7)
        second["ground"] = second["ground"] + 0.05
        aligned = seam.align_heading(first, self._turn(second, 30.0), 4)
        self.assertAlmostEqual(float(aligned["ground"].abs().max()), 0.0, places=6)

    def test_the_node_turns_the_following_segment_too(self):
        first = _clip(9)
        second = self._turn(_clip(7), 40.0)
        joined, _ = _join(first, second, segment_policy="auto", seam_blend=4)
        straight = geometry.rotation_matrix_to_rot6d(torch.eye(3)).reshape(1, 6)
        worst = float(_angle_to(joined["rot6d"][:, 8:, 0], straight).max())
        self.assertLess(worst, 0.1, f"Motion Concat left the seam facing {worst:.1f} deg off")

    def test_a_seam_that_does_not_fit_is_not_turned(self):
        first, second = _clip(3), self._turn(_clip(5), 40.0)
        joined, printed = _join(first, second, segment_policy="auto", seam_blend=12)
        self.assertEqual(joined["rot6d"].shape[1], 8)
        self.assertIn("needs both segments longer", printed)


class ChannelSeamTest(unittest.TestCase):
    def test_a_track_stays_between_the_two_segments(self):
        first = torch.zeros(1, 6)
        second = torch.ones(1, 6)
        joined = seam.blend_channel(first, second, 3)
        self.assertEqual(joined.shape[1], 9)
        self.assertTrue(bool(((joined[:, 3:6] > 0) & (joined[:, 3:6] < 1)).all()))

    def test_the_overlap_has_to_fit_inside_both_segments(self):
        first, second = _clip(4)["rot6d"], _clip(6)["rot6d"]
        with self.assertRaises(ValueError):
            seam.blend_channel(first, second, 0, "rotation")
        with self.assertRaises(ValueError):
            seam.blend_channel(first, second, 4, "rotation")
        with self.assertRaises(ValueError):
            seam.blend_channel(_clip(6, batch=2)["rot6d"], _clip(6, batch=1)["rot6d"], 2, "rotation")


class BlendMotionTest(unittest.TestCase):
    def test_the_result_is_shorter_by_the_overlap(self):
        first, second = _clip(9), _clip(7)
        joined = seam.blend(first, second, 4)
        self.assertEqual(joined["rot6d"].shape[1], 12)
        self.assertEqual(sorted(joined), sorted(first))

    def test_derived_views_are_dropped_and_rotations_rebuilt(self):
        first, second = _clip(9), _clip(7)
        first["pelvis_world"] = torch.zeros(1, 9, 3)
        joined = seam.blend(first, second, 4)
        self.assertNotIn("pelvis_world", joined)
        self.assertTrue(torch.equal(joined["root_rot6d"], joined["rot6d"][:, :, 0]))
        self.assertTrue(torch.equal(joined["body_rot6d"], joined["rot6d"][:, :, 1:]))

    def test_fps_is_carried_over_unchanged(self):
        first, second = _clip(9), _clip(7)
        first["fps"] = 24.0
        self.assertEqual(seam.blend(first, second, 4)["fps"], 24.0)

    def test_a_one_frame_channel_rides_along(self):
        first, second = _clip(9), _clip(7)
        first["single"] = torch.zeros(1, 1, 2)
        joined = seam.blend(first, second, 4)
        self.assertEqual(joined["single"].shape[1], 1)


class ConcatNodeTest(unittest.TestCase):
    """The node keeps its rules: off is what W0 froze, auto is the seam pass."""

    def test_off_is_a_plain_cat(self):
        first, second = _clip(6), _clip(5)
        joined, printed = _join(first, second)
        self.assertEqual(joined["rot6d"].shape[1], 11)
        for key in ("rot6d", "trans", "ground"):
            self.assertTrue(torch.equal(joined[key], torch.cat([first[key], second[key]], dim=1)))
        self.assertEqual(printed, "")

    def test_off_crossfade_matches_the_frozen_formula(self):
        first, second = _clip(6), _clip(5)
        joined, _ = _join(first, second, blend_frames=2)
        weight = torch.linspace(0, 1, 4, dtype=torch.float32)[1:-1].view(1, 2, 1)
        expected = torch.cat([first["trans"][:, :-2],
                              first["trans"][:, -2:] * (1 - weight) + second["trans"][:, :2] * weight,
                              second["trans"][:, 2:]], dim=1)
        self.assertTrue(torch.equal(joined["trans"], expected))

    def test_auto_hands_the_overlap_to_the_seam(self):
        first, second = _clip(9), _clip(7)
        second["trans"] = second["trans"] + 0.3
        joined, printed = _join(first, second, segment_policy="auto", seam_blend=4)
        expected = seam.blend(first, second, 4, "smooth")
        self.assertEqual(joined["rot6d"].shape[1], 12)
        for key in ("rot6d", "trans", "ground"):
            self.assertTrue(torch.equal(joined[key], expected[key]), key)
        self.assertIn("seamed 4 frames", printed)

    def test_a_seam_that_does_not_fit_joins_end_to_end(self):
        first, second = _clip(3), _clip(5)
        joined, printed = _join(first, second, segment_policy="auto", seam_blend=12)
        self.assertEqual(joined["rot6d"].shape[1], 8)
        self.assertIn("needs both segments longer", printed)

    def test_auto_with_no_overlap_is_a_plain_cat(self):
        first, second = _clip(3), _clip(5)
        joined, _ = _join(first, second, segment_policy="auto", seam_blend=0)
        self.assertTrue(torch.equal(joined["trans"], torch.cat([first["trans"], second["trans"]], dim=1)))

    def test_the_ground_track_note_is_unchanged(self):
        first, second = _clip(6), _clip(5)
        del first["ground"]
        joined, printed = _join(first, second)
        self.assertNotIn("ground", joined)
        self.assertIn("motion_b's ground track was dropped", printed)


def _step_series(motion):
    """Root speed in centimetres per frame and the rotation step in degrees, both per frame."""
    root = (motion["trans"][:, 1:] - motion["trans"][:, :-1]).norm(dim=-1)[0] * 100.0
    rotation = _steps(motion["rot6d"])[0].flatten(1).sum(dim=-1)
    return root, rotation


@unittest.skipUnless(FIXTURE.is_file(), "no real motion under output/flowhmr")
class RealFixtureTest(unittest.TestCase):
    """A decode that chose its own root path, joined the way a long shot is joined."""

    OVERLAP = 16

    @classmethod
    def setUpClass(cls):
        export = importlib.import_module("ysc_flowhmr.flowhmr_core.export")
        motion, _ = export.read_npz(FIXTURE)
        cls.first = _cut(motion, 0, 32)
        cls.second = _cut(motion, 16, 48)
        cls.second["trans"] = cls.second["trans"] + torch.tensor([0.45, 0.02, -0.30]).view(1, 1, 3)

    def _seam_window(self, joined):
        """The worst step that touches the seam, and the p95 of the ones that do not."""
        root, rotation = _step_series(joined)
        low, high = self.OVERLAP - 3, self.OVERLAP + self.OVERLAP + 2
        inside_root = torch.cat([root[:low], root[high:]])
        inside_rotation = torch.cat([rotation[:low], rotation[high:]])
        return (float(root[low:high].max()), float(inside_root.quantile(0.95)),
                float(rotation[low:high].max()), float(inside_rotation.quantile(0.95)))

    def test_the_seam_does_not_step_more_than_the_clip_itself(self):
        joined = seam.blend(self.first, self.second, self.OVERLAP)
        root_max, root_p95, rotation_max, rotation_p95 = self._seam_window(joined)
        self.assertLessEqual(root_max, root_p95, f"root {root_max:.2f} > p95 {root_p95:.2f} cm")
        self.assertLessEqual(rotation_max, rotation_p95,
                             f"rotation {rotation_max:.3f} > p95 {rotation_p95:.3f} deg")

    def test_the_correction_is_what_keeps_it_there(self):
        smooth = self._seam_window(seam.blend(self.first, self.second, self.OVERLAP, "smooth"))
        crossfade = self._seam_window(seam.blend(self.first, self.second, self.OVERLAP, "crossfade"))
        self.assertLess(smooth[0], crossfade[0] * 0.5,
                        f"seam step {smooth[0]:.2f} cm against a plain crossfade's {crossfade[0]:.2f}")

    def test_a_shot_that_fits_in_one_segment_is_not_cut(self):
        self.assertEqual(segment.plan(48, 360), [(0, 48)])


if __name__ == "__main__":
    unittest.main()
