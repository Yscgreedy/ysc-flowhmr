"""Several takes at once: the spans Motion Concat records, and what a seam costs.

Two promises are pinned here, and they pull in opposite directions on purpose.

The compatibility one: a join of two motions that carry no spans has to stay
the join W0 froze - every channel concatenated, rot6d rebuilt from it, derived
keys dropped - bit for bit.  The span map is additive information on top of
those numbers, never a rewrite of them, so the frozen formula is quoted in this
file as the reference rather than recorded as a golden: a formula can say *which*
channel moved without someone re-deriving the answer from the code under test.

The take one: the spans are the intervals flowhmr_core/segment.py plans with.
A long shot is cut into (start, stop) slices that share frames, and a clip joined
back together has to report exactly those intervals - same coordinates, same
integers - or the table below describes a clip nobody has.

The fixture is a real 48 frame decode under ComfyUI/output/flowhmr.  The takes
are slices of it, moved apart, so a take that lands in the wrong place shows up
as a moved root rather than as a plausible-looking clip.  The seam table needs
the SMPL-H body model (summarize skins every frame of every row); it skips,
saying what it needs, on a checkout without the weights.

    python -m unittest discover -s tests -p "test_multi_take.py" -v
    python tests/test_multi_take.py -v
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT.parents[1] / "output" / "flowhmr" / "rose_stage4_contact.npz"

BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


def _body_file():
    """Neutral SMPL-H next to the pack, or wherever FLOWHMR_MODELS_ROOT points."""
    roots = [Path(item) for item in os.environ.get("FLOWHMR_MODELS_ROOT", "").split(os.pathsep)
             if item.strip()]
    roots.append(ROOT.parents[1] / "models")  # custom_nodes/../models of this install
    for root in roots:
        for relative in BODY_FILES:
            path = root / relative
            if path.is_file():
                return path
    return None


comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

export = importlib.import_module("ysc_flowhmr.flowhmr_core.export")
metrics = importlib.import_module("ysc_flowhmr.flowhmr_core.metrics")
segment = importlib.import_module("ysc_flowhmr.flowhmr_core.segment")
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")
exporting = importlib.import_module("ysc_flowhmr.nodes.exporting")
postprocess = importlib.import_module("ysc_flowhmr.nodes.postprocess")

BODY_FILE = _body_file()
BODY = None if BODY_FILE is None else smpl.load_body(BODY_FILE)
NO_BODY = "neutral SMPL-H model not found: set FLOWHMR_MODELS_ROOT to the models folder"

SPANS = ("segment_bounds", "segment_index", "take_id")


def _fixture():
    if not FIXTURE.is_file():
        return None
    motion, _ = export.read_npz(FIXTURE, 0, 0.0)
    return motion


MOTION = _fixture()
NO_FIXTURE = f"no decoded npz fixture at {FIXTURE}"


def _takes(motion, cuts, offsets=None):
    """The slices a plan names, each moved along X so a misplaced take is visible."""
    offsets = [0.5 * index for index in range(len(cuts))] if offsets is None else offsets
    trim = postprocess.FlowHMRMotionTrim
    move = postprocess.FlowHMRMotionTransform
    takes = []
    for (start, stop), offset in zip(cuts, offsets):
        piece, = trim.execute(motion, start, stop - start).args
        piece, _ = move.execute(piece, 1.0, 0.0, offset, 0.0, 0.0).args
        takes.append(piece)
    return takes


def _concat(*motions, **kwargs):
    """Run Motion Concat on 2..8 takes and hand back the motion plus what it printed.

    The sockets after motion_b are named arguments in the node (ComfyUI wires by
    name), so a positional third take would land in blend_frames; the helper
    names them here to keep the call sites reading like a chain of takes.
    """
    names = postprocess.TAKE_INPUTS[2:len(motions)]
    kwargs.update(zip(names, motions[2:]))
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        joined, = postprocess.FlowHMRMotionConcat.execute(motions[0], motions[1], **kwargs).args
    return joined, stream.getvalue()


def _cut(motion, start, stop):
    out = dict(motion)
    for key, value in motion.items():
        if torch.is_tensor(value) and value.dim() >= 2 and value.shape[1] == motion["rot6d"].shape[1]:
            out[key] = value[:, start:stop]
    return out


def _frozen_join(first, second):
    """Motion Concat as W0 froze it: every channel concatenated, rot6d rebuilt.

    This is the compatibility promise, written out instead of recorded: a graph
    saved against the two input node has to read the same numbers afterwards, so
    the reference here is the formula and not a run of the code under test.
    """
    result = {}
    for key, value in first.items():
        other = second.get(key)
        if not torch.is_tensor(value) or other is None or value.dim() < 2 or value.shape[1] == 1:
            result[key] = value
            continue
        if key in ("rot6d", "root_rot6d", "body_rot6d"):
            continue
        result[key] = torch.cat([value, other], dim=1)
    rot6d = torch.cat([first["rot6d"], second["rot6d"]], dim=1)
    result["rot6d"] = rot6d
    result["root_rot6d"] = rot6d[:, :, 0]
    result["body_rot6d"] = rot6d[:, :, 1:]
    for key in ("local_joints_positions", "smooth_root_pos", "pelvis_world"):
        result.pop(key, None)
    result["fps"] = first.get("fps", 30.0)
    return result


@unittest.skipIf(MOTION is None, NO_FIXTURE)
class FrozenJoinTest(unittest.TestCase):
    def test_a_join_without_spans_is_the_join_of_before(self):
        first, second = _takes(MOTION, [(0, 24), (24, 48)])
        # Motion Trim stamps source_span for seam tracking; drop it here so the
        # inputs really carry no spans, then also verify the tracked join updates it.
        tracked, _ = _concat(first, second)
        self.assertEqual(tuple(tracked["source_span"]), (0, 48))
        for take in (first, second):
            take.pop("source_span", None)
        joined, _ = _concat(first, second)
        reference = _frozen_join(first, second)
        self.assertEqual(set(joined) - set(reference), set(SPANS),
                         "the take dimension added a key the old join did not have")
        self.assertEqual(set(reference) - set(joined), set(),
                         "a key the old join wrote is gone")
        for key, expected in reference.items():
            with self.subTest(key=key):
                if not torch.is_tensor(expected):
                    self.assertEqual(joined[key], expected, f"{key} moved")
                    continue
                self.assertTrue(torch.equal(joined[key], expected), f"{key} moved")
        self.assertEqual([tuple(pair) for pair in joined["segment_bounds"]], [(0, 24), (24, 48)])
        self.assertEqual(joined["segment_index"], 1)
        self.assertEqual(joined["take_id"], 0)

    def test_the_frozen_join_drops_the_derived_views(self):
        first, second = _takes(MOTION, [(0, 24), (24, 48)])
        first["local_joints_positions"] = torch.zeros(1, 24, 52, 3)
        joined, _ = _concat(first, second)
        self.assertNotIn("local_joints_positions", joined,
                         "a join describes neither segment, so its derived joints are dropped")

    def test_a_crossfade_still_counts_frames_once(self):
        first, second = _takes(MOTION, [(0, 24), (24, 48)])
        joined, _ = _concat(first, second, blend_frames=6)
        self.assertEqual(joined["rot6d"].shape[1], 24 + 24 - 6)
        self.assertEqual([tuple(pair) for pair in joined["segment_bounds"]], [(0, 24), (18, 42)],
                         "the shared frames belong to both spans, not to neither")
        self.assertTrue(torch.equal(joined["rot6d"][:, :18], first["rot6d"][:, :18]),
                        "the frames before the seam are the first take's, untouched")


@unittest.skipIf(MOTION is None, NO_FIXTURE)
class MultiTakeTest(unittest.TestCase):
    def test_three_takes_in_one_call_land_end_to_end(self):
        takes = _takes(MOTION, [(0, 16), (16, 32), (32, 48)])
        joined, _ = _concat(takes[0], takes[1], takes[2], segments=3)
        self.assertEqual(joined["rot6d"].shape[1], 48)
        self.assertEqual([tuple(pair) for pair in joined["segment_bounds"]],
                         [(0, 16), (16, 32), (32, 48)])
        for index, (start, stop) in enumerate(joined["segment_bounds"]):
            with self.subTest(take=index):
                self.assertTrue(torch.equal(joined["rot6d"][:, start:stop], takes[index]["rot6d"]),
                                "a take is not where its span says it is")
        self.assertEqual(joined["segment_index"], 2)
        self.assertEqual(joined["take_id"], 0)

    def test_the_duration_is_what_the_takes_add_up_to(self):
        takes = _takes(MOTION, [(0, 16), (16, 32), (32, 48)])
        joined, _ = _concat(takes[0], takes[1], takes[2], segments=3)
        fps = joined["fps"]
        seconds = sum((stop - start) for start, stop in joined["segment_bounds"]) / fps
        self.assertAlmostEqual(seconds, 48 / fps, places=9)
        self.assertAlmostEqual(joined["rot6d"].shape[1] / fps, seconds, places=9)

    def test_two_calls_record_what_one_call_records(self):
        takes = _takes(MOTION, [(0, 16), (16, 32), (32, 48)])
        one, _ = _concat(takes[0], takes[1], takes[2], segments=3)
        half, _ = _concat(takes[0], takes[1])
        chain, _ = _concat(half, takes[2])
        self.assertEqual(chain["segment_bounds"], one["segment_bounds"])
        self.assertTrue(torch.equal(chain["rot6d"], one["rot6d"]))
        self.assertEqual(chain["segment_index"], one["segment_index"])

    def test_a_take_the_call_was_told_to_join_but_was_not_wired_says_which(self):
        first, second = _takes(MOTION, [(0, 24), (24, 48)])
        with self.assertRaisesRegex(ValueError, "motion_c"):
            _concat(first, second, segments=3)

    def test_a_take_number_rides_along_the_chain(self):
        takes = _takes(MOTION, [(0, 16), (16, 32), (32, 48)])
        first, _ = _concat(takes[0], takes[1], take_id=7)
        self.assertEqual(first["take_id"], 7)
        chain, _ = _concat(first, takes[2])
        self.assertEqual(chain["take_id"], 7, "a chained call keeps the take it belongs to")
        restamped, _ = _concat(first, takes[2], take_id=2)
        self.assertEqual(restamped["take_id"], 2)

    def test_a_motion_too_short_for_the_spans_it_records_is_refused(self):
        first, second = _takes(MOTION, [(0, 24), (24, 48)])
        joined, _ = _concat(first, second)
        trimmed, = postprocess.FlowHMRMotionTrim.execute(joined, 0, 12).args
        self.assertNotIn("segment_bounds", trimmed,
                         "a window that cuts the clip cannot keep a map of the old axis")
        with self.assertRaisesRegex(ValueError, "does not fit"):
            postprocess._segment_bounds(dict(trimmed, segment_bounds=[[0, 30]]))


@unittest.skipIf(MOTION is None, NO_FIXTURE)
class PlanSpanTest(unittest.TestCase):
    """The spans have to be flowhmr_core/segment.py's intervals, not a second convention."""

    def test_the_bounds_are_the_plan_the_clip_was_cut_with(self):
        cuts = segment.plan(48, 20, 8)
        self.assertEqual(cuts, [(0, 20), (12, 32), (24, 44), (36, 48)], "the fixture plan moved")
        takes = _takes(MOTION, cuts)
        joined, _ = _concat(*takes, segments=len(cuts), blend_frames=8)
        self.assertEqual([tuple(pair) for pair in joined["segment_bounds"]], cuts,
                         "a joined long shot does not report the slices it was cut into")
        self.assertEqual(joined["rot6d"].shape[1], cuts[-1][1],
                         "the shared frames are counted once")
        self.assertEqual(sum(stop - start for start, stop in cuts) - 8 * (len(cuts) - 1),
                         joined["rot6d"].shape[1])

    def test_every_span_keeps_the_length_of_the_take_it_came_from(self):
        cuts = segment.plan(48, 20, 8)
        takes = _takes(MOTION, cuts)
        joined, _ = _concat(*takes, segments=len(cuts), blend_frames=8)
        for (start, stop), take in zip(joined["segment_bounds"], takes):
            with self.subTest(span=(start, stop)):
                self.assertEqual(stop - start, take["rot6d"].shape[1])


@unittest.skipIf(MOTION is None, NO_FIXTURE)
class ResampleTimeBaseTest(unittest.TestCase):
    def test_doubling_the_frames_doubles_the_rate_and_keeps_the_duration(self):
        out, = postprocess.FlowHMRMotionResample.execute(MOTION, 96).args
        self.assertEqual(out["rot6d"].shape[1], 96)
        self.assertEqual(out["fps"], 60.0, "the frames were retimed, the rate has to say so")
        self.assertAlmostEqual(48 / 30.0, 96 / out["fps"], places=12)

    def test_an_explicit_rate_retimes_instead(self):
        out, = postprocess.FlowHMRMotionResample.execute(MOTION, 96, 24.0).args
        self.assertEqual(out["fps"], 24.0)
        self.assertAlmostEqual(96 / 24.0, 4.0, places=9)

    def test_the_same_count_leaves_the_rate_alone(self):
        out, = postprocess.FlowHMRMotionResample.execute(MOTION, 48).args
        self.assertEqual(out["fps"], 30.0)


@unittest.skipIf(BODY is None, NO_BODY)
@unittest.skipIf(MOTION is None, NO_FIXTURE)
class SegmentTableTest(unittest.TestCase):
    def _joined(self):
        takes = _takes(MOTION, [(0, 16), (16, 32), (32, 48)])
        joined, _ = _concat(takes[0], takes[1], takes[2], segments=3)
        return joined, takes

    def _rows(self, report):
        lines = report.splitlines()
        rows = [line.split() for line in lines[2:]]
        return lines, [row for row in rows if row[0].isdigit() or row[0] == "all"]

    def test_one_row_per_segment_and_one_for_the_clip(self):
        joined, _ = self._joined()
        report, = postprocess.FlowHMRMotionSegments.execute(joined, BODY).args
        lines, rows = self._rows(report)
        self.assertIn("3 segment(s)", lines[0])
        self.assertEqual([row[0] for row in rows], ["0", "1", "2", "all"])
        self.assertEqual([row[1] for row in rows], ["16", "16", "16", "48"])
        self.assertEqual([row[-1] for row in rows[:3]], ["in-segment"] * 3)
        self.assertEqual(" ".join(rows[3][-3:]), "across 2 seam(s)")

    def test_the_numbers_are_the_ones_summarize_prints(self):
        joined, _ = self._joined()
        report, = postprocess.FlowHMRMotionSegments.execute(joined, BODY).args
        _, rows = self._rows(report)
        values, _ = metrics.summarize(_cut(joined, 16, 32), BODY, 30.0)
        middle = rows[1]
        self.assertAlmostEqual(float(middle[2]), values["slip_p95_cm"], places=3)
        self.assertAlmostEqual(float(middle[4]), values["jitter"], places=4)

    def test_a_motion_nobody_cut_says_so_and_measures_the_whole_clip(self):
        take, = postprocess.FlowHMRMotionTrim.execute(MOTION, 0, 16).args
        report, = postprocess.FlowHMRMotionSegments.execute(take, BODY).args
        lines, rows = self._rows(report)
        self.assertEqual([row[0] for row in rows], ["0"])
        self.assertIn("no segment_bounds", lines[-1])

    def test_the_spans_reach_the_export_node(self):
        joined, _ = self._joined()
        self.assertEqual(len(joined["segment_bounds"]), 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "takes.npz"
            written, report = exporting.FlowHMRExportNPZ.execute(joined, BODY, str(path), 0).args
            self.assertTrue(Path(written).is_file(), report)
            self.assertIn("48 frames", report)
            back, info = export.read_npz(path, 0, 0.0)
        self.assertEqual(back["rot6d"].shape[1], 48)
        self.assertEqual(len(joined["segment_bounds"]), 3,
                         "the export node consumed the spans instead of reading them")


if __name__ == "__main__":
    unittest.main()
