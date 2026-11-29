"""Closed-form checks on flowhmr_core.metrics: a known motion in, the same number out.

Every row in metrics.ROWS is our own geometric definition, and none of them has
been lined up with an outside tool (see docs/metrics.md, status analytic-only).
What can be pinned without one is that each reading recovers an input whose value
is known on paper, so a later change to the arithmetic has to break a stated
expectation instead of quietly moving every "improvement 30%" claim:

* slip is planted foot travel per frame at 30 fps, so a foot sliding at v m/s
  reads 100*v/30 cm whatever the sampling rate;
* jitter, jerk and root_accel are finite differences of the joint tracks, and the
  third difference of a cubic, the second of a parabola, are exact on every frame;
* body tilt is the angle between the hip-shoulder axis and world +Y;
* penetration is the distance from the support plane to the lowest skinned foot
  vertex, so a body sunk by d reads 100*d cm.

The expected value in each test is derived in its docstring from the definition
and the input, never copied from a run of the metric.  Where a number reads the
mesh, the SMPL-H body model is the ground truth for the geometry (it is the skin
being measured) and metrics.py is not consulted to decide what the answer is.

    python -m unittest discover -s tests -p "test_metrics_analytic.py" -v
    python tests/test_metrics_analytic.py -v
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


# nodes/_support reads the model folders while importing, and there is no ComfyUI
# process behind this test.
_folder_paths = sys.modules.setdefault("folder_paths", types.ModuleType("folder_paths"))
if not hasattr(_folder_paths, "get_folder_paths"):
    _folder_paths.get_folder_paths = lambda name: []
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
if "ysc_flowhmr.nodes" not in sys.modules:
    # nodes/__init__.py is the ComfyUI registration table and imports comfy_api,
    # which is not installed outside a running ComfyUI; nodes/metrics.py itself only
    # needs torch, numpy and its siblings.  Registering the package without running
    # its __init__ keeps the report assertion running instead of skipped.
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

metrics = importlib.import_module("ysc_flowhmr.flowhmr_core.metrics")
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")
geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
try:
    node_metrics = importlib.import_module("ysc_flowhmr.nodes.metrics")
except ImportError:  # a core-only checkout, where the node layer has no dependencies
    node_metrics = None

BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")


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


BODY_FILE = _body_file()
BODY = None if BODY_FILE is None else smpl.load_body(BODY_FILE)
NO_BODY = "neutral SMPL-H model not found: set FLOWHMR_MODELS_ROOT to the models folder"
NO_NODE = "the node layer needs ComfyUI at import time: this is a core-only checkout"

JOINTS = 52
FRAMES = 31
FPS = 30.0
# This pack reads the 6D as three (x, y) pairs, so the identity rotation is
# [1, 0, 0, 1, 0, 0]: first column (1, 0, 0), second column (0, 1, 0).
REST = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
FOOT = list(metrics.FOOT_POINTS)


def motion(frames=FRAMES, trans=None, shapes=None, rot6d=None):
    """A rest-pose clip: every joint at the identity rotation, no ground offset."""
    out = {
        "rot6d": REST.repeat(1, frames, JOINTS, 1) if rot6d is None else rot6d,
        "shapes": torch.zeros(1, 16) if shapes is None else shapes,
    }
    if trans is not None:
        out["trans"] = trans
    return out


def planted(frames=FRAMES):
    return torch.ones(1, frames, 4)


def slide(speed, fps, frames=FRAMES, height=-0.22):
    """Foot points on one height, travelling speed m/s along +X; body stands still."""
    joints = torch.zeros(1, frames, JOINTS, 3)
    travelled = torch.arange(frames, dtype=torch.float64) * (speed / fps)
    joints[0, :, FOOT, 0] = travelled.float()[:, None]
    joints[0, :, FOOT, 1] = height
    return joints


def track(frames, values):
    """Every joint on the same track along X, which is what the averages read."""
    joints = torch.zeros(1, frames, JOINTS, 3)
    joints[0, :, :, 0] = values.float()[:, None]
    return joints


def tilted(degrees, frames=7):
    """Hips at the origin, shoulders at (sin t, cos t, 0), so the axis is t off +Y."""
    angle = math.radians(degrees)
    joints = torch.zeros(1, frames, JOINTS, 3)
    joints[0, :, list(metrics.SHOULDER_JOINTS), 0] = math.sin(angle)
    joints[0, :, list(metrics.SHOULDER_JOINTS), 1] = math.cos(angle)
    return joints


class Case(unittest.TestCase):
    """5% is the tolerance this suite is specified with; the arithmetic here is
    exact up to float32, so a wider miss than that is a changed definition."""

    tolerance = 0.05

    def close(self, value, expected, tolerance=None):
        span = abs(expected) * (self.tolerance if tolerance is None else tolerance)
        self.assertLessEqual(abs(value - expected), span,
                             f"{value!r} is not within {span:g} of {expected!r}")

    def near_zero(self, value, floor=1e-6):
        self.assertLessEqual(abs(value), floor, f"{value!r} is not zero")


class Slip(Case):
    """slip_p95_cm: travel of a foot point between two frames, both planted."""

    def test_a_constant_slide_reads_its_speed_per_frame_at_30_fps(self):
        """v m/s sampled at F fps moves the foot v/F m per frame; slip_cm scales
        the step by 100*F/30, so every sampled value is 100*v/F * F/30 = 100*v/30.
        The rate cancels, so one physical slide reads the same at 24, 30 and 60."""
        speed = 0.45
        for fps in (24.0, 30.0, 60.0):
            with self.subTest(fps=fps):
                joints = slide(speed, fps)
                contact = metrics.contact_mask(joints, planted())
                self.assertTrue(bool(contact.all()), "a planted slide must stay planted")
                slip = metrics.slip_cm(joints, contact, fps)
                self.close(slip["p95"], 100.0 * speed / 30.0)
                self.close(slip["mean"], 100.0 * speed / 30.0)
                self.close(slip["max"], 100.0 * speed / 30.0)

    def test_a_planted_foot_that_never_moves_reads_zero(self):
        """Zero travel on every planted pair: all samples are 0, so p95 is 0."""
        joints = slide(0.0, FPS)
        slip = metrics.slip_cm(joints, metrics.contact_mask(joints, planted()), FPS)
        self.near_zero(slip["p95"])
        self.near_zero(slip["max"])

    def test_a_step_is_not_a_slide(self):
        """Only pairs planted at both ends count.  The foot is parked for nine
        frames, covers 60 cm over three airborne frames, then parks again: every
        counted pair has zero travel, so p95 stays 0 however far the foot moved."""
        joints = torch.zeros(1, FRAMES, JOINTS, 3)
        joints[0, :, FOOT, 1] = -0.22
        joints[0, 10:13, FOOT, 0] = torch.tensor([0.2, 0.4, 0.6])[:, None]
        joints[0, 13:, FOOT, 0] = 0.6
        contacts = planted()
        contacts[0, 10:13] = 0.0
        slip = metrics.slip_cm(joints, metrics.contact_mask(joints, contacts), FPS)
        self.near_zero(slip["p95"])
        self.near_zero(slip["max"])

    def test_a_slide_faster_than_the_swing_gate_is_dropped(self):
        """Known bias, written down in docs/metrics.md: contact_mask calls a foot
        moving more than swing_speed (5 cm) in one frame airborne.  At 30 fps that
        is 1.5 m/s, so a 2 m/s slide reads 0 cm instead of 6.67 cm.  The row is
        blind to slip above the gate, not merely insensitive."""
        joints = slide(2.0, FPS)
        contact = metrics.contact_mask(joints, planted())
        self.assertFalse(bool(contact.any()))
        self.near_zero(metrics.slip_cm(joints, contact, FPS)["p95"])


class Smoothness(Case):
    """jitter / jerk / root_accel: finite differences of the joint tracks."""

    def test_a_cubic_track_has_an_exact_third_difference(self):
        """p(t) = c*t^3/6.  The stencil p(t+3)-3p(t+2)+3p(t+1)-p(t) is the third
        forward difference with step h = 1/fps, and for a cubic that is exactly
        c*h^3 on every frame.  jitter is the norm times fps^3/10, so the mean is
        c*h^3*fps^3/10 = c/10 at any sampling rate."""
        rate = 2.0
        for fps, frames in ((30.0, 31), (120.0, 121)):
            with self.subTest(fps=fps):
                seconds = torch.arange(frames, dtype=torch.float64) / fps
                values = metrics.smoothness(track(frames, rate * seconds ** 3 / 6.0), fps)
                self.close(values["jitter"], rate / 10.0)

    def test_a_parabola_track_has_an_exact_second_difference(self):
        """p(t) = a*t^2/2.  The second difference with step h is exactly a*h^2, so
        jerk (mean over all joints) and root_accel (root joint alone) both read
        a*h^2*fps^2 = a."""
        accel = 1.5
        seconds = torch.arange(FRAMES, dtype=torch.float64) / FPS
        values = metrics.smoothness(track(FRAMES, accel * seconds ** 2 / 2.0), FPS)
        self.close(values["jerk"], accel)
        self.close(values["root_accel"], accel)

    def test_only_the_root_accelerating_separates_the_two_rows(self):
        """Same parabola, root joint only: root_accel is still a, while jerk
        averages one moving joint over the 52 in the skeleton, so it reads a/52."""
        accel = 1.5
        seconds = torch.arange(FRAMES, dtype=torch.float64) / FPS
        joints = torch.zeros(1, FRAMES, JOINTS, 3)
        joints[0, :, 0, 0] = (accel * seconds ** 2 / 2.0).float()
        values = metrics.smoothness(joints, FPS)
        self.close(values["root_accel"], accel)
        self.close(values["jerk"], accel / JOINTS)

    def test_a_still_clip_is_smooth(self):
        values = metrics.smoothness(torch.zeros(1, FRAMES, JOINTS, 3), FPS)
        for key in ("jitter", "jerk", "root_accel"):
            self.near_zero(values[key])

    def test_too_few_frames_report_zero(self):
        """The four point stencil needs four frames.  Below that there is no
        reading, and the row says 0 rather than inventing one."""
        values = metrics.smoothness(torch.zeros(1, 3, JOINTS, 3), FPS)
        self.assertEqual(values, {"jitter": 0.0, "jerk": 0.0, "root_accel": 0.0})


class Tilt(Case):
    """body_tilt_*_deg: angle between the hip-shoulder axis and world +Y."""

    def test_a_fabricated_axis_reads_its_own_angle(self):
        """Hips at the origin, shoulders at (sin t, cos t, 0): the normalized axis
        is exactly t degrees from +Y, and every frame carries the same angle, so
        median and p95 are both t."""
        for degrees in (0.0, 30.0, 60.0, 120.0):
            with self.subTest(degrees=degrees):
                values = metrics.body_tilt(tilted(degrees))
                self.close(values["median_deg"], degrees, tolerance=1e-3)
                self.close(values["p95_deg"], degrees, tolerance=1e-3)

    def test_translation_does_not_change_the_angle(self):
        """The row is defined on the difference of two joint pairs, so moving the
        whole body by metres must leave the reading untouched."""
        moved = tilted(30.0) + torch.tensor([5.0, -3.0, 2.0])
        self.close(metrics.body_tilt(moved)["median_deg"], 30.0, tolerance=1e-3)


class Calibration(unittest.TestCase):
    """The block that says how far the rows above have been checked."""

    def test_the_block_says_what_was_checked(self):
        block = metrics.CALIBRATION
        self.assertEqual(block["status"], "analytic-only")
        self.assertIsNone(block["dataset"], "no outside dataset has been used yet")
        self.assertRegex(block["date"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertTrue(block["notes"])
        self.assertTrue((ROOT / block["source"]).is_file(),
                        f"{block['source']} must exist: it is the only definition")

    def test_only_two_statuses_are_defined(self):
        self.assertIn(metrics.CALIBRATION["status"], ("analytic-only", "externally-validated"))


@unittest.skipUnless(BODY is not None, NO_BODY)
class Skinned(Case):
    """The rows that read the mesh, measured against the body model itself."""

    def lowest(self, clip):
        """(lowest vertex, its id) over the whole mesh: an independent path to the
        point the metric skins, so the answer does not come from metrics.py."""
        verts = BODY.vertices(clip["rot6d"], clip["shapes"], clip.get("trans"), chunk=64)[..., 1]
        flat = verts.reshape(-1)
        vertex = int(flat.argmin()) % flat.shape[-1]
        return float(flat.min()), vertex

    def test_the_rest_pose_touches_its_own_floor(self):
        """Every frame of a still clip has the same foot minimum, so the fifth
        percentile the auto floor takes is that minimum: no frame lies below it,
        penetration is 0, and the median distance to it is 0."""
        clip = motion(9)
        lowest, vertex = self.lowest(clip)
        self.assertGreater(float(BODY.lbs_weights[vertex, FOOT].sum()), 0.5,
                           "the deepest vertex must be one the foot skin covers")
        values, _ = metrics.summarize(clip, BODY, FPS)
        self.near_zero(values["penetration_max_cm"])
        self.near_zero(values["float_cm"])
        self.assertAlmostEqual(values["floor_m"], round(lowest, 4), places=4)

    def test_a_body_sunk_by_d_reads_d_cm(self):
        """Pinning the plane at the rest-pose foot minimum and moving the body down
        by d puts the lowest vertex exactly d below it: penetration is 100*d and
        the median float, -d, is -100*d."""
        plane = float(self.lowest(motion(9))[0])
        depth = 0.03
        sunk = motion(9, trans=torch.zeros(1, 9, 3) + torch.tensor([0.0, -depth, 0.0]))
        values, _ = metrics.summarize(sunk, BODY, FPS, plane)
        self.close(values["penetration_max_cm"], 100.0 * depth)
        self.close(values["float_cm"], -100.0 * depth)
        self.assertEqual(values["penetration_frames"], 9)
        self.assertEqual(values["penetration_frames_over_1cm"], 9)

    def test_a_long_clip_chunks_the_skinning_without_losing_a_frame(self):
        """The foot skin is skinned VERTEX_CHUNK frames at a time.  A clip two
        chunks long must still read the same depth as a short one, so the chunk
        boundary cannot drop the deepest frame."""
        frames = 2 * metrics.VERTEX_CHUNK + 1
        plane = float(self.lowest(motion(frames))[0])
        depth = 0.02
        sunk = motion(frames, trans=torch.zeros(1, frames, 3) + torch.tensor([0.0, -depth, 0.0]))
        values, _ = metrics.summarize(sunk, BODY, FPS, plane)
        self.close(values["penetration_max_cm"], 100.0 * depth)

    def test_a_floating_clip_cannot_penetrate(self):
        """Above the plane the depth clamps at 0 and the reading moves to
        float_cm: a body raised by d reads 0 penetration and +100*d float."""
        plane = float(self.lowest(motion(9))[0])
        lift = 0.02
        raised = motion(9, trans=torch.zeros(1, 9, 3) + torch.tensor([0.0, lift, 0.0]))
        values, _ = metrics.summarize(raised, BODY, FPS, plane)
        self.near_zero(values["penetration_max_cm"])
        self.close(values["float_cm"], 100.0 * lift)
        self.assertEqual(values["penetration_frames"], 0)

    def test_the_rest_pose_has_no_bone_error(self):
        """Bone lengths are read from the same shaped rest skeleton that is posed,
        and the rest pose is that skeleton: only float32 rounding is left."""
        self.assertLess(metrics.bone_error(BODY, motion(5))["max_mm"], 1e-2)

    def test_rigid_motion_cannot_stretch_a_bone(self):
        """Random rotations and a random translation are rigid: every bone keeps
        its length, so the error stays at the rounding floor."""
        generator = torch.Generator().manual_seed(11)
        quat = torch.randn(1, 9, JOINTS, 4, generator=generator)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        rot6d = geometry.rotation_matrix_to_rot6d(geometry.quaternion_to_rotation_matrix(quat))
        trans = torch.randn(1, 9, 3, generator=generator) * 0.3
        values = metrics.bone_error(BODY, motion(9, trans=trans, rot6d=rot6d))
        self.assertLess(values["max_mm"], 1e-2)

    def test_bone_error_is_blind_to_the_shape_vector(self):
        """Known limit, written down in docs/metrics.md: the rest side is shaped
        with the same betas as the posed side, so a wrong shape vector cancels.
        Betas of one still read as no error, which is why the row cannot be used
        to judge a body scale."""
        self.assertLess(metrics.bone_error(BODY, motion(5, shapes=torch.ones(1, 16)))["max_mm"], 1e-2)

    def test_the_rest_pose_carries_the_neutral_offset(self):
        """The neutral rest skeleton puts the shoulders slightly behind the hips,
        so the absolute tilt starts at ~4.2 degrees instead of 0 and only deltas
        against a reference mean anything."""
        joints = BODY.joints(motion(1)["rot6d"], torch.zeros(1, 16), None)
        self.assertAlmostEqual(metrics.body_tilt(joints)["median_deg"], 4.2348, delta=0.02)


@unittest.skipUnless(BODY is not None, NO_BODY)
class Summary(Case):
    """summarize() is the only entry point a node uses, so its key surface is a
    contract: the numeric rows may not appear or disappear by accident."""

    NUMERIC_KEYS = {
        "frames", "seconds", "batch", "fps", "floor_mode", "floor_m", "float_cm",
        "contact_ratio", "slip_p95_cm", "slip_mean_cm", "slip_max_cm",
        "penetration_max_cm", "penetration_frames_over_1cm", "penetration_frames",
        "jitter", "jerk", "root_accel", "body_tilt_median_deg", "body_tilt_p95_deg",
        "bone_error_mean_mm", "bone_error_max_mm",
    }

    def test_every_reported_key_is_still_there(self):
        values, _ = metrics.summarize(motion(9), BODY, FPS)
        self.assertEqual(set(values), self.NUMERIC_KEYS | {"calibration"})

    def test_calibration_rides_along_as_a_copy(self):
        values, _ = metrics.summarize(motion(9), BODY, FPS)
        self.assertEqual(values["calibration"], metrics.CALIBRATION)
        self.assertIsNot(values["calibration"], metrics.CALIBRATION)
        values["calibration"]["status"] = "externally-validated"
        again, _ = metrics.summarize(motion(9), BODY, FPS)
        self.assertEqual(again["calibration"]["status"], "analytic-only")


@unittest.skipUnless(BODY is not None and node_metrics is not None,
                     NO_BODY if node_metrics is not None else NO_NODE)
class Report(Case):
    """The node's report is the metrics report plus one line, and nothing else."""

    def test_the_calibration_line_is_added_and_no_other_line_moves(self):
        clip = motion(9)
        report = node_metrics.FlowHMRMotionMetrics().execute(clip, BODY).args[0]
        _, base = metrics.summarize(clip, BODY, 30.0)
        self.assertTrue(report.startswith(base), "the measured rows must be untouched")
        self.assertEqual(report[len(base):], "\n  calibration: analytic-only (source: docs/metrics.md)")


if __name__ == "__main__":
    unittest.main()
