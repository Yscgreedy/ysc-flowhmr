"""Two implementations of the same definitions, run side by side.

The rows in docs/metrics.md are a specification.  This file turns that
specification into a second, independent implementation - plain NumPy, written
from the text, importing nothing from flowhmr_core.metrics and sharing no code
with it - and runs both on the same motions:

* the production rows come from metrics.summarize, which is what a node reports;
* the reference rows come from the block between the two sentinels below;
* every row is compared at the 1% level, and a row that misses is not left as
  "they differ": the harness re-runs the reference under the conventions the
  document leaves open (even-length median, the first frame's contact evidence)
  and either names the convention that explains it, or calls it an arithmetic
  error.

Where the document is silent, the reference takes the textbook reading and the
alternative stays available as a switch.  That is deliberate: a difference the
document cannot settle is a documentation defect, and it has to come out of this
file as one instead of being silently absorbed.

    python -m unittest discover -s tests -p "test_metrics_reference.py" -v
    python tests/test_metrics_reference.py          # prints the comparison table

The tables printed by the second form are the M1b deliverable; the unittest form
asserts the verdicts so a later change cannot quietly turn an explained row into
an unexplained one.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import math
import os
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


_folder_paths = sys.modules.setdefault("folder_paths", types.ModuleType("folder_paths"))
if not hasattr(_folder_paths, "get_folder_paths"):
    _folder_paths.get_folder_paths = lambda name: []
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)

metrics = importlib.import_module("ysc_flowhmr.flowhmr_core.metrics")   # production side only
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")
geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")

BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")
OUTPUT_DIR = Path(os.environ.get("FLOWHMR_OUTPUT_DIR", r"E:/ComfyUI-aki-v3/ComfyUI/output/flowhmr"))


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


# <reference>
# Written from docs/metrics.md alone.  NumPy only: this block must not import or
# call the production module, and it must not be a transcript of it - the point
# is a second opinion, not a second copy.  It also does not round: the
# production rows are rounded for the report and the harness carries that
# rounding as its own allowance instead of hiding it inside the comparison.
import numpy as np

FOOT_JOINTS = (7, 10, 8, 11)        # section 2: left ankle, left toe, right ankle, right toe
SHOULDER_JOINTS = (16, 17)          # section 7
HIP_JOINTS = (1, 2)                 # section 7
CONTACT_PROBABILITY = 0.5           # section 1
CONTACT_HEIGHT_M = 0.05             # section 1
CONTACT_TRAVEL_M = 0.05             # section 1
FOOT_WEIGHT_MASS = 0.5              # section 3: a vertex the four foot joints dominate
REFERENCE_FPS = 30.0                # section 2: the frame the slip is scaled to
NOISE_FLOOR_MM = 1e-3               # section 8: float32 rounding, three orders under damage

# Conventions the document leaves open.  The first value is the textbook
# reading and what the reference uses by default; the second is what the
# production code happens to do, kept so a difference can be named.
DEFAULT_CONVENTIONS = {"median": "average", "first_frame": "still"}
ALTERNATE_CONVENTIONS = {"median": "low", "first_frame": "borrow"}


def median(values, convention="average"):
    """Section 3 and 7: the middle of the clip.

    With an even number of samples "the middle" is either the average of the two
    central values (the usual definition) or the lower one (what torch.median
    returns).  docs/metrics.md does not say which, so both exist here.
    """
    ordered = np.sort(np.asarray(values, dtype=np.float64).ravel())
    if ordered.size == 0:
        return 0.0
    middle = ordered.size // 2
    if ordered.size % 2:
        return float(ordered[middle])
    if convention == "low":
        return float(ordered[middle - 1])
    return float(0.5 * (ordered[middle - 1] + ordered[middle]))


def percentile(values, percent):
    """Sections 2 and 3: linear interpolation between the two nearest samples."""
    return float(np.percentile(np.asarray(values, dtype=np.float64), percent, method="linear"))


def planted_mask(joints, probabilities, first_frame="still"):
    """(batch, frames, 4) bool, section 1.

    A foot point is planted where the predicted probability clears 0.5, the foot
    is within 5 cm of the clip's lowest foot point, and no point of that foot
    moved more than 5 cm since the previous frame.  Frame 0 has no previous
    frame: the reference leaves it planted (nothing is known to have moved), the
    production code borrows the 0 -> 1 step from the future.
    """
    joints = np.asarray(joints, dtype=np.float64)
    feet = joints[:, :, list(FOOT_JOINTS), :]
    batch, frames = feet.shape[:2]
    if probabilities is None:
        if frames < 2:
            return np.zeros((batch, frames, 4), dtype=bool)
        step = np.linalg.norm(np.diff(feet, axis=1), axis=-1)
        still = step <= 0.05 * np.median(step)
        first = still[:, :1]
        still = np.concatenate([first, still], axis=1)
        return still

    probability = np.asarray(probabilities, dtype=np.float64) > CONTACT_PROBABILITY
    pair_low = feet[..., 1].reshape(batch, frames, 2, 2).min(axis=-1)
    grounded = pair_low <= pair_low.min(axis=(1, 2), keepdims=True) + CONTACT_HEIGHT_M
    still = np.ones((batch, frames, 2), dtype=bool)
    if frames > 1:
        step = np.linalg.norm(np.diff(feet[:, :, :, [0, 2]], axis=1), axis=-1)
        moved = step.reshape(batch, frames - 1, 2, 2).max(axis=-1) <= CONTACT_TRAVEL_M
        still[:, 1:] = moved
        still[:, 0] = moved[:, 0] if first_frame == "borrow" else True
    foot = np.repeat(grounded & still, 2, axis=-1)
    return probability & foot


def slip(joints, probabilities, fps, first_frame="still"):
    """Sections 1-2: planted foot travel per frame, scaled to 30 fps, in cm.

    v m/s at F fps moves the foot v/F per frame; the 100*fps/30 factor turns that
    into 100*v/30 cm whatever F is - but only when fps is the true rate (see the
    erratum in docs/metrics.md section 10.1).
    """
    joints = np.asarray(joints, dtype=np.float64)
    feet = joints[:, :, list(FOOT_JOINTS), :][..., [0, 2]]
    contact = planted_mask(joints, probabilities, first_frame)
    step = np.linalg.norm(np.diff(feet, axis=1), axis=-1) * (100.0 * float(fps) / REFERENCE_FPS)
    held = (contact[:, 1:] & contact[:, :-1]).reshape(-1)
    values = step.reshape(-1)[held]
    if values.size == 0:
        return {"p95": 0.0, "mean": 0.0, "max": 0.0}
    return {"p95": percentile(values, 95.0), "mean": float(values.mean()),
            "max": float(values.max())}


def penetration(lowest, floor=None, convention="average"):
    """Section 3: how far the lowest foot point sits under the support plane.

    lowest is (batch, frames) metres.  With no plane given, the document derives
    one from the clip as the 5th percentile of those values; the depth is the
    clamped distance below it, and float_cm is the median signed distance.
    """
    lowest = np.asarray(lowest, dtype=np.float64)
    plane = percentile(lowest.ravel(), 5.0) if floor is None else float(floor)
    depth = np.clip(plane - lowest, 0.0, None)
    return {
        "penetration_max_cm": float(depth.max()) * 100.0,
        "frames_over_1cm": int((depth > 0.01).sum()),
        "count": int((depth > 0.0).sum()),
        "floor": plane,
        "float_cm": median(lowest - plane, convention) * 100.0,
    }


def smoothness(joints, fps):
    """Sections 4-6: the finite differences of the joint tracks.

    jitter is the third forward difference (np.diff applied three times), jerk
    the second, root_accel the second on joint 0 alone.  The norms are averaged
    over every joint and frame; jitter carries the documented 1/10 scale.
    """
    pose = np.asarray(joints, dtype=np.float64)
    if pose.shape[1] < 4:
        return {"jitter": 0.0, "jerk": 0.0, "root_accel": 0.0}
    third = np.diff(pose, n=3, axis=1)
    second = np.diff(pose, n=2, axis=1)
    return {
        "jitter": float(np.linalg.norm(third, axis=-1).mean()) * float(fps) ** 3 / 10.0,
        "jerk": float(np.linalg.norm(second, axis=-1).mean()) * float(fps) ** 2,
        "root_accel": float(np.linalg.norm(second[:, :, 0, :], axis=-1).mean()) * float(fps) ** 2,
    }


def body_tilt(joints, convention="average"):
    """Section 7: the hip-to-shoulder axis against world +Y, in degrees."""
    joints = np.asarray(joints, dtype=np.float64)
    axis = joints[..., list(SHOULDER_JOINTS), :].mean(axis=-2) - joints[..., list(HIP_JOINTS), :].mean(axis=-2)
    cosine = axis[..., 1] / np.maximum(np.linalg.norm(axis, axis=-1), 1e-8)
    tilt = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).ravel()
    return {"median_deg": median(tilt, convention), "p95_deg": percentile(tilt, 95.0)}


def bone_error(rest_joints, posed_joints, parents):
    """Section 8: bone length now against the same bone in the shaped rest skeleton.

    rest_joints is (batch, joints, 3), posed_joints (batch, frames, joints, 3).
    """
    rest = np.asarray(rest_joints, dtype=np.float64)
    posed = np.asarray(posed_joints, dtype=np.float64)
    parents = np.asarray(parents)[1:]
    children = np.arange(1, rest.shape[-2])
    rest_length = np.linalg.norm(rest[:, children] - rest[:, parents], axis=-1)
    posed_length = np.linalg.norm(posed[:, :, children] - posed[:, :, parents], axis=-1)
    error = np.abs(posed_length - rest_length[..., None, :]) * 1000.0
    return {"mean_mm": float(error.mean()), "max_mm": float(error.max())}


def shaped_rest_joints(template, shape_directions, betas):
    """Section 8: j_template + sum over the betas of the shape directions."""
    template = np.asarray(template, dtype=np.float64)
    directions = np.asarray(shape_directions, dtype=np.float64)
    betas = np.asarray(betas, dtype=np.float64).reshape(-1, directions.shape[-1])
    return template[None] + np.einsum("bL,jkL->bjk", betas, directions)
# </reference>



METRICS = (
    ("slip_p95_cm", 4),
    ("penetration_max_cm", 4),
    ("float_cm", 4),
    ("jitter", 6),
    ("jerk", 6),
    ("root_accel", 6),
    ("body_tilt_median_deg", 4),
    ("body_tilt_p95_deg", 4),
    ("bone_error_mean_mm", 6),
    ("bone_error_max_mm", 6),
)

AGREES = "agrees"
ROUNDED = "agrees (rounding)"      # the gap is inside the half-unit the report rounds away
PRECISION = "agrees (precision)"   # bone_error below the float32 floor, so both are noise
AMBIGUITY = "definition ambiguity"
ERROR = "arithmetic error"
AGREEMENT = (AGREES, ROUNDED, PRECISION)


def rounding_allowance(metric, decimals):
    """Half a unit of the last digit the production row is reported at.

    A row is rounded before it is reported, so a gap smaller than that half unit
    is the rounding, not a difference in the arithmetic.
    """
    allowance = 0.5 * 10.0 ** (-decimals)
    if metric.startswith("bone_error"):
        allowance = max(allowance, NOISE_FLOOR_MM)
    return allowance


# How far float32 arithmetic inside production can move a row.  Tilt is computed
# in float32 degrees, the vertex minima are float32 metres, and the difference
# rows are promoted to float64 before the subtraction; a convention is only
# credited when it lands inside these widths plus the report rounding.
FLOAT32_SLOP = {
    "body_tilt_median_deg": 1e-3,
    "body_tilt_p95_deg": 1e-3,
    "float_cm": 1e-4,
    "penetration_max_cm": 1e-4,
    "slip_p95_cm": 1e-6,
    "jitter": 1e-12,
    "jerk": 1e-12,
    "root_accel": 1e-12,
    "bone_error_mean_mm": 0.0,
    "bone_error_max_mm": 0.0,
}


def diagnosis_allowance(metric, decimals):
    return rounding_allowance(metric, decimals) + FLOAT32_SLOP.get(metric, 0.0)


def relative_difference(production, reference):
    scale = max(abs(production), abs(reference))
    return 0.0 if scale < 1e-12 else abs(production - reference) / scale


class MotionCase:
    """One motion, both implementations, and the geometry they share.

    The body passes (joints, vertices, rest joints) are shared on purpose: they
    are the geometry the rows are defined on, already pinned by
    tests/test_metrics_analytic.py, and this file is about the arithmetic that
    sits on top of them.
    """

    def __init__(self, name, motion, fps):
        self.name = name
        self.fps = float(fps)
        self.motion = motion
        self.production = metrics.summarize(motion, BODY, self.fps)[0]
        self.joints = BODY.joints(motion["rot6d"], motion["shapes"], motion.get("trans")).detach().numpy()
        probabilities = motion.get("foot_contacts")
        self.probabilities = None if probabilities is None else probabilities.detach().numpy()
        vertices = BODY.vertices(motion["rot6d"], motion["shapes"], motion.get("trans")).detach().numpy()
        foot = (BODY.lbs_weights[:, list(FOOT_JOINTS)].sum(dim=-1) > FOOT_WEIGHT_MASS).numpy()
        self.lowest = vertices[..., 1][..., foot].min(axis=-1)
        self.rest = shaped_rest_joints(BODY.j_template.numpy(), BODY.j_shapedirs.numpy(),
                                       motion["shapes"].numpy())
        self.parents = BODY.parents.numpy()
        self._reference = {}

    def reference(self, conventions):
        """Every row, computed by the reference block under one set of conventions."""
        key = (conventions["median"], conventions["first_frame"])
        if key in self._reference:
            return self._reference[key]
        slip_values = slip(self.joints, self.probabilities, self.fps, conventions["first_frame"])
        depth = penetration(self.lowest, None, conventions["median"])
        rough = smoothness(self.joints, self.fps)
        tilt = body_tilt(self.joints, conventions["median"])
        bones = bone_error(self.rest, self.joints, self.parents)
        self._reference[key] = {
            "slip_p95_cm": slip_values["p95"],
            "penetration_max_cm": depth["penetration_max_cm"],
            "float_cm": depth["float_cm"],
            "jitter": rough["jitter"],
            "jerk": rough["jerk"],
            "root_accel": rough["root_accel"],
            "body_tilt_median_deg": tilt["median_deg"],
            "body_tilt_p95_deg": tilt["p95_deg"],
            "bone_error_mean_mm": bones["mean_mm"],
            "bone_error_max_mm": bones["max_mm"],
        }
        return self._reference[key]


def diagnose(case, metric, decimals):
    """The convention that turns this row from a miss into a match, if one does."""
    for conventions in (
        {"median": "low", "first_frame": "still"},
        {"median": "average", "first_frame": "borrow"},
        {"median": "low", "first_frame": "borrow"},
    ):
        reference = case.reference(conventions)[metric]
        if abs(case.production[metric] - reference) <= diagnosis_allowance(metric, decimals):
            changed = [name for name, value in conventions.items() if value != DEFAULT_CONVENTIONS[name]]
            return changed, float(reference)
    return None, None


def compare_case(case):
    """One row per metric: production value, reference value, gap, verdict."""
    base = case.reference(DEFAULT_CONVENTIONS)
    rows = []
    for metric, decimals in METRICS:
        production = float(case.production[metric])
        reference = float(base[metric])
        relative = relative_difference(production, reference)
        row = {"case": case.name, "metric": metric, "production": production,
               "reference": reference, "relative": relative, "cause": "", "matched": None}
        difference = abs(production - reference)
        if relative <= 0.01:
            row["verdict"] = AGREES
        elif difference <= rounding_allowance(metric, decimals):
            row["verdict"] = PRECISION if metric.startswith("bone_error") else ROUNDED
        else:
            changed, alternate = diagnose(case, metric, decimals)
            if changed is None:
                row["verdict"] = ERROR
            else:
                row["verdict"] = AMBIGUITY
                row["matched"] = alternate
                cause = []
                if "median" in changed:
                    cause.append("even-length median: the document does not say whether an even "
                                 "number of samples takes the average of the middle pair or the lower one")
                if "first_frame" in changed:
                    cause.append("frame 0 contact evidence: the document does not say what a frame "
                                 "with no predecessor is")
                row["cause"] = "; ".join(cause)
        rows.append(row)
    return rows


def synthetic_cases():
    """Three clips that are cheap to reason about, so the contact paths are covered."""
    identity = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    generator = torch.Generator().manual_seed(7)
    cases = []

    rest = {"rot6d": identity.repeat(1, 24, 52, 1), "shapes": torch.zeros(1, 16),
            "foot_contacts": torch.ones(1, 24, 4)}
    cases.append(MotionCase("synthetic rest", rest, 30.0))

    travel = torch.zeros(1, 24, 3)
    travel[0, :, 0] = torch.arange(24, dtype=torch.float32) * 0.01   # 1 cm per frame
    slide = {"rot6d": identity.repeat(1, 24, 52, 1), "shapes": torch.zeros(1, 16),
             "trans": travel, "foot_contacts": torch.ones(1, 24, 4)}
    cases.append(MotionCase("synthetic 1 cm/frame slide", slide, 30.0))

    quat = torch.randn(1, 24, 52, 4, generator=generator)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    shaken = {
        "rot6d": geometry.rotation_matrix_to_rot6d(geometry.quaternion_to_rotation_matrix(quat)),
        "shapes": torch.zeros(1, 16),
        "trans": torch.randn(1, 24, 3, generator=generator) * 0.05,
        "foot_contacts": torch.rand(1, 24, 4, generator=generator),
    }
    cases.append(MotionCase("synthetic shake", shaken, 30.0))
    return cases


def real_cases():
    """Every output/*.npz that still carries rot6d, the truth source of the pack."""
    cases = []
    if not OUTPUT_DIR.is_dir():
        return cases
    for path in sorted(OUTPUT_DIR.glob("*.npz")):
        with np.load(path) as archive:
            if "rot6d" not in archive.files:
                continue
            motion = {
                "rot6d": torch.from_numpy(np.ascontiguousarray(archive["rot6d"])[None].astype(np.float32)),
                "shapes": torch.from_numpy(np.ascontiguousarray(archive["betas"]).reshape(1, -1).astype(np.float32)),
                "trans": torch.from_numpy(np.ascontiguousarray(archive["trans"])[None].astype(np.float32)),
            }
            if "foot_contacts" in archive.files:
                motion["foot_contacts"] = torch.from_numpy(
                    np.ascontiguousarray(archive["foot_contacts"])[None].astype(np.float32))
            fps = float(archive["fps"]) if "fps" in archive.files else 30.0
        cases.append(MotionCase(path.stem, motion, fps))
    return cases


def all_rows():
    """Every comparison row over every available motion, in a stable order."""
    rows = []
    for case in synthetic_cases() + real_cases():
        rows.extend(compare_case(case))
    return rows


def worst_per_metric(rows):
    """(metric, worst row) for the report table, one line per metric."""
    worst = {}
    for row in rows:
        current = worst.get(row["metric"])
        if current is None or row["relative"] > current["relative"]:
            worst[row["metric"]] = row
    return [(metric, worst[metric]) for metric, _decimals in METRICS if metric in worst]


def format_report(rows):
    lines = ["metric                 production     reference      rel      case                     verdict"]
    for metric, row in worst_per_metric(rows):
        lines.append(f"{metric:22s} {row['production']:12.6g} {row['reference']:12.6g} "
                     f"{row['relative'] * 100:7.3f}%  {row['case']:24s} {row['verdict']}")
    counts = {name: sum(1 for row in rows if row["verdict"] == name)
              for name in (AGREES, ROUNDED, PRECISION, AMBIGUITY, ERROR)}
    lines.append("")
    lines.append(f"rows compared: {len(rows)}  " + "  ".join(f"{name}: {count}"
                                                          for name, count in counts.items()))
    if counts[AMBIGUITY]:
        by_metric = {}
        for row in rows:
            if row["verdict"] == AMBIGUITY:
                by_metric[row["metric"]] = by_metric.get(row["metric"], 0) + 1
        lines.append("  ambiguity by row: " + ", ".join(f"{metric} {count}"
                                                        for metric, count in sorted(by_metric.items())))
    misses = [row for row in rows if row["verdict"] == AMBIGUITY or row["verdict"] == ERROR]
    if misses:
        lines.append("")
        lines.append("rows outside the 1% tolerance:")
        for row in misses:
            matched = "" if row["matched"] is None else f" -> {row['matched']:.6g} with the other convention"
            lines.append(f"  {row['case']:24s} {row['metric']:22s} production {row['production']:12.6g} "
                         f"reference {row['reference']:12.6g}{matched}")
            lines.append(f"  {'':24s} {row['verdict']}: {row['cause'] or 'no convention explains it'}")
    return "\n".join(lines)


@unittest.skipUnless(BODY is not None, NO_BODY)
class Independence(unittest.TestCase):
    """The reference has to be a second opinion, and that is checkable."""

    def test_the_reference_block_does_not_reach_for_the_production_module(self):
        source = Path(__file__).resolve().read_text(encoding="utf-8")
        block = source.split("# <reference>", 1)[1].split("# </reference>", 1)[0]
        tree = ast.parse(block)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("flowhmr_core", alias.name)
                    self.assertNotEqual(alias.name, "metrics")
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn("flowhmr_core", node.module or "")
            if isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "metrics", "the reference may not call the production code")
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                self.assertNotEqual(node.value.id, "metrics")

    def test_the_reference_covers_every_row(self):
        for name in ("slip", "penetration", "smoothness", "body_tilt", "bone_error"):
            with self.subTest(name=name):
                self.assertTrue(callable(globals()[name]))
        self.assertEqual([metric for metric, _decimals in METRICS], [row[0] for row in metrics.ROWS])


@unittest.skipUnless(BODY is not None, NO_BODY)
class Comparison(unittest.TestCase):
    """Both implementations, the same motions, every row judged."""

    @classmethod
    def setUpClass(cls):
        cls.rows = all_rows()

    def test_the_synthetic_cases_are_all_compared(self):
        names = {row["case"] for row in self.rows if row["case"].startswith("synthetic")}
        self.assertEqual(len(names), len(synthetic_cases()))

    def test_no_row_is_an_unexplained_arithmetic_error(self):
        errors = [row for row in self.rows if row["verdict"] == ERROR]
        self.assertEqual(errors, [], "rows nobody can explain:\n" + format_report(self.rows))

    def test_every_difference_names_the_convention_it_is_about(self):
        for row in self.rows:
            if row["verdict"] == AMBIGUITY:
                with self.subTest(case=row["case"], metric=row["metric"]):
                    self.assertTrue(row["cause"])
                    self.assertIsNotNone(row["matched"], "the other convention has to reproduce the number")

    def test_the_rows_mostly_agree(self):
        agree = sum(1 for row in self.rows if row["verdict"] in AGREEMENT)
        self.assertGreaterEqual(agree / len(self.rows), 0.9,
                                "more than a tenth of the rows need a convention to line up:\n"
                                + format_report(self.rows))

    def test_every_metric_agrees_somewhere(self):
        seen = {row["metric"] for row in self.rows if row["verdict"] in AGREEMENT}
        self.assertEqual(seen, {metric for metric, _decimals in METRICS},
                         "a metric that never agrees was not compared")


@unittest.skipUnless(BODY is not None, NO_BODY)
class EvenMedian(unittest.TestCase):
    """The reading M1b settled, on the textbook example [1, 2, 3, 4].

    Four samples have no single middle: the average of the two central values is
    2.5 and the lower one is 2.  docs/metrics.md section 3 and section 7 say
    "median", numpy says 2.5, and the report now says 2.5 as well.
    """

    def test_float_cm_takes_the_two_middle_average(self):
        """Four frames whose lowest foot point sits 1, 2, 3 and 4 cm above the
        plane; the row is 100 * median(lowest - plane) in cm, so 2.5."""
        plane = float(BODY.vertices(torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).repeat(1, 1, 52, 1),
                                    torch.zeros(1, 16), None)[..., 1].min())
        lift = torch.tensor([0.01, 0.02, 0.03, 0.04])
        trans = torch.zeros(1, 4, 3)
        trans[0, :, 1] = lift
        motion = {"rot6d": torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).repeat(1, 4, 52, 1),
                  "shapes": torch.zeros(1, 16), "trans": trans}
        values, _ = metrics.summarize(motion, BODY, 30.0, plane)
        self.assertAlmostEqual(values["float_cm"], float(np.median([1.0, 2.0, 3.0, 4.0])), places=3)

    def test_body_tilt_median_takes_the_two_middle_average(self):
        """Four frames tilted 1, 2, 3 and 4 degrees: the axis is fabricated, so the
        angle is exact and the median has to be 2.5."""
        joints = torch.zeros(1, 4, 52, 3)
        for frame, degrees in enumerate((1.0, 2.0, 3.0, 4.0)):
            angle = math.radians(degrees)
            joints[0, frame, list(SHOULDER_JOINTS), 0] = math.sin(angle)
            joints[0, frame, list(SHOULDER_JOINTS), 1] = math.cos(angle)
        self.assertAlmostEqual(metrics.body_tilt(joints)["median_deg"],
                               float(np.median([1.0, 2.0, 3.0, 4.0])), places=3)


@unittest.skipUnless(BODY is not None, NO_BODY)
class RealMotions(unittest.TestCase):
    """The real exports, when this install has them."""

    @classmethod
    def setUpClass(cls):
        cls.cases = real_cases()

    def test_the_outputs_are_there(self):
        if not self.cases:
            self.skipTest(f"no rot6d export under {OUTPUT_DIR}")
        self.assertGreaterEqual(len(self.cases), 5)

    def test_bone_error_reads_noise_on_every_real_export(self):
        """No export in this corpus has a damaged skeleton, so bone_error sits at
        the float32 floor on all of them (about 1e-4 mm) and this data cannot
        validate the row: both implementations are reading rounding, not damage.
        That is why the analytic suite's rigid-motion case is the row's real test."""
        if not self.cases:
            self.skipTest(f"no rot6d export under {OUTPUT_DIR}")
        for case in self.cases:
            reference = case.reference(DEFAULT_CONVENTIONS)
            for metric in ("bone_error_mean_mm", "bone_error_max_mm"):
                with self.subTest(case=case.name, metric=metric):
                    self.assertLess(case.production[metric], NOISE_FLOOR_MM)
                    self.assertLess(reference[metric], NOISE_FLOOR_MM)

    def test_the_even_length_median_is_the_two_middle_average(self):
        """The convention M1b settled, pinned: on an even number of frames the
        report now takes the average of the middle pair, so it agrees with the
        reference's default reading instead of needing the lower-middle switch."""
        if not self.cases:
            self.skipTest(f"no rot6d export under {OUTPUT_DIR}")
        checked = 0
        for case in self.cases:
            if case.motion["rot6d"].shape[1] % 2:
                continue
            for metric, value in (("float_cm", penetration(case.lowest, None, "average")["float_cm"]),
                                  ("body_tilt_median_deg", body_tilt(case.joints, "average")["median_deg"])):
                with self.subTest(case=case.name, metric=metric):
                    self.assertLessEqual(abs(case.production[metric] - value),
                                         diagnosis_allowance(metric, 4),
                                         "the production median is not the two-middle average")
            checked += 1
        self.assertGreater(checked, 0, "no even-length clip to check the median convention on")


if __name__ == "__main__":
    print(format_report(all_rows()))
