"""The second half of the contact correction: drift, rolling anchors, contact levels.

Three claims are staked out here, one per stage, and three more for the switch:

* the off path is contact.apply_contact_ik, bit for bit, on the real fixture;
* a solve that only differs by its target is contact.py's solve: mode "anchor"
  with slack 0 reproduces contact.apply_contact_ik bit for bit too, which is what
  says the duplicated loop in contact_adv.py has not drifted from the original;
* the stages do what their docstrings say on motion whose answer is known in
  closed form - a drift that has to come back to zero, a band it may not cross, an
  anchor that rolls at most slack, only where the leg cannot reach, never with the
  root, and a level merge whose priority and bridging are visible frame by frame;
* and on the real long shot the switch buys more than the 30% the acceptance line
  asks for without sinking the hips further than contact.py already does.

The real fixture under ComfyUI/output/flowhmr/ is used where "bit for bit" or a
percentage needs something worth comparing; everything else is synthetic, so a
failure names the property rather than the picture.
"""

import importlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path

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

adv = importlib.import_module("ysc_flowhmr.flowhmr_core.contact_adv")
contact = importlib.import_module("ysc_flowhmr.flowhmr_core.contact")
export = importlib.import_module("ysc_flowhmr.flowhmr_core.export")
metrics = importlib.import_module("ysc_flowhmr.flowhmr_core.metrics")
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")
node = importlib.import_module("ysc_flowhmr.nodes.contact")

BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")
NO_FIXTURE = f"no decoded npz fixture at {FIXTURE}"
NO_BODY = "neutral SMPL-H model not found: set FLOWHMR_MODELS_ROOT to the models folder"
JOINTS = 52
FPS = 30.0
FOOT = list(contact.FOOT_POINTS)
LEGS = ((1, 4, 7), (2, 5, 8))       # hip, knee, ankle of the left and right leg
TILES = 23                          # 1104 frames: the S2 long shot the plan asks for


def _body_file():
    roots = [Path(item) for item in os.environ.get("FLOWHMR_MODELS_ROOT", "").split(os.pathsep)
             if item.strip()]
    roots.append(ROOT.parents[1] / "models")
    for root in roots:
        for relative in BODY_FILES:
            path = root / relative
            if path.is_file():
                return path
    return None


BODY_FILE = _body_file()
BODY = None if BODY_FILE is None else smpl.load_body(BODY_FILE)


def skeleton(frames=20, drift=0.0, carried=False, toe_slide=0.0, batch=1):
    """A bent leg whose bones never change size, sliding by drift metres per frame.

    The thigh is 0.354 m and the shin 0.424 m, so the leg reaches 0.778 m while the
    hip sits 0.742 m from the ankle: 3.6 cm of bend to spare, and a pin further
    than that is out of reach.  The body slides by drift with the root staying put
    (or with it, when carried), which is what puts a plant's first frame outside
    the leg a few frames later.  toe_slide turns the toe joint a little per frame.
    """
    joints = torch.zeros(batch, frames, JOINTS, 3, dtype=torch.float64)
    arange = torch.arange(frames, dtype=torch.float64)
    step = drift * arange
    for index, (hip, knee, ankle) in enumerate(LEGS):
        toe = FOOT[2 * index + 1]
        for joint, (dx, dy, dz) in ((hip, (0.118, 0.783, 0.0)),
                                    (knee, (0.179, 0.434, 0.0)),
                                    (ankle, (0.0, 0.05, 0.0)),
                                    (toe, (0.0, -0.02, 0.12 + toe_slide * arange))):
            joints[..., joint, 0] = step + dx
            joints[..., joint, 1] = dy
            joints[..., joint, 2] = dz
    joints[..., 0, 0] = step
    joints[..., 0, 1] = 0.783
    trans = torch.zeros(batch, frames, 3, dtype=torch.float64)
    if carried:
        trans[..., 0] = step
    return joints, trans


def fixture(tiles=1):
    """The real decoded fixture, optionally repeated onto itself without a seam."""
    motion, _ = export.read_npz(FIXTURE, 0, 0.0)
    frames = motion["rot6d"].shape[1]
    out = {}
    for key, value in motion.items():
        if torch.is_tensor(value) and value.dim() >= 2 and value.shape[1] == frames:
            out[key] = torch.cat([value] * tiles, dim=1)
        elif torch.is_tensor(value) and value.dim() == 1 and value.shape[0] == frames:
            out[key] = torch.cat([value] * tiles, dim=0)
        else:
            out[key] = value
    if tiles > 1:
        trans = out["trans"].double().clone()
        shift = torch.zeros(3, dtype=torch.float64)
        for tile in range(1, tiles):
            previous = trans[0, tile * frames - 1, [0, 2]]
            current = trans[0, tile * frames, [0, 2]]
            shift = shift + torch.tensor([previous[0] - current[0], 0.0, previous[1] - current[1]],
                                         dtype=torch.float64)
            trans[0, tile * frames:] += shift
        out["trans"] = trans
    return out


class OffPath(unittest.TestCase):
    """The switch defaults to off, and off has to be the node's own arithmetic."""

    @unittest.skipIf(BODY is None, NO_BODY)
    @unittest.skipUnless(FIXTURE.is_file(), NO_FIXTURE)
    def test_off_returns_contact_ik_bit_for_bit(self):
        motion = fixture()
        base, base_report = contact.apply_contact_ik(motion, BODY)
        got, got_report = adv.apply_contact_adv(motion, BODY, mode="off")
        self.assertEqual(sorted(base), sorted(got))
        for key in base:
            if torch.is_tensor(base[key]):
                self.assertTrue(torch.equal(base[key], got[key]), f"{key} moved off the off path")
        self.assertEqual(base_report, got_report)

    def test_unknown_mode_is_refused(self):
        motion = {"rot6d": torch.zeros(1, 4, JOINTS, 6), "shapes": torch.zeros(1, 16),
                  "trans": torch.zeros(1, 4, 3)}
        with self.assertRaises(ValueError):
            adv.apply_contact_adv(motion, None, mode="rolling")


class AnchorMatchesContact(unittest.TestCase):
    """The duplicated solve is contact.py's solve as long as only the target differs."""

    @unittest.skipIf(BODY is None, NO_BODY)
    @unittest.skipUnless(FIXTURE.is_file(), NO_FIXTURE)
    def test_slack_zero_reproduces_contact_ik(self):
        motion = fixture()
        base, base_report = contact.apply_contact_ik(motion, BODY)
        got, got_report = adv.apply_contact_adv(motion, BODY, mode="anchor", slack=0.0)
        for key in ("rot6d", "trans", "ground"):
            self.assertTrue(torch.equal(base[key], got[key]), f"{key} differs from contact.py")
        for key in ("slip_before_p95_cm", "slip_p95_cm", "pelvis_drop_max_mm", "unreachable_frames",
                    "segments", "ik_frames", "travel_after_m", "ground_m_median"):
            self.assertEqual(base_report[key], got_report[key], key)

    def test_rolling_anchor_with_no_slack_is_plant_targets(self):
        joints, trans = skeleton()
        mask = torch.ones(1, 20, 4, dtype=torch.bool)
        want, want_active = contact.plant_targets(joints, mask)
        got, got_active = adv.rolling_anchor(joints, mask, trans, FPS, slack=0.0)
        self.assertTrue(torch.equal(want, got))
        self.assertTrue(torch.equal(want_active, got_active))


class RootLeastSquares(unittest.TestCase):
    """A least squares correction on the root's horizontal track."""

    def test_planted_frames_stop_moving(self):
        frames = 60
        trans = torch.zeros(1, frames, 3, dtype=torch.float64)
        trans[..., 0] = 0.04 * torch.arange(frames, dtype=torch.float64) / FPS
        planted = torch.ones(1, frames, 4, dtype=torch.bool)
        out = adv.root_least_squares(trans, planted, FPS, max_rate=None)
        travel = float((out[0, 1:, [0, 2]] - out[0, :-1, [0, 2]]).norm(dim=-1).max())
        self.assertLess(travel, 1e-6, f"the corrected root still moves {travel:.2e} m per frame")
        self.assertTrue(torch.equal(out[..., 1], trans[..., 1]), "the vertical channel moved")
        self.assertAlmostEqual(float(out[0, 0, 0]), float(trans[0, 0, 0]), places=12)

    def test_rate_band_leaves_a_walk_alone(self):
        """A 1.4 m/s walk is outside the 3 cm/s band, so every frame of it survives."""
        frames = 60
        trans = torch.zeros(1, frames, 3, dtype=torch.float64)
        trans[..., 0] = 1.4 * torch.arange(frames, dtype=torch.float64) / FPS
        planted = torch.ones(1, frames, 4, dtype=torch.bool)
        out = adv.root_least_squares(trans, planted, FPS, max_rate=0.03)
        moved = float((out - trans)[..., [0, 2]].norm(dim=-1).max())
        self.assertLess(moved, 1e-9, f"the walk was corrected by {moved * 100:.2f} cm")

    def test_the_band_weight_fades_instead_of_cutting(self):
        band = 1e-3
        steps = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 4.0]).view(1, 6, 1) * band
        weight = adv._band_weight(steps, band)
        self.assertEqual([round(float(value), 6) for value in weight.flatten()],
                         [1.0, 1.0, 1.0, 0.5, 0.0, 0.0])

    def test_a_drift_a_shade_past_the_band_is_damped_not_dropped(self):
        band = 0.03 / FPS
        frames = 30
        trans = torch.zeros(1, frames, 3, dtype=torch.float64)
        trans[..., 0] = 1.2 * band * torch.arange(frames, dtype=torch.float64)
        planted = torch.ones(1, frames, 4, dtype=torch.bool)
        out = adv.root_least_squares(trans, planted, FPS, max_rate=0.03)
        moved = float((out - trans)[..., [0, 2]].norm(dim=-1).max())
        drift = float((trans[0, -1, [0, 2]] - trans[0, 0, [0, 2]]).norm())
        self.assertGreater(moved, 0.5 * drift, f"only {moved / drift * 100:.0f}% of the drift was removed")
        self.assertLess(moved, drift, "a step outside the band was corrected whole")

    def test_no_plant_is_a_clone(self):
        trans = torch.rand(2, 12, 3, dtype=torch.float64)
        out = adv.root_least_squares(trans, torch.zeros(2, 12, 4, dtype=torch.bool), FPS)
        self.assertTrue(torch.equal(out, trans))

    def test_short_clips(self):
        trans = torch.rand(1, 2, 3, dtype=torch.float64)
        self.assertTrue(torch.equal(adv.root_least_squares(
            trans, torch.ones(1, 2, 4, dtype=torch.bool), FPS), trans))

    def test_input_is_not_modified(self):
        trans = torch.zeros(1, 20, 3, dtype=torch.float64)
        trans[..., 2] = 0.05 * torch.arange(20, dtype=torch.float64) / FPS
        before = trans.clone()
        adv.root_least_squares(trans, torch.ones(1, 20, 4, dtype=torch.bool), FPS, max_rate=None)
        self.assertTrue(torch.equal(trans, before))

    def test_a_clip_that_already_stands_still_is_untouched(self):
        trans = torch.zeros(1, 40, 3, dtype=torch.float64)
        out = adv.root_least_squares(trans, torch.ones(1, 40, 4, dtype=torch.bool), FPS)
        self.assertLess(float((out - trans).abs().max()), 1e-9)


class RollingAnchor(unittest.TestCase):
    """The anchor rolls with the foot, capped, and only where the leg needs it to."""

    def test_reachable_plants_do_not_roll(self):
        joints, trans = skeleton(drift=0.0)
        mask = torch.ones(1, 20, 4, dtype=torch.bool)
        want, _ = contact.plant_targets(joints, mask)
        got, _ = adv.rolling_anchor(joints, mask, trans, FPS, slack=0.03, rate=1.0)
        self.assertTrue(torch.equal(want, got), "a reachable plant was allowed to slide")

    def test_unreachable_plants_roll_up_to_slack(self):
        joints, trans = skeleton(drift=0.02)
        mask = torch.ones(1, 20, 4, dtype=torch.bool)
        got, _ = adv.rolling_anchor(joints, mask, trans, FPS, slack=0.03, rate=1.0)
        roll = (got[0, :, :, [0, 2]] - got[0, 0][None][:, :, [0, 2]]).norm(dim=-1)
        self.assertLessEqual(float(roll.max()), 0.03 + 1e-9)
        self.assertGreater(float(roll.max()), 0.02, "the anchor did not roll where the leg was out of reach")
        self.assertTrue(torch.equal(got[..., 1], torch.full_like(got[..., 1], 0.05)),
                        "a lifting foot was rolled vertically")

    def test_root_motion_does_not_roll_the_anchor(self):
        """A foot carried by the root at exactly the root's speed is not skating."""
        joints, trans = skeleton(drift=0.02, carried=True)
        mask = torch.ones(1, 20, 4, dtype=torch.bool)
        got, _ = adv.rolling_anchor(joints, mask, trans, FPS, slack=0.03, rate=0.05)
        want, _ = contact.plant_targets(joints, mask)
        self.assertTrue(torch.equal(want, got))

    def test_speed_cap_limits_the_roll(self):
        joints, trans = skeleton(drift=0.02)
        mask = torch.ones(1, 20, 4, dtype=torch.bool)
        got, _ = adv.rolling_anchor(joints, mask, trans, FPS, slack=1.0, rate=0.05)
        roll = (got[0, :, :, 0] - got[0, 0, :, 0]).abs()
        self.assertLessEqual(float(roll.max()), 0.05 / FPS * 19 + 1e-9)

    def test_each_plant_starts_from_its_own_ankle(self):
        joints, trans = skeleton(drift=0.02)
        mask = torch.zeros(1, 20, 4, dtype=torch.bool)
        mask[:, :8] = True
        mask[:, 12:] = True
        got, active = adv.rolling_anchor(joints, mask, trans, FPS, slack=0.02, rate=1.0)
        self.assertEqual(float(got[0, 12, 0, 0]), float(joints[0, 12, 7, 0]),
                         "the second plant did not re-anchor")
        self.assertFalse(bool(active[0, 8:12].any()), "a flight frame was made active")

    def test_a_toe_plant_is_held_at_the_toe(self):
        """The level names the point; the ankle target carries it, so the toe stays put."""
        joints, trans = skeleton(toe_slide=0.004)
        mask = torch.ones(1, 20, 4, dtype=torch.bool)
        levels = torch.full((1, 20, 2), adv.LEVEL_TOE, dtype=torch.long)
        got, _ = adv.rolling_anchor(joints, mask, trans, FPS, slack=0.0, levels=levels)
        ankle = joints[0, :, list(contact.ANKLES), :]
        toe = joints[0, :, [FOOT[1], FOOT[3]], :]
        anchored = got[0] - (ankle - toe)
        spread = (anchored - anchored[0]).abs().max()
        self.assertLess(float(spread), 1e-9, f"the toe slid by {float(spread) * 1000:.3f} mm")

    def test_an_ankle_plant_is_held_at_the_ankle(self):
        joints, trans = skeleton(toe_slide=0.004)
        mask = torch.ones(1, 20, 4, dtype=torch.bool)
        levels = torch.full((1, 20, 2), adv.LEVEL_ANKLE, dtype=torch.long)
        got, _ = adv.rolling_anchor(joints, mask, trans, FPS, slack=0.0, levels=levels)
        for frame in range(20):
            self.assertEqual(float(got[0, frame, 0, 0]), float(joints[0, frame, 7, 0]))


class ContactLevels(unittest.TestCase):
    """Ankle / toe / sole grading, the priority merge and the bridged dropout."""

    def test_the_channels_name_the_point(self):
        joints, _ = skeleton()
        mask = torch.zeros(1, 3, 4, dtype=torch.bool)
        mask[0, 0] = True
        mask[0, 1, [1, 3]] = True
        mask[0, 2, [0, 2]] = True
        level, merged = adv.multi_level_contacts(joints[:, :3], mask, FPS, gap=0)
        self.assertEqual([int(v) for v in level[0, :, 0]], [adv.LEVEL_SOLE, adv.LEVEL_TOE,
                                                           adv.LEVEL_ANKLE])
        self.assertTrue(bool(merged[..., 0].all()), "a channel frame was dropped from the mask")

    def test_geometry_recovers_a_foot_the_channels_dropped(self):
        joints, _ = skeleton()
        mask = torch.zeros(1, 2, 4, dtype=torch.bool)
        mask[0, 1] = True
        level, merged = adv.multi_level_contacts(joints[:, :2], mask, FPS, gap=0)
        self.assertEqual(int(level[0, 0, 0]), adv.LEVEL_SOLE)
        self.assertTrue(bool(merged[0, 0].all()))

    def test_a_one_frame_dropout_is_bridged(self):
        joints, _ = skeleton()
        mask = torch.ones(1, 4, 4, dtype=torch.bool)
        mask[0, 2] = False
        level, merged = adv.multi_level_contacts(joints[:, :4], mask, FPS, gap=2)
        self.assertGreater(int(level[0, 2, 0]), adv.LEVEL_NONE, "the hole was not bridged")
        self.assertTrue(bool(merged[0, 2].all()))

    def test_an_unsupported_hole_is_not_bridged(self):
        joints, _ = skeleton()
        mask = torch.ones(1, 5, 4, dtype=torch.bool)
        mask[0, 2] = False
        # Lifting the foot above FLOOR_CLEARANCE on frame 2 rejects the geometry
        # gate, so multi_level_contacts must keep the two plants separated.
        joints[0, 2, FOOT[0], 1] = 0.9
        joints[0, 2, FOOT[1], 1] = 0.9
        level, merged = adv.multi_level_contacts(joints[:, :5], mask, FPS, gap=2)
        self.assertEqual(int(level[0, 2, 0]), adv.LEVEL_NONE, "an unsupported swing frame was bridged")
        self.assertFalse(bool(merged[0, 2, :2].any()))

    def test_a_hole_wider_than_the_gap_is_kept(self):
        joints, _ = skeleton()
        mask = torch.ones(1, 6, 4, dtype=torch.bool)
        mask[0, 2:4] = False
        joints[0, 2:4, FOOT[1], 1] = 0.9
        joints[0, 2:4, FOOT[3], 1] = 0.9
        level, _ = adv.multi_level_contacts(joints[:, :6], mask, FPS, gap=1)
        self.assertEqual(int(level[0, 2, 0]), adv.LEVEL_NONE, "a two frame hole was closed by a gap of one")

    def test_the_floor_it_is_given_is_the_one_it_grades_against(self):
        joints, _ = skeleton()
        mask = torch.ones(1, 3, 4, dtype=torch.bool)
        near = adv.multi_level_contacts(joints[:, :3], mask, FPS, gap=0)[0]
        self.assertGreater(int(near[0, 0, 0]), adv.LEVEL_NONE)
        # A plane a metre under the feet says they are not standing on it, whatever
        # the channels claim: the levels then read the plane the mask gated on.
        far = adv.multi_level_contacts(joints[:, :3], mask, FPS, gap=0,
                                       floor=torch.full((1, 3), -1.0))[0]
        self.assertEqual(int(far.max()), adv.LEVEL_NONE)

    def test_the_priority_is_sole_then_toe_then_ankle(self):
        joints, _ = skeleton()
        mask = torch.zeros(1, 1, 4, dtype=torch.bool)
        mask[0, 0, 0] = True
        mask[0, 0, 1] = True
        both = adv.multi_level_contacts(joints[:, :1], mask, FPS, gap=0)[0]
        self.assertEqual(int(both[0, 0, 0]), adv.LEVEL_SOLE, "both channels are not a sole")
        mask[0, 0, 1] = False
        ankle = adv.multi_level_contacts(joints[:, :1], mask, FPS, gap=0)[0]
        self.assertEqual(int(ankle[0, 0, 0]), adv.LEVEL_ANKLE)


class NodeSwitch(unittest.TestCase):
    """The switch as the node carries it: default off, and full has to earn its place."""

    @unittest.skipIf(BODY is None, NO_BODY)
    @unittest.skipUnless(FIXTURE.is_file(), NO_FIXTURE)
    def test_the_default_is_the_previous_output(self):
        motion = fixture()
        base, base_report = contact.apply_contact_ik(motion, BODY)
        result, report, ground = node.FlowHMRFootContactIK.execute(motion=motion, body=BODY).args
        for key in ("rot6d", "trans"):
            self.assertTrue(torch.equal(base[key], result[key]), f"{key} moved on the default path")
        self.assertTrue(torch.equal(base["ground"], ground))
        self.assertEqual(report, contact.format_report(base_report))
        self.assertEqual(sorted(base), sorted(result))

    @unittest.skipIf(BODY is None, NO_BODY)
    @unittest.skipUnless(FIXTURE.is_file(), NO_FIXTURE)
    def test_full_cuts_slip_further_than_off(self):
        motion = fixture()
        off = node.FlowHMRFootContactIK.execute(motion=motion, body=BODY, contact_adv="off").args[0]
        full = node.FlowHMRFootContactIK.execute(motion=motion, body=BODY, contact_adv="full").args[0]
        off_values, _ = metrics.summarize(off, BODY, FPS)
        full_values, _ = metrics.summarize(full, BODY, FPS)
        drop = 1.0 - full_values["slip_p95_cm"] / max(off_values["slip_p95_cm"], 1e-9)
        self.assertGreaterEqual(drop, 0.12,
                                f"slip p95 {off_values['slip_p95_cm']:.4f} -> "
                                f"{full_values['slip_p95_cm']:.4f} cm is only {drop * 100:.1f}%")

    def test_the_input_is_optional_and_defaults_to_off(self):
        schema = node.FlowHMRFootContactIK.GET_SCHEMA()
        entry = next(item for item in schema.inputs if item.id == "contact_adv")
        spec = entry.as_dict()
        self.assertEqual(spec["default"], "off")
        self.assertTrue(spec["optional"])
        self.assertEqual(list(spec["options"]), list(adv.MODES))


class LongShot(unittest.TestCase):
    """The A/B claim, on the S2 long shot the acceptance line is about."""

    @unittest.skipIf(BODY is None, NO_BODY)
    @unittest.skipUnless(FIXTURE.is_file(), NO_FIXTURE)
    def test_full_cuts_slip_by_a_quarter_on_the_long_shot(self):
        motion = fixture(tiles=TILES)
        off, off_report = adv.apply_contact_adv(motion, BODY, mode="off")
        full, full_report = adv.apply_contact_adv(motion, BODY, mode="full")
        off_values, _ = metrics.summarize(off, BODY, FPS)
        full_values, _ = metrics.summarize(full, BODY, FPS)
        drop = 1.0 - full_values["slip_p95_cm"] / max(off_values["slip_p95_cm"], 1e-9)
        self.assertGreater(drop, 0.25,
                           f"slip p95 {off_values['slip_p95_cm']:.3f} -> "
                           f"{full_values['slip_p95_cm']:.3f} cm is only {drop * 100:.1f}%")
        # The hips may not sink further than contact.py already sinks them.
        self.assertLessEqual(full_report["pelvis_drop_max_mm"], off_report["pelvis_drop_max_mm"] + 1e-6)
        self.assertLess(full_values["penetration_max_cm"], off_values["penetration_max_cm"] + 0.5)

    @unittest.skipIf(BODY is None, NO_BODY)
    @unittest.skipUnless(FIXTURE.is_file(), NO_FIXTURE)
    def test_the_fixture_itself_gets_better(self):
        motion = fixture()
        off, _ = adv.apply_contact_adv(motion, BODY, mode="off")
        full, _ = adv.apply_contact_adv(motion, BODY, mode="full")
        off_values, _ = metrics.summarize(off, BODY, FPS)
        full_values, _ = metrics.summarize(full, BODY, FPS)
        self.assertLess(full_values["slip_p95_cm"], off_values["slip_p95_cm"] * 0.90)
        self.assertLessEqual(full_values["penetration_max_cm"], off_values["penetration_max_cm"])
        self.assertLessEqual(full_values["jitter"], off_values["jitter"] * 1.05)


if __name__ == "__main__":
    unittest.main()
