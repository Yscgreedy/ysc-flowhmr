"""Issue #8 L1: part visibility, subject profiles, and visibility-aware backoff.

The tests are synthetic on purpose.  A 52-joint rest skeleton and a small foot
mesh are enough to exercise contact IK, the root least squares and sole
leveling without a licensed body model or a GPU, and every bit-for-bit claim can
be compared against the same call with ``visibility=None``.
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
importlib.import_module("ysc_flowhmr.nodes")

truncation = importlib.import_module("ysc_flowhmr.flowhmr_core.truncation")
contact = importlib.import_module("ysc_flowhmr.flowhmr_core.contact")
contact_adv = importlib.import_module("ysc_flowhmr.flowhmr_core.contact_adv")
sole = importlib.import_module("ysc_flowhmr.flowhmr_core.sole")
metrics = importlib.import_module("ysc_flowhmr.flowhmr_core.metrics")
hamer = importlib.import_module("ysc_flowhmr.flowhmr_core.hamer_adapter")
nodes_body = importlib.import_module("ysc_flowhmr.nodes.body")
nodes_truncation = importlib.import_module("ysc_flowhmr.nodes.truncation")

FPS = 30.0
JOINTS = 52


class FakeBody:
    """A rest SMPL-H skeleton and two small foot meshes, nothing learned."""

    def __init__(self):
        self.j_template = torch.zeros(JOINTS, 3, dtype=torch.float32)
        coordinates = {
            0: (0.00, 0.90, 0.00), 1: (0.10, 0.86, 0.00), 2: (-0.10, 0.86, 0.00),
            3: (0.00, 0.95, 0.00), 4: (0.12, 0.48, 0.00), 5: (-0.12, 0.48, 0.00),
            6: (0.00, 1.05, 0.00), 7: (0.11, 0.10, 0.00), 8: (-0.11, 0.10, 0.00),
            9: (0.00, 1.20, 0.00), 10: (0.11, 0.05, 0.12), 11: (-0.11, 0.05, 0.12),
            12: (0.00, 1.30, 0.00), 13: (0.08, 1.25, 0.00), 14: (-0.08, 1.25, 0.00),
            15: (0.00, 1.55, 0.00), 16: (0.18, 1.28, 0.00), 17: (-0.18, 1.28, 0.00),
            18: (0.38, 1.28, 0.00), 19: (-0.38, 1.28, 0.00),
            20: (0.58, 1.28, 0.00), 21: (-0.58, 1.28, 0.00),
        }
        for index, value in coordinates.items():
            self.j_template[index] = torch.tensor(value, dtype=torch.float32)
        self.j_shapedirs = torch.zeros(JOINTS, 3, 16)
        parents = torch.zeros(JOINTS, dtype=torch.long)
        parents[0] = -1
        for index in (1, 2, 3, 6, 9, 12, 13, 14, 15, 16, 17):
            parents[index] = 0
        parents[4], parents[7], parents[10] = 1, 4, 7
        parents[5], parents[8], parents[11] = 2, 5, 8
        parents[18], parents[20] = 16, 18
        parents[19], parents[21] = 17, 19
        for index in range(22, 52):
            parents[index] = 20 if index < 37 else 21
        self.parents = parents
        vertices, weights = [], torch.zeros(200, JOINTS)
        for foot, ankle, toe in ((0, 7, 10), (1, 8, 11)):
            base = foot * 100
            x = 0.11 if foot == 0 else -0.11
            for k in range(50):
                vertices.append([x + 0.001 * (k % 5), 0.08, 0.0])
                weights[base + k, ankle] = 1.0
            for k in range(50):
                vertices.append([x + 0.15 + 0.001 * (k % 5), 0.05, 0.12])
                weights[base + 50 + k, toe] = 1.0
        self.v_template = torch.tensor(vertices, dtype=torch.float32)
        self.shapedirs = torch.zeros(200, 3, 16)
        self.lbs_weights = weights
        self.faces = torch.tensor([[0, 1, 2]], dtype=torch.long)
        self.num_betas = 16

    def to(self, _device):
        return self

    def joints(self, rot6d, _shapes, trans=None):
        batch, frames = rot6d.shape[:2]
        joints = self.j_template.to(rot6d.device)[None, None].expand(batch, frames, -1, -1).clone()
        if trans is not None:
            joints = joints + trans[:, :, None, :]
        return joints

    def vertices_subset(self, rot6d, _shapes, trans=None, vertex_ids=None, chunk=48):
        batch, frames = rot6d.shape[:2]
        ids = (torch.arange(len(self.v_template)) if vertex_ids is None
               else torch.as_tensor(vertex_ids))
        vertices = self.v_template[ids].to(rot6d.device)[None, None].expand(batch, frames, -1, -1).clone()
        if trans is not None:
            vertices = vertices + trans[:, :, None, :]
        return vertices

    def vertices(self, rot6d, shapes, trans=None, chunk=48):
        return self.vertices_subset(rot6d, shapes, trans)


BODY = FakeBody()


def _motion(frames=20, drift=0.0, contacts=True, height=0.0):
    rot6d = torch.zeros(1, frames, JOINTS, 6)
    rot6d[..., 0] = 1.0
    rot6d[..., 3] = 1.0
    trans = torch.zeros(1, frames, 3)
    if drift:
        trans[0, :, 0] = torch.linspace(0.0, float(drift), frames)
    if height:
        trans[0, :, 1] = torch.linspace(0.0, float(height), frames)
    return {
        "rot6d": rot6d,
        "shapes": torch.zeros(1, 1, 16),
        "trans": trans,
        "foot_contacts": torch.ones(1, frames, 4) if contacts else torch.zeros(1, frames, 4),
        "fps": FPS,
    }


def _zero_feet(frames=20):
    return {"left_foot": np.zeros(frames, np.float32), "right_foot": np.zeros(frames, np.float32)}


def _assert_same(first, second, keys=None):
    for key in keys or first:
        if torch.is_tensor(first[key]):
            if not torch.equal(first[key], second[key]):
                raise AssertionError(f"{key} changed")
        elif first[key] != second[key]:
            raise AssertionError(f"{key} changed")


class ComputeVisibilityTest(unittest.TestCase):
    def test_a_full_body_box_is_fully_visible(self):
        boxes = np.tile(np.asarray([10.0, 10.0, 90.0, 190.0], np.float32), (4, 1))
        result = truncation.compute_visibility(boxes, (100, 200))
        for part in truncation.VISIBILITY_PARTS:
            self.assertEqual(result[part].shape, (4,))
            self.assertEqual(result[part].dtype, np.float32)
            self.assertTrue(np.allclose(result[part], 1.0), part)
        self.assertEqual(result["edge_truncated"].shape, (4, 4))
        self.assertTrue(np.allclose(result["in_frame"], 1.0))

    def test_the_bottom_edge_hides_the_lower_body_and_the_feet(self):
        boxes = np.tile(np.asarray([50.0, 20.0, 350.0, 400.0], np.float32), (3, 1))
        result = truncation.compute_visibility(boxes, (400, 400))
        self.assertTrue(result["edge_truncated"][:, 3].all())
        self.assertTrue(np.allclose(result["upper_body"], 1.0))
        self.assertTrue(np.allclose(result["lower_body"], 0.0))
        self.assertTrue(np.allclose(result["left_foot"], 0.0))
        self.assertTrue(np.allclose(result["right_foot"], 0.0))
        self.assertLess(float(result["in_frame"].mean()), 0.5)

    def test_the_top_edge_hides_the_upper_body_but_not_the_feet(self):
        boxes = np.tile(np.asarray([50.0, 0.0, 350.0, 380.0], np.float32), (3, 1))
        result = truncation.compute_visibility(boxes, (400, 400))
        self.assertTrue(result["edge_truncated"][:, 1].all())
        self.assertTrue(np.allclose(result["upper_body"], 0.0))
        self.assertTrue(np.allclose(result["lower_body"], 1.0))
        self.assertTrue(np.allclose(result["left_foot"], 1.0))

    def test_a_side_edge_hides_that_hand_only_when_the_torso_is_inside(self):
        boxes = np.tile(np.asarray([0.0, 50.0, 300.0, 350.0], np.float32), (3, 1))
        result = truncation.compute_visibility(boxes, (400, 400))
        self.assertTrue(np.allclose(result["left_hand"], 0.0))
        self.assertTrue(np.allclose(result["right_hand"], 1.0))
        self.assertTrue(np.allclose(result["upper_body"], 1.0))

    def test_foreign_occlusion_scales_every_part(self):
        boxes = np.tile(np.asarray([50.0, 50.0, 350.0, 350.0], np.float32), (3, 1))
        result = truncation.compute_visibility(
            boxes, (400, 400), foreign=np.full(3, 0.5, np.float32))
        for part in truncation.VISIBILITY_PARTS:
            self.assertTrue(np.allclose(result[part], 0.5), part)

    def test_keypoints_gate_only_the_part_that_left_the_frame(self):
        frames = 3
        boxes = np.tile(np.asarray([50.0, 50.0, 350.0, 350.0], np.float32), (frames, 1))
        points = np.full((frames, JOINTS, 2), 200.0, np.float32)
        points[:, 22:37, 0] = -5.0
        result = truncation.compute_visibility(boxes, (400, 400), keypoints_2d=points)
        self.assertTrue(np.allclose(result["left_hand"], 0.0))
        self.assertTrue(np.allclose(result["right_hand"], 1.0))
        self.assertTrue(np.allclose(result["upper_body"], 1.0))

    def test_projected_3d_joints_gate_the_same_way(self):
        frames = 3
        boxes = np.tile(np.asarray([20.0, 20.0, 80.0, 80.0], np.float32), (frames, 1))
        joints = torch.zeros(frames, JOINTS, 3, dtype=torch.float64)
        joints[..., 2] = 2.0
        joints[:, 37:52, 0] = 10.0
        intrinsic = np.tile(np.asarray([[100.0, 0.0, 50.0],
                                        [0.0, 100.0, 50.0],
                                        [0.0, 0.0, 1.0]]), (frames, 1, 1))
        result = truncation.compute_visibility(
            boxes, (100, 100), joints_3d=joints, intrinsic=intrinsic)
        self.assertTrue(np.allclose(result["right_hand"], 0.0))
        self.assertTrue(np.allclose(result["left_hand"], 1.0))

    def test_masks_make_an_empty_part_invisible(self):
        frames = 3
        boxes = np.tile(np.asarray([50.0, 50.0, 350.0, 350.0], np.float32), (frames, 1))
        masks = {"left_foot": np.zeros((frames, 8, 8), np.float32)}
        result = truncation.compute_visibility(boxes, (400, 400), masks=masks)
        self.assertTrue(np.allclose(result["left_foot"], 0.0))
        self.assertTrue(np.allclose(result["right_foot"], 1.0))

    def test_missing_boxes_have_no_visibility(self):
        boxes = np.full((2, 4), np.nan, np.float32)
        result = truncation.compute_visibility(boxes, (100, 100))
        for part in truncation.VISIBILITY_PARTS:
            self.assertTrue(np.allclose(result[part], 0.0), part)


class JointExpansionTest(unittest.TestCase):
    def _visibility(self, **overrides):
        base = {part: np.ones(2, np.float32) for part in truncation.VISIBILITY_PARTS}
        base.update({key: np.asarray(value, np.float32) for key, value in overrides.items()})
        return base

    def test_all_parts_visible_expands_to_every_joint(self):
        joints = truncation.parts_to_joints_52(self._visibility())
        self.assertEqual(joints.shape, (2, JOINTS))
        self.assertEqual(joints.dtype, np.float32)
        self.assertTrue(np.allclose(joints, 1.0))

    def test_hands_and_feet_map_to_their_smplh_slices(self):
        visibility = self._visibility(left_hand=np.zeros(2, np.float32),
                                      right_foot=np.zeros(2, np.float32))
        joints = truncation.parts_to_joints_52(visibility)
        self.assertTrue(np.allclose(joints[:, 22:37], 0.0))
        self.assertTrue(np.allclose(joints[:, 37:52], 1.0))
        self.assertTrue(np.allclose(joints[:, [8, 11]], 0.0))
        self.assertTrue(np.allclose(joints[:, [7, 10]], 1.0))

    def test_upper_body_maps_to_the_spine_head_and_arms(self):
        joints = truncation.parts_to_joints_52(
            self._visibility(upper_body=np.zeros(2, np.float32)))
        self.assertTrue(np.allclose(joints[:, [9, 12, 15, 16, 17, 18, 19]], 0.0))
        self.assertTrue(np.allclose(joints[:, [4, 5, 7, 8]], 1.0))


class SubjectProfileTest(unittest.TestCase):
    def test_median_shapes_use_only_the_visible_frames(self):
        frames = 10
        motion = _motion(frames)
        motion["shapes"] = torch.arange(16, dtype=torch.float32).reshape(1, 1, 16).repeat(1, frames, 1)
        motion["shapes"][:, 5:] = 99.0
        visibility = {"in_frame": np.asarray([1.0] * 5 + [0.0] * 5, np.float32)}
        profile = truncation.extract_subject_profile(motion, BODY, visibility=visibility)
        self.assertEqual(profile["shapes"].shape, (16,))
        self.assertEqual(profile["shapes"].dtype, torch.float32)
        self.assertTrue(torch.allclose(profile["shapes"], torch.arange(16, dtype=torch.float32)))

    def test_proportions_come_from_the_shaped_rest_skeleton(self):
        profile = truncation.extract_subject_profile(_motion(), BODY)
        proportions = profile["proportions"]
        self.assertEqual(set(proportions), {
            "height_m", "torso_to_height", "shoulder_to_height",
            "head_to_pelvis_m", "shoulder_width_m", "pelvis_to_ankle_m",
        })
        self.assertGreater(proportions["height_m"], 1.0)
        self.assertGreater(proportions["head_to_pelvis_m"], 0.3)
        self.assertGreater(proportions["shoulder_width_m"], 0.2)
        self.assertGreater(proportions["pelvis_to_ankle_m"], 0.5)

    def test_optional_anchors_are_carried_through(self):
        profile = truncation.extract_subject_profile(
            _motion(), BODY, floor_ref=0.12, lower_prior={"frames": (0, 1)},
            appearance_anchor=np.ones(8, np.float32))
        self.assertEqual(profile["floor_ref"], 0.12)
        self.assertEqual(profile["lower_prior"], {"frames": (0, 1)})
        self.assertTrue(np.array_equal(profile["appearance_anchor"], np.ones(8, np.float32)))

    def test_a_lower_prior_is_derived_from_the_first_and_last_visible_frame(self):
        frames = 10
        motion = _motion(frames)
        lower = np.asarray([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32)
        profile = truncation.extract_subject_profile(
            motion, BODY, visibility={"lower_body": lower})
        prior = profile["lower_prior"]
        self.assertIsNotNone(prior)
        self.assertEqual(prior["frames"], (2, 4))
        self.assertEqual(prior["rot6d"].shape[1], 2)
        self.assertEqual(prior["trans"].shape[1], 2)

    def test_shape_lock_broadcasts_and_clears_derived_keys(self):
        motion = _motion(5)
        motion["local_joints_positions"] = torch.zeros(1, 5, JOINTS, 3)
        motion["smooth_root_pos"] = torch.zeros(1, 5, 3)
        motion["pelvis_world"] = torch.zeros(1, 5, 3)
        profile = {"shapes": torch.ones(16, dtype=torch.float32)}
        locked = truncation.apply_subject_profile_shapes(motion, profile)
        self.assertEqual(locked["shapes"].shape, (1, 1, 16))
        self.assertTrue(torch.allclose(locked["shapes"], torch.ones(1, 1, 16)))
        self.assertNotIn("local_joints_positions", locked)
        self.assertNotIn("smooth_root_pos", locked)
        self.assertNotIn("pelvis_world", locked)
        self.assertIn("local_joints_positions", motion, "the input was mutated")

    def test_a_batch_locks_every_item(self):
        motion = _motion(4)
        motion["rot6d"] = motion["rot6d"].repeat(2, 1, 1, 1)
        motion["shapes"] = motion["shapes"].repeat(2, 1, 1)
        motion["trans"] = motion["trans"].repeat(2, 1, 1)
        locked = truncation.apply_subject_profile_shapes(
            motion, {"shapes": torch.full((16,), 2.0)})
        self.assertEqual(locked["shapes"].shape, (2, 1, 16))
        self.assertTrue(torch.allclose(locked["shapes"], torch.full((2, 1, 16), 2.0)))


class ContactBackoffTest(unittest.TestCase):
    """A visible body is not allowed to sink for a foot that is out of frame."""

    def test_contact_ik_does_not_drop_the_pelvis_for_an_invisible_foot(self):
        motion = _motion(20, drift=0.2)
        base, base_report = contact.apply_contact_ik(motion, BODY, pelvis_drop=0.05)
        self.assertGreater(base_report["contact_frames"], 0)
        self.assertLess(float(base["trans"][0, -1, 1]), float(motion["trans"][0, -1, 1]))
        gated, gated_report = contact.apply_contact_ik(
            motion, BODY, pelvis_drop=0.05, visibility=_zero_feet(20))
        self.assertEqual(gated_report["contact_frames"], 0)
        self.assertEqual(gated_report["pelvis_drop_max_mm"], 0.0)
        self.assertTrue(torch.equal(gated["trans"], motion["trans"]))
        self.assertTrue(torch.equal(gated["rot6d"], motion["rot6d"]))

    def test_contact_ik_reads_the_motions_own_visibility(self):
        motion = _motion(20, drift=0.2)
        motion["visibility"] = _zero_feet(20)
        gated, _ = contact.apply_contact_ik(motion, BODY, pelvis_drop=0.05)
        self.assertTrue(torch.equal(gated["trans"], motion["trans"]))

    def test_visibility_none_is_bit_for_bit(self):
        motion = _motion(20, drift=0.2)
        first, first_report = contact.apply_contact_ik(motion, BODY)
        second, second_report = contact.apply_contact_ik(motion, BODY, visibility=None)
        _assert_same(first, second)
        self.assertEqual(first_report, second_report)

    def test_contact_adv_root_and_pelvis_back_off(self):
        motion = _motion(20, drift=0.2)
        base, _ = contact_adv.apply_contact_adv(motion, BODY, mode="full", pelvis_drop=0.05)
        self.assertLess(float(base["trans"][0, -1, 1]), float(motion["trans"][0, -1, 1]))
        gated, _ = contact_adv.apply_contact_adv(
            motion, BODY, mode="full", pelvis_drop=0.05, visibility=_zero_feet(20))
        self.assertTrue(torch.equal(gated["trans"], motion["trans"]))
        self.assertTrue(torch.equal(gated["rot6d"], motion["rot6d"]))

    def test_root_least_squares_gets_no_weight_from_an_invisible_foot(self):
        frames = 20
        trans = torch.zeros(1, frames, 3)
        trans[0, :, 0] = torch.linspace(0.0, 0.2, frames)
        mask = torch.ones(1, frames, 4, dtype=torch.bool)
        moved = contact_adv.root_least_squares(trans, mask, FPS, max_rate=None)
        still = contact_adv.root_least_squares(
            trans, mask, FPS, max_rate=None, visibility=_zero_feet(frames))
        self.assertTrue(torch.equal(still, trans.clone()))
        self.assertFalse(torch.equal(moved, trans), "the root least squares did not run")

    def test_rolling_anchor_skips_an_invisible_foot(self):
        frames = 12
        motion = _motion(frames, drift=0.2)
        joints = BODY.joints(motion["rot6d"], motion["shapes"], motion["trans"]).double()
        mask = torch.ones(1, frames, 4, dtype=torch.bool)
        targets, active = contact_adv.rolling_anchor(
            joints, mask, motion["trans"], FPS, slack=0.03, visibility=_zero_feet(frames))
        self.assertFalse(bool(active.any()))
        self.assertTrue(torch.equal(targets, joints[..., list(contact.ANKLES), :]))


class SoleBackoffTest(unittest.TestCase):
    def test_an_invisible_foot_is_not_a_support_span(self):
        motion = _motion(20)
        leveled, report = sole.level_soles(motion, BODY, strength=1.0)
        self.assertGreater(report["spans"], 0)
        self.assertFalse(torch.equal(leveled["rot6d"], motion["rot6d"]))
        gated, gated_report = sole.level_soles(
            motion, BODY, strength=1.0, visibility=_zero_feet(20))
        self.assertEqual(gated_report["spans"], 0)
        self.assertTrue(torch.equal(gated["rot6d"], motion["rot6d"]))

    def test_visibility_none_is_bit_for_bit(self):
        motion = _motion(20)
        first, first_report = sole.level_soles(motion, BODY, strength=1.0)
        second, second_report = sole.level_soles(motion, BODY, strength=1.0, visibility=None)
        _assert_same(first, second)
        self.assertEqual(first_report, second_report)


class HandVisibilityTest(unittest.TestCase):
    def _rotations(self, frames=6):
        angle = torch.tensor(0.4)
        cosine, sine = torch.cos(angle), torch.sin(angle)
        matrix = torch.tensor([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
        return matrix.reshape(1, 1, 1, 3, 3).repeat(frames, 2, hamer.FINGER_JOINTS, 1, 1)

    def test_zero_hand_visibility_returns_the_input_fingers(self):
        motion = _motion(6)
        rotations = self._rotations()
        valid = np.ones((6, 2), dtype=bool)
        refined, written = hamer.merge_fingers(
            motion, rotations.numpy(), valid, hand_visibility=np.zeros((6, 2), np.float32))
        self.assertEqual(written, 12)
        self.assertTrue(torch.equal(refined["rot6d"], motion["rot6d"]))

    def test_full_visibility_matches_the_historical_overlay(self):
        motion = _motion(6)
        rotations = self._rotations()
        valid = np.ones((6, 2), dtype=bool)
        base, _ = hamer.merge_fingers(motion, rotations.numpy(), valid)
        gated, _ = hamer.merge_fingers(
            motion, rotations.numpy(), valid, hand_visibility=np.ones((6, 2), np.float32))
        self.assertTrue(torch.equal(base["rot6d"], gated["rot6d"]))

    def test_none_is_bit_for_bit(self):
        motion = _motion(6)
        rotations = self._rotations()
        valid = np.ones((6, 2), dtype=bool)
        first, _ = hamer.merge_fingers(motion, rotations.numpy(), valid)
        second, _ = hamer.merge_fingers(motion, rotations.numpy(), valid, hand_visibility=None)
        _assert_same(first, second)


class MetricsVisibilityTest(unittest.TestCase):
    def test_the_split_keeps_the_full_body_key_surface(self):
        motion = _motion(10)
        split = metrics.summarize_with_visibility(
            motion, BODY, truncation.compute_visibility(
                np.tile([10.0, 10.0, 90.0, 190.0], (10, 1)), (100, 200)))
        full, _ = metrics.summarize(motion, BODY)
        self.assertEqual(set(split["full_body"]), set(full))
        for key in ("jitter", "accel_mean", "root_accel", "finger_jitter"):
            self.assertIn(key, split["in_frame"])
        self.assertIn("visible_ratio", split["in_frame"])
        self.assertAlmostEqual(split["in_frame"]["visible_ratio"], 1.0, places=4)

    def test_reprojection_uses_the_profile_height_and_adds_the_in_frame_row(self):
        frames = 10
        motion = _motion(frames)
        profile = truncation.extract_subject_profile(motion, BODY)
        visibility = truncation.compute_visibility(
            np.tile([10.0, 10.0, 90.0, 190.0], (frames, 1)), (100, 200))
        masks = np.ones((frames, 20, 20), dtype=bool)
        boxes = np.tile([2.0, 2.0, 18.0, 18.0], (frames, 1)).astype(np.float32)
        intrinsic = np.tile(np.asarray([[20.0, 0.0, 10.0],
                                        [0.0, 20.0, 10.0],
                                        [0.0, 0.0, 1.0]]), (frames, 1, 1))
        plain = metrics.reprojection(BODY, motion, intrinsic, masks=masks, boxes=boxes)
        measured = metrics.reprojection(
            BODY, motion, intrinsic, masks=masks, boxes=boxes,
            visibility=visibility, subject_profile=profile)
        self.assertNotIn("in_frame_iou", plain)
        self.assertIn("in_frame_iou", measured)
        self.assertEqual(measured["in_frame_frames"], frames)
        self.assertAlmostEqual(measured["reference_m"], profile["proportions"]["height_m"], places=5)


class NodeWiringTest(unittest.TestCase):
    def test_subject_profile_node_exposes_the_contract(self):
        motion = _motion(8)
        profile, report = nodes_truncation.FlowHMRSubjectProfile.execute(
            motion, BODY, visibility={"in_frame": np.ones(8, np.float32)}).args
        self.assertEqual(profile["shapes"].shape, (16,))
        self.assertIn("height", report)
        self.assertIn("proportions", profile)

    def test_visibility_node_accepts_boxes_and_an_image(self):
        frames = 4
        image = torch.zeros(frames, 64, 64, 3)
        boxes = torch.tensor([[8.0, 8.0, 56.0, 56.0]] * frames)
        visibility, report = nodes_truncation.FlowHMRVisibilityMask.execute(
            image, boxes=boxes).args
        self.assertTrue(np.allclose(visibility["in_frame"], 1.0))
        self.assertIn("in-frame", report)

    def test_to_smplh_locks_shapes_and_rebuilds_trans(self):
        motion = _motion(5)
        motion["pelvis_world"] = torch.zeros(1, 5, 3)
        profile = {"shapes": torch.ones(16)}
        result, report = nodes_body.FlowHMRToSMPLH.execute(motion, BODY, profile).args
        self.assertEqual(result["shapes"].shape, (1, 1, 16))
        self.assertEqual(result["trans"].shape, (1, 5, 3))
        self.assertIn("locked", report)


if __name__ == "__main__":
    unittest.main()
