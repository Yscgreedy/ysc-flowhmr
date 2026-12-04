"""Issue #3 P1 perception and alignment checks."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path

from unittest import mock

import comfy_stub
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

geocalib_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.geocalib_adapter")
geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
hamer_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.hamer_adapter")
paths = importlib.import_module("ysc_flowhmr.flowhmr_core.paths")
tracker = importlib.import_module("ysc_flowhmr.flowhmr_core.tracker")
vggt_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.vggt_adapter")
yolo = importlib.import_module("ysc_flowhmr.flowhmr_core.yolo")
perception = importlib.import_module("ysc_flowhmr.nodes.perception")


def _geocalib_ckpt():
    roots = [Path(item) for item in os.environ.get("FLOWHMR_MODELS_ROOT", "").split(os.pathsep) if item.strip()]
    roots.append(ROOT.parents[1] / "models")
    for root in roots:
        for rel in (paths.GEOCALIB_CKPT, f"{paths.FOLDER_PERCEPTION}/{paths.GEOCALIB_CKPT}"):
            candidate = root / rel
            if candidate.is_file():
                return candidate
    return None


GEOCALIB_CKPT = _geocalib_ckpt()


class GeoCalibTest(unittest.TestCase):
    def test_gravity_align_yup_levels_tilted_root_and_translation(self):
        pitch = 20.0 * torch.pi / 180.0
        roll = 10.0 * torch.pi / 180.0
        r_align = geocalib_adapter.gravity_align_yup(roll, pitch)

        _, Gravity = geocalib_adapter._import_geocalib(ROOT / "third_party" / "geocalib_inference")
        g_cv = Gravity.from_rp(torch.tensor(roll), torch.tensor(pitch)).vec3d
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
        g_yup = flip @ g_cv
        leveled = r_align @ g_yup
        self.assertTrue(torch.allclose(leveled, torch.tensor([0.0, 1.0, 0.0]), atol=1e-4), leveled)

        # Apply to a motion whose root is tilted by the inverse rotation; it must stand upright.
        frames = 6
        rot6d = torch.zeros(1, frames, 52, 6)
        rot6d[..., 0] = 1.0
        rot6d[..., 3] = 1.0
        tilted_root = geometry.rotation_matrix_to_rot6d(r_align.transpose(-1, -2)).view(1, 1, 6)
        rot6d[:, :, 0] = tilted_root
        trans = torch.zeros(1, frames, 3)
        trans[0, :, :] = torch.arange(frames, dtype=torch.float32)[:, None] * g_yup[None] * 0.2
        motion = {
            "rot6d": rot6d,
            "root_rot6d": rot6d[:, :, 0],
            "body_rot6d": rot6d[:, :, 1:],
            "trans": trans,
            "shapes": torch.zeros(1, 1, 10),
            "local_joints_positions": torch.zeros(1, frames, 52, 3),
            "ground": torch.zeros(1, frames),
        }
        aligned = geocalib_adapter.align_motion_gravity(motion, r_align)
        root_mat = geometry.rot6d_to_rotation_matrix(aligned["root_rot6d"])
        self.assertTrue(torch.allclose(root_mat, torch.eye(3).expand(1, frames, 3, 3), atol=1e-4))
        # Translation along the tilted up axis maps to +Y vertical.
        self.assertTrue(torch.allclose(aligned["trans"][0, :, 1], torch.arange(frames, dtype=torch.float32) * 0.2, atol=1e-4))
        self.assertTrue(torch.equal(aligned["body_rot6d"], motion["body_rot6d"]))
        self.assertNotIn("local_joints_positions", aligned)
        self.assertNotIn("ground", aligned)

    @unittest.skipIf(GEOCALIB_CKPT is None, "GeoCalib pinhole.tar not found")
    def test_real_geocalib_loads_and_estimates_gravity(self):
        model = geocalib_adapter.load_geocalib(ROOT / "third_party" / "geocalib_inference", GEOCALIB_CKPT, device="cpu")
        frames = torch.rand(4, 3, 256, 256)
        out = geocalib_adapter.estimate_gravity(model, frames, stride=2)
        self.assertEqual(tuple(out["R_align"].shape), (3, 3))
        self.assertEqual(out["samples"], 2)


class VGGTPreprocessingAndIntrinsicsTest(unittest.TestCase):
    def test_preprocess_uses_max_size_without_cropping_wide_frames(self):
        # A 4:1 frame (320x80) would be center-cropped to 2:1 under balanced cropping;
        # max_size keeps the full width/aspect ratio.
        vggt_adapter._import_vggt(ROOT / "third_party" / "vggt-omega")
        wide = torch.zeros(1, 3, 80, 320, dtype=torch.uint8)
        out = vggt_adapter._preprocess_frames(wide, image_resolution=512)
        self.assertEqual(out.shape[-1], 512)
        self.assertEqual(out.shape[-2], 128)

    def test_estimate_camera_interpolates_per_frame_intrinsics(self):
        def _predict(_cam, images):
            return torch.arange(images.shape[0], dtype=torch.float32).view(-1, 1, 1)

        def _encode(pose, _size):
            count = pose.shape[0]
            flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
            extrinsic = torch.zeros(count, 3, 4)
            extrinsic[:, :3, :3] = flip.unsqueeze(0).expand(count, 3, 3)
            k = torch.eye(3).unsqueeze(0).repeat(count, 1, 1)
            k[:, 0, 0] = 500.0 + pose[:, 0, 0] * 100.0
            k[:, 1, 1] = 500.0 + pose[:, 0, 0] * 100.0
            return extrinsic, k

        import types
        fake_cam = types.SimpleNamespace(device=torch.device("cpu"),
                                         model=types.SimpleNamespace(cached_source="stub"))
        with (mock.patch.object(vggt_adapter, "_import_vggt", return_value=(None, _encode)),
              mock.patch.object(vggt_adapter, "_preprocess_frames", side_effect=lambda f, r: f.float()),
              mock.patch.object(vggt_adapter, "_predict_pose", side_effect=_predict)):
            clip = torch.zeros(5, 3, 64, 64, dtype=torch.uint8)
            cam = vggt_adapter.estimate_camera(fake_cam, clip, interval=4)
        self.assertEqual(tuple(cam["intrinsic"].shape), (5, 3, 3))
        # Samples at [0, 4] have fx = 500 and 600 -> frame 2 must interpolate to 550.
        self.assertAlmostEqual(float(cam["intrinsic"][2, 0, 0]), 550.0, places=4)
        intrinsics, = perception.FlowHMRIntrinsics.execute(
            torch.zeros(5, 64, 64, 3), "auto_focal", 60.0, camera=cam).args
        self.assertEqual(tuple(intrinsics.shape), (5, 3, 3))
        self.assertAlmostEqual(float(intrinsics[2, 0, 0]), 550.0, places=4)


class TrackerTest(unittest.TestCase):
    def test_interior_gaps_interpolate_linearly_and_velocity_survives_occlusion(self):
        # Person (width 80) moves +25 px/frame along X, disappears on frame 2..3,
        # reappears on frame 4 at x1=110 (only 5 px overlap with frame 1 -> needs velocity).
        dets = [
            {"boxes": [[10.0, 10.0, 90.0, 170.0]], "scores": [0.9]},
            {"boxes": [[35.0, 10.0, 115.0, 170.0]], "scores": [0.9]},
            {"boxes": [], "scores": []},
            {"boxes": [], "scores": []},
            {"boxes": [[110.0, 10.0, 190.0, 170.0]], "scores": [0.9]},
        ]
        tracks = tracker.associate(dets, max_age=5)
        self.assertEqual(len(tracks), 1, "moving person split across a 2-frame gap")
        boxes, _, report = tracker.pick(tracks, 5)
        self.assertEqual(report["active_span"], [0, 5])
        # Frame 2 (1/3 between frame 1 x1=35 and frame 4 x1=110) -> x1 = 60.0
        self.assertAlmostEqual(float(boxes[2, 0]), 60.0, places=4)
        self.assertAlmostEqual(float(boxes[3, 0]), 85.0, places=4)


class HamerAndYoloIssue3Test(unittest.TestCase):
    def test_crop_hand_uses_unscaled_box_extent(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[40:60, 40:60] = 255
        crop = hamer_adapter._crop_hand(img, np.array([50.0, 50.0]), np.array([20.0, 20.0]),
                                        [192, 256], 64, flip=False)
        # 20x20 extent in a 100x100 image mapped to 64px: with 1x scale the white box
        # fills ~3/4 of the width (64 * 192/256 = 48 px); with old 2x it would be half that.
        white_cols = (crop.mean(axis=(0, 2)) > 128).sum()
        self.assertGreaterEqual(int(white_cols), 40)

    def test_merge_fingers_supports_multi_batch(self):
        rot6d = torch.zeros(2, 4, 52, 6)
        rot6d[..., 0] = 1.0
        rot6d[..., 3] = 1.0
        motion = {"rot6d": rot6d, "root_rot6d": rot6d[:, :, 0], "body_rot6d": rot6d[:, :, 1:]}
        rots = np.tile(np.eye(3, dtype=np.float32), (4, 2, hamer_adapter.FINGER_JOINTS, 1, 1))
        rots[:, 0, :, 0, 0] = 0.0
        rots[:, 0, :, 0, 1] = -1.0
        rots[:, 0, :, 1, 0] = 1.0
        rots[:, 0, :, 1, 1] = 0.0
        valid = np.ones((4, 2), dtype=bool)
        merged, written = hamer_adapter.merge_fingers(motion, rots, valid, fade_frames=0)
        self.assertEqual(written, 16)
        self.assertEqual(tuple(merged["rot6d"].shape), (2, 4, 52, 6))
        self.assertTrue(torch.allclose(merged["rot6d"][0], merged["rot6d"][1]))

    def test_yolo_defaults_and_top_left_letterbox(self):
        import inspect
        sig = inspect.signature(yolo.load_yolox_l)
        self.assertEqual(sig.parameters["bn_mode"].default, "running")
        img = torch.ones(1, 3, 100, 200)
        padded, scale, (left, top) = yolo.letterbox(img, input_size=640)
        self.assertEqual((left, top), (0, 0))
        self.assertAlmostEqual(scale, 640 / 200, places=6)
        # Bottom half (y >= 320) must be pad color 114.
        self.assertEqual(float(padded[0, 0, 400, 10]), yolo.PAD_VALUE)


if __name__ == "__main__":
    unittest.main()
