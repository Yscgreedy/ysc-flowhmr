"""The time base: what a clip's frame rate does to the numbers a graph reports.

The checkpoint was trained at 30 fps, so one latent step is 1/30 s.  Everything
that reads time (contact speed, slip, jitter, the 360 frame cap) reads
motion["fps"], which means the rate has to be right at the two places that write
it: the decode's stamp and the displacement integration.  These cases pin:

* a clip that declares 30 fps comes out bit for bit as one that declares nothing,
  including the arithmetic inside decode_latent;
* above 30 fps the frames land on the trained grid (every second frame of a 60 fps
  clip, an even spread otherwise) and the result is stamped 30;
* below it no frame is invented and the real rate goes into the result;
* the 360 frame cap is read in seconds, so a slow clip that fits the count can
  still be too long, and a 60 fps clip that broke the count now fits;
* resample_motion records the rate it retimed to, and the npz keeps a fractional
  mocap_framerate instead of rounding 29.97 to 30.

    python -m unittest discover -s tests -p "test_fps.py" -v
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


comfy_stub.install(ROOT)


def _import_clean(*names):
    """Import 'names' with the package skeleton pinned, then put sys.modules back.

    discover imports every test file before running any of them, so a package left
    in sys.modules here becomes the node registry test_workflow_contract reads.
    """
    before = {name: module for name, module in sys.modules.items() if name.startswith("ysc_flowhmr")}
    if "ysc_flowhmr" not in sys.modules:
        _register("ysc_flowhmr", ROOT)
        _register("ysc_flowhmr.nodes", ROOT / "nodes")          # skip the registry __init__
        _register("ysc_flowhmr.flowhmr_core", ROOT / "flowhmr_core")
    try:
        return tuple(importlib.import_module(name) for name in names)
    finally:
        for name in [name for name in sys.modules if name.startswith("ysc_flowhmr")]:
            if name not in before:
                del sys.modules[name]
        sys.modules.update(before)


pipeline, motionops, exporter, motion_node, exporting_node = _import_clean(
    "ysc_flowhmr.flowhmr_core.motion_pipeline",
    "ysc_flowhmr.flowhmr_core.motionops",
    "ysc_flowhmr.flowhmr_core.export",
    "ysc_flowhmr.nodes.motion",
    "ysc_flowhmr.nodes.exporting")

BODY = types.SimpleNamespace(num_betas=16, variant="neutral")


def _stats():
    """The motion statistics decode_latent denormalises with: mean 0, std 1."""
    shapes = {
        "smooth_root_vel": (3,),
        "smooth_root_pos": (3,),
        "local_joints_positions": (52, 3),
        "local_rot_data": (52, 6),
        "rep_shapes": (16,),
        "rep_foot_contacts": (4,),
    }
    return {key: (torch.zeros(1, 1, *shape), torch.ones(1, 1, *shape))
            for key, shape in shapes.items()}


def _model(fps=30.0, max_frame=360):
    """A FlowHMRModel without weights: only the decode and the time base are read."""
    model = types.SimpleNamespace(fps=fps, max_frame=max_frame, motion_style="basic",
                                  device=torch.device("cpu"), stats=_stats())
    model._splits = pipeline._component_splits()
    model.timebase = types.MethodType(pipeline.FlowHMRModel.timebase, model)
    model._denorm = types.MethodType(pipeline.FlowHMRModel._denorm, model)
    model.decode_latent = types.MethodType(pipeline.FlowHMRModel.decode_latent, model)
    model.to_smplh = lambda motion, body: motion
    model.activate = lambda device: model

    def sample(feature, **options):
        frames = int(feature["feature"].shape[-2])
        return torch.zeros(1, frames, 491)

    model.sample = sample
    return model


def _latent(frames=24, seed=7):
    return torch.randn(1, frames, 491, generator=torch.Generator().manual_seed(seed))


def _feature(frames, width=8, seed=3):
    return {"feature": torch.randn(1, frames, width,
                                    generator=torch.Generator().manual_seed(seed)),
            "camera_R": torch.randn(frames, 9, generator=torch.Generator().manual_seed(seed + 1))}


def _motion(frames=8, fps=30.0):
    rot6d = torch.zeros(1, frames, 52, 6)
    rot6d[..., 0], rot6d[..., 4] = 1.0, 1.0
    return {"rot6d": rot6d,
            "shapes": torch.zeros(1, 1, 16),
            "trans": torch.zeros(1, frames, 3),
            "pelvis_world": torch.zeros(1, frames, 3),
            "foot_contacts": torch.zeros(1, frames, 4),
            "fps": fps,
            "body_reference": "neutral"}


class TrainedRateTest(unittest.TestCase):
    """A 30 fps clip has to keep the bits it had before the rate was a parameter."""

    def test_declaring_the_trained_rate_gives_the_same_bits(self):
        model, latent = _model(), _latent()
        trained = model.decode_latent(latent)
        declared = model.decode_latent(latent, 1.0 / 30.0)
        for key, value in trained.items():
            self.assertEqual(value.numpy().tobytes(), declared[key].numpy().tobytes(), key)

    def test_the_stamp_is_the_trained_rate_when_nothing_is_wired(self):
        motion, summary = motion_node.FlowHMRMotionDecode.execute(_model(), _latent(), None).args
        self.assertEqual(motion["fps"], 30.0)
        self.assertIn("fps 30.0", summary)

    def test_wiring_thirty_explicitly_matches_wiring_nothing(self):
        model = _model()
        quiet, _ = motion_node.FlowHMRMotionDecode.execute(model, _latent(), None).args
        declared, _ = motion_node.FlowHMRMotionDecode.execute(model, _latent(), None, fps=30.0).args
        self.assertEqual(quiet["fps"], declared["fps"])
        self.assertEqual(quiet["smooth_root_pos"].numpy().tobytes(),
                         declared["smooth_root_pos"].numpy().tobytes())

    def test_the_root_track_is_integrated_at_the_clip_rate(self):
        model, latent = _model(), _latent()
        trained = model.decode_latent(latent)["smooth_root_pos"][..., [0, 2]]
        for rate in (24.0, 60.0):
            retimed = model.decode_latent(latent, 1.0 / rate)["smooth_root_pos"][..., [0, 2]]
            self.assertAlmostEqual(float(retimed.norm() / trained.norm()), 30.0 / rate, places=5)

    def test_ntsc_29_97_is_not_mistaken_for_the_trained_rate(self):
        model, latent = _model(), _latent()
        trained = model.decode_latent(latent)["smooth_root_pos"]
        ntsc = model.decode_latent(latent, 1.0 / 29.97)["smooth_root_pos"]
        self.assertNotEqual(trained.numpy().tobytes(), ntsc.numpy().tobytes())


class SubsamplingTest(unittest.TestCase):
    def test_sixty_fps_keeps_every_second_frame(self):
        index, effective, basis, _ = pipeline.frames_normalize(178, 60.0, 30.0)
        self.assertEqual(index.tolist(), list(range(0, 178, 2)))
        self.assertEqual(len(index), 89)
        self.assertEqual(effective, 30.0)
        self.assertEqual(basis, "subsampled")

    def test_a_rate_that_is_not_a_multiple_spreads_evenly(self):
        index, effective, basis, _ = pipeline.frames_normalize(100, 50.0, 30.0)
        steps = index[1:] - index[:-1]
        self.assertEqual(index[0], 0)
        self.assertEqual(index[-1], 99)
        self.assertEqual(len(index), 60)
        self.assertEqual(steps.unique().tolist(), [1, 2])
        self.assertEqual(basis, "subsampled")

    def test_below_the_model_rate_no_frame_is_invented(self):
        for rate in (24.0, 25.0, 22.4138):
            index, effective, basis, _ = pipeline.frames_normalize(71, rate, 30.0)
            self.assertIsNone(index)
            self.assertEqual(effective, rate)
            self.assertEqual(basis, "domain-shift")

    def test_the_trained_rate_and_ntsc_values_are_left_alone(self):
        for rate in (30.0, 29.97, 30.5):
            index, effective, basis, note = pipeline.frames_normalize(89, rate, 30.0)
            self.assertIsNone(index)
            self.assertEqual(effective, 30.0)
            self.assertEqual(basis, "model")
            self.assertEqual(note, "")

    def test_off_stamps_the_trained_rate_whatever_the_source_was(self):
        index, effective, basis, _ = pipeline.frames_normalize(178, 60.0, 30.0, "off")
        self.assertIsNone(index)
        self.assertEqual(effective, 30.0)
        self.assertEqual(basis, "off")

    def test_unknown_modes_are_named(self):
        with self.assertRaises(ValueError) as raised:
            pipeline.frames_normalize(10, 60.0, 30.0, "fast")
        self.assertIn("fast", str(raised.exception))

    def test_a_clip_shorter_than_one_frame_survives_the_index(self):
        for frames in (1, 2, 3):
            index = pipeline.subsample_index(frames, 2.0)
            self.assertTrue(0 <= int(index[0]) < frames)
            self.assertEqual(len(index), max(1, (frames + 1) // 2))


class FeatureTimeBaseTest(unittest.TestCase):
    def test_sixty_fps_conditioning_lands_on_the_even_frames(self):
        model = _model()
        source = _feature(178)
        result, info = model.timebase(source, source_fps=60.0)
        self.assertTrue(torch.equal(result["feature"][0], source["feature"][0, ::2]))
        self.assertTrue(torch.equal(result["camera_R"], source["camera_R"][::2]))
        self.assertEqual(info["effective_fps"], 30.0)
        self.assertEqual(info["fps_basis"], "subsampled")
        self.assertEqual((info["kept"], info["frames"]), (89, 178))

    def test_twenty_four_fps_conditioning_is_handed_over_untouched(self):
        model = _model()
        source = _feature(71)
        result, info = model.timebase(source, source_fps=24.0)
        self.assertTrue(torch.equal(result["feature"], source["feature"]))
        self.assertTrue(torch.equal(result["camera_R"], source["camera_R"]))
        self.assertEqual(info["effective_fps"], 24.0)
        self.assertEqual(info["fps_basis"], "domain-shift")

    def test_a_batched_camera_track_is_subsampled_on_its_own_axis(self):
        # camera_R arrives as (1, T, 9) once a pass has batched it: the frames are
        # the axis before the last one, never the batch axis in front of it.
        model = _model()
        source = _feature(90)
        source["camera_R"] = source["camera_R"].unsqueeze(0)
        result, info = model.timebase(source, source_fps=60.0)
        self.assertEqual(tuple(result["camera_R"].shape), (1, 45, 9))
        self.assertTrue(torch.equal(result["camera_R"], source["camera_R"][:, ::2]))
        self.assertEqual((info["kept"], info["frames"]), (45, 90))

    def test_thirty_fps_conditioning_is_handed_over_untouched(self):
        model = _model()
        source = _feature(89)
        result, info = model.timebase(source, source_fps=30.0)
        self.assertTrue(torch.equal(result["feature"], source["feature"]))
        self.assertEqual(info["fps_basis"], "model")
        self.assertEqual(info["note"], "")

    def test_an_undeclared_rate_is_reported_as_assumed(self):
        result, info = _model().timebase(_feature(89), source_fps=0.0)
        self.assertEqual(info["source_fps"], 30.0)
        self.assertEqual(info["effective_fps"], 30.0)
        self.assertEqual(info["fps_basis"], "assumed")
        self.assertIn("assumed", info["note"])


class FrameBudgetTest(unittest.TestCase):
    def test_the_trained_rate_gate_is_still_the_frame_count(self):
        self.assertFalse(pipeline.frame_budget(360, 30.0, 360, 30.0)["over"])
        over = pipeline.frame_budget(361, 30.0, 360, 30.0)
        self.assertTrue(over["over"])
        self.assertTrue(over["by_frames"])

    def test_a_slow_clip_runs_out_of_seconds_while_fitting_the_count(self):
        budget = pipeline.frame_budget(300, 24.0, 360, 30.0)
        self.assertTrue(budget["over"])
        self.assertFalse(budget["by_frames"])
        self.assertAlmostEqual(budget["seconds"], 12.5)
        self.assertAlmostEqual(budget["limit_seconds"], 12.0)

    def test_the_long_sixty_fps_clip_gets_under_the_gate(self):
        # 9.133 s at 60 fps is 548 frames: it used to break the count gate.
        index, effective, basis, _ = pipeline.frames_normalize(548, 60.0, 30.0)
        kept = int(index.numel())
        budget = pipeline.frame_budget(kept, effective, 360, 30.0)
        self.assertTrue(548 > 360)
        self.assertEqual(kept, 274)
        self.assertFalse(budget["over"])
        self.assertAlmostEqual(budget["seconds"], 548 / 60.0)


class SamplerNodeTest(unittest.TestCase):
    def test_the_report_carries_all_three_rate_fields(self):
        latent, frames, effective, report = motion_node.FlowHMRMotionSampler.execute(
            _model(), _feature(178), 1, "euler", 1.0, 0, device="cpu", source_fps=60.0).args
        self.assertEqual((frames, effective), (89, 30.0))
        for field in ("source_fps 60", "effective_fps 30", "fps_basis subsampled"):
            self.assertIn(field, report)
        self.assertIn("89 of 178", report)
        self.assertIn("seconds 2.967 of 12", report)

    def test_twenty_four_fps_keeps_its_frame_count_and_says_domain_shift(self):
        latent, frames, effective, report = motion_node.FlowHMRMotionSampler.execute(
            _model(), _feature(71), 1, "euler", 1.0, 0, device="cpu", source_fps=24.0).args
        self.assertEqual((frames, effective), (71, 24.0))
        self.assertIn("fps_basis domain-shift", report)

    def test_an_undeclared_rate_still_runs_and_says_it_was_assumed(self):
        latent, frames, effective, report = motion_node.FlowHMRMotionSampler.execute(
            _model(), _feature(89), 1, "euler", 1.0, 0, device="cpu").args
        self.assertEqual((frames, effective), (89, 30.0))
        self.assertIn("fps_basis assumed", report)

    def test_the_cap_error_says_whether_frames_or_seconds_broke_it(self):
        with self.assertRaises(ValueError) as frames_error:
            motion_node.FlowHMRMotionSampler.execute(
                _model(max_frame=64), _feature(100), 1, "euler", 1.0, 0, device="cpu")
        self.assertIn("frame count is over the cap", str(frames_error.exception))
        with self.assertRaises(ValueError) as seconds_error:
            motion_node.FlowHMRMotionSampler.execute(
                _model(max_frame=64), _feature(60), 1, "euler", 1.0, 0, device="cpu", source_fps=24.0)
        message = str(seconds_error.exception)
        self.assertIn("frame count fits", message)
        self.assertIn("2.500 s", message)


class ResampleFpsTest(unittest.TestCase):
    def test_the_rate_it_retimed_to_is_written_back(self):
        result = motionops.resample_motion(_motion(10), 5, 15.0)
        self.assertEqual(result["rot6d"].shape[1], 5)
        self.assertEqual(result["fps"], 15.0)

    def test_without_a_rate_the_one_it_carries_stays(self):
        result = motionops.resample_motion(_motion(10), 5)
        self.assertEqual(result["fps"], 30.0)

    def test_an_unchanged_count_can_still_record_a_new_rate(self):
        result = motionops.resample_motion(_motion(8), 8, 12.5)
        self.assertEqual(result["fps"], 12.5)


class ExportRateTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_a_fractional_mocap_framerate_is_kept(self):
        path = Path(self.folder.name) / "ntsc.npz"
        exporter.save_npz(_motion(8, fps=29.97), BODY, path, 29.97, 0)
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(float(archive["mocap_framerate"]), 29.97)
            self.assertIsInstance(archive["mocap_framerate"].item(), float)
            self.assertAlmostEqual(float(archive["fps"]), 29.97, places=4)
            self.assertEqual(int(archive["num_frames"]), 8)

    def test_a_file_with_the_old_integer_rate_still_reads(self):
        path = Path(self.folder.name) / "old.npz"
        exporter.save_npz(_motion(8), BODY, path, 30.0, 0)
        with np.load(path, allow_pickle=False) as archive:
            payload = {key: archive[key] for key in archive.files}
        payload["mocap_framerate"] = np.int64(30)
        np.savez(path, **payload)
        motion, summary = exporter.read_npz(path)
        self.assertEqual(summary["frames"], 8)
        self.assertEqual(summary["fps"], 30.0)
        self.assertEqual(motion["fps"], 30.0)

    def test_the_export_report_names_the_rate_it_wrote(self):
        path = Path(self.folder.name) / "reported.npz"
        written, report = exporting_node.FlowHMRExport.execute(_motion(8, fps=24.0), BODY,
                                                               "npz", str(path), 0).args
        self.assertEqual(written, str(path))
        self.assertIn("8 frames", report)
        self.assertIn("0.333 s", report)
        self.assertIn("fps 24", report)
        self.assertIn("mocap_framerate 24", report)


if __name__ == "__main__":
    unittest.main()
