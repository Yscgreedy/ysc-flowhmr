"""Issue #9 L2: explicit 491-dim inpainting, physics selection, guided flow.

Everything here is synthetic on purpose.  A zero MMDiT and one that returns a
fixed ``x1`` are enough to prove the anchoring algebra, the per-dimension CFG
blend and the guidance path; the motion statistics are the real checkpoint
ones, so encode/decode round trips are exact without a GPU or a checkpoint.
The two SubjectProfile anchors are tested as toggles: off they must leave the
gradient exactly as it was, and on they must add a term.

    python -m unittest discover -s tests -p "test_inpainting_l2.py" -v
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]
comfy_stub.install(ROOT)

FRAMES = 5
JOINTS = 52
FOOT_POINTS = (7, 10, 8, 11)

CONFIG = {
    "max_frame": 360,
    "train_pipeline_args": {
        "fps": 30.0,
        "pred_type": "velocity",
        "motion_style": "basic",
        "infer_noise_scheduler_cfg": {"validation_steps": 3},
    },
}


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


def _import_clean(*names):
    before = {name: module for name, module in sys.modules.items() if name.startswith("ysc_flowhmr")}
    if "ysc_flowhmr" not in sys.modules:
        _register("ysc_flowhmr", ROOT)
        _register("ysc_flowhmr.flowhmr_core", ROOT / "flowhmr_core")
    try:
        return tuple(importlib.import_module(name) for name in names)
    finally:
        for name in [name for name in sys.modules if name.startswith("ysc_flowhmr")]:
            if name not in before:
                del sys.modules[name]
        sys.modules.update(before)


pipeline, inpainting, truncation = _import_clean(
    "ysc_flowhmr.flowhmr_core.motion_pipeline",
    "ysc_flowhmr.flowhmr_core.inpainting",
    "ysc_flowhmr.flowhmr_core.truncation",
)

STATS = pipeline.load_motion_stats(ROOT / "assets" / "motion_stats.json")


class ZeroNetwork(torch.nn.Module):
    """A stand-in MMDiT that predicts a zero velocity field."""

    vtxt_input_dim = 8

    def forward(self, x, ctxt_input, vtxt_input, timesteps, x_mask_temporal, ctxt_mask_temporal,
                **kwargs):
        return torch.zeros_like(x)


class TargetNetwork(torch.nn.Module):
    """A stand-in MMDiT whose x1 prediction is a fixed latent."""

    vtxt_input_dim = 8

    def __init__(self, target):
        super().__init__()
        self.target = target
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, x, ctxt_input, vtxt_input, timesteps, x_mask_temporal, ctxt_mask_temporal,
                **kwargs):
        return (self.target * self.scale).expand_as(x)


class RowNetwork(torch.nn.Module):
    """Conditional rows add one, unconditional rows add zero: CFG becomes a scale."""

    vtxt_input_dim = 8

    def forward(self, x, ctxt_input, vtxt_input, timesteps, x_mask_temporal, ctxt_mask_temporal,
                **kwargs):
        signal = (ctxt_input["feature"].abs().sum(dim=(1, 2)) > 0).to(x.dtype).reshape(-1, 1, 1)
        return x + signal


class RecordingNetwork(torch.nn.Module):
    """Records the conditioning tensors the sampler actually handed it."""

    vtxt_input_dim = 8

    def __init__(self):
        super().__init__()
        self.vtxt = []

    def forward(self, x, ctxt_input, vtxt_input, timesteps, x_mask_temporal, ctxt_mask_temporal,
                **kwargs):
        self.vtxt.append(vtxt_input.detach().clone())
        return torch.zeros_like(x)


def _model(network=None, pred_type="velocity"):
    config = {**CONFIG, "train_pipeline_args": {**CONFIG["train_pipeline_args"],
                                               "pred_type": pred_type}}
    return pipeline.FlowHMRModel(network or ZeroNetwork(), STATS, config, "test.ckpt",
                                 torch.float32, torch.device("cpu"))


def _feature(frames=FRAMES, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return {"feature": torch.randn(1, frames, 8, generator=generator) + 0.1,
            "camera_R": torch.randn(1, frames, 9, generator=generator)}


def _motion(frames=FRAMES, foot_y=0.05, foot_drift=0.0, pelvis_y=0.92, contacts=1.0,
            root_drift=0.0):
    joints = torch.zeros(1, frames, JOINTS, 3)
    joints[..., 1] = pelvis_y
    joints[..., [4, 5], 1] = pelvis_y - 0.45
    joints[..., [1, 2], 1] = pelvis_y - 0.04
    drift = torch.linspace(0.0, foot_drift, frames).reshape(1, frames, 1)
    for ids, sign in (((7, 10), 1.0), ((8, 11), -1.0)):
        joints[..., list(ids), 1] = foot_y
        joints[..., list(ids), 0] = sign * 0.11 + drift
    root = torch.zeros(1, frames, 3)
    root[..., 0] = torch.linspace(0.0, root_drift, frames)
    root[..., 1] = pelvis_y
    rotations = torch.zeros(1, frames, JOINTS, 6)
    rotations[..., 0] = 1.0
    rotations[..., 3] = 1.0
    return {"local_joints_positions": joints, "smooth_root_pos": root, "rot6d": rotations,
            "shapes": torch.zeros(1, 1, 16),
            "foot_contacts": torch.full((1, frames, 4), float(contacts))}


def _visibility(frames=FRAMES, upper=1.0, lower=0.0, feet=None, hands=1.0):
    feet = lower if feet is None else feet
    return {
        "upper_body": np.full(frames, upper, np.float32),
        "lower_body": np.full(frames, lower, np.float32),
        "left_foot": np.full(frames, feet, np.float32),
        "right_foot": np.full(frames, feet, np.float32),
        "left_hand": np.full(frames, hands, np.float32),
        "right_hand": np.full(frames, hands, np.float32),
    }


def _joint_mask(mask, joint):
    return mask[0, 0, inpainting.LOCAL_JOINTS.start + joint * 3]


def _joint_rotation_mask(mask, joint):
    return mask[0, 0, inpainting.LOCAL_ROT.start + joint * 6]


def _foot_min(motion):
    return float(motion["local_joints_positions"][..., list(FOOT_POINTS), 1].min())


class EncodeDecodeTest(unittest.TestCase):
    """The 491 dim layout encode_latent writes is the one decode_latent reads."""

    def setUp(self):
        self.model = _model()
        self.motion = _motion(root_drift=0.8)

    def test_encode_fills_the_explicit_slices(self):
        latent = self.model.encode_latent(self.motion)
        self.assertEqual(tuple(latent.shape), (1, FRAMES, 491))
        self.assertEqual(latent.dtype, torch.float32)

        mean, std = self.model.stats["smooth_root_pos"]
        expected_y = (self.motion["smooth_root_pos"][..., 1:2] - mean[..., 1:2]) / std[..., 1:2]
        self.assertTrue(torch.allclose(latent[..., 2:3], expected_y, atol=1e-6))

        mean, std = self.model.stats["smooth_root_vel"]
        step = 0.8 / (FRAMES - 1)
        expected_vel = torch.zeros(1, FRAMES, 2)
        expected_vel[:, 1:, 0] = step * self.model.fps
        expected = (expected_vel - mean[..., [0, 2]]) / std[..., [0, 2]]
        self.assertTrue(torch.allclose(latent[..., 0:2], expected, atol=1e-5))

        mean, std = self.model.stats["local_joints_positions"]
        expected = (self.motion["local_joints_positions"][..., 12, :] - mean[..., 12, :]) / std[..., 12, :]
        encoded = latent[..., 3 + 12 * 3:3 + 13 * 3].reshape(1, FRAMES, 3)
        self.assertTrue(torch.allclose(encoded, expected, atol=1e-6))

        mean, std = self.model.stats["rep_foot_contacts"]
        expected = (self.motion["foot_contacts"] - mean) / std
        self.assertTrue(torch.allclose(latent[..., 487:491], expected, atol=1e-6))

    def test_decode_is_the_inverse_of_encode(self):
        decoded = self.model.decode_latent(self.model.encode_latent(self.motion))
        for key in ("smooth_root_pos", "local_joints_positions", "rot6d", "shapes", "foot_contacts"):
            with self.subTest(key=key):
                self.assertTrue(torch.allclose(decoded[key], self.motion[key], atol=1e-5),
                                key)

    def test_a_decoded_latent_encodes_back_to_itself(self):
        generator = torch.Generator().manual_seed(11)
        latent = torch.randn(1, FRAMES, 491, generator=generator)
        # decode starts the root velocity at zero and keeps one beta per clip:
        # both are the fixed points encode_latent writes, so the fixture stores
        # them (the velocity as the normalized zero, not as a bare 0).
        mean, std = self.model.stats["smooth_root_vel"]
        latent[0, 0, 0:2] = (0.0 - mean[..., [0, 2]]) / std[..., [0, 2]]
        latent[..., 471:487] = 0.25
        back = self.model.encode_latent(self.model.decode_latent(latent))
        self.assertTrue(torch.allclose(back, latent, atol=1e-5),
                        f"max diff {float((back - latent).abs().max())}")

    def test_a_retimed_root_is_encoded_at_the_rate_it_was_decoded_with(self):
        step_seconds = 1.0 / 24.0
        latent = self.model.encode_latent(self.motion, step_seconds=step_seconds)
        decoded = self.model.decode_latent(latent, step_seconds=step_seconds)
        self.assertTrue(torch.allclose(decoded["smooth_root_pos"],
                                       self.motion["smooth_root_pos"], atol=1e-5))

    def test_a_motion_without_a_required_field_says_which_one(self):
        motion = {key: value for key, value in self.motion.items() if key != "rot6d"}
        with self.assertRaises(ValueError) as raised:
            self.model.encode_latent(motion)
        self.assertIn("rot6d", str(raised.exception))


class LatentMaskTest(unittest.TestCase):
    """The mask says which dimensions are a measurement and which are free."""

    def setUp(self):
        self.model = _model()

    def test_a_waist_up_shot_keeps_the_upper_half_and_releases_the_lower_half(self):
        mask = inpainting.build_latent_mask_491(_visibility())
        self.assertEqual(tuple(mask.shape), (1, FRAMES, 491))
        self.assertTrue(bool(((mask >= 0.0) & (mask <= 1.0)).all()))

        self.assertAlmostEqual(float(_joint_mask(mask, 12)), 1.0)     # chest
        self.assertAlmostEqual(float(_joint_mask(mask, 22)), 1.0)     # left hand
        self.assertAlmostEqual(float(_joint_mask(mask, 51)), 1.0)     # right hand
        self.assertAlmostEqual(float(_joint_mask(mask, 1)), 0.0)      # left hip
        self.assertAlmostEqual(float(_joint_mask(mask, 7)), 0.0)      # left ankle
        self.assertAlmostEqual(float(_joint_rotation_mask(mask, 10)), 0.0)
        self.assertTrue(torch.allclose(mask[..., 487:491], torch.zeros(1, FRAMES, 4)))
        self.assertTrue(torch.allclose(mask[..., 471:487], torch.zeros(1, FRAMES, 16)))

        # The pelvis and the shared spine joints are the soft seam.
        for joint in inpainting.SPINE_JOINTS:
            self.assertAlmostEqual(float(_joint_mask(mask, joint)), 0.5, places=6)
            self.assertAlmostEqual(float(_joint_rotation_mask(mask, joint)), 0.5, places=6)
        self.assertTrue(torch.allclose(mask[..., 0:3], torch.full((1, FRAMES, 3), 0.5)))

    def test_the_spine_soft_weight_moves_the_boundary_between_the_halves(self):
        hard_visible = inpainting.build_latent_mask_491(_visibility(), spine_soft_weight=0.0)
        hard_hidden = inpainting.build_latent_mask_491(_visibility(), spine_soft_weight=1.0)
        for joint in inpainting.SPINE_JOINTS:
            self.assertAlmostEqual(float(_joint_mask(hard_visible, joint)), 1.0)
            self.assertAlmostEqual(float(_joint_mask(hard_hidden, joint)), 0.0)

    def test_a_fully_visible_subject_keeps_every_measured_dimension(self):
        mask = inpainting.build_latent_mask_491(_visibility(upper=1.0, lower=1.0, feet=1.0))
        self.assertTrue(torch.allclose(mask[..., :471], torch.ones(1, FRAMES, 471)))
        self.assertTrue(torch.allclose(mask[..., 487:491], torch.ones(1, FRAMES, 4)))

    def test_a_head_only_shot_hides_the_lower_half_and_releases_the_hands(self):
        mask = inpainting.build_latent_mask_491(
            _visibility(upper=0.0, lower=1.0, feet=1.0, hands=0.0))
        self.assertAlmostEqual(float(_joint_mask(mask, 9)), 0.0)
        self.assertAlmostEqual(float(_joint_mask(mask, 22)), 0.0)
        self.assertAlmostEqual(float(_joint_mask(mask, 1)), 1.0)
        self.assertTrue(torch.allclose(mask[..., 487:491], torch.ones(1, FRAMES, 4)))

    def test_lock_shapes_holds_the_identity_slice(self):
        free = inpainting.build_latent_mask_491(_visibility())
        locked = inpainting.build_latent_mask_491(_visibility(), lock_shapes=True)
        self.assertTrue(torch.allclose(free[..., 471:487], torch.zeros(1, FRAMES, 16)))
        self.assertTrue(torch.allclose(locked[..., 471:487], torch.ones(1, FRAMES, 16)))

    def test_the_mask_is_a_view_onto_the_visible_joint_track(self):
        visibility = truncation.compute_visibility(
            np.tile(np.asarray([50.0, 20.0, 350.0, 400.0], np.float32), (FRAMES, 1)), (400, 400))
        mask = inpainting.build_latent_mask_491(visibility)
        joints = truncation.parts_to_joints_52(visibility)
        self.assertAlmostEqual(float(_joint_mask(mask, 12)), float(joints[0, 12]))
        self.assertAlmostEqual(float(_joint_mask(mask, 4)), float(joints[0, 4]))

    def test_an_empty_visibility_is_refused(self):
        with self.assertRaises(ValueError):
            inpainting.build_latent_mask_491({})


def _frozen_sample(model, feature, steps, cfg_scale, seed, solver="euler"):
    """The pre-Issue-9 sampling loop, kept as the baseline the new path must match."""
    frames = feature["feature"].shape[-2]
    noise = pipeline._manual_seed_noise((1, frames, model.latent_dim), seed, model.device)
    ctxt, vtxt, temporal = model._conditioning(feature, cfg_scale, frames, 1, model.dtype)
    do_cfg = cfg_scale > 1.0
    x = noise
    grid = torch.linspace(0, 1, steps + 1, device=model.device, dtype=torch.float32)
    t_eps = 1.0 / steps

    def velocity(t, value):
        t = t.clamp(max=1.0 - t_eps)
        x_input = torch.cat([value, value], dim=0) if do_cfg else value
        pred = model.network(x=x_input.to(model.dtype), ctxt_input=ctxt, vtxt_input=vtxt,
                             timesteps=t.expand(x_input.shape[0]).to(model.dtype),
                             x_mask_temporal=temporal, ctxt_mask_temporal=temporal).float()
        if model.pred_type == "velocity":
            out = pred
        elif model.pred_type == "x1":
            out = (pred - x_input) / (1.0 - t).clamp_min(t_eps)
        elif model.pred_type == "x1raw":
            out = pred - (torch.cat([noise, noise], dim=0) if do_cfg else noise)
        else:
            raise ValueError(model.pred_type)
        if do_cfg:
            base, text = out.chunk(2, dim=0)
            out = base + cfg_scale * (text - base)
        return out

    with torch.inference_mode():
        for index in range(steps):
            t, dt = grid[index], grid[index + 1] - grid[index]
            if solver == "euler":
                x = x + dt * velocity(t, x)
            elif solver == "midpoint":
                first = velocity(t, x)
                x = x + dt * velocity(t + dt * 0.5, x + dt * 0.5 * first)
            elif solver == "heun":
                first = velocity(t, x)
                x = x + dt * 0.5 * (first + velocity(t + dt, x + dt * first))
            else:
                first = velocity(t, x)
                second = velocity(t + dt * 0.5, x + dt * 0.5 * first)
                third = velocity(t + dt * 0.5, x + dt * 0.5 * second)
                x = x + dt / 6.0 * (first + 2.0 * second + 2.0 * third
                                    + velocity(t + dt, x + dt * third))
    return x.detach()


class FlowInpaintingTest(unittest.TestCase):
    """Stage A: visible dimensions ride the reference, released ones do not."""

    def test_the_released_half_is_not_copied_from_the_reference(self):
        model = _model()
        reference = model.encode_latent(_motion(pelvis_y=1.1, foot_y=0.4))
        mask = inpainting.build_latent_mask_491(_visibility())
        result = model.sample(_feature(), steps=4, seed=1, latent_mask=mask,
                              reference_latent=reference)
        visible = mask[0, :, :471] > 0.99
        self.assertTrue(torch.allclose(result[0][:, :471][visible],
                                       reference[0][:, :471][visible]))
        hidden = mask[0, :, 3:159] < 0.01
        self.assertGreater(float((result[0][:, 3:159][hidden]
                                  - reference[0][:, 3:159][hidden]).abs().max()), 1e-3)

    def test_no_mask_and_no_guidance_reproduces_the_old_loop_bit_for_bit(self):
        for solver in ("euler", "midpoint", "heun", "rk4"):
            for pred_type in ("velocity", "x1"):
                with self.subTest(solver=solver, pred_type=pred_type):
                    model = _model(pred_type=pred_type)
                    feature = _feature()
                    steps = 3
                    old = _frozen_sample(model, feature, steps, 2.0, 7, solver)
                    new = model.sample(feature, steps=steps, cfg_scale=2.0, seed=7,
                                       solver=solver, latent_mask=None, reference_latent=None,
                                       offscreen_cfg_scale=None, subject_profile=None,
                                       guidance=None, vtxt=None)
                    self.assertTrue(torch.equal(old, new))

    def test_a_reference_without_a_mask_changes_nothing(self):
        model = _model()
        feature = _feature()
        reference = model.encode_latent(_motion())
        plain = model.sample(feature, steps=3, seed=2)
        with_reference = model.sample(feature, steps=3, seed=2, reference_latent=reference)
        self.assertTrue(torch.equal(plain, with_reference))

    def test_offscreen_cfg_scale_blends_per_dimension(self):
        model = _model(RowNetwork())
        reference = model.encode_latent(_motion(pelvis_y=1.0, foot_y=0.3))
        mask = inpainting.build_latent_mask_491(_visibility())
        feature = _feature()
        shared = model.sample(feature, steps=3, cfg_scale=2.0, seed=1, latent_mask=mask,
                              reference_latent=reference, offscreen_cfg_scale=2.0)
        released = model.sample(feature, steps=3, cfg_scale=2.0, seed=1, latent_mask=mask,
                                reference_latent=reference, offscreen_cfg_scale=1.0)
        visible = mask[0, :, :471] > 0.99
        self.assertTrue(torch.equal(shared[0][:, :471][visible],
                                    released[0][:, :471][visible]),
                        "the anchored half must not depend on the off-screen CFG scale")
        hidden = mask[0, :, 3:159] < 0.01
        self.assertGreater(float((shared[0][:, 3:159][hidden]
                                  - released[0][:, 3:159][hidden]).abs().max()), 1e-4)

    def test_subject_profile_locks_the_shapes_slice(self):
        model = _model()
        reference = model.encode_latent(_motion())
        profile = {"shapes": torch.arange(16, dtype=torch.float32) * 0.05 - 0.3}
        mask = inpainting.build_latent_mask_491(_visibility())
        result = model.sample(_feature(), steps=2, seed=1, latent_mask=mask,
                              reference_latent=reference, subject_profile=profile)
        mean, std = model.stats["rep_shapes"]
        expected = (profile["shapes"].reshape(1, 1, 16) - mean) / std
        self.assertTrue(torch.allclose(result[..., 471:487], expected.expand(1, FRAMES, 16),
                                       atol=1e-6))
        self.assertTrue(torch.allclose(model.decode_latent(result)["shapes"],
                                       profile["shapes"].reshape(1, 1, 16), atol=1e-5))

    def test_external_vtxt_reaches_the_network_and_defaults_to_zeros(self):
        model = _model(RecordingNetwork())
        feature = _feature()
        custom = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)
        model.sample(feature, steps=1, seed=0, vtxt=custom)
        self.assertTrue(torch.equal(model.network.vtxt[-1], custom))

        model.network.vtxt.clear()
        model.sample(feature, steps=1, seed=0)
        self.assertTrue(torch.equal(model.network.vtxt[-1], torch.zeros(1, 1, 8)))

    def test_a_wrong_vtxt_width_is_refused(self):
        model = _model()
        with self.assertRaises(ValueError) as raised:
            model.sample(_feature(), steps=1, seed=0, vtxt=torch.zeros(1, 3))
        self.assertIn("vtxt", str(raised.exception))


class GuidedFlowTest(unittest.TestCase):
    """Stage B: a differentiable physical/intent penalty on the predicted x1."""

    def setUp(self):
        self.model = _model()

    def test_standing_raises_and_sitting_lowers_the_pelvis(self):
        low = self.model.encode_latent(_motion(pelvis_y=0.30)).requires_grad_(True)
        standing = inpainting.compute_guidance_grad(low, t=0.5, model=self.model,
                                                    intent="standing", floor_height=0.0)
        self.assertLess(float(standing[..., 2].mean()), 0.0,
                        "standing must push the pelvis up, so x is lowered along -grad")

        high = self.model.encode_latent(_motion(pelvis_y=1.20)).requires_grad_(True)
        sitting = inpainting.compute_guidance_grad(high, t=0.5, model=self.model,
                                                   intent="sitting", floor_height=0.0)
        self.assertGreater(float(sitting[..., 2].mean()), 0.0)

    def test_walking_stays_quiet_inside_its_band(self):
        at_target = self.model.encode_latent(_motion(pelvis_y=0.92)).requires_grad_(True)
        grad = inpainting.compute_guidance_grad(at_target, t=0.5, model=self.model,
                                                intent="walking", floor_height=0.0)
        self.assertLess(float(grad.abs().max()), 1e-6)

    def test_penetration_gradient_points_up(self):
        low = self.model.encode_latent(_motion(foot_y=-0.10)).requires_grad_(True)
        grad = inpainting.compute_guidance_grad(low, t=0.5, model=self.model,
                                                intent="auto", floor_height=0.0)
        for foot in FOOT_POINTS:
            self.assertLess(float(grad[0, 0, 3 + foot * 3 + 1]), 0.0)

    def test_guided_sampling_reduces_floor_penetration_on_both_solvers(self):
        target = self.model.encode_latent(_motion(foot_y=-0.10))
        model = _model(TargetNetwork(target), pred_type="x1")
        mask = inpainting.build_latent_mask_491(_visibility())
        feature = _feature()
        baseline = self.model.decode_latent(target)
        for solver in ("euler", "heun"):
            with self.subTest(solver=solver):
                config = inpainting.GuidedFlowConfig(
                    intent="auto", guidance_scale=2.0, floor_height=0.0,
                    visibility=_visibility())
                result = model.sample(feature, steps=4, seed=1, solver=solver,
                                      latent_mask=mask, reference_latent=target,
                                      guidance=config)
                self.assertTrue(bool(torch.isfinite(result).all()))
                self.assertGreater(_foot_min(model.decode_latent(result)), _foot_min(baseline))

    def test_guidance_never_touches_the_visible_dimensions(self):
        target = self.model.encode_latent(_motion(foot_y=-0.10))
        model = _model(TargetNetwork(target), pred_type="x1")
        mask = inpainting.build_latent_mask_491(_visibility())
        plain = model.sample(_feature(), steps=3, seed=1, latent_mask=mask,
                             reference_latent=target)
        guided = model.sample(_feature(), steps=3, seed=1, latent_mask=mask,
                              reference_latent=target,
                              guidance=inpainting.GuidedFlowConfig(
                                  intent="auto", guidance_scale=2.0, floor_height=0.0,
                                  visibility=_visibility()))
        visible = mask[0, :, :471] > 0.99
        self.assertTrue(torch.equal(plain[0][:, :471][visible], guided[0][:, :471][visible]))

    def test_guidance_does_not_backpropagate_into_the_network(self):
        target = self.model.encode_latent(_motion(foot_y=-0.10))
        model = _model(TargetNetwork(target), pred_type="x1")
        config = inpainting.GuidedFlowConfig(intent="auto", guidance_scale=1.0,
                                             floor_height=0.0,
                                             visibility=_visibility())
        model.sample(_feature(), steps=3, seed=1, latent_mask=inpainting.build_latent_mask_491(
            _visibility()), reference_latent=target, guidance=config)
        self.assertIsNone(model.network.scale.grad)

    def test_the_sampler_enters_guidance_with_grad_enabled(self):
        target = self.model.encode_latent(_motion(foot_y=-0.10))
        model = _model(TargetNetwork(target), pred_type="x1")
        seen = []

        def guidance(x1_hat, t):
            seen.append((torch.is_grad_enabled(), x1_hat.requires_grad, tuple(x1_hat.shape)))
            return torch.zeros_like(x1_hat)

        model.sample(_feature(), steps=2, seed=1,
                     latent_mask=inpainting.build_latent_mask_491(_visibility()),
                     reference_latent=target, guidance=guidance)
        self.assertTrue(seen)
        self.assertTrue(all(enabled and requires for enabled, requires, _ in seen))
        self.assertEqual(seen[0][2], (1, FRAMES, 491))

    def test_use_floor_ref_is_ignored_until_it_is_enabled(self):
        latents = self.model.encode_latent(_motion(foot_y=0.10)).requires_grad_(True)
        profile = {"floor_ref": 0.30, "shapes": torch.zeros(16)}
        off = inpainting.compute_guidance_grad(latents, t=0.5, model=self.model, intent="auto",
                                               floor_height=0.0, subject_profile=profile,
                                               use_floor_ref=False)
        on = inpainting.compute_guidance_grad(latents, t=0.5, model=self.model, intent="auto",
                                              floor_height=0.0, subject_profile=profile,
                                              use_floor_ref=True)
        self.assertLess(float(off.abs().max()), 1e-6, "another scene's floor must not leak in")
        self.assertGreater(float(on.abs().max()), 0.0)

    def test_use_lower_prior_is_ignored_until_it_is_enabled(self):
        latents = self.model.encode_latent(_motion()).requires_grad_(True)
        prior = torch.zeros(1, 2, JOINTS, 6)
        prior[..., 0] = 3.0
        profile = {"lower_prior": {"rot6d": prior,
                                   "foot_contacts": torch.ones(1, 2, 4)}}
        off = inpainting.compute_guidance_grad(latents, t=0.5, model=self.model, intent="auto",
                                               floor_height=0.0, subject_profile=profile,
                                               use_lower_prior=False)
        on = inpainting.compute_guidance_grad(latents, t=0.5, model=self.model, intent="auto",
                                              floor_height=0.0, subject_profile=profile,
                                              use_lower_prior=True)
        self.assertLess(float(off.abs().max()), 1e-6)
        self.assertGreater(float(on.abs().max()), 0.0)

    def test_auto_intent_does_not_guess_without_a_floor_reference(self):
        high = self.model.encode_latent(_motion(pelvis_y=1.30)).requires_grad_(True)
        grad = inpainting.compute_guidance_grad(high, t=0.5, model=self.model, intent="auto",
                                                floor_height=0.0, subject_profile=None,
                                                use_floor_ref=False)
        self.assertLess(float(grad.abs().max()), 1e-6)

    def test_an_unknown_intent_is_refused(self):
        latents = self.model.encode_latent(_motion())
        with self.assertRaises(ValueError):
            inpainting.compute_guidance_grad(latents, t=0.5, model=self.model, intent="dancing")

    def test_reprojection_only_pulls_visible_joints(self):
        model = self.model
        motion = _motion()
        motion["smooth_root_pos"][..., 2] = 5.0
        latents = model.encode_latent(motion).requires_grad_(True)
        decoded = model.decode_latent(latents)
        joints = decoded["local_joints_positions"]
        root = decoded["smooth_root_pos"]
        world = torch.stack([joints[..., 0] + root[..., 0:1], joints[..., 1],
                             joints[..., 2] + root[..., 2:3]], dim=-1)
        intrinsic = torch.tensor([[500.0, 0.0, 256.0], [0.0, 500.0, 256.0],
                                  [0.0, 0.0, 1.0]])
        predicted = torch.stack([
            intrinsic[0, 2] - intrinsic[0, 0] * world[..., 0] / world[..., 2].clamp_min(1e-6),
            intrinsic[1, 2] - intrinsic[1, 1] * world[..., 1] / world[..., 2].clamp_min(1e-6)],
            dim=-1)
        matched = inpainting.compute_guidance_grad(
            latents, t=0.5, model=model, intent="auto", floor_height=0.0,
            target_keypoints_2d=predicted, intrinsic=intrinsic)
        self.assertLess(float(matched.abs().max()), 1e-5)
        shifted = inpainting.compute_guidance_grad(
            latents.detach().clone().requires_grad_(True), t=0.5, model=model,
            intent="auto", floor_height=0.0, target_keypoints_2d=predicted + 8.0,
            intrinsic=intrinsic)
        self.assertGreater(float(shifted.abs().max()), 0.0)


class PhysicsSelectionTest(unittest.TestCase):
    """Stage A selection: grounded beats penetrating and slipping."""

    def setUp(self):
        self.model = _model()

    def test_a_grounded_candidate_scores_zero(self):
        score = inpainting.score_candidate_physics(_motion())
        self.assertAlmostEqual(score["total"], 0.0, places=6)
        self.assertAlmostEqual(score["ground_penetration"], 0.0, places=6)
        self.assertAlmostEqual(score["foot_slip"], 0.0, places=6)

    def test_a_penetrating_candidate_scores_worse(self):
        grounded = inpainting.score_candidate_physics(_motion())
        penetrating = inpainting.score_candidate_physics(_motion(foot_y=-0.10))
        self.assertGreater(penetrating["ground_penetration"], 0.0)
        self.assertGreater(penetrating["total"], grounded["total"])

    def test_a_slipping_candidate_scores_worse(self):
        grounded = inpainting.score_candidate_physics(_motion())
        slipping = inpainting.score_candidate_physics(_motion(foot_drift=0.08))
        self.assertGreater(slipping["foot_slip"], 0.0)
        self.assertGreater(slipping["total"], grounded["total"])

    def test_visible_feet_carry_no_penalty(self):
        visible = inpainting.score_candidate_physics(
            _motion(foot_y=-0.10), visibility=_visibility(upper=1.0, lower=1.0, feet=1.0))
        self.assertAlmostEqual(visible["ground_penetration"], 0.0, places=6)

    def test_the_floor_height_is_a_parameter(self):
        negative = inpainting.score_candidate_physics(_motion(foot_y=-0.10), floor_height=-0.20)
        self.assertAlmostEqual(negative["ground_penetration"], 0.0, places=6)
        raised = inpainting.score_candidate_physics(_motion(foot_y=0.05), floor_height=0.20)
        self.assertGreater(raised["ground_penetration"], 0.0)

    def test_select_best_candidate_keeps_the_grounded_seed(self):
        latents = torch.cat([
            self.model.encode_latent(_motion()),
            self.model.encode_latent(_motion(foot_y=-0.10)),
            self.model.encode_latent(_motion(foot_drift=0.08)),
        ], dim=0)
        best, index, scores = inpainting.select_best_candidate(latents, self.model)
        self.assertEqual(index, 0)
        self.assertEqual(len(scores), 3)
        self.assertEqual(tuple(best.shape), (1, FRAMES, 491))
        self.assertTrue(torch.equal(best, latents[0:1]))
        self.assertLess(scores[0]["total"], scores[1]["total"])
        self.assertLess(scores[0]["total"], scores[2]["total"])

    def test_select_best_candidate_accepts_a_list(self):
        items = [self.model.encode_latent(_motion(foot_y=-0.10)),
                 self.model.encode_latent(_motion())]
        best, index, scores = inpainting.select_best_candidate(items, self.model)
        self.assertEqual(index, 1)
        self.assertEqual(len(scores), 2)
        self.assertTrue(torch.equal(best, items[1]))


def _node_class():
    """The real node module, imported without running the registry entrypoint."""
    if "ysc_flowhmr" not in sys.modules:
        _register("ysc_flowhmr", ROOT)
    if "ysc_flowhmr.nodes" not in sys.modules:
        _register("ysc_flowhmr.nodes", ROOT / "nodes")
    return importlib.import_module("ysc_flowhmr.nodes.motion").FlowHMRInpaintSampler


class InpaintNodeTest(unittest.TestCase):
    """The ComfyUI node wires the two stages and reports what it chose."""

    def test_the_node_returns_a_locked_candidate_and_a_report(self):
        model = _model()
        reference = model.encode_latent(_motion())
        node = _node_class()
        best, report = node.execute(
            model=model, feature=_feature(), reference_latent=reference,
            visibility=_visibility(), steps=2, cfg_scale=1.0, offscreen_cfg_scale=1.0,
            seed=4, num_candidates=2, solver="euler", intent="auto", guidance_scale=0.0,
            spine_soft_weight=0.5).args
        self.assertEqual(tuple(best.shape), (1, FRAMES, 491))
        self.assertIn("inpaint", report)
        self.assertIn("chosen", report)
        self.assertIn("#1", report)
        mask = inpainting.build_latent_mask_491(_visibility())
        visible = mask[0, :, :471] > 0.99
        self.assertTrue(torch.allclose(best[0][:, :471][visible],
                                       reference[0][:, :471][visible]))

    def test_the_node_runs_stage_b_when_guidance_is_enabled(self):
        model = _model()
        reference = model.encode_latent(_motion(foot_y=-0.10))
        node = _node_class()
        best, report = node.execute(
            model=model, feature=_feature(), reference_latent=reference,
            visibility=_visibility(), steps=2, cfg_scale=1.0, offscreen_cfg_scale=1.0,
            seed=0, num_candidates=1, solver="euler", intent="standing", guidance_scale=1.0,
            spine_soft_weight=0.5, subject_profile={"shapes": torch.zeros(16)},
            use_floor_ref=False, use_lower_prior=False).args
        self.assertEqual(tuple(best.shape), (1, FRAMES, 491))
        self.assertIn("intent standing", report)
        self.assertIn("floor_ref off", report)

    def test_the_node_rejects_a_mismatched_visibility_track(self):
        model = _model()
        node = _node_class()
        with self.assertRaises(ValueError) as raised:
            node.execute(
                model=model, feature=_feature(), reference_latent=model.encode_latent(_motion()),
                visibility=_visibility(frames=FRAMES + 1), steps=1, cfg_scale=1.0,
                offscreen_cfg_scale=1.0, seed=0, num_candidates=1, solver="euler",
                intent="auto", guidance_scale=0.0, spine_soft_weight=0.5)
        self.assertIn("frames", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
