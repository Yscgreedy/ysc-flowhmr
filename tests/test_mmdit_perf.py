"""MMDiT attention backend, ODE invariant precomputation, shared RoPE, and torch.compile.

Covers Issue #7:
- Fused SDPA backend selection (cuDNN / memory-efficient with MATH fallback,
  plus FLOWHMR_SDPA_BACKEND=math override) and single-pass mask sanitization.
- ODE-loop invariant precomputation (ctxt_encoder, vtxt_encoder, refiner
  context/mask, narrowband attention mask / AttentionPlan built once per sample).
- Single shared RotaryEmbedding across all double and single stream blocks.
- Optional torch.compile wiring on load_model / FlowHMRModelLoader.

    python -m unittest discover -s tests -p "test_mmdit_perf.py" -v
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch.nn.attention import SDPBackend

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)


def _register(name, directory):
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.flowhmr_core", ROOT / "flowhmr_core")


def _import_modules(*names):
    return tuple(importlib.import_module(name) for name in names)


attn_mod, mmdit_mod, pipeline_mod, loading_mod = _import_modules(
    "ysc_flowhmr.flowhmr_core.network.mmdit.attention",
    "ysc_flowhmr.flowhmr_core.network.hymotion_mmdit_for_v2m",
    "ysc_flowhmr.flowhmr_core.motion_pipeline",
    "ysc_flowhmr.nodes.loading",
)


def _tiny_mmdit(attention_backend="original", with_refiner=True, mask_mode="narrowband_v2m"):
    torch.manual_seed(0)
    kwargs = dict(
        input_dim=16,
        feat_dim=32,
        output_dim=16,
        ctxt_input_dim={"feature": 12, "camera_R": 9},
        vtxt_input_dim=8,
        num_layers=3,
        num_heads=4,
        mlp_ratio=2.0,
        mask_mode=mask_mode,
        attention_backend=attention_backend,
        attention_query_chunk_size=4,
        narrowband_length=0.2,
        narrowband_v2m_length=6.0,
        narrowband_tm_length=0.0,
    )
    if with_refiner:
        kwargs["text_refiner_module"] = "flowhmr/network/token_refiner.SingleTokenRefiner"
        kwargs["text_refiner_cfg"] = {"num_layers": 1}
    net = mmdit_mod.HunyuanMotionMMDiT(**kwargs)
    net.eval()
    return net


def _tiny_model(net, dtype=torch.float32):
    model = types.SimpleNamespace(
        dtype=dtype,
        device=torch.device("cpu"),
        pred_type="x1",
        latent_dim=16,
        validation_steps=4,
        network=net,
        compiled=False,
    )
    model.sample = types.MethodType(pipeline_mod.FlowHMRModel.sample, model)
    model._conditioning = types.MethodType(pipeline_mod.FlowHMRModel._conditioning, model)
    return model


def _sample_feature(frames=8, seed=11):
    gen = torch.Generator().manual_seed(seed)
    return {
        "feature": torch.randn(1, frames, 12, generator=gen),
        "camera_R": torch.randn(1, frames, 9, generator=gen),
    }


class SdpaBackendTest(unittest.TestCase):
    def test_auto_enables_fused_backends_with_math_fallback(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLOWHMR_SDPA_BACKEND", None)
            backends = attn_mod.resolve_sdpa_backends()
        self.assertIn(SDPBackend.EFFICIENT_ATTENTION, backends)
        self.assertEqual(backends[-1], SDPBackend.MATH)

    def test_math_override_forces_math_only(self):
        with mock.patch.dict(os.environ, {"FLOWHMR_SDPA_BACKEND": "math"}):
            self.assertEqual(attn_mod.resolve_sdpa_backends(), [SDPBackend.MATH])

    def test_invalid_sdpa_env_raises(self):
        with mock.patch.dict(os.environ, {"FLOWHMR_SDPA_BACKEND": "bogus"}):
            with self.assertRaises(ValueError):
                attn_mod.resolve_sdpa_backends()

    def test_pre_sanitized_mask_matches_unsanitized_and_handles_all_inf_rows(self):
        torch.manual_seed(1)
        q = torch.randn(2, 6, 4, 8)
        k = torch.randn(2, 6, 4, 8)
        v = torch.randn(2, 6, 4, 8)
        raw_mask = torch.zeros(2, 1, 6, 6)
        raw_mask[:, :, -1, :] = float("-inf")  # fully masked query row

        ref = attn_mod.attention(q, k, v, mode="torch", attn_mask=raw_mask, training=False)
        sanitized = attn_mod.sanitize_attn_mask(raw_mask, q.dtype)
        got = attn_mod.attention(
            q, k, v, mode="torch", attn_mask=sanitized, training=False, mask_sanitized=True
        )
        self.assertTrue(bool(torch.isfinite(got).all()))
        self.assertTrue(torch.allclose(ref, got, atol=1e-6, rtol=1e-6))


class SharedRopeTest(unittest.TestCase):
    def test_all_blocks_share_single_rotary_embedding_instance(self):
        net = _tiny_mmdit()
        for block in net.double_blocks:
            self.assertIs(block.rotary_emb, net.rotary_emb)
        for block in net.single_blocks:
            self.assertIs(block.rotary_emb, net.rotary_emb)
        # Non-persistent RoPE buffers must not pollute checkpoint state_dict keys.
        self.assertFalse(any("rotary_emb" in key for key in net.state_dict()))


class OdeInvariantPrecomputationTest(unittest.TestCase):
    def test_prepared_conditioning_matches_unprepared_forward_exactly(self):
        for backend in ("original", "query_batched"):
            for with_refiner in (True, False):
                with self.subTest(backend=backend, with_refiner=with_refiner):
                    net = _tiny_mmdit(attention_backend=backend, with_refiner=with_refiner)
                    torch.manual_seed(42)
                    bsz, frames = 2, 8
                    x = torch.randn(bsz, frames, 16)
                    ctxt = {
                        "feature": torch.randn(bsz, frames, 12),
                        "camera_R": torch.randn(bsz, frames, 9),
                    }
                    vtxt = torch.zeros(bsz, 1, 8)
                    mask = torch.ones(bsz, frames, dtype=torch.bool)
                    mask[1, -2:] = False  # exercise padded tail rows
                    t = torch.tensor([0.25, 0.75])

                    with torch.inference_mode():
                        ref = net(x, ctxt, vtxt, t, mask, mask)
                        prepared = net.prepare_conditioning(
                            bsz=bsz,
                            motion_len=frames,
                            ctxt_input=ctxt,
                            vtxt_input=vtxt,
                            x_mask_temporal=mask,
                            ctxt_mask_temporal=mask,
                            dtype=x.dtype,
                        )
                        got = net(x, ctxt, vtxt, t, mask, mask, prepared_conditioning=prepared)

                    self.assertTrue(bool(torch.isfinite(got).all()))
                    self.assertTrue(torch.allclose(ref, got, atol=1e-6, rtol=1e-6))

    def test_sample_builds_conditioning_and_attention_plan_only_once_across_ode_steps(self):
        for backend in ("original", "query_batched"):
            with self.subTest(backend=backend):
                net = _tiny_mmdit(attention_backend=backend, with_refiner=True)
                model = _tiny_model(net)
                feat = _sample_feature(frames=8)

                with (
                    mock.patch.object(net, "prepare_conditioning", wraps=net.prepare_conditioning) as prep_spy,
                    mock.patch.object(net, "_encode_ctxt", wraps=net._encode_ctxt) as ctxt_spy,
                    mock.patch.object(
                        mmdit_mod, "build_local_attention_plan", wraps=mmdit_mod.build_local_attention_plan
                    ) as plan_spy,
                ):
                    out = model.sample(feat, steps=4, cfg_scale=2.0, seed=3, solver="euler")

                self.assertEqual(tuple(out.shape), (1, 8, 16))
                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertEqual(prep_spy.call_count, 1)
                self.assertEqual(ctxt_spy.call_count, 1)
                self.assertEqual(plan_spy.call_count, 1 if backend == "query_batched" else 0)

    def test_sample_skips_per_layer_isinf_mask_scans(self):
        net = _tiny_mmdit(attention_backend="original", with_refiner=True)
        model = _tiny_model(net)
        feat = _sample_feature(frames=8)

        with (
            mock.patch.object(mmdit_mod, "sanitize_attn_mask", wraps=mmdit_mod.sanitize_attn_mask) as prep_san_spy,
            mock.patch.object(attn_mod, "sanitize_attn_mask", wraps=attn_mod.sanitize_attn_mask) as layer_san_spy,
        ):
            model.sample(feat, steps=4, cfg_scale=1.0, seed=5, solver="euler")

        # Sanitized once inside prepare_conditioning, never repeated per layer/step inside attention().
        self.assertEqual(prep_san_spy.call_count, 1)
        self.assertEqual(layer_san_spy.call_count, 0)


class CompileOptionTest(unittest.TestCase):
    def test_loader_schema_exposes_optional_compile_default_false(self):
        schema = loading_mod.FlowHMRModelLoader.define_schema()
        by_id = {inp.id: inp for inp in schema.inputs}
        self.assertIn("compile", by_id)
        self.assertTrue(by_id["compile"].optional)
        self.assertIs(by_id["compile"].default, False)

    def test_sample_unwraps_compiled_module_for_prepare_conditioning(self):
        net = _tiny_mmdit(attention_backend="original", with_refiner=True)

        class FakeCompiled(torch.nn.Module):
            def __init__(self, orig):
                super().__init__()
                self._orig_mod = orig
                self.vtxt_input_dim = orig.vtxt_input_dim

            def forward(self, *args, **kwargs):
                return self._orig_mod(*args, **kwargs)

        wrapped = FakeCompiled(net)
        model = _tiny_model(wrapped)
        feat = _sample_feature(frames=6)

        with mock.patch.object(net, "prepare_conditioning", wraps=net.prepare_conditioning) as prep_spy:
            out = model.sample(feat, steps=3, cfg_scale=1.0, seed=1, solver="euler")

        self.assertEqual(tuple(out.shape), (1, 6, 16))
        self.assertEqual(prep_spy.call_count, 1)


if __name__ == "__main__":
    unittest.main()
