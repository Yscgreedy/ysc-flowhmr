"""The sampling loop, and what precision the ODE state is carried at.

bf16 is a forward-pass setting: the state, the grid and the step arithmetic stay
float32, so a twenty step integration does not round twenty times.

    python -m unittest discover -s tests -p "test_sampler_loop.py" -v
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)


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


pipeline, = _import_clean("ysc_flowhmr.flowhmr_core.motion_pipeline")

FRAMES = 5


class FakeNetwork(torch.nn.Module):
    """The state scaled by the conditioning row, so a mispaired half changes a number.

    An unconditional row carries a zero feature and predicts the state unchanged;
    a conditional row scales it.  Pairing the halves the wrong way then shows up in
    the value, where a shape check would have passed.
    """

    vtxt_input_dim = 3

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, ctxt_input, vtxt_input, timesteps, x_mask_temporal, ctxt_mask_temporal):
        signal = ctxt_input["feature"].sum(dim=(1, 2)).reshape(-1, 1, 1)
        self.calls.append({"rows": int(x.shape[0]), "signal": signal.reshape(-1).tolist(),
                           "x_dtype": x.dtype, "t_dtype": timesteps.dtype})
        return x * (1.0 + signal)


def _model(dtype=torch.float32, pred_type="velocity"):
    model = types.SimpleNamespace(dtype=dtype, device=torch.device("cpu"), pred_type=pred_type,
                                  latent_dim=491, network=FakeNetwork())
    model.sample = types.MethodType(pipeline.FlowHMRModel.sample, model)
    model._conditioning = types.MethodType(pipeline.FlowHMRModel._conditioning, model)
    return model


def _feature(seed=3):
    generator = torch.Generator().manual_seed(seed)
    return {"feature": torch.randn(1, FRAMES, 8, generator=generator) + 0.1,
            "camera_R": torch.randn(1, FRAMES, 9, generator=generator)}


class PrecisionTest(unittest.TestCase):
    def test_a_half_precision_net_leaves_the_state_in_float32(self):
        latent = _model(dtype=torch.bfloat16).sample(_feature(), steps=3, cfg_scale=1.0, seed=0,
                                                     solver="heun")
        self.assertEqual(latent.dtype, torch.float32)

    def test_the_forward_pass_is_the_only_place_the_dtype_applies(self):
        model = _model(dtype=torch.bfloat16)
        model.sample(_feature(), steps=1, cfg_scale=1.0, seed=0, solver="euler")
        call = model.network.calls[0]
        self.assertEqual((call["x_dtype"], call["t_dtype"]), (torch.bfloat16, torch.bfloat16))

    def test_the_last_step_of_a_multistage_solver_stays_finite(self):
        # heun and rk4 evaluate the x1 form at t = 1, where the division is clamped.
        for solver in ("heun", "rk4"):
            with self.subTest(solver=solver):
                latent = _model(pred_type="x1").sample(_feature(), steps=3, cfg_scale=1.0, seed=0,
                                                       solver=solver)
                self.assertTrue(bool(torch.isfinite(latent).all()))


if __name__ == "__main__":
    unittest.main()
