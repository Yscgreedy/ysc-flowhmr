"""Issue #31: the inpaint node's floor reference and the overlay's handedness.

``FlowHMRInpaintSampler`` read ``profile_floor`` before anything assigned it, so a
``SubjectProfile`` with ``use_floor_ref`` on raised NameError; it now reads
``floor_ref`` straight off the profile.  ``FlowHMRDrawSkeleton`` mapped +X to the
right of the image, which mirrored a frontal orthographic overlay: internal FlowHMR
coordinates face -Z, so body-right (+X) belongs on the screen's left.

Both cases are synthetic: the overlay projection is pure numpy, and the sampler is
wired to recording stubs so no checkpoint, network or GPU is needed.
"""

import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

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


import comfy_stub  # noqa: E402

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

visualize = importlib.import_module("ysc_flowhmr.nodes.visualize")
inpainting = importlib.import_module("ysc_flowhmr.flowhmr_core.inpainting")
motion_nodes = importlib.import_module("ysc_flowhmr.nodes.motion")

JOINTS = 52
FRAMES = 3
LATENT = 491
# SMPL-H's 22-joint order: 20 is the body's left wrist, 21 its right one.
LEFT_WRIST = 20
RIGHT_WRIST = 21


class OrthographicProjectionTest(unittest.TestCase):
    def test_draw_skeleton_orthographic_maps_positive_x_to_screen_left(self):
        track = np.zeros((1, JOINTS, 3), dtype=np.float32)
        track[0, RIGHT_WRIST] = (0.5, 0.5, 0.0)
        track[0, LEFT_WRIST] = (-0.5, 0.0, 0.0)
        points = visualize._project(track, width=200, height=200, camera=None, distance=2.5)
        right_wrist = points[0, RIGHT_WRIST]
        left_wrist = points[0, LEFT_WRIST]
        self.assertLess(right_wrist[0], 100.0, "body-right +X has to land left of centre")
        self.assertGreater(left_wrist[0], 100.0, "body-left -X has to land right of centre")
        self.assertLess(right_wrist[1], 100.0, "the vertical axis still grows downward")


class FakeModel:
    """The three fields the node reads, plus one zero candidate per seed."""

    max_frame = 360
    device = "cpu"
    fps = 30.0

    def sample(self, feature, **kwargs):
        frames = int(feature["feature"].shape[-2])
        return torch.zeros(len(kwargs["batch_seeds"]), frames, LATENT)


def _feature(frames):
    return {"feature": torch.zeros(1, frames, 8)}


def _visibility(frames):
    return {
        "upper_body": np.ones(frames, np.float32),
        "lower_body": np.zeros(frames, np.float32),
        "left_foot": np.zeros(frames, np.float32),
        "right_foot": np.zeros(frames, np.float32),
        "left_hand": np.ones(frames, np.float32),
        "right_hand": np.ones(frames, np.float32),
    }


class InpaintFloorRefTest(unittest.TestCase):
    def test_inpaint_sampler_use_floor_ref_does_not_raise_name_error(self):
        floors = {}

        def guided(**kwargs):
            floors["config"] = kwargs["floor_height"]
            return types.SimpleNamespace(**kwargs)

        def select(latents, model, *, visibility=None, floor_height=0.0, fps=30.0,
                   step_seconds=None):
            floors["select"] = floor_height
            return latents[0:1], 0, [{"total": 0.0, "ground_penetration": 0.0,
                                      "foot_slip": 0.0, "com_stability": 0.0}]

        with mock.patch.object(inpainting, "GuidedFlowConfig", guided), \
                mock.patch.object(inpainting, "select_best_candidate", select):
            best, report = motion_nodes.FlowHMRInpaintSampler.execute(
                model=FakeModel(), feature=_feature(FRAMES),
                reference_latent=torch.zeros(1, FRAMES, LATENT),
                visibility=_visibility(FRAMES), steps=1, cfg_scale=1.0,
                offscreen_cfg_scale=1.0, seed=0, num_candidates=1, solver="euler",
                intent="auto", guidance_scale=1.0, spine_soft_weight=0.5,
                subject_profile={"floor_ref": 0.12}, use_floor_ref=True,
                use_lower_prior=False).args
        self.assertEqual(tuple(best.shape), (1, FRAMES, LATENT))
        self.assertEqual(floors["config"], 0.12)
        self.assertEqual(floors["select"], 0.12)
        self.assertIn("floor +0.120", report)

    def test_sampler_vram_weights_bytes_accepts_offloaded_model(self):
        class DummyNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(16, dtype=torch.float32))

        class OffloadedModel:
            def __init__(self):
                self.net = DummyNet()
                self.device = torch.device("cpu")
                self.fps = 30.0
                self.max_frame = 360

            def parameters(self):
                return self.net.parameters()

        self.assertEqual(motion_nodes._weights_bytes([OffloadedModel()]), 16 * 4)


if __name__ == "__main__":
    unittest.main()
