"""Issue #33 part 3: the perception nodes a graph no longer has to wire.

Assemble FlowHMR Feature used to demand a camera_R, so a fixed-camera shot still
needed a camera node feeding it.  Unwired, it now builds a static camera for the
tokens' own frame count.  The static-shot check says which frame the first hard
cut is on instead of burying it in the report text.  FlowHMR Token Cache folds a
person mask into its key, so a masked run never reads the tokens of the same clip
that were computed without it.  And the two nodes newer ones replaced -
PersonDetector and FlowHMRPersonCrop - are gone rather than left unwired.

Everything here is synthetic: no weights, no GPU, and the cache cases stop at a
recorder standing in for the token pass.

    python tests/test_perception_simplify.py
"""

import importlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import comfy_stub
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

perception = importlib.import_module("ysc_flowhmr.nodes.perception")
token_files = importlib.import_module("ysc_flowhmr.flowhmr_core.tokens")
vggt_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.vggt_adapter")

FEATURE_DIM = token_files.FEATURE_DIM
FRAMES, HEIGHT, WIDTH = 4, 48, 64


def _camera(count):
    """A camera the way VGGT hands it over: one rotation per frame, all valid."""
    angles = torch.arange(count, dtype=torch.float32) * 0.1
    rotation = torch.zeros(count, 3, 3)
    rotation[:, 0, 0] = torch.cos(angles)
    rotation[:, 0, 2] = torch.sin(angles)
    rotation[:, 1, 1] = 1.0
    rotation[:, 2, 0] = -torch.sin(angles)
    rotation[:, 2, 2] = torch.cos(angles)
    return {"rotation": rotation, "valid": torch.ones(count, dtype=torch.bool)}


def _texture(seed, height=HEIGHT, width=WIDTH):
    """A still with corners worth tracking: noise, so two seeds are two shots."""
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


class FeatureAssemble(unittest.TestCase):
    """The assembler fills in the camera the graph did not supply."""

    def setUp(self):
        self.tokens = torch.arange(FRAMES * FEATURE_DIM, dtype=torch.float32).reshape(FRAMES, FEATURE_DIM)

    def test_tokens_alone_get_a_static_camera(self):
        feature = perception.FlowHMRFeatureAssemble.execute(self.tokens).args[0]
        self.assertEqual(tuple(feature["feature"].shape), (1, FRAMES, FEATURE_DIM))
        self.assertEqual(tuple(feature["camera_R"].shape), (1, FRAMES, 9))
        # Relative to the first frame a static camera is the identity, every frame.
        expected = torch.eye(3).reshape(9).expand(FRAMES, 9)
        self.assertTrue(torch.allclose(feature["camera_R"][0], expected))

    def test_a_camera_is_conditioned_like_the_camera_node_would(self):
        camera = _camera(FRAMES)
        feature = perception.FlowHMRFeatureAssemble.execute(self.tokens, camera=camera).args[0]
        self.assertTrue(torch.allclose(feature["camera_R"],
                                       vggt_adapter.camera_conditioning(camera)[0][None]))

    def test_a_wired_camera_R_still_wins(self):
        camera_R = vggt_adapter.camera_conditioning(_camera(FRAMES))[0][None]
        wired = perception.FlowHMRFeatureAssemble.execute(self.tokens, camera_R).args[0]
        self.assertTrue(torch.allclose(wired["camera_R"], camera_R.float()))
        # A batched token tensor is the same clip: it keeps the same frame count.
        batched = perception.FlowHMRFeatureAssemble.execute(self.tokens[None]).args[0]
        self.assertTrue(torch.allclose(batched["feature"], wired["feature"]))
        self.assertEqual(tuple(batched["camera_R"].shape), (1, FRAMES, 9))


class StaticCameraCheck(unittest.TestCase):
    """The fourth output names the first cut, so a sampler need not parse text."""

    def _run(self, frames):
        image = torch.from_numpy(np.stack(frames)).float() / 255.0
        return perception.FlowHMRStaticCameraCheck.execute(image).args

    def test_a_static_clip_has_no_first_cut(self):
        is_static, _, report, first_cut = self._run([_texture(11)] * 10)
        self.assertTrue(is_static)
        self.assertEqual(first_cut, 0)
        self.assertNotIn("scene cut", report)

    def test_a_cut_at_frame_15_is_the_first_cut_frame(self):
        is_static, _, report, first_cut = self._run([_texture(21)] * 15 + [_texture(22)] * 15)
        self.assertFalse(is_static)
        self.assertEqual(first_cut, 15)
        self.assertIn("scene cut at frames [15]", report)


class _SAM3D:
    """Only what FlowHMRTokenCache reads off the loader: the checkpoint in the key."""

    checkpoint = ""


class TokenCacheMask(unittest.TestCase):
    """A mask is part of the key, and reaches the pass that computes the tokens."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.cache = self.output / token_files.CACHE_DIR
        # The module global the node reads, not sys.modules["folder_paths"].
        patcher = mock.patch.object(perception.folder_paths, "get_output_directory",
                                    return_value=str(self.output))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.image = torch.rand(FRAMES, HEIGHT, WIDTH, 3)
        self.boxes = torch.tensor([[8.0, 6.0, 40.0, 44.0]] * FRAMES)
        self.masks_seen = []
        patcher = mock.patch.object(perception, "_extract_tokens", self._extract)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _extract(self, sam3d, frames, boxes, camera, hand_stride, on_progress,
                 offload_after=False, masks=None):
        self.masks_seen.append(masks)
        return {"tokens": torch.zeros(len(frames), FEATURE_DIM),
                "hand_boxes": np.zeros((len(frames), 2, 4), dtype=np.float32)}

    def _run(self, mask=None):
        with mock.patch.object(perception, "_load_sam3d", return_value=_SAM3D()):
            return perception.SAM3DFeatureExtract.execute(
                self.image, self.boxes, "model.ckpt", "auto", 1, mask=mask).args[-1]

    def test_a_mask_is_a_different_clip(self):
        unmasked = self._run()
        self.assertIn("cache miss", unmasked)
        mask = torch.zeros(FRAMES, HEIGHT, WIDTH)
        mask[:, 10:30, 20:40] = 1.0
        masked = self._run(mask)
        self.assertIn("cache miss", masked)
        self.assertEqual(len(list(self.cache.glob("*.npz"))), 2,
                         "a masked run must not read the unmasked tokens of this clip")
        self.assertIsNone(self.masks_seen[0])
        self.assertEqual(tuple(self.masks_seen[1].shape), (FRAMES, HEIGHT, WIDTH))
        # The same mask again is the hit it bought: same identity and same key.
        again = self._run(mask)
        self.assertIn("cache hit", again)
        self.assertEqual(again.splitlines()[1].split(" | hit:")[0],
                         masked.splitlines()[1].split(" | hit:")[0])
        self.assertEqual(len(self.masks_seen), 2, "a hit must not run the model again")

    def test_a_single_mask_covers_every_frame(self):
        self._run()
        self._run(torch.ones(HEIGHT, WIDTH))
        self.assertEqual(tuple(self.masks_seen[1].shape), (FRAMES, HEIGHT, WIDTH))


class RemovedNodes(unittest.TestCase):
    """The replaced nodes are gone, not merely unwired."""

    def test_the_module_declares_none_of_the_removed_nodes(self):
        source = (ROOT / "nodes" / "perception.py").read_text(encoding="utf-8")
        for name in ("PersonDetector", "FlowHMRPersonCrop", "YOLOXLoader", "SAM3DLoader",
                     "FlowHMRTokenCache", "FlowHMRCameraFeature", "FlowHMRStaticCamera"):
            self.assertNotIn(f"class {name}(", source)
            self.assertFalse(hasattr(perception, name), name)


if __name__ == "__main__":
    unittest.main()
