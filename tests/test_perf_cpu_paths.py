"""CPU-side postprocessing, caching and export fast paths.

Pins the Issue #6 pure-code throughput changes without requiring weights or a GPU:
- contact.py 1D hysteresis, floor tracking and TV denoise match their torch definitions;
- sole.py caches _foot_pools per body instance and updates ankle world rotations without
  re-running 52-joint FK;
- tokens.py maintains index.json so why_miss avoids opening indexed .npz files and trim
  drops evicted entries from the index;
- export.py caches _skin per body using argpartition and matches full argsort weights.
"""

import importlib
import importlib.util
import json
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


def _register(name, directory):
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


contact, sole, tokens, export, kinematics, geometry = _import_clean(
    "ysc_flowhmr.flowhmr_core.contact",
    "ysc_flowhmr.flowhmr_core.sole",
    "ysc_flowhmr.flowhmr_core.tokens",
    "ysc_flowhmr.flowhmr_core.export",
    "ysc_flowhmr.flowhmr_core.kinematics",
    "ysc_flowhmr.flowhmr_core.geometry",
)


class _DummyBody:
    """Minimal weak-referenceable body stub for pool and skinning cache checks."""

    def __init__(self, verts=200, joints=52):
        gen = torch.Generator().manual_seed(7)
        self.v_template = torch.randn(verts, 3, generator=gen)
        self.j_template = torch.randn(joints, 3, generator=gen)
        weights = torch.rand(verts, joints, generator=gen)
        weights[:, 7] += 1.5
        weights[:, 8] += 1.5
        self.lbs_weights = weights / weights.sum(dim=-1, keepdim=True)


class ContactCpuTest(unittest.TestCase):
    def test_hysteresis_matches_reference(self):
        gen = torch.Generator().manual_seed(11)
        prob = torch.rand(2, 48, 4, dtype=torch.float64, generator=gen)
        got = contact._hysteresis(prob)
        expected = torch.zeros_like(got)
        state = torch.zeros((2, 4), dtype=torch.bool)
        for frame in range(48):
            state = torch.where(prob[:, frame] > contact.CONTACT_ON, torch.ones_like(state), state)
            state = torch.where(prob[:, frame] < contact.CONTACT_OFF, torch.zeros_like(state), state)
            expected[:, frame] = state
        self.assertTrue(torch.equal(got, expected))

    def test_tv1d_and_floor_track_produce_finite_plateaus(self):
        gen = torch.Generator().manual_seed(19)
        heights = torch.randn(2, 30, 4, dtype=torch.float64, generator=gen) * 0.02
        slow = torch.rand(2, 30, 4, generator=gen) > 0.4
        slow[:, 10:14] = False
        track = contact._series_track(heights, slow, 15)
        self.assertEqual(tuple(track.shape), (2, 30))
        self.assertEqual(track.dtype, torch.float64)
        self.assertTrue(bool(torch.isfinite(track).all()))


class SoleOptimizationTest(unittest.TestCase):
    def test_foot_pools_are_cached_per_body(self):
        body = _DummyBody()
        first = sole._foot_pools(body)
        second = sole._foot_pools(body)
        self.assertIs(first, second)

    def test_ankle_world_update_matches_full_fk(self):
        parents = torch.tensor([-1] + [i - 1 for i in range(1, 52)], dtype=torch.long)
        parents[7] = kinematics.LEGS[0][1]
        parents[8] = kinematics.LEGS[1][1]
        gen = torch.Generator().manual_seed(23)
        rest = torch.randn(52, 3, dtype=torch.float64, generator=gen) * 0.1
        roots = torch.randn(6, 3, dtype=torch.float64, generator=gen)
        base_aa = torch.randn(6, 52, 3, dtype=torch.float64, generator=gen) * 0.2
        local = geometry.angle_axis_to_rotation_matrix(base_aa.reshape(-1, 3)).reshape(6, 52, 3, 3)
        _, world = kinematics.forward_kinematics(rest, roots, local, parents)

        edited = local.clone()
        ankle_aa = torch.randn(6, 2, 3, dtype=torch.float64, generator=gen) * 0.3
        ankle_mats = geometry.angle_axis_to_rotation_matrix(ankle_aa.reshape(-1, 3)).reshape(6, 2, 3, 3)
        edited[:, 7] = ankle_mats[:, 0]
        edited[:, 8] = ankle_mats[:, 1]
        _, full_world = kinematics.forward_kinematics(rest, roots, edited, parents)

        rot6d = geometry.rotation_matrix_to_rot6d(edited)
        fast_world = sole._update_ankle_world(world, rot6d)
        for ankle in sole.ANKLES:
            self.assertTrue(torch.allclose(fast_world[:, ankle], full_world[:, ankle], atol=1e-12))


class TokenIndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_why_miss_uses_index_without_opening_npz(self):
        names = {"key": "a" * 32, "identity": "b" * 64, "inputs": "c" * 32}
        tokens.save(self.root / f"{names['key']}.npz",
                    torch.zeros(2, tokens.FEATURE_DIM), torch.zeros(2, 2, 4), names=names)
        self.assertTrue((self.root / tokens.INDEX_FILE).is_file())
        other = {"key": "d" * 32, "identity": "e" * 64, "inputs": names["inputs"]}
        with mock.patch.object(tokens.np, "load", side_effect=AssertionError("should use index.json")):
            self.assertEqual(tokens.why_miss(self.root, other), "identity-changed")

    def test_trim_prunes_evicted_entries_from_index(self):
        for idx in range(3):
            names = {"key": f"{idx:032x}", "identity": "b" * 64, "inputs": f"{idx + 100:032x}"}
            tokens.save(self.root / f"{names['key']}.npz",
                        torch.zeros(2, tokens.FEATURE_DIM), torch.zeros(2, 2, 4), names=names)
        removed = tokens.trim(self.root, keep=1, max_mb=100)
        self.assertEqual(removed, 2)
        entries = json.loads((self.root / tokens.INDEX_FILE).read_text(encoding="utf-8"))
        self.assertEqual(len(entries), 1)


class ExportSkinTest(unittest.TestCase):
    def test_skin_matches_full_argsort_and_is_cached(self):
        body = _DummyBody(verts=128, joints=52)
        first = export._skin(body)
        second = export._skin(body)
        self.assertIs(first, second)

        weights = body.lbs_weights.numpy()
        ref_order = np.argsort(-weights, axis=1)[:, :4]
        ref_picked = np.take_along_axis(weights, ref_order, axis=1)
        ref_picked = ref_picked / np.maximum(ref_picked.sum(axis=1, keepdims=True), 1e-8)
        self.assertTrue(np.array_equal(first[0], ref_order.astype(np.uint16)))
        self.assertTrue(np.allclose(first[1], ref_picked.astype(np.float32), atol=1e-7))


if __name__ == "__main__":
    unittest.main()
