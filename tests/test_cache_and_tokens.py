"""The two caches FlowHMR keeps: model weights in memory, SAM 3D tokens on disk.

Both are content-addressed by their callers, so neither can overwrite an entry and
both would grow without a bound.  Fixtures and the plugin's own tree only: no
weights, no model, no GPU, and the SAM 3D adapter is replaced by a stub because
only its FEATURE_DIM is read here.

    python tests/test_cache_and_tokens.py
"""

import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


PINNED = ("ysc_flowhmr", "ysc_flowhmr.nodes", "ysc_flowhmr.flowhmr_core",
          "ysc_flowhmr.flowhmr_core.sam3d_adapter")


def _import_pinned(*names):
    """Import 'names' with the package skeleton pinned, then put sys.modules back.

    The pins are only needed while 'tokens' reads FEATURE_DIM at module scope.
    discover imports every test file before running any of them, so a stub left
    in sys.modules here becomes test_source_import's adapter and hands
    test_workflow_contract an empty node registry.
    """
    kept = {name: sys.modules.get(name) for name in PINNED + names}
    if "ysc_flowhmr" not in sys.modules:
        _register("ysc_flowhmr", ROOT)
        _register("ysc_flowhmr.nodes", ROOT / "nodes")   # skip the registry __init__
        core = _register("ysc_flowhmr.flowhmr_core", ROOT / "flowhmr_core")
        stub = types.ModuleType("ysc_flowhmr.flowhmr_core.sam3d_adapter")
        stub.FEATURE_DIM = 3072
        sys.modules["ysc_flowhmr.flowhmr_core.sam3d_adapter"] = stub
        core.sam3d_adapter = stub
    try:
        return tuple(importlib.import_module(name) for name in names)
    finally:
        for name, module in kept.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


comfy_stub.install(ROOT)
cache, tokens = _import_pinned("ysc_flowhmr.nodes._cache", "ysc_flowhmr.flowhmr_core.tokens")


class ModelCache(unittest.TestCase):
    def setUp(self):
        cache._CACHE.clear()

    def tearDown(self):
        cache._CACHE.clear()

    def test_one_entry_per_scope(self):
        cache.put(("flowhmr", "fp32"), "old")
        cache.put(("flowhmr", "bf16"), "new")
        self.assertEqual(cache.entries(), [("flowhmr", "bf16")])
        self.assertEqual(cache.get(("flowhmr", "bf16")), "new")

    def test_scopes_coexist(self):
        for scope in ("flowhmr", "body", "sam3d", "yolox"):
            cache.put((scope, "same-args"), scope)
        self.assertEqual(len(cache.entries()), 4)

    def test_total_cap(self):
        for index in range(cache.MAX_CACHED_MODELS + 3):
            cache.put((f"scope{index}", "x"), index)
        self.assertEqual(len(cache.entries()), cache.MAX_CACHED_MODELS)

    def test_cap_keeps_the_newest_scopes(self):
        for index in range(cache.MAX_CACHED_MODELS + 2):
            cache.put((f"scope{index}", "x"), index)
        kept = [key[0] for key in cache.entries()]
        self.assertNotIn("scope0", kept)
        self.assertNotIn("scope1", kept)
        self.assertIn(f"scope{cache.MAX_CACHED_MODELS + 1}", kept)

    def test_get_refreshes_order(self):
        cache.put(("flowhmr", "a"), "a")
        cache.put(("body", "b"), "b")
        cache.get(("flowhmr", "a"))
        order = [key[0] for key in cache.entries()]
        # entries() sorts, so read the ordered dict itself for recency
        self.assertEqual(list(cache._CACHE)[-1], ("flowhmr", "a"))
        self.assertEqual(order, ["body", "flowhmr"])

    def test_drop_by_scope(self):
        cache.put(("flowhmr", "a"), types.SimpleNamespace(cpu=lambda: None))
        cache.put(("body", "b"), types.SimpleNamespace(cpu=lambda: None))
        removed = cache.drop("flowhmr")
        self.assertEqual(removed, [("flowhmr", "a")])
        self.assertEqual(cache.entries(), [("body", "b")])

    def test_drop_all(self):
        cache.put(("flowhmr", "a"), types.SimpleNamespace())
        cache.put(("body", "b"), types.SimpleNamespace())
        self.assertEqual(len(cache.drop()), 2)
        self.assertEqual(cache.entries(), [])


class TokenFolder(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, name, size, mtime):
        path = self.root / name
        path.write_bytes(b"x" * size)
        os.utime(path, (mtime, mtime))
        return path

    def test_trim_by_count_keeps_the_newest(self):
        for index in range(10):
            self._write(f"{index}.npz", 100, 1000 + index)
        removed = tokens.trim(self.root, keep=4, max_mb=100)
        self.assertEqual(removed, 6)
        self.assertEqual(sorted(p.name for p in self.root.glob("*.npz")),
                         ["6.npz", "7.npz", "8.npz", "9.npz"])

    def test_trim_by_size(self):
        for index in range(10):
            self._write(f"{index}.npz", 1024 * 1024, 1000 + index)
        removed = tokens.trim(self.root, keep=100, max_mb=3)
        self.assertEqual(removed, 7)
        self.assertEqual(len(list(self.root.glob("*.npz"))), 3)

    def test_trim_leaves_a_small_folder_alone(self):
        for index in range(3):
            self._write(f"{index}.npz", 100, 1000 + index)
        self.assertEqual(tokens.trim(self.root, keep=8, max_mb=100), 0)
        self.assertEqual(len(list(self.root.glob("*.npz"))), 3)

    def test_trim_skips_partial_writes(self):
        for index in range(5):
            self._write(f"{index}.npz", 100, 1000 + index)
        partial = self._write("6.part.npz", 100, 900)
        tokens.trim(self.root, keep=1, max_mb=100)
        self.assertTrue(partial.exists(), "a half-written file is not ours to count")

    def test_trim_on_missing_folder(self):
        self.assertEqual(tokens.trim(self.root / "nope"), 0)

    def test_budget_constants(self):
        self.assertEqual(tokens.MAX_CACHED_FILES, 64)
        self.assertEqual(tokens.MAX_CACHED_MB, 256)


if __name__ == "__main__":
    unittest.main()
