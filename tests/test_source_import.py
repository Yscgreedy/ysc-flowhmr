"""Loading an upstream tree by path must leave sys.path alone.

The three trees ship inside the plugin, so this runs on the real packages: one
that imports cleanly proves the load works with nothing added to sys.path, and
one missing an optional dependency has to leave sys.path and sys.modules exactly
as it found them.  Either outcome passes; the run prints which one happened.
"""

import ast
import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"
TREES = (("sam-3d-body", "sam_3d_body"),
         ("vggt-omega", "vggt_omega"),
         ("hamer_inference", "hamer"),
         ("geocalib_inference", "geocalib"))
ADAPTERS = ("sam3d_adapter.py", "vggt_adapter.py", "hamer_adapter.py", "geocalib_adapter.py")


def _plugin():
    """The plugin package, registered without running its node registry."""
    if "ysc_flowhmr" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)
    return sys.modules["ysc_flowhmr"]


# source_import has no relative imports, so the module loads on its own.
spec = importlib.util.spec_from_file_location(
    "ysc_flowhmr_source_import_probe", ROOT / "flowhmr_core" / "source_import.py")
source_import = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source_import)


class EnsurePackageTest(unittest.TestCase):
    def test_loads_each_tree_without_touching_sys_path(self):
        for directory, package in TREES:
            with self.subTest(package=package):
                self._load(THIRD_PARTY / directory, package)

    def _load(self, root, package):
        before = list(sys.path)
        try:
            module = source_import.ensure_package(root, package)
        except ImportError as error:
            self.assertEqual(list(sys.path), before)
            self.assertNotIn(package, sys.modules)
            print(f"{package}: ImportError ({error}); sys.path unchanged, half-loaded module dropped")
            return
        self.assertEqual(list(sys.path), before)
        self.assertIn(package, sys.modules)
        self.assertEqual(module.__name__, package)
        self.assertTrue(Path(module.__file__).resolve().is_relative_to(root.resolve()), module.__file__)
        self.assertIs(source_import.ensure_package(root, package), module)
        print(f"{package}: loaded {Path(module.__file__).parent}; sys.path unchanged ({len(before)} entries)")

    def test_missing_package_names_the_root(self):
        before = list(sys.path)
        with self.assertRaises(FileNotFoundError) as raised:
            source_import.ensure_package(THIRD_PARTY, "not_a_source_tree")
        self.assertIn("third_party", str(raised.exception))
        self.assertEqual(list(sys.path), before)


class AdapterTest(unittest.TestCase):
    """The adapters keep reaching their trees, now through the loaded package."""

    def test_sam3d_import_point(self):
        _plugin()
        adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.sam3d_adapter")
        estimator, loader = adapter._import_sam(THIRD_PARTY / "sam-3d-body")
        self.assertTrue(callable(estimator))
        self.assertTrue(callable(loader))

    def test_vggt_import_point(self):
        _plugin()
        adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.vggt_adapter")
        model, camera = adapter._import_vggt(THIRD_PARTY / "vggt-omega")
        self.assertTrue(callable(model))
        self.assertTrue(callable(camera))

    def test_the_missing_tree_message_is_unchanged(self):
        _plugin()
        adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.sam3d_adapter")
        with self.assertRaises(FileNotFoundError) as raised:
            adapter._import_sam(THIRD_PARTY / "vggt-omega")
        self.assertIn("sam3d_source must contain the 'sam_3d_body' package",
                      str(raised.exception))


class AdapterSourceTest(unittest.TestCase):
    """A fallback to `sys.path.insert` would put the trees back on for every import."""

    def test_no_sys_path_insert(self):
        for name in ADAPTERS:
            with self.subTest(adapter=name):
                source = (ROOT / "flowhmr_core" / name).read_text(encoding="utf-8")
                self.assertNotIn("sys.path", source)
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, ast.Import):
                        self.assertNotIn("sys", [alias.name for alias in node.names])
                    elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                        self.assertNotEqual(node.value.id, "sys", f"{name} line {node.lineno}")

    def test_they_load_through_ensure_package(self):
        for name in ADAPTERS:
            with self.subTest(adapter=name):
                source = (ROOT / "flowhmr_core" / name).read_text(encoding="utf-8")
                self.assertIn("from .source_import import ensure_package", source)
                self.assertIn("ensure_package(source,", source)


if __name__ == "__main__":
    unittest.main()
