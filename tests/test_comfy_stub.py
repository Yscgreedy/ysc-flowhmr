"""The one folder_paths double, and what install() promises about it.

discover imports every test file into a single process, and nodes/_support binds
folder_paths when it is imported: a thin stub installed later cannot take that
binding back.  So install() has to be idempotent, and it has to replace a
thinner stub rather than keep it.  That is what makes the file order irrelevant.

    python tests/test_comfy_stub.py
"""

import sys
import types
import unittest
from pathlib import Path

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]


class Install(unittest.TestCase):
    def setUp(self):
        self.installed = comfy_stub.install(ROOT)
        self.addCleanup(comfy_stub.install, ROOT)

    def test_repeating_it_returns_the_same_module(self):
        self.assertIs(comfy_stub.install(ROOT), self.installed)
        self.assertIs(sys.modules["folder_paths"], self.installed)

    def test_it_replaces_a_thin_stub(self):
        sys.modules["folder_paths"] = types.ModuleType("folder_paths")
        installed = comfy_stub.install(ROOT)
        self.assertIs(sys.modules["folder_paths"], installed)
        self.assertTrue(hasattr(installed, "get_filename_list"))

    def test_it_touches_nothing_else_in_sys_modules(self):
        before = {name for name in sys.modules if name != "folder_paths"}
        comfy_stub.install(ROOT)
        self.assertEqual({name for name in sys.modules if name != "folder_paths"}, before)

    def test_it_answers_what_the_node_layer_asks(self):
        module = comfy_stub.install(ROOT)
        self.assertEqual(module.get_filename_list("flowhmr"), [])
        self.assertEqual(module.get_folder_paths("flowhmr"), [])
        self.assertTrue(module.models_dir.endswith("models"))
        module.add_model_folder_path("flowhmr", module.models_dir)


if __name__ == "__main__":
    unittest.main()
