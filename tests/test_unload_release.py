"""FlowHMR Model Unload closes the resident child, not just this process's cache.

A worker child holds SAM 3D Body (~3.5 GB) or VGGT (4.3 GB) between prompts and
only exits once it has been idle for IDLE_SECONDS, so an unload that dropped the
cache and nothing else left the card busy for five more minutes - the leak behind
issue 5.  The child here is the stand-in in tests/worker_fake_stage.py: a real
process, no weights, no GPU.

    python -m unittest tests.test_unload_release
"""

import importlib
import importlib.util
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests" / "worker_fake_stage.py"
NEEDS_COMFY = "the node layer imports comfy_api: run next to ComfyUI or put its root on PYTHONPATH"

comfy_stub.install(ROOT)


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
if "ysc_flowhmr.nodes" not in sys.modules:
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

cache = importlib.import_module("ysc_flowhmr.nodes._cache")
worker = importlib.import_module("ysc_flowhmr.flowhmr_core.worker")
child = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.child")
runner = importlib.import_module("ysc_flowhmr.flowhmr_core.worker.runner")
try:
    loader = importlib.import_module("ysc_flowhmr.nodes.loading")
except ImportError:  # a checkout with no ComfyUI beside it: no comfy_api for the schema layer
    loader = None


class ResidentChild(unittest.TestCase):
    """The unload closes the child, so the next job pays for a fresh process."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="flowhmr-unload-")

    @classmethod
    def tearDownClass(cls):
        worker.shutdown()
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        if loader is None:
            self.skipTest(NEEDS_COMFY)
        worker.shutdown()
        self.output = tempfile.mkdtemp(prefix="flowhmr-unload-out-", dir=self.root)

    def tearDown(self):
        worker.shutdown()
        shutil.rmtree(self.output, ignore_errors=True)

    def count(self):
        """One fake token job; the answer names the process that ran it."""
        job = {"stage": "probe", "output": {"dir": self.output}, "mode": "count"}
        return worker.run(job, stages=(str(FAKE),))

    def unload(self, scope):
        return loader.FlowHMRModelUnload.execute(scope).args[0]

    def test_an_unload_closes_the_child_instead_of_waiting_out_the_idle(self):
        first = self.count()
        report = self.unload("all")
        # The registry is the count: shutdown() pops every child it closed.
        self.assertEqual(child._CHILDREN, {}, "a resident child survived the unload")
        second = self.count()
        self.assertNotEqual(first["pid"], second["pid"], "the unloaded child answered again")
        self.assertEqual(second["model"], 1, "the new child inherited a loaded model")
        for stage in (runner.SAM3D_TOKENS, runner.VGGT_CAMERA):
            self.assertIn(stage, report)


class Scopes(unittest.TestCase):
    """A named scope closes the child that holds those weights, and no other."""

    def setUp(self):
        if loader is None:
            self.skipTest(NEEDS_COMFY)
        self.asked = []
        self.shutdown = loader.worker_shutdown
        loader.worker_shutdown = lambda stage=None: self.asked.append(stage)

    def tearDown(self):
        loader.worker_shutdown = self.shutdown

    def unload(self, scope):
        return loader.FlowHMRModelUnload.execute(scope).args[0]

    def test_a_scope_closes_the_child_that_holds_those_weights(self):
        self.unload("sam3d")
        self.assertEqual(self.asked, [runner.SAM3D_TOKENS])
        self.asked.clear()
        self.unload("vggt")
        self.assertEqual(self.asked, [runner.VGGT_CAMERA])

    def test_all_closes_every_child_in_one_call(self):
        report = self.unload("all")
        self.assertEqual(self.asked, [None], "no stage name is what closes the whole set")
        self.assertIn("closed worker stages: {}, {}".format(runner.SAM3D_TOKENS, runner.VGGT_CAMERA),
                      report)

    def test_a_scope_with_no_child_closes_nothing(self):
        for scope in ("flowhmr", "flowhmr_base", "body", "sam2", "yolox", "hamer"):
            with self.subTest(scope=scope):
                self.assertNotIn("closed worker stages", self.unload(scope))
        self.assertEqual(self.asked, [])

    def test_the_report_counts_the_entries_and_names_the_stages(self):
        cache.put(("flowhmr", "bf16"), types.SimpleNamespace())
        cache.put(("body", "neutral"), types.SimpleNamespace())
        self.addCleanup(cache._CACHE.clear)
        released, closed = self.unload("all").split("; ")
        self.assertEqual(released, "released 2 entries: flowhmr|bf16, body|neutral")
        self.assertEqual(closed, "closed worker stages: {}, {}".format(
            runner.SAM3D_TOKENS, runner.VGGT_CAMERA))


if __name__ == "__main__":
    unittest.main()
