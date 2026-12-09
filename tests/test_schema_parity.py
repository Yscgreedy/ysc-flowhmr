"""Every node still declares the schema it declared before V3.

tests/schema_golden.json is the V1 oracle: 74 node ids, and for each one the
display name, category, output flag, output types and names, input order, and
the full spec of every input - type, default, min, max, step, options, tooltip,
multiline - plus the declared hidden inputs.

Every node is a ComfyNode now, so the shape they are compared in lives in
schema_view.v1_form(): it reads the live V3 schema back into the V1 shape the
snapshot was taken in.  A dropped tooltip, a reordered input, or a combo whose
options moved all fail here, whoever edits the node.

The recording is no longer a picture of the migration: it is the schema contract
this pack promises to keep.  An intended change - a new optional input, a new
node - is one that also re-baselines this file in the same commit, and the diff
has to show that change and nothing else; a diff that carries anything else is an
accident and has to be rolled back before the commit.

    python tests/test_schema_parity.py
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.machinery
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).resolve().parent / "schema_golden.json"

comfy_stub.install(ROOT)

from comfy_api.latest import ComfyExtension  # noqa: E402 - install() puts comfy_api on the path
import schema_view  # noqa: E402 - reads a V3 schema in the snapshot's shape

spec = importlib.util.spec_from_file_location(
    "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
package = importlib.util.module_from_spec(spec)
sys.modules["ysc_flowhmr"] = package

# Same residue rule as test_workflow_contract: a leftover skeleton from another
# module would hand this one an empty registry.
for stale in ("ysc_flowhmr.nodes", "ysc_flowhmr.flowhmr_core"):
    sys.modules.pop(stale, None)

NODES = importlib.import_module("ysc_flowhmr.nodes")

GOLDEN_NODES = json.loads(GOLDEN.read_text(encoding="utf-8"))
CLASSES = {cls.GET_SCHEMA().node_id: cls for cls in NODES.node_classes()}
VIEWS = {name: schema_view.v1_form(cls) for name, cls in CLASSES.items()}


def _oracle(view):
    """The recorded view, with the one spelling the two schemas disagree on.

    A V1 STRING that says "multiline": False and a V3 String.Input that leaves
    it at the default describe the same single-line widget, and V3's as_dict
    cannot tell the two spellings apart.  False is dropped from both sides;
    True still has to match."""
    inputs = {}
    for name, entry in view["inputs"].items():
        kind, *rest = entry
        options = dict(rest[0]) if rest else {}
        if kind == "STRING" and options.get("multiline") is False:
            del options["multiline"]
        inputs[name] = [kind, options] if options else [kind]
    return view | {"inputs": inputs}


class SchemaParity(unittest.TestCase):
    """The live schemas against the recorded ones, field by field."""

    def test_every_golden_node_is_registered(self):
        self.assertEqual(sorted(VIEWS), sorted(GOLDEN_NODES))
        self.assertEqual(len(VIEWS), 58, str(len(VIEWS)) + " nodes registered")

    def test_metadata(self):
        for name, want in GOLDEN_NODES.items():
            got = VIEWS[name]
            with self.subTest(node=name):
                self.assertEqual(got["display"], want["display"])
                self.assertEqual(got["category"], want["category"])
                self.assertEqual(got["output_node"], want["output_node"])

    def test_outputs(self):
        for name, want in GOLDEN_NODES.items():
            got = VIEWS[name]
            with self.subTest(node=name):
                self.assertEqual(got["return_types"], want["return_types"])
                self.assertEqual(got["return_names"], want["return_names"])

    def test_input_order(self):
        for name, want in GOLDEN_NODES.items():
            with self.subTest(node=name):
                self.assertEqual(VIEWS[name]["input_order"], want["input_order"])

    def test_input_specs(self):
        for name, recorded in GOLDEN_NODES.items():
            got = VIEWS[name]
            want = _oracle(recorded)["inputs"]
            with self.subTest(node=name):
                self.assertEqual(sorted(got["inputs"]), sorted(want))
            for input_name, kind in want.items():
                with self.subTest(node=name, input=input_name):
                    self.assertEqual(got["inputs"][input_name], kind)

    def test_hidden(self):
        for name, want in GOLDEN_NODES.items():
            with self.subTest(node=name):
                self.assertEqual(VIEWS[name]["hidden"], want["hidden"])


class Entrypoint(unittest.TestCase):
    """The way ComfyUI actually loads the pack."""

    def test_entrypoint_returns_every_node(self):
        async def load():
            extension = await NODES.comfy_entrypoint()
            self.assertIsInstance(extension, ComfyExtension)
            return await extension.get_node_list()

        loaded = asyncio.run(load())
        self.assertEqual(len(loaded), 58, str(len(loaded)) + " nodes through the entrypoint")
        self.assertEqual(len(loaded), len(GOLDEN_NODES))
        ids = [cls.GET_SCHEMA().node_id for cls in loaded]
        self.assertTrue(all(ids), "a node has no node_id")
        self.assertEqual(len(set(ids)), len(ids), "duplicate node_id")
        self.assertEqual(sorted(ids), sorted(GOLDEN_NODES))

    def test_package_root_exposes_the_entrypoint(self):
        """nodes.py looks for comfy_entrypoint on the custom-node package itself."""
        root = types.ModuleType("ysc_flowhmr")
        root.__package__ = "ysc_flowhmr"
        root.__path__ = [str(ROOT)]
        importlib.machinery.SourceFileLoader(
            "ysc_flowhmr", str(ROOT / "__init__.py")).exec_module(root)
        entrypoint = getattr(root, "comfy_entrypoint", None)
        self.assertTrue(callable(entrypoint), "the package root does not export comfy_entrypoint")
        self.assertFalse(hasattr(root, "NODE_CLASS_MAPPINGS"))
        self.assertIsInstance(asyncio.run(entrypoint()), ComfyExtension)


if __name__ == "__main__":
    unittest.main()
