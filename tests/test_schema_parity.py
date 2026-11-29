"""Every node still declares the schema it declared before V3.

tests/schema_golden.json is the V1 oracle: 69 node ids, and for each one the
display name, category, output flag, output types and names, input order, and
the full spec of every input - type, default, min, max, step, options, tooltip,
multiline - plus the declared hidden inputs.

The check does not care how a node was migrated.  legacy_view() reads the live
V3 schema back into the V1 shape, so a hand-written ComfyNode and one the bridge
wraps are compared with the same golden fields: a dropped tooltip, a reordered
input, or a combo whose options moved all fail here.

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

spec = importlib.util.spec_from_file_location(
    "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
package = importlib.util.module_from_spec(spec)
sys.modules["ysc_flowhmr"] = package

# Same residue rule as test_workflow_contract: a leftover skeleton from another
# module would hand this one an empty registry.
for stale in ("ysc_flowhmr.nodes", "ysc_flowhmr.flowhmr_core"):
    sys.modules.pop(stale, None)

NODES = importlib.import_module("ysc_flowhmr.nodes")
V3 = importlib.import_module("ysc_flowhmr.nodes.v3")

GOLDEN_NODES = json.loads(GOLDEN.read_text(encoding="utf-8"))
CLASSES = {cls.GET_SCHEMA().node_id: cls for cls in NODES.node_classes()}
VIEWS = {name: NODES.legacy_view(cls) for name, cls in CLASSES.items()}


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
        self.assertEqual(len(VIEWS), 69, str(len(VIEWS)) + " nodes registered")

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
        self.assertEqual(len(loaded), 69, str(len(loaded)) + " nodes through the entrypoint")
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


class BridgeBoundary(unittest.TestCase):
    """What the bridge carries, and what it refuses to carry quietly."""

    @staticmethod
    def _fake(**attributes):
        base = {
            "INPUT_TYPES": classmethod(lambda cls: {"required": {}}),
            "RETURN_TYPES": ("INT",),
            "FUNCTION": "run",
            "CATEGORY": "Test/Bridge",
            "run": lambda self, **kwargs: (0,),
        }
        return type("FakeNode", (), base | attributes)

    def test_every_legacy_feature_survives_the_round_trip(self):
        class Sample:
            @classmethod
            def INPUT_TYPES(cls):
                return {
                    "required": {
                        "count": ("INT", {"default": 3, "min": 0, "max": 9, "step": 1, "tooltip": "how many"}),
                        "rate": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                        "text": ("STRING", {"default": "motion", "multiline": True}),
                        "flag": ("BOOLEAN", {"default": True}),
                        "pick": (["a", "b"], {"default": "b"}),
                        "custom": ("FLOWHMR_MOTION",),
                        "anything": ("*", {"tooltip": "wire anything"}),
                    },
                    "optional": {"tail": ("IMAGE",)},
                }

            RETURN_TYPES = ("INT", "FLOWHMR_MOTION")
            RETURN_NAMES = ("count", "motion")
            FUNCTION = "run"
            CATEGORY = "Test/Bridge"

            def run(self, **kwargs):
                return (kwargs["count"], None)

        self.assertEqual(V3.legacy_view(V3.as_comfy_node(Sample, "Bridge Sample")), {
            "display": "Bridge Sample",
            "category": "Test/Bridge",
            "output_node": False,
            "return_types": ["INT", "FLOWHMR_MOTION"],
            "return_names": ["count", "motion"],
            "input_order": [["count", "rate", "text", "flag", "pick", "custom", "anything"], ["tail"]],
            "inputs": {
                "count": ["INT", {"default": 3, "min": 0, "max": 9, "step": 1, "tooltip": "how many"}],
                "rate": ["FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}],
                "text": ["STRING", {"default": "motion", "multiline": True}],
                "flag": ["BOOLEAN", {"default": True}],
                "pick": [["a", "b"], {"default": "b"}],
                "custom": ["FLOWHMR_MOTION"],
                "anything": ["*", {"tooltip": "wire anything"}],
                "tail": ["IMAGE"],
            },
            "hidden": [],
        })

    def test_execute_returns_a_node_output(self):
        node = V3.as_comfy_node(self._fake())
        self.assertEqual(node.execute(count=7).args, (0,))

    def test_a_ui_return_becomes_a_node_output(self):
        def run(self, **kwargs):
            return {"ui": {"text": ["done"]}, "result": (1,)}

        node = V3.as_comfy_node(self._fake(run=run))
        output = node.execute()
        self.assertEqual(output.args, (1,))
        self.assertEqual(output.ui, {"text": ["done"]})

    def test_declared_hidden_reaches_the_function(self):
        node = V3.as_comfy_node(self._fake(
            INPUT_TYPES=classmethod(lambda cls: {
                "required": {},
                "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT"},
            }),
            OUTPUT_NODE=True,
            run=lambda self, **kwargs: (kwargs["unique_id"],),
        ))
        view = V3.legacy_view(node)
        self.assertTrue(view["output_node"])
        # PROMPT/EXTRA_PNGINFO are added by finalize() for every output node and
        # are not part of what a legacy class declared.
        self.assertEqual(view["hidden"], ["UNIQUE_ID", "DYNPROMPT"])
        node.hidden = types.SimpleNamespace(unique_id="7", dynprompt={})
        self.assertEqual(node.execute().args, ("7",))

    def test_input_list_and_output_list_flags(self):
        node = V3.as_comfy_node(self._fake(INPUT_IS_LIST=True, OUTPUT_IS_LIST=(True,)))
        schema = node.GET_SCHEMA()
        self.assertTrue(schema.is_input_list)
        self.assertTrue(schema.outputs[0].is_output_list)

    def test_validate_and_fingerprint_hooks(self):
        node = V3.as_comfy_node(self._fake(
            VALIDATE_INPUTS=classmethod(lambda cls, count: "count must be smaller" if count > 9 else True),
            IS_CHANGED=staticmethod(lambda count: count * 2),
        ))
        self.assertEqual(node.validate_inputs(count=10), "count must be smaller")
        self.assertTrue(node.validate_inputs(count=1))
        self.assertEqual(node.fingerprint_inputs(count=3), 6)

    def test_unknown_option_is_refused(self):
        node = V3.as_comfy_node(self._fake(INPUT_TYPES=classmethod(lambda cls: {
            "required": {"seed": ("INT", {"control_after_generate": True})},
        })))
        with self.assertRaisesRegex(ValueError, "no option"):
            node.define_schema()

    def test_unknown_section_is_refused(self):
        node = V3.as_comfy_node(self._fake(INPUT_TYPES=classmethod(lambda cls: {
            "required": {}, "dynamic": {},
        })))
        with self.assertRaisesRegex(ValueError, "section"):
            node.define_schema()

    def test_unknown_type_is_refused(self):
        node = V3.as_comfy_node(self._fake(INPUT_TYPES=classmethod(lambda cls: {
            "required": {"thing": (42, {})},
        })))
        with self.assertRaisesRegex(ValueError, "neither a name nor a list"):
            node.define_schema()

    def test_a_pair_with_three_items_is_refused(self):
        node = V3.as_comfy_node(self._fake(INPUT_TYPES=classmethod(lambda cls: {
            "required": {"thing": ("INT", {}, "extra")},
        })))
        with self.assertRaisesRegex(ValueError, "two items"):
            node.define_schema()

    def test_a_socket_option_is_refused(self):
        node = V3.as_comfy_node(self._fake(INPUT_TYPES=classmethod(lambda cls: {
            "required": {"image": ("IMAGE", {"default": 0})},
        })))
        with self.assertRaisesRegex(ValueError, "socket"):
            node.define_schema()

    def test_unknown_hidden_is_refused(self):
        node = V3.as_comfy_node(self._fake(INPUT_TYPES=classmethod(lambda cls: {
            "required": {}, "hidden": {"uid": "NOT_A_HIDDEN"},
        })))
        with self.assertRaisesRegex(ValueError, "Hidden member"):
            node.define_schema()

    def test_return_name_count_must_match(self):
        node = V3.as_comfy_node(self._fake(RETURN_NAMES=("a", "b")))
        with self.assertRaisesRegex(ValueError, "RETURN_NAMES"):
            node.define_schema()

    def test_output_list_count_must_match(self):
        node = V3.as_comfy_node(self._fake(OUTPUT_IS_LIST=(True, False)))
        with self.assertRaisesRegex(ValueError, "OUTPUT_IS_LIST"):
            node.define_schema()

    def test_a_class_without_a_function_is_refused(self):
        with self.assertRaisesRegex(TypeError, "FUNCTION"):
            V3.as_comfy_node(self._fake(FUNCTION=None))
        with self.assertRaisesRegex(TypeError, "FUNCTION"):
            V3.as_comfy_node(self._fake(FUNCTION="missing"))


if __name__ == "__main__":
    unittest.main()
