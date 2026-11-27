"""The example workflows still fit the nodes they name.

examples/*.json are the recorded chains: the README says their wiring was checked
against the schemas, so they are the fixture rather than a second copy of the node
list.  A renamed class, a changed output order, or a required input that appears
from nowhere fails here before it fails in somebody's graph.

The registry is the real one: nodes/__init__.py collects all twelve modules, and
folder_paths is stubbed because only the schema is under test.

    python tests/test_workflow_contract.py
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

# Nodes that ship with ComfyUI or with another custom-node pack.  Only their output
# types are needed: they are always the source end of a link here.
PLATFORM_OUTPUTS = {
    "LoadImage": ("IMAGE", "MASK"),
    "SaveImage": (),
    "PreviewAny": (),
    "VHS_LoadVideo": ("IMAGE", "AUDIO", "VIDEO_INFO"),
    "VHS_VideoCombine": ("IMAGE",),
}


def _folder_paths():
    """Just enough of ComfyUI's model registry for INPUT_TYPES() to run."""
    module = types.ModuleType("folder_paths")
    module.models_dir = str(ROOT / "models")
    module.get_filename_list = lambda name: []
    module.get_folder_paths = lambda name: []
    module.get_full_path = lambda name, value: None
    module.get_output_directory = lambda: str(ROOT / "output")
    module.get_input_directory = lambda: str(ROOT / "input")
    module.get_temp_directory = lambda: str(ROOT / "temp")
    module.add_model_folder_path = lambda *args, **kwargs: None
    return module


sys.modules["folder_paths"] = _folder_paths()

spec = importlib.util.spec_from_file_location(
    "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
package = importlib.util.module_from_spec(spec)
sys.modules["ysc_flowhmr"] = package

NODES = importlib.import_module("ysc_flowhmr.nodes")
MAPPINGS = NODES.NODE_CLASS_MAPPINGS


def _declared(schema, name):
    """The type a node declares for one input, widget or socket."""
    entry = schema.get("required", {}).get(name) or schema.get("optional", {}).get(name)
    if not entry:
        return None
    kind = entry[0]
    return kind if isinstance(kind, str) else None


# Types a node may ask for that no node in this pack produces: they come from
# ComfyUI itself (LoadImage hands out a mask) or from another custom-node pack.
EXTERNAL_TYPES = {"MASK", "LATENT", "CONDITIONING", "CLIP", "VAE"}

WIDGETS = {"INT", "FLOAT", "STRING", "BOOLEAN"}


def _compatible(upstream, declared):
    return upstream == declared or upstream == "*" or declared == "*"


class WorkflowContract(unittest.TestCase):
    def _graphs(self):
        files = sorted(EXAMPLES.glob("*.json"))
        self.assertTrue(files, "no example workflow to check")
        return [(path, json.loads(path.read_text(encoding="utf-8"))) for path in files]

    def test_registry_size(self):
        self.assertEqual(len(MAPPINGS), 68, str(len(MAPPINGS)) + " nodes registered")

    def test_every_node_is_reachable(self):
        named = set()
        for _, graph in self._graphs():
            for node in graph.values():
                if node["class_type"] not in PLATFORM_OUTPUTS:
                    named.add(node["class_type"])
        self.assertTrue(named <= set(MAPPINGS), "unknown: " + str(sorted(named - set(MAPPINGS))))

    def test_required_inputs_are_supplied(self):
        for path, graph in self._graphs():
            for node_id, node in graph.items():
                class_type = node["class_type"]
                if class_type in PLATFORM_OUTPUTS:
                    continue
                required = MAPPINGS[class_type].INPUT_TYPES().get("required", {})
                missing = [name for name in required if name not in node.get("inputs", {})]
                with self.subTest(workflow=path.name, node=node_id, cls=class_type):
                    self.assertEqual(missing, [], class_type + " needs " + str(missing))

    def test_links_point_at_a_real_output(self):
        for path, graph in self._graphs():
            for node_id, node in graph.items():
                for name, value in node.get("inputs", {}).items():
                    if not (isinstance(value, list) and len(value) == 2
                            and isinstance(value[0], str)):
                        continue
                    source_id, index = value
                    with self.subTest(workflow=path.name, node=node_id, input=name):
                        self.assertIn(source_id, graph)
                        source = graph[source_id]
                        if source["class_type"] in PLATFORM_OUTPUTS:
                            available = PLATFORM_OUTPUTS[source["class_type"]]
                        else:
                            available = MAPPINGS[source["class_type"]].RETURN_TYPES
                        self.assertLess(index, len(available),
                                        source["class_type"] + " has " + str(len(available))
                                        + " outputs")

    def test_link_types_match(self):
        for path, graph in self._graphs():
            for node_id, node in graph.items():
                class_type = node["class_type"]
                if class_type in PLATFORM_OUTPUTS:
                    continue
                schema = MAPPINGS[class_type].INPUT_TYPES()
                for name, value in node.get("inputs", {}).items():
                    if not (isinstance(value, list) and len(value) == 2
                            and isinstance(value[0], str)):
                        continue
                    declared = _declared(schema, name)
                    if declared is None:
                        continue
                    source = graph[value[0]]
                    if source["class_type"] in PLATFORM_OUTPUTS:
                        produced = PLATFORM_OUTPUTS[source["class_type"]][value[1]]
                    else:
                        produced = MAPPINGS[source["class_type"]].RETURN_TYPES[value[1]]
                    with self.subTest(workflow=path.name, node=node_id, input=name):
                        self.assertTrue(_compatible(produced, declared),
                                        str(produced) + " into " + str(declared))

    def test_input_types_have_a_producer(self):
        """A socket nobody produces is a node that can never be wired."""
        produced = set()
        for cls in MAPPINGS.values():
            produced.update(cls.RETURN_TYPES)
        orphans = {}
        for class_type, cls in MAPPINGS.items():
            schema = cls.INPUT_TYPES()
            for section in ("required", "optional"):
                for name, entry in schema.get(section, {}).items():
                    kind = entry[0]
                    if not isinstance(kind, str) or kind in WIDGETS or kind == "*":
                        continue
                    if kind in produced or kind in EXTERNAL_TYPES:
                        continue
                    orphans.setdefault(kind, []).append(class_type + "." + name)
        self.assertEqual({kind: users[:3] for kind, users in orphans.items()}, {},
                         "no node produces these input types")

    def test_every_node_has_a_callable(self):
        for class_type, cls in MAPPINGS.items():
            with self.subTest(cls=class_type):
                self.assertTrue(callable(getattr(cls, getattr(cls, "FUNCTION", "") or "execute", None)),
                                class_type + " has no entry point")


if __name__ == "__main__":
    unittest.main()
