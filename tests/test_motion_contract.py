"""The motion dict's contract, and the I/O of the nodes that read it.

Fixtures and the plugin's own tree only: no weights, no model, no GPU.  Motion
values are numpy here, except where the node under test concatenates tensors.
The plugin is imported by path because the checkout directory name
(`ysc-flowhmr`) is not a valid module name.
"""

# Migration window (V3 hardening, 2026-11): the nodes move from INPUT_TYPES to
# define_schema one module at a time, so this file reads both shapes.  _view()
# answers for a V3 class and for one still written against INPUT_TYPES; _entry()
# names the method the node's logic sits in.  The V1 branches are scaffolding and
# must go once the last module is migrated: then only legacy_view(cls) and
# "execute" are left, and nobody has to guess whether they still matter.

import contextlib
import importlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path

import comfy_stub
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


comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

from comfy_api.latest import io as comfy_io  # noqa: E402 - comfy_stub.install() puts comfy_api on the path

motionops = importlib.import_module("ysc_flowhmr.flowhmr_core.motionops")
v3 = importlib.import_module("ysc_flowhmr.nodes.v3")
metrics_node = importlib.import_module("ysc_flowhmr.nodes.metrics")
contact_node = importlib.import_module("ysc_flowhmr.nodes.contact")
sole_node = importlib.import_module("ysc_flowhmr.nodes.sole")
motion_node = importlib.import_module("ysc_flowhmr.nodes.postprocess")

NODES = {
    "FlowHMRMotionMetrics": metrics_node.FlowHMRMotionMetrics,
    "FlowHMRFootContactIK": contact_node.FlowHMRFootContactIK,
    "FlowHMRSoleLevel": sole_node.FlowHMRSoleLevel,
}


def _motion(**overrides):
    """The keys these three nodes read, as (batch 1, 4 frames, 52 joints) arrays."""
    motion = {
        "rot6d": np.zeros((1, 4, 52, 6), dtype=np.float32),
        "shapes": np.zeros((1, 1, 16), dtype=np.float32),
        "trans": np.zeros((1, 4, 3), dtype=np.float32),
        "foot_contacts": np.zeros((1, 4, 4), dtype=np.float32),
        "fps": 30.0,
    }
    motion.update(overrides)
    return motion


class RequireKeysTest(unittest.TestCase):
    def test_names_the_one_missing_key(self):
        motion = _motion()
        del motion["shapes"]
        with self.assertRaises(ValueError) as raised:
            motionops.require_keys(motion, ("rot6d", "shapes"), hint="wire a decoded motion")
        self.assertEqual(str(raised.exception),
                         "motion is missing shapes: wire a decoded motion")

    def test_lists_every_missing_key_in_the_order_asked_for(self):
        with self.assertRaises(ValueError) as raised:
            motionops.require_keys({}, ("rot6d", "shapes", "trans"), hint="wire a decoded motion")
        self.assertEqual(str(raised.exception),
                         "motion is missing rot6d,shapes,trans: wire a decoded motion")

    def test_a_complete_motion_passes_through(self):
        motion = _motion()
        self.assertIs(motionops.require_keys(motion, ("rot6d", "shapes"), hint="unread"), motion)


class RequireGroundTest(unittest.TestCase):
    def test_missing_ground_names_both_ways_out(self):
        with self.assertRaises(ValueError) as raised:
            motionops.require_ground(_motion())
        message = str(raised.exception)
        self.assertTrue(message.startswith("motion is missing ground: "), message)
        self.assertIn("Foot Contact IK", message)
        self.assertIn("floor_mode", message)

    def test_returns_the_track(self):
        ground = np.zeros((1, 4), dtype=np.float32)
        self.assertIs(motionops.require_ground(_motion(ground=ground)), ground)


class NodeContractTest(unittest.TestCase):
    """body=None stands in for the model: the contract has to fail before it is read."""

    def test_metrics_names_the_missing_shapes(self):
        motion = _motion()
        del motion["shapes"]
        with self.assertRaises(ValueError) as raised:
            metrics_node.FlowHMRMotionMetrics().execute(motion, None)
        message = str(raised.exception)
        self.assertIn("motion is missing shapes: ", message)
        self.assertIn("FlowHMR Decode Latent", message)

    def test_metrics_floor_mode_motion_asks_for_the_ik(self):
        with self.assertRaises(ValueError) as raised:
            metrics_node.FlowHMRMotionMetrics().execute(_motion(), None, floor_mode="motion")
        message = str(raised.exception)
        self.assertIn("motion is missing ground: ", message)
        self.assertIn("Foot Contact IK", message)
        self.assertIn("floor_mode", message)

    def test_contact_ik_names_the_missing_translation(self):
        motion = _motion()
        del motion["trans"]
        with self.assertRaises(ValueError) as raised:
            contact_node.FlowHMRFootContactIK.execute(motion, None)
        message = str(raised.exception)
        self.assertIn("motion is missing trans: ", message)
        self.assertIn("FlowHMR Decode Latent", message)

    def test_sole_level_names_the_missing_shapes(self):
        motion = _motion()
        del motion["shapes"]
        with self.assertRaises(ValueError) as raised:
            sole_node.FlowHMRSoleLevel.execute(motion, None)
        message = str(raised.exception)
        self.assertIn("motion is missing shapes: ", message)
        self.assertIn("FlowHMR Decode Latent", message)


def _clip(frames, track=True):
    """A clip the concat can join: same batch, its own frame count, optional ground."""
    clip = {
        "rot6d": torch.zeros((1, frames, 52, 6)),
        "root_rot6d": torch.zeros((1, frames, 6)),
        "body_rot6d": torch.zeros((1, frames, 51, 6)),
        "trans": torch.zeros((1, frames, 3)),
        "shapes": torch.zeros((1, 1, 16)),
        "fps": 30.0,
    }
    if track:
        clip["ground"] = torch.zeros((1, frames))
    return clip


def _concat(first, second):
    """Run the node and return the joined motion plus whatever it printed."""
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        joined, = motion_node.FlowHMRMotionConcat.execute(first, second).args
    return joined, stream.getvalue()


class MotionConcatTest(unittest.TestCase):
    """Ground is (B, T) and only motion_a's keys are walked, so a track that does
    not survive leaves no trace in the dict.  The node has one output and adding a
    report socket would change its I/O, so the console line is the visible part;
    the joined motion itself is left exactly as it was."""

    def test_a_track_only_the_second_clip_has_is_reported_dropped(self):
        joined, printed = _concat(_clip(4, track=False), _clip(3, track=True))
        self.assertNotIn("ground", joined)
        self.assertEqual(joined["rot6d"].shape[1], 7)
        self.assertIn("motion_b's ground track was dropped", printed)
        self.assertIn("Foot Contact IK", printed)

    def test_a_track_left_at_the_first_clips_length_is_reported_stale(self):
        joined, printed = _concat(_clip(4), _clip(3, track=False))
        self.assertEqual(joined["ground"].shape[1], 4)
        self.assertEqual(joined["rot6d"].shape[1], 7)
        self.assertIn("kept its own frame count", printed)
        self.assertIn("Foot Contact IK", printed)

    def test_two_tracked_clips_join_without_a_word(self):
        joined, printed = _concat(_clip(4), _clip(3))
        self.assertEqual(joined["ground"].shape[1], 7)
        self.assertEqual(printed, "")


EXPECTED_IO = {
    "FlowHMRMotionMetrics": {
        "inputs": [
            ('required', 'motion', 'FLOWHMR_MOTION', {}),
            ('required', 'body', 'FLOWHMR_BODY', {}),
            ('optional', 'reference', 'FLOWHMR_MOTION', {}),
            ('optional', 'floor_mode', ('auto', 'fixed', 'motion'), {'default': 'auto'}),
            ('optional', 'floor', 'FLOAT', {'default': 0.0, 'min': -10.0, 'max': 10.0, 'step': 0.01}),
            ('optional', 'camera', 'FLOWHMR_CAMERA', {}),
            ('optional', 'intrinsics', 'FLOWHMR_INTRINSICS', {}),
            ('optional', 'segments', 'FLOWHMR_SEGMENTS', {}),
            ('optional', 'person', 'INT', {'default': 0, 'min': 0, 'max': 5, 'step': 1}),
            ('optional', 'boxes', 'FLOWHMR_BOXES', {}),
        ],
        "returns": ('STRING', 'FLOAT', 'FLOAT', 'FLOAT', 'FLOAT', 'FLOAT', 'TENSOR'),
        "return_names": (
            'report', 'slip_p95_cm', 'penetration_cm', 'jitter',
            'body_tilt_deg', 'reprojection_iou', 'reprojection_series',
        ),
        "function": 'execute',
        "category": 'YSC/FlowHMR/Metrics',
    },
    "FlowHMRFootContactIK": {
        "inputs": [
            ('required', 'motion', 'FLOWHMR_MOTION', {}),
            ('required', 'body', 'FLOWHMR_BODY', {}),
            ('optional', 'release', 'FLOAT', {'default': 0.65, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
            ('optional', 'strength', 'FLOAT', {'default': 1.0, 'min': 0.0, 'max': 1.0, 'step': 0.05}),
            ('optional', 'plant', 'BOOLEAN', {'default': True}),
            ('optional', 'fix_skate', 'BOOLEAN', {'default': False}),
            ('optional', 'floor_mode', ('auto', 'fixed'), {'default': 'auto'}),
            ('optional', 'floor_height', 'FLOAT', {'default': 0.0, 'min': -10.0, 'max': 10.0, 'step': 0.01}),
            ('optional', 'pelvis_drop', 'FLOAT', {'default': 0.05, 'min': -0.25, 'max': 0.25, 'step': 0.01}),
            ('optional', 'max_knee_flex', 'FLOAT', {'default': 160.0, 'min': 90.0, 'max': 175.0, 'step': 1.0}),
        ],
        "returns": ('FLOWHMR_MOTION', 'STRING', 'TENSOR'),
        "return_names": (
            'motion', 'report', 'ground',
        ),
        "function": 'execute',
        "category": 'YSC/FlowHMR/Postprocess',
    },
    "FlowHMRSoleLevel": {
        "inputs": [
            ('required', 'motion', 'FLOWHMR_MOTION', {}),
            ('required', 'body', 'FLOWHMR_BODY', {}),
            ('optional', 'strength', 'FLOAT', {'default': 0.6, 'min': 0.0, 'max': 1.0, 'step': 0.05}),
            ('optional', 'max_residual_deg', 'FLOAT', {'default': 6.0, 'min': 0.0, 'max': 20.0, 'step': 0.5}),
            ('optional', 'guard', 'BOOLEAN', {'default': True}),
        ],
        "returns": ('FLOWHMR_MOTION', 'STRING'),
        "return_names": (
            'motion', 'report',
        ),
        "function": 'execute',
        "category": 'YSC/FlowHMR/Postprocess',
    },
}


def _kind(value):
    """A combo list becomes a tuple so the table compares and reads as one value."""
    return tuple(value) if isinstance(value, list) else value


def _view(cls):
    """The node's inputs in the V1 shape, however the node is written.

    A V3 class only answers through its schema, so it goes through the pack's
    reader; one still written against INPUT_TYPES answers directly."""
    if not issubclass(cls, comfy_io.ComfyNode):
        raw = cls.INPUT_TYPES()
        order = [list(raw.get(group, {})) for group in ("required", "optional")]
        inputs = {}
        for group in ("required", "optional"):
            for name, entry in raw.get(group, {}).items():
                options = entry[1] if isinstance(entry, tuple) and len(entry) > 1 else {}
                inputs[name] = [entry[0], options] if options else [entry[0]]
        return {"input_order": order, "inputs": inputs}
    return v3.legacy_view(cls)


def _io_table(cls):
    """The inputs as (group, name, type, options) with the tooltips dropped."""
    view = _view(cls)
    rows = []
    for group, names in zip(("required", "optional"), view["input_order"]):
        for name in names:
            kind, *rest = view["inputs"][name]
            options = rest[0] if rest else {}
            rows.append((group, name, _kind(kind),
                         {key: value for key, value in options.items() if key != "tooltip"}))
    return rows


def _entry(cls):
    """The method the node's own logic sits in: V3 runs execute, a V1 class names it."""
    return "execute" if issubclass(cls, comfy_io.ComfyNode) else cls.FUNCTION


class NodeIoTest(unittest.TestCase):
    """Pinned literals: a saved workflow must load against these exact sockets."""

    def test_input_types_are_unchanged(self):
        for name, expected in EXPECTED_IO.items():
            with self.subTest(node=name):
                self.assertEqual(_io_table(NODES[name]), expected["inputs"])

    def test_return_contract_is_unchanged(self):
        for name, expected in EXPECTED_IO.items():
            with self.subTest(node=name):
                node = NODES[name]
                self.assertEqual(tuple(node.RETURN_TYPES), expected["returns"])
                self.assertEqual(tuple(node.RETURN_NAMES), expected["return_names"])
                self.assertEqual(_entry(node), expected["function"])
                self.assertEqual(node.CATEGORY, expected["category"])

    def test_prerequisite_inputs_say_which_node_produces_them(self):
        # The two required inputs are the ones carrying a prerequisite, so they name
        # the node that fills them.
        upstream = {"FlowHMRMotionMetrics": "Foot Contact IK",
                    "FlowHMRFootContactIK": "Decode Latent",
                    "FlowHMRSoleLevel": "Foot Contact IK"}
        for name, word in upstream.items():
            with self.subTest(node=name):
                inputs = _view(NODES[name])["inputs"]
                tooltips = {name_: entry[1].get("tooltip") if len(entry) > 1 else None
                            for name_, entry in inputs.items()}
                for input_name in ("motion", "body"):
                    self.assertTrue(tooltips[input_name], f"{name}.{input_name} carries no tooltip")
                self.assertIn(word, tooltips["motion"])


if __name__ == "__main__":
    unittest.main()
