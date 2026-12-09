"""The motion dict's keys: what each one is, and which reads must guard for it.

The dict travels between nodes as a bare dict, so a key that an upstream pass
dropped surfaces as a KeyError from the middle of the arithmetic.
motionops.require_keys exists for exactly that; this test pins which keys need it
and stops a new key from appearing without a line in the table.

    python tests/test_motion_keys.py
"""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(
    path for path in list((ROOT / "nodes").glob("*.py"))
    + list((ROOT / "flowhmr_core").rglob("*.py"))
    if "third_party" not in str(path)
)

# required: every decoded motion has it.  derived: the decode writes it and the
# smoothing passes drop it again (motionops.DERIVED_KEYS).  optional: a later node
# may add it, so a reader that indexes it directly is wrong.
MOTION_KEYS = {
    "rot6d": "required",
    "shapes": "required",
    "root_rot6d": "required",
    "body_rot6d": "required",
    "local_joints_positions": "derived",
    "smooth_root_pos": "derived",
    "pelvis_world": "derived",
    "foot_contacts": "optional",
    "trans": "optional",
    "fps": "optional",
    "ground": "optional",
    "visibility": "optional",
    "body_reference": "optional",
    "take_id": "optional",
    "segment_index": "optional",
    "segment_bounds": "optional",
}

# The name the dict carries through nearly every function in the pack.  Restricting
# the scan to it keeps report/metrics/payload dicts, which reuse some of these key
# names, out of the result.
MOTION_NAMES = {"motion"}


def _literal(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _guards(func):
    """Keys this function provably checks before indexing: in / get / require_keys / write."""
    guarded = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            func_node = node.func
            name = func_node.id if isinstance(func_node, ast.Name) else getattr(func_node, "attr", "")
            if name == "require_keys" and len(node.args) > 1 and isinstance(node.args[1], ast.Tuple):
                guarded.update(value for value in map(_literal, node.args[1].elts) if value)
            if name == "get" and isinstance(func_node, ast.Attribute) and node.args:
                key = _literal(node.args[0])
                if key:
                    guarded.add(key)
        if isinstance(node, ast.Compare):
            for operator in node.ops:
                if isinstance(operator, ast.In):
                    key = _literal(node.left)
                    if key:
                        guarded.add(key)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            key = _literal(node.slice)
            if key:
                guarded.add(key)
    return guarded


def _motion_subscripts(func):
    """(key, is_store, lineno) for every string index into a name called motion."""
    found = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
            continue
        if node.value.id not in MOTION_NAMES:
            continue
        key = _literal(node.slice)
        if key:
            found.append((key, isinstance(node.ctx, ast.Store), node.lineno))
    return found


def _functions():
    for path in SOURCES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                yield path.relative_to(ROOT).as_posix(), node


class MotionKeys(unittest.TestCase):
    def test_derived_keys_match_motionops(self):
        tree = ast.parse((ROOT / "flowhmr_core" / "motionops.py").read_text(encoding="utf-8"))
        declared = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "DERIVED_KEYS" for t in node.targets):
                declared = tuple(_literal(value) for value in node.value.elts)
        self.assertIsNotNone(declared, "motionops.DERIVED_KEYS not found")
        derived = {key for key, role in MOTION_KEYS.items() if role == "derived"}
        self.assertEqual(set(declared), derived)

    def test_decode_writes_the_required_keys(self):
        tree = ast.parse((ROOT / "flowhmr_core" / "motion_pipeline.py").read_text(encoding="utf-8"))
        built = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            keys = [value for value in map(_literal, node.keys) if value]
            if "rot6d" in keys:
                built.update(keys)
        self.assertTrue(built, "the decode's motion literal was not found")
        must = {key for key, role in MOTION_KEYS.items() if role in ("required", "derived")}
        self.assertEqual(must - built, set(), "the decode does not write every required key")
        self.assertEqual(built - set(MOTION_KEYS), set(),
                         "the decode writes keys the table does not declare")

    def test_keys_that_can_vanish_are_guarded(self):
        # optional keys are added by a later node, derived ones are popped again by
        # every smoothing pass; both can be absent where a decode output arrives.
        vanishes = {key for key, role in MOTION_KEYS.items() if role in ("optional", "derived")}
        offenders = []
        for path, func in _functions():
            guarded = _guards(func)
            for key, is_store, lineno in _motion_subscripts(func):
                if is_store or key not in vanishes or key in guarded:
                    continue
                offenders.append(f"{path}:{lineno} {func.name}() indexes motion[{key!r}] "
                                 f"without a guard")
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_no_undeclared_key_is_indexed(self):
        offenders = []
        for path, func in _functions():
            for key, _, lineno in _motion_subscripts(func):
                if key not in MOTION_KEYS:
                    offenders.append(f"{path}:{lineno} {func.name}() reads motion[{key!r}], "
                                     f"which the table does not declare")
        self.assertEqual(offenders, [], "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
