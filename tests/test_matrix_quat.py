"""The quaternion helpers in flowhmr_core/matrix.py.

matrix.py carries two generations of the same helpers; the later block wins at import
time, so the earlier one was dead weight that made every reader guess which definition
was live.  These tests pin the surviving behaviour and fail if a re-vendored copy puts
a shadowed definition back.

    python tests/test_matrix_quat.py
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import math
import sys
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]
MATRIX_PY = ROOT / "flowhmr_core" / "matrix.py"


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

matrix = importlib.import_module("ysc_flowhmr.flowhmr_core.matrix")


class Definitions(unittest.TestCase):
    def test_no_shadowed_quat_helper(self):
        tree = ast.parse(MATRIX_PY.read_text(encoding="utf-8"))
        seen: dict[str, list[int]] = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("quat_"):
                seen.setdefault(node.name, []).append(node.lineno)
        duplicates = {name: lines for name, lines in seen.items() if len(lines) > 1}
        self.assertEqual(duplicates, {}, f"shadowed definitions: {duplicates}")

    def test_removed_helpers_stay_removed(self):
        for name in ("quat_abs", "quat_imaginary", "quat_real"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(matrix, name))


class Helpers(unittest.TestCase):
    def test_identity_is_identity(self):
        identity = matrix.quat_identity([1])
        self.assertTrue(torch.allclose(identity, torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
                                       atol=1e-6))

    def test_mul_by_identity_keeps_the_rotation(self):
        q = matrix.quat_unit(torch.tensor([[0.0, 0.6, 0.0, 0.8]]))
        out = matrix.quat_mul(matrix.quat_identity([1]), q)
        self.assertTrue(torch.allclose(out, q, atol=1e-6))

    def test_unit_has_norm_one(self):
        q = matrix.quat_unit(torch.tensor([[0.0, 3.0, 4.0, 0.0]]))
        self.assertAlmostEqual(float(q.norm()), 1.0, places=5)

    def test_conjugate_twice_is_the_same_rotation(self):
        q = matrix.quat_unit(torch.tensor([[0.2, 0.3, 0.4, 0.5]]))
        self.assertTrue(torch.allclose(matrix.quat_conjugate(matrix.quat_conjugate(q)), q,
                                       atol=1e-6))

    def test_rotate_quarter_turn_about_z(self):
        half = math.pi / 4.0
        q = torch.tensor([[0.0, 0.0, math.sin(half), math.cos(half)]])
        out = matrix.quat_rotate(q, torch.tensor([[1.0, 0.0, 0.0]]))
        self.assertTrue(torch.allclose(out, torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-6))

    def test_angle_axis_builds_the_turn_it_names(self):
        quarter = math.pi / 2.0
        q = matrix.tgm_quat_from_angle_axis(torch.tensor([quarter]), torch.tensor([[0.0, 0.0, 1.0]]))
        # The helpers here read xyzw, real part last: the old build put it first,
        # which turned the z rotation it was asked for into an x rotation.
        self.assertAlmostEqual(float(q[0, 3]), math.cos(quarter / 2.0), places=5)
        out = matrix.quat_rotate(q, torch.tensor([[1.0, 0.0, 0.0]]))
        self.assertTrue(torch.allclose(out, torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-6))

    def test_product_of_unit_quats_is_unit(self):
        q = matrix.quat_unit(torch.tensor([[0.2, 0.3, 0.4, 0.5]]))
        self.assertAlmostEqual(float(matrix.quat_mul_norm(q, q).norm()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
