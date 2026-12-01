"""forward_kinematics reads the parent chain once, not once per joint.

Taking a parent index out of a device tensor inside the FK loop is one stream
synchronisation per joint - 51 of them for a 52 joint pose, and contact IK runs
one pose per frame - so the chain is copied to python ints before the loop and the
loop only does lookups.  The numbers must not move: this file pins that the same
pose comes out of a chain read whole and out of a tensor, for every integer dtype.

No body model, no weights, no GPU.

    python -m unittest tests.test_kinematics_parents
"""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    sys.modules[name] = importlib.util.module_from_spec(spec)


if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)

geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
kinematics = importlib.import_module("ysc_flowhmr.flowhmr_core.kinematics")

JOINTS = 52


class ReadWhole:
    """A chain that can only be read as a whole, and counts every read.

    `tolist()` is the one copy a device tensor should cost; `__getitem__` is what
    the loop used to reach for, one synchronisation per joint.
    """

    def __init__(self, values):
        self.values = tuple(int(value) for value in values)
        self.reads = 0

    def tolist(self):
        self.reads += 1
        return list(self.values)

    def __getitem__(self, index):
        self.reads += 1
        return self.values[index]


def _pose(frames=2):
    """A 52 joint chain, its rest pose and two frames of local rotations."""
    parents = torch.arange(-1, JOINTS - 1)
    rest = torch.linspace(-0.3, 0.3, JOINTS * 3).reshape(JOINTS, 3)
    roots = torch.zeros(frames, 3)
    angle = torch.linspace(-0.2, 0.2, frames * JOINTS * 3).reshape(frames, JOINTS, 3)
    return rest, roots, geometry.angle_axis_to_rotation_matrix(angle), parents


class ChainRead(unittest.TestCase):
    def test_the_chain_is_read_once_instead_of_once_per_joint(self):
        rest, roots, local, parents = _pose()
        chain = ReadWhole(parents)
        positions, world = kinematics.forward_kinematics(rest, roots, local, chain)
        self.assertEqual(chain.reads, 1, "the loop indexed the chain again")

        expected_positions, expected_world = kinematics.forward_kinematics(rest, roots, local, parents)
        self.assertTrue(torch.equal(positions, expected_positions))
        self.assertTrue(torch.equal(world, expected_world))

    def test_an_int32_chain_pins_the_same_pose_as_an_int64_one(self):
        rest, roots, local, parents = _pose()
        wide, _ = kinematics.forward_kinematics(rest, roots, local, parents)
        narrow, _ = kinematics.forward_kinematics(rest, roots, local, parents.to(torch.int32))
        self.assertTrue(torch.equal(wide, narrow))


if __name__ == "__main__":
    unittest.main()
