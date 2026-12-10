"""Issue #33: the skeleton overlay fits a tracked box, and the 3D preview pairs it.

`FlowHMRDrawSkeleton` draws the root-relative orthographic overlay it always had,
or - when a box is wired - fits each frame's skeleton into that person box instead:
crown to the box top, soles on the box bottom, so the pelvis is no longer pinned at
the frame's centre.  `FlowHMRPreview3D` puts that overlay beside a square panel of
the same frame turned on its yaw axis, standing on a one-metre ground grid.

Everything here is synthetic: a hand-built standing SMPL-H pose (soles on y=0, head
joint at 1.62 m) and flat IMAGE tensors, so no checkpoint, camera or GPU is needed.

    python tests/test_visualize_nodes.py
"""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    sys.modules[name] = importlib.util.module_from_spec(spec)
    return sys.modules[name]


import comfy_stub  # noqa: E402

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    _register("ysc_flowhmr", ROOT)
    _register("ysc_flowhmr.nodes", ROOT / "nodes")

visualize = importlib.import_module("ysc_flowhmr.nodes.visualize")

JOINTS = 52
# SMPL-H's 22 body joints in a standing pose: soles at y=0, crown joint at 1.62 m.
# 20/21 are the left/right wrists, and body-left is -X because the model faces -Z.
REST = np.array([
    (0.00, 0.95, 0.00), (0.09, 0.90, 0.00), (-0.09, 0.90, 0.00),
    (0.00, 1.06, 0.00), (0.10, 0.50, 0.00), (-0.10, 0.50, 0.00),
    (0.00, 1.18, 0.00), (0.10, 0.09, 0.00), (-0.10, 0.09, 0.00),
    (0.00, 1.30, 0.00), (0.10, 0.00, 0.08), (-0.10, 0.00, 0.08),
    (0.00, 1.50, 0.00), (0.08, 1.45, 0.00), (-0.08, 1.45, 0.00),
    (0.00, 1.62, 0.00), (0.18, 1.44, 0.00), (-0.18, 1.44, 0.00),
    (0.22, 1.20, 0.00), (-0.22, 1.20, 0.00),
    (0.24, 0.98, 0.00), (-0.24, 0.98, 0.00),
], dtype=np.float32)


def pose():
    """One frame of 52 joints: the standing body plus hands parked at the wrists."""
    track = np.zeros((JOINTS, 3), dtype=np.float32)
    track[:22] = REST
    track[22:, 1] = 0.95
    return track


def drawn(image, frame=0):
    """Bones and joint dots: everything the node drew onto a black frame."""
    return (image[frame].numpy() * 255.0).round().astype(np.int16).sum(axis=-1) > 60


def bones(image, frame=0):
    """Just the bone colour, for a frame whose background is not black."""
    array = (image[frame].numpy() * 255.0).round().astype(np.int16)
    return (array[..., 0] > 150) & (array[..., 1] < 120) & (array[..., 2] < 120)


def draw(track, boxes=None, mode="orthographic"):
    image = torch.zeros((1, 256, 256, 3))
    joints = torch.from_numpy(track[None])
    return visualize.FlowHMRPreview3D.execute(
        image, layout="overlay", joints=joints, index=0, thickness=2, radius=3,
        mode=mode, distance=2.5, camera=None, boxes=boxes).args[0]


class BoxFitTest(unittest.TestCase):

    def test_the_skeleton_lands_in_an_off_centre_box_and_stands_on_its_bottom(self):
        # A box whose centre is x=192 in a 256 wide frame: a pelvis-centred
        # skeleton would sit at 128 and fail every assertion below.
        boxes = torch.tensor([[0.6, 0.1, 0.9, 0.9]])
        image = draw(pose(), boxes=boxes)
        self.assertEqual(tuple(image.shape), (1, 256, 256, 3))
        mask = drawn(image)
        self.assertGreater(int(mask.sum()), 200, "nothing was drawn")
        rows, columns = np.nonzero(mask)
        centre = float(columns.mean())
        self.assertAlmostEqual(centre, 192.0, delta=8.0, msg="the box centre holds the body")
        self.assertGreater(abs(centre - 128.0), 30.0, "the pelvis is no longer pinned at the frame centre")
        # The fitted sole (y=0) sits on the box bottom at row 230; the head joint
        # at 1.62 m stays below the box top, the 0.22 m of skull the fit adds.
        self.assertGreaterEqual(int(rows.max()), 229)
        self.assertLessEqual(int(rows.max()), 235)
        self.assertGreater(int(rows.min()), 25)
        self.assertLess(int(rows.min()), 60)


class OrthographicTest(unittest.TestCase):

    def test_without_boxes_the_overlay_still_draws_and_mirrors_positive_x(self):
        right = pose()
        right[19] = (0.70, 1.20, 0.0)
        right[21] = (1.20, 0.98, 0.0)          # body-right arm reaches +X
        left = pose()
        left[18] = (-0.70, 1.20, 0.0)
        left[20] = (-1.20, 0.98, 0.0)          # the mirrored body-left arm

        image = draw(right)
        self.assertEqual(tuple(image.shape), (1, 256, 256, 3))
        mask = drawn(image)
        self.assertGreater(int(mask.sum()), 200)
        self.assertLess(int(np.nonzero(mask)[1].min()), 40,
                        "body-right +X has to land left of centre")

        image = draw(left)
        mask = drawn(image)
        self.assertGreater(int(mask.sum()), 200)
        self.assertGreater(int(np.nonzero(mask)[1].max()), 216,
                           "body-left -X has to land right of centre")


class Preview3DTest(unittest.TestCase):

    def test_both_panels_render_at_the_requested_height(self):
        image = torch.full((2, 96, 128, 3), 0.5)
        joints = torch.from_numpy(np.stack([pose(), pose()]))
        out = visualize.FlowHMRPreview3D.execute(
            image=image, layout="side_by_side_3d", joints=joints, boxes=None, index=0,
            yaw_start_deg=15.0, yaw_step_deg=5.0, height=256).args[0]

        left_width = max(2, int(round(128 * 256 / 96 / 2.0)) * 2)
        self.assertEqual(left_width % 2, 0)
        self.assertEqual(tuple(out.shape), (2, 256, left_width + 256, 3))
        self.assertEqual(out.dtype, torch.float32)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

        for frame in range(2):
            self.assertGreater(int(bones(out, frame)[:, :left_width].sum()), 200,
                               "the source panel lost its overlay")
        pixels = (out.numpy() * 255.0).round().astype(np.int16)[:, :, left_width:]
        self.assertGreater(int(np.count_nonzero(pixels != 24)), 2000,
                           "the 3D panel is an empty background")
        self.assertFalse(np.array_equal(pixels[0], pixels[1]),
                         "a 5 degree yaw step has to turn the view")

    def test_preview_accepts_motion_and_body_without_joints(self):
        class _FakeBody:
            def to(self, _device):
                return self

            def joints(self, _rot6d, _shapes, _trans):
                return torch.from_numpy(np.stack([pose(), pose()])[None])

        image = torch.full((2, 96, 128, 3), 0.5)
        motion = {
            "rot6d": torch.zeros(1, 2, 52, 6),
            "shapes": torch.zeros(1, 10),
        }
        out = visualize.FlowHMRPreview3D.execute(
            image=image, layout="overlay", motion=motion, body=_FakeBody()).args[0]
        self.assertEqual(tuple(out.shape), (2, 96, 128, 3))
        self.assertGreater(int(bones(out, 0).sum()), 100)


if __name__ == "__main__":
    unittest.main()
