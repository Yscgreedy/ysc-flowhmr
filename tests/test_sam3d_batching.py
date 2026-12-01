"""Where the SAM 3D Body adapter puts a second frame in a batch.

Two frames used to be stacked along the person axis, which left cam_int at
(1,3,3): the model reads one intrinsic per batch row, so the second frame was
lifted with the first frame's camera.  Upstream's lite path stacks frames along
the batch axis instead.  No weights, no GPU: the model is a stub that records the
batch it was handed, and prepare_batch is the vendor's contract in five lines.

    python -m unittest tests.test_sam3d_batching
"""

import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowhmr_core import sam3d_adapter

PREPARE = "sam_3d_body.data.utils.prepare_batch"
PARENTS = ("sam_3d_body", "sam_3d_body.data", "sam_3d_body.data.utils")


def prepare_batch(img, transform, boxes, masks=None, masks_score=None, cam_int=None):
    """Upstream's prepare_batch, reduced to the shapes this adapter reads.

    data/utils/prepare_batch.py builds one unsqueezed entry per crop, one affine
    per person and one intrinsic per batch row; the vendored package pulls
    torchvision at import time, so the contract is restated here rather than
    imported.
    """
    images, affines = [], []
    for index in range(boxes.shape[0]):
        images.append(torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1))
        affines.append(torch.eye(3))
    return {"img": torch.stack(images).unsqueeze(0),
            "affine_trans": torch.stack(affines).unsqueeze(0),
            "cam_int": torch.as_tensor(cam_int, dtype=torch.float32).reshape(-1, 3, 3),
            "person_valid": torch.ones((1, int(boxes.shape[0]))),
            "img_ori": [img]}


class _Decoder(torch.nn.Module):
    """One conditioning token per person row, carrying that row's mean pixel."""

    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, batch):
        image = batch["img"].float()
        rows = int(image.shape[0] * image.shape[1])
        value = image.mean(dim=(2, 3, 4)).reshape(rows, 1, 1)
        return value.expand(rows, 2, self.width).contiguous(),


class _Model(torch.nn.Module):
    """The three methods extract_tokens drives, plus the decoders it hooks."""

    def __init__(self, width=1024):
        super().__init__()
        self.decoder = _Decoder(width)
        self.decoder_hand = _Decoder(width)
        self.seen = []

    def _initialize_batch(self, batch):
        self.seen.append((tuple(int(value) for value in batch["img"].shape[:2]),
                          batch["cam_int"].detach().clone()))

    def forward_step(self, batch, decoder_type="body"):
        return self.decoder(batch) if decoder_type == "body" else self.decoder_hand(batch)

    def _get_hand_box(self, pose_output, batch):
        rows = int(batch["affine_trans"].shape[1])
        left = np.tile(np.array([[8.0, 8.0, 24.0, 24.0]], np.float32), (rows, 1))
        return left, left + 8.0


class _Estimator:
    def __init__(self, model):
        self.model = model
        self.device = torch.device("cpu")
        self.transform = object()
        self.transform_hand = object()


class Batches(unittest.TestCase):

    def setUp(self):
        self._saved = {name: sys.modules.get(name) for name in PARENTS + (PREPARE,)}
        for name in PARENTS:
            sys.modules.setdefault(name, types.ModuleType(name))
        stand_in = types.ModuleType(PREPARE)
        stand_in.prepare_batch = prepare_batch
        sys.modules[PREPARE] = stand_in
        self.model = _Model()
        self.body = sam3d_adapter.Sam3DBody(_Estimator(self.model), "cpu")

    def tearDown(self):
        for name, module in self._saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    @staticmethod
    def _frames(count):
        return [np.full((32, 32, 3), index + 1, np.uint8) for index in range(count)]

    @staticmethod
    def _cameras(count):
        return np.stack([np.diag([100.0 * (index + 1), 100.0 * (index + 1), 1.0])
                         for index in range(count)])

    def _extract(self, count, hand_stride=1):
        boxes = np.tile(np.array([[4.0, 4.0, 28.0, 28.0]], np.float32), (count, 1))
        return sam3d_adapter.extract_tokens(self.body, self._frames(count), boxes,
                                            self._cameras(count), hand_stride=hand_stride)

    def test_each_frame_of_a_batch_keeps_its_own_intrinsics(self):
        result = self._extract(2)
        body_shape, cam_int = self.model.seen[0]
        self.assertEqual(body_shape, (2, 1), "one batch row per frame")
        self.assertEqual(tuple(cam_int.shape), (2, 3, 3))
        self.assertEqual([float(one[0, 0]) for one in cam_int], [100.0, 200.0])
        self.assertEqual(result["tokens"].shape, (2, sam3d_adapter.FEATURE_DIM))
        self.assertEqual(result["tokens"][:, 0].tolist(), [1.0, 2.0], "rows stay in frame order")

    def test_the_two_hands_of_a_frame_share_its_person_axis(self):
        self._extract(2)
        self.assertEqual(self.model.seen[1][0], (1, 2))
        self.assertEqual(self.model.seen[2][0], (1, 2))

    def test_a_single_frame_batch_is_passed_through_unmerged(self):
        self._extract(1)
        body_shape, cam_int = self.model.seen[0]
        self.assertEqual(body_shape, (1, 1))
        self.assertEqual(tuple(cam_int.shape), (1, 3, 3))

    def test_a_strided_hand_pass_reads_the_last_frame_too(self):
        result = self._extract(4, hand_stride=2)
        self.assertEqual(len(self.model.seen), 5, "two body batches, then the hands of frames 0/2/3")
        hands = result["tokens"][:, 1024]
        self.assertEqual(hands[3].item(), 4.0, "the tail frame has hands of its own")
        self.assertEqual(hands[1].item(), 2.0, "frame 1 is halfway between the frames 0 and 2 passes")


if __name__ == "__main__":
    unittest.main()
