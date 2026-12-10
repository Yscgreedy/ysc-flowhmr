"""Person masks reach the SAM 3D Body prompt and stop at the body pass.

Upstream's prepare_batch already takes one mask per crop, so the adapter only
had to carry a caller's masks to the body pass; it used to drop them.  No
weights, no GPU: prepare_batch is a recorder and the model is a stub that hands
back one token per person row.

    python -m unittest tests.test_sam3d_masks
"""

import importlib
import sys
import tempfile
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
SIZE = 16

# Every prepare_batch keyword the adapter handed over, in call order.
CALLS = []


def prepare_batch(img, transform, boxes, **kwargs):
    """Upstream's prepare_batch, reduced to the shapes this adapter reads.

    The keyword set is what the adapter is being tested for, so the parameters
    stay open and each call is recorded instead of restated.
    """
    CALLS.append(kwargs)
    images, affines = [], []
    for _ in range(boxes.shape[0]):
        images.append(torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1))
        affines.append(torch.eye(3))
    mask = kwargs.get("masks", np.zeros((1, *img.shape[:2]), np.uint8))
    return {"img": torch.stack(images).unsqueeze(0),
            "affine_trans": torch.stack(affines).unsqueeze(0),
            "mask": torch.as_tensor(np.asarray(mask)).float().unsqueeze(0).unsqueeze(2),
            "cam_int": torch.as_tensor(kwargs["cam_int"], dtype=torch.float32).reshape(-1, 3, 3),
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
        self.masks = []

    def _initialize_batch(self, batch):
        self.masks.append(batch["mask"])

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


class Masks(unittest.TestCase):

    def setUp(self):
        self._saved = {name: sys.modules.get(name) for name in PARENTS + (PREPARE,)}
        for name in PARENTS:
            sys.modules.setdefault(name, types.ModuleType(name))
        stand_in = types.ModuleType(PREPARE)
        stand_in.prepare_batch = prepare_batch
        sys.modules[PREPARE] = stand_in
        del CALLS[:]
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
        return [np.full((SIZE, SIZE, 3), index + 1, np.uint8) for index in range(count)]

    @staticmethod
    def _cameras(count):
        return np.stack([np.diag([100.0 * (index + 1), 100.0 * (index + 1), 1.0])
                         for index in range(count)])

    def _extract(self, masks=None, count=2):
        boxes = np.tile(np.array([[4.0, 4.0, 12.0, 12.0]], np.float32), (count, 1))
        return sam3d_adapter.extract_tokens(self.body, self._frames(count), boxes,
                                            self._cameras(count), masks=masks)

    def test_no_masks_keeps_the_batch_unchanged(self):
        self._extract()
        self.assertTrue(CALLS, "the stub never saw a batch")
        self.assertEqual([key for call in CALLS for key in ("masks", "masks_score") if key in call], [],
                         "masks=None must not add mask keywords")

    def test_masks_reach_the_body_pass_with_their_own_score(self):
        masks = np.zeros((2, SIZE, SIZE), dtype=bool)
        masks[0, 2:10, 2:10] = True
        self._extract(masks)

        body, hands = CALLS[:2], CALLS[2:]
        self.assertEqual(len(body), 2, "one prepare_batch per body frame")
        self.assertEqual(tuple(body[0]["masks"].shape), (1, SIZE, SIZE),
                         "the mask encoder reads one 2D plane per crop")
        self.assertEqual(int(body[0]["masks"][0].sum()), 64)
        self.assertEqual(body[0]["masks"][0].dtype, np.uint8)
        self.assertEqual(float(body[0]["masks_score"][0]), 1.0)
        self.assertEqual(int(body[1]["masks"][0].sum()), 0)
        self.assertEqual(float(body[1]["masks_score"][0]), 0.0,
                         "an empty mask falls back to the no-mask embedding")
        self.assertTrue(hands, "the hand pass ran")
        self.assertEqual([key for call in hands for key in ("masks", "masks_score") if key in call], [],
                         "hand crops are driven by their own boxes")

        merged = self.model.masks[0].view(2, 1, SIZE, SIZE)
        self.assertEqual([int(merged[index].sum()) for index in range(2)], [64, 0],
                         "the batch merge keeps each frame on its own row")

    def test_a_single_plane_per_frame_is_accepted(self):
        masks = np.zeros((2, SIZE, SIZE, 1), dtype=np.uint8)
        masks[1, 2:6, 2:6, 0] = 255
        self._extract(torch.as_tensor(masks))

        body = CALLS[:2]
        self.assertEqual(tuple(body[1]["masks"].shape), (1, SIZE, SIZE))
        self.assertEqual(sorted(int(value) for value in np.unique(body[1]["masks"])), [0, 1],
                         "a 0..255 mask collapses to the 0/1 the encoder was trained on")
        self.assertEqual(int(body[1]["masks"].sum()), 16)
        self.assertEqual(float(body[1]["masks_score"][0]), 1.0)

    def test_a_mask_per_frame_is_required(self):
        with self.assertRaises(ValueError):
            self._extract(np.zeros((3, SIZE, SIZE), dtype=bool))
        self.assertEqual(CALLS, [], "the count is checked before the body pass starts")

    def test_pin_batch_runs_once_per_merged_batch_not_per_frame(self):
        from unittest import mock
        pin_calls = []
        orig_pin = sam3d_adapter._pin_batch

        def record_pin(batch):
            pin_calls.append(tuple(batch["img"].shape))
            return orig_pin(batch)

        self.body.device = torch.device("cuda")
        try:
            with mock.patch.object(sam3d_adapter.torch.cuda.device, "__enter__", return_value=None), \
                 mock.patch.object(sam3d_adapter.torch.cuda.device, "__exit__", return_value=False), \
                 mock.patch.object(sam3d_adapter.vram, "info", return_value={"free": 6 << 30}), \
                 mock.patch.object(sam3d_adapter, "_pin_batch", side_effect=record_pin), \
                 mock.patch.object(sam3d_adapter, "_to_device", side_effect=lambda b, _d: b):
                self._extract(count=2)
        finally:
            self.body.device = torch.device("cpu")
        # 1 merged body batch of 2 frames + 1 merged hand batch of 2 frames = 2 pin calls.
        self.assertEqual(len(pin_calls), 2)

    def test_worker_jobs_and_stages_forward_masks(self):
        from unittest import mock
        worker_jobs = importlib.import_module("flowhmr_core.worker.jobs")
        worker_stages = importlib.import_module("flowhmr_core.worker.stages")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "sam3d"
            (ckpt_dir / "assets").mkdir(parents=True)
            ckpt = ckpt_dir / "model.ckpt"
            mhr = ckpt_dir / "assets" / "mhr_model.pt"
            ckpt.write_bytes(b"ckpt")
            mhr.write_bytes(b"mhr")
            handle = sam3d_adapter.LazySam3DBody(tmp, str(ckpt), str(mhr), device="cpu")
            frames = self._frames(2)
            boxes = np.tile(np.array([[4.0, 4.0, 12.0, 12.0]], np.float32), (2, 1))
            cams = self._cameras(2)
            masks = np.zeros((2, SIZE, SIZE), dtype=np.uint8)
            masks[0, 2:6, 2:6] = 255
            with mock.patch.object(worker_jobs, "_loaded_tree", return_value=tmp), \
                 mock.patch.object(worker_jobs.payload, "shm_enabled", return_value=False):
                with worker_jobs.sam3d(handle, frames, boxes, cams, masks=masks) as job:
                    with mock.patch.object(worker_stages, "_sam3d", return_value=(self.body, {"loaded": False, "seconds": 0.0})):
                        event = worker_stages.sam3d_tokens(job, lambda *_a, **_kw: None, mock.MagicMock(check=lambda: None))
            self.assertEqual(event["frames"], 2)
            self.assertEqual(len(CALLS[:2]), 2)
            self.assertIn("masks", CALLS[0])
            self.assertEqual(int(CALLS[0]["masks"].sum()), 16)


if __name__ == "__main__":
    unittest.main()
