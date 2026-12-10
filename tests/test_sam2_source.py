"""Which frames the SAM 2.1 masks are computed on.

Every mask used to come out of a JPEG q95 re-encode of the clip: _write_frames
wrote *.jpg into a temporary folder and the predictor read them back, so the
mask boxes that crop the estimator's input were measured on frames that had
already moved.  The frame path is now lossless by default - the frames go out as
PNG, and SAM 2.1's loader, which globs *.jpg but leaves the decoding to OpenCV,
reads them back bit for bit - and the report says which frames the masks came
from.

The predictor here is stubbed: it reads the folder exactly the way SAM 2.1 reads
it (a *.jpg glob plus an OpenCV decode) and answers with a chroma threshold
instead of weights, so these checks measure the frame path and nothing else.

    python tests/test_sam2_source.py            # what discover runs
    python tests/test_sam2_source.py measure CLIP.mp4   # the same two paths on a real clip
"""

import importlib
import importlib.util
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import comfy_stub
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

sam2_adapter = importlib.import_module("ysc_flowhmr.flowhmr_core.sam2_adapter")
_support = importlib.import_module("ysc_flowhmr.nodes._support")
segmentation = importlib.import_module("ysc_flowhmr.nodes.segmentation")


def body_mask(frame):
    """The stub's mask: warm pixels.  Any threshold works, it is the frame path under test."""
    return (frame[:, :, 0] > 150) & (frame[:, :, 1] < 110)


def read_like_sam2(folder):
    """SAM 2.1's own reading step: glob *.jpg, let OpenCV decide the format."""
    names = [p for p in Path(folder).iterdir()
             if p.suffix in (".jpg", ".jpeg", ".JPG", ".JPEG")]
    names.sort(key=lambda p: int(p.stem))
    frames = []
    for name in names:
        frame = cv2.imread(str(name))
        if frame is None:
            raise AssertionError(f"SAM 2.1 cannot decode {name.name}")
        frames.append(frame[:, :, ::-1])
    return frames


class StubPredictor:
    """SAM 2.1's video predictor with the weights taken out."""

    device = torch.device("cpu")

    def __init__(self):
        self.frames = []
        self.resets = 0

    def to(self, device):
        return self

    def init_state(self, video_path, offload_video_to_cpu=False, offload_state_to_cpu=False):
        self.frames = read_like_sam2(video_path)
        return {"frames": self.frames}

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        state.setdefault("prompts", []).append((frame_idx, obj_id, box))

    def propagate_in_video(self, state, start_frame_idx, reverse=False):
        total = len(state["frames"])
        order = range(start_frame_idx - 1, -1, -1) if reverse else range(start_frame_idx, total)
        for index in order:
            logit = torch.from_numpy(body_mask(state["frames"][index]).astype(np.float32))
            yield index, [1], [logit[None, None]]

    def reset_state(self, state):
        self.resets += 1


def synthetic_clip(count=6, height=48, width=64):
    """A clip with one coloured body on textured ground, as read-only frame views."""
    rng = np.random.default_rng(11)
    clip = rng.integers(40, 90, (count, height, width, 3)).astype(np.uint8)
    for index in range(count):
        left = 8 + index * 3
        clip[index, 12:40, left:left + 18] = (210, 60, 40)
    image = torch.from_numpy(clip.astype(np.float32) / 255.0)
    return clip, _support.frames_view(image)


class FrameSources(unittest.TestCase):

    def setUp(self):
        self.clip, self.frames = synthetic_clip()
        self.boxes = np.array([[10.0, 12.0, 40.0, 40.0]], dtype=np.float32)

    def _segment(self, **kwargs):
        predictor = StubPredictor()
        segments = sam2_adapter.segment(predictor, self.frames, 0, self.boxes,
                                        precision="float32", **kwargs)
        return predictor, segments

    def test_lossless_frames_come_back_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as folder:
            written = sam2_adapter._write_frames(self.frames, Path(folder), "png")
            read = read_like_sam2(folder)
            sizes = sum(path.stat().st_size for path in Path(folder).iterdir())
        self.assertEqual(len(read), len(self.frames))
        for want, got in zip(self.frames, read):
            self.assertEqual(got.tobytes(), want.tobytes())
        self.assertEqual(written, sizes, "the reported bytes are the bytes on disk")

    def test_jpeg95_does_not_come_back_the_same(self):
        with tempfile.TemporaryDirectory() as folder:
            sam2_adapter._write_frames(self.frames, Path(folder), "jpeg95")
            read = read_like_sam2(folder)
        moved = sum(not np.array_equal(got, want) for got, want in zip(self.frames, read))
        self.assertEqual(moved, len(self.frames), "JPEG q95 moves every frame of the clip")

    def test_lossless_costs_more_disk_than_jpeg95(self):
        """It is a trade, not a free win: the lossless folder is the bigger one."""
        with tempfile.TemporaryDirectory() as folder:
            png = sam2_adapter._write_frames(self.frames, Path(folder), "png")
        with tempfile.TemporaryDirectory() as folder:
            jpeg = sam2_adapter._write_frames(self.frames, Path(folder), "jpeg95")
        self.assertGreater(png, jpeg)

    def test_the_default_source_is_lossless_png(self):
        _, segments = self._segment()
        self.assertEqual(segments["frame_source"], "png")
        self.assertGreater(segments["frame_bytes"], 0)

    def test_the_scratch_folder_is_gone_after_a_run(self):
        created = []
        original = tempfile.mkdtemp

        def remember(*args, **kwargs):
            path = original(*args, **kwargs)
            created.append(path)
            return path

        tempfile.mkdtemp = remember
        try:
            _, segments = self._segment()
        finally:
            tempfile.mkdtemp = original
        self.assertEqual(len(created), 1)
        self.assertFalse(Path(created[0]).exists(), "the frames do not outlive the run")
        self.assertEqual(segments["frame_source"], "png")

    def test_a_caller_folder_is_used_as_it_is(self):
        with tempfile.TemporaryDirectory() as folder:
            sam2_adapter._write_frames(self.frames, Path(folder), "jpeg95")
            before = sorted(path.name for path in Path(folder).iterdir())
            predictor, segments = self._segment(frame_dir=folder)
            after = sorted(path.name for path in Path(folder).iterdir())
        self.assertEqual(before, after, "nothing is written into a caller's folder")
        self.assertEqual(segments["frame_source"], "frame_dir")
        self.assertEqual(segments["frame_bytes"], 0)
        self.assertEqual(len(predictor.frames), len(self.frames))

    def test_a_failed_precision_does_not_encode_again(self):
        """The fp32 retry reuses the folder: the frames go out once per run."""
        written = []
        original = sam2_adapter._write_frames

        def count(frames, directory, frame_format="png"):
            written.append(directory)
            return original(frames, directory, frame_format)

        predictor = StubPredictor()
        calls = []

        def propagate(state, start_frame_idx, reverse=False):
            calls.append(reverse)
            if len(calls) == 1:
                raise RuntimeError("bf16 is not what this device takes")
            yield from StubPredictor.propagate_in_video(predictor, state, start_frame_idx, reverse)

        predictor.propagate_in_video = propagate
        sam2_adapter._write_frames = count
        try:
            segments = sam2_adapter.segment_with_fallback(predictor, self.frames, 0, self.boxes,
                                                          "bfloat16")
        finally:
            sam2_adapter._write_frames = original
        self.assertEqual(len(written), 1, "one encode for both precision attempts")
        self.assertEqual(segments["precision"], "float32")
        self.assertEqual(segments["frame_source"], "png")


class MaskArea(unittest.TestCase):

    def setUp(self):
        self.clip, self.frames = synthetic_clip(count=8)
        self.boxes = np.array([[10.0, 12.0, 40.0, 40.0]], dtype=np.float32)
        self.truth = np.array([int(body_mask(frame).sum()) for frame in self.frames])

    def _areas(self, frame_format):
        segments = sam2_adapter.segment(StubPredictor(), self.frames, 0, self.boxes,
                                        precision="float32", frame_format=frame_format)
        return segments["areas"][0]

    def test_lossless_masks_are_the_masks_of_the_frames(self):
        areas = self._areas("png")
        self.assertEqual(areas.tolist(), self.truth.tolist(),
                         "a lossless frame path cannot move the mask")

    def test_jpeg95_moves_the_mask_area(self):
        delta = np.abs(self._areas("jpeg95") - self.truth) / np.maximum(self.truth, 1)
        self.assertGreater(int(np.count_nonzero(delta)), 0,
                           "the re-encode is supposed to be visible in the mask area")

    def test_the_two_paths_disagree_on_some_frames(self):
        lossless, jpeg = self._areas("png"), self._areas("jpeg95")
        change = np.abs(jpeg - lossless) / np.maximum(lossless, 1)
        self.assertGreater(int(np.count_nonzero(change)), 0)


class Report(unittest.TestCase):
    """The node has to say what the masks were computed on."""

    def setUp(self):
        self.clip, _ = synthetic_clip()
        self.image = torch.from_numpy(self.clip.astype(np.float32) / 255.0)
        self.detections = [{"boxes": torch.tensor([[10.0, 12.0, 40.0, 40.0]])}
                           for _ in range(len(self.clip))]

    def _run(self):
        with mock.patch.object(segmentation, "_load_sam2", return_value=StubPredictor()):
            return segmentation.FlowHMRSAM2Segment.execute(
                self.image, "sam2.1_hiera_small.pt", "auto", self.detections,
                anchor_frame=0, people=1, precision="float32").args

    def test_the_report_names_the_mask_frame_source(self):
        segments, report, _mask = self._run()
        self.assertIn("mask frames png", report)
        self.assertIn("MB temp", report)
        self.assertEqual(segments["frame_source"], "png")

    def test_the_clip_is_materialised_once(self):
        """The frames the writer reads are the views the node already holds."""
        _support._FRAMES.entries.clear()
        _support._FRAMES.conversions = 0
        self._run()
        self.assertEqual(_support._FRAMES.conversions, 1)
        _support._FRAMES.entries.clear()

    def test_the_report_names_a_caller_dir(self):
        self.assertEqual(segmentation._frame_source({"frame_source": "frame_dir", "frame_bytes": 0}),
                         "mask frames frame_dir")

    def test_the_report_names_the_lossy_path(self):
        self.assertEqual(
            segmentation._frame_source({"frame_source": "jpeg95", "frame_bytes": 2 ** 20}),
            "mask frames jpeg95 1.0 MB temp")


def measure(video, count=48):
    """Both frame paths on one real clip: mask area, seconds, scratch bytes."""
    capture = cv2.VideoCapture(video)
    frames = []
    while len(frames) < count and capture.isOpened():
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame[:, :, ::-1])
    capture.release()
    height, width = frames[0].shape[:2]
    image = torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0)
    views = _support.frames_view(image)
    boxes = np.array([[width * 0.25, height * 0.08, width * 0.75, height * 0.95]], dtype=np.float32)
    checkpoint = ROOT.parents[1] / "models/flowhmr_perception/sam2/sam2.1_hiera_small.pt"

    runs = {}
    for frame_format in ("png", "jpeg95"):
        predictor = sam2_adapter.load_predictor(checkpoint, "cuda")
        started = time.perf_counter()
        segments = sam2_adapter.segment(predictor, views, 0, boxes, "bfloat16",
                                        frame_format=frame_format)
        runs[frame_format] = (segments, time.perf_counter() - started)
    lossless, jpeg = runs["png"][0], runs["jpeg95"][0]
    truth, lossy = lossless["areas"][0], jpeg["areas"][0]
    delta = np.abs(lossy - truth) / np.maximum(truth, 1)
    signed = lossy / np.maximum(truth, 1)
    shared = union = 0
    for index in range(len(frames)):
        first = sam2_adapter.frame_mask(lossless, 0, index)
        second = sam2_adapter.frame_mask(jpeg, 0, index)
        shared += int(np.count_nonzero(first & second))
        union += int(np.count_nonzero(first | second))
    box = np.abs(jpeg["mask_boxes"][0] - lossless["mask_boxes"][0])
    print(f"frames {len(frames)} {width}x{height}")
    print(f"mask area: mean |d| {delta.mean() * 100:.2f}%  max {delta.max() * 100:.2f}%  "
          f"signed {signed.mean():.3f}x  frames moved {int(np.count_nonzero(delta))}/{len(delta)}")
    print(f"mask IoU {shared / max(union, 1):.4f}; lossless covered by the lossy mask "
          f"{shared / max(int(truth.sum()), 1):.4f}")
    print(f"mask box moved mean {box.mean():.1f}px  max {box.max():.1f}px "
          f"(w {np.mean(box[:, 2] - box[:, 0]):.1f}, h {np.mean(box[:, 3] - box[:, 1]):.1f})")
    raw = len(frames) * width * height * 3
    for name, (segments, seconds) in runs.items():
        print(f"{name}: {seconds:.1f}s, scratch {segments['frame_bytes'] / raw:.2f}x raw frames "
              f"({segments['frame_bytes'] / 2 ** 20:.1f} MB)")


class MemoryPredictor(StubPredictor):
    """Stub predictor exposing SAM 2.1's in-memory image_size and _get_image_feature."""

    image_size = 32

    def __init__(self):
        super().__init__()
        self.states = []

    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        self.states.append(inference_state)
        return None

    def propagate_in_video(self, state, start_frame_idx, reverse=False):
        total = state["num_frames"]
        order = range(start_frame_idx - 1, -1, -1) if reverse else range(start_frame_idx, total)
        height, width = state["video_height"], state["video_width"]
        for index in order:
            # Reconstruct normalized image back to [0, 1] RGB to test memory path parity.
            img = state["images"][index].cpu()
            mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
            std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
            rgb = ((img * std + mean).clamp(0, 1) * 255.0).permute(1, 2, 0).numpy().astype(np.uint8)
            resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_NEAREST)
            logit = torch.from_numpy(body_mask(resized).astype(np.float32))
            yield index, [1], [logit[None, None]]


class MemoryFrameSource(unittest.TestCase):

    def setUp(self):
        self.clip, self.frames = synthetic_clip(count=4, height=32, width=32)
        self.boxes = np.array([[4.0, 4.0, 28.0, 28.0]], dtype=np.float32)

    def test_memory_path_skips_disk_io_and_normalizes(self):
        predictor = MemoryPredictor()
        with mock.patch.object(sam2_adapter, "_write_frames") as writer:
            segments = sam2_adapter.segment(predictor, self.frames, 0, self.boxes, precision="float32")
        writer.assert_not_called()
        self.assertEqual(segments["frame_source"], "memory")
        self.assertEqual(segments["frame_bytes"], 0)
        state = predictor.states[0]
        self.assertEqual(tuple(state["images"].shape), (4, 3, 32, 32))
        self.assertEqual(state["images"].dtype, torch.float32)
        self.assertGreater(int(segments["areas"][0].sum()), 0)

    def test_memory_fallback_reuses_prepared_images_without_re_resizing(self):
        predictor = MemoryPredictor()
        calls = []

        def propagate(state, start_frame_idx, reverse=False):
            calls.append(reverse)
            if len(calls) == 1:
                raise RuntimeError("bf16 failed")
            yield from MemoryPredictor.propagate_in_video(predictor, state, start_frame_idx, reverse)

        predictor.propagate_in_video = propagate
        with mock.patch.object(sam2_adapter, "_prepare_memory_images",
                               wraps=sam2_adapter._prepare_memory_images) as prep:
            segments = sam2_adapter.segment_with_fallback(
                predictor, self.frames, 0, self.boxes, precision="bfloat16")
        prep.assert_called_once()
        self.assertEqual(segments["precision"], "float32")
        self.assertEqual(segments["frame_source"], "memory")
        self.assertEqual(segments["frame_bytes"], 0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "measure":
        if len(sys.argv) < 3:
            sys.exit("usage: python tests/test_sam2_source.py measure <clip.mp4>")
        measure(sys.argv[2])
    else:
        unittest.main()
