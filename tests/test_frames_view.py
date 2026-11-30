"""One conversion per clip: frames_view hands out one uint8 buffer.

ComfyUI hands the same IMAGE tensor to every node that reads it, and the seven
call sites (perception, segmentation, visualize) used to convert the clip again
each: one clamp per frame, one `.cpu()` per frame, one Python-level uint8 copy
per frame.  `frames_view` keeps the bytes identical - `per_frame` below is the
loop it replaced - and gives every reader views of a single buffer.

    python tests/test_frames_view.py
"""

import gc
import importlib
import importlib.util
import sys
import tracemalloc
import unittest
from pathlib import Path

import comfy_stub
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

_support = importlib.import_module("ysc_flowhmr.nodes._support")
perception = importlib.import_module("ysc_flowhmr.nodes.perception")
visualize = importlib.import_module("ysc_flowhmr.nodes.visualize")


def per_frame(image):
    """The loop frames_view replaced: one clamp, one `.cpu()`, one copy per frame."""
    frames = []
    for index in range(image.shape[0]):
        frame = (image[index].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        frames.append(np.ascontiguousarray(frame))
    return frames


class Conversions(unittest.TestCase):

    def setUp(self):
        _support._FRAMES.entries.clear()
        _support._FRAMES.conversions = 0
        _support._FRAMES.hits = 0

    def tearDown(self):
        _support._FRAMES.entries.clear()

    def test_bytes_match_the_per_frame_loop(self):
        for shape in ((4, 6, 8, 3), (1, 12, 9, 3), (7, 5, 5, 3)):
            image = torch.rand(*shape)
            image[::3] = image[::3] * 3.0 - 1.0   # outside 0..1: the clamp has to work
            expected, actual = per_frame(image), _support.frames_view(image)
            self.assertEqual(len(actual), shape[0])
            for want, got in zip(expected, actual):
                self.assertEqual(got.dtype, np.uint8)
                self.assertEqual(got.shape, shape[1:])
                self.assertEqual(got.tobytes(), want.tobytes())

    def test_two_reads_of_one_tensor_share_the_buffer(self):
        image = torch.rand(5, 8, 6, 3)
        first = _support.frames_view(image)
        second = _support.frames_view(image)
        self.assertEqual(_support._FRAMES.conversions, 1)
        self.assertEqual(_support._FRAMES.hits, 1)
        self.assertIs(second[2], first[2])
        self.assertEqual(len({id(frame.base) for frame in second}), 1)
        self.assertEqual(sum(frame.nbytes for frame in second), 5 * 8 * 6 * 3)

    def test_a_different_tensor_does_not_share(self):
        first = _support.frames_view(torch.rand(3, 4, 4, 3))
        second = _support.frames_view(torch.rand(3, 4, 4, 3))
        self.assertEqual(_support._FRAMES.conversions, 2)
        self.assertIsNot(first[0].base, second[0].base)

    def test_slices_match_the_reference(self):
        image = torch.rand(11, 6, 7, 3)
        expected = per_frame(image)
        for start, stop in ((0, 1), (2, 5), (None, None), (3, None), (None, 4), (5, 99), (7, 7)):
            sliced = _support.frames_view(image, start, stop)
            reference = expected[slice(start, stop)]
            self.assertEqual(len(sliced), len(reference), (start, stop))
            for got, want in zip(sliced, reference):
                self.assertEqual(got.tobytes(), want.tobytes(), (start, stop))

    def test_a_slice_is_a_view_of_the_same_clip(self):
        image = torch.rand(6, 4, 5, 3)
        full = _support.frames_view(image)
        part = _support.frames_view(image, 2, 4)
        self.assertIs(part[0], full[2])
        self.assertIs(part[1], full[3])

    def test_an_edited_tensor_converts_again(self):
        image = torch.rand(2, 4, 4, 3)
        before = _support.frames_view(image)[0].copy()
        image[0] = 0.0
        after = _support.frames_view(image)[0]
        self.assertEqual(_support._FRAMES.conversions, 2)
        self.assertNotEqual(after.tobytes(), before.tobytes())
        self.assertEqual(int(after.sum()), 0)

    def test_frames_are_read_only(self):
        frame = _support.frames_view(torch.rand(1, 4, 4, 3))[0]
        with self.assertRaises(ValueError):
            frame[0, 0, 0] = 1

    def test_two_clips_at_most(self):
        images = [torch.rand(2, 4, 4, 3) for _ in range(3)]
        for image in images:
            _support.frames_view(image)
        self.assertEqual(len(_support._FRAMES.entries), _support._FRAMES.kept)

    def test_seven_readers_convert_the_clip_once(self):
        """What P1 is worth: perception, segmentation and visualize read one clip."""
        image = torch.rand(16, 64, 48, 3)
        readers = [_support.frames_view(image) for _ in range(7)]
        self.assertEqual(_support._FRAMES.conversions, 1)
        self.assertEqual(_support._FRAMES.hits, 6)
        self.assertTrue(all(frames[0] is readers[0][0] for frames in readers))

    def test_a_clip_whose_tensor_is_gone_is_dropped(self):
        image = torch.rand(2, 4, 4, 3)
        frames = _support.frames_view(image)
        self.assertEqual(len(_support._FRAMES.entries), 1)
        del image
        gc.collect()
        _support.frames_view(torch.rand(2, 4, 4, 3))
        self.assertEqual(len(_support._FRAMES.entries), 1, "the dead clip is swept, not kept")
        self.assertEqual(frames[0].dtype, np.uint8, "the caller keeps the frames it asked for")


class LargeClip(unittest.TestCase):

    def setUp(self):
        _support._FRAMES.entries.clear()
        _support._FRAMES.conversions = 0
        _support._FRAMES.hits = 0

    def test_one_clip_one_buffer_64_frames(self):
        """One allocation and one buffer per clip, not one of each per frame.

        Peak bytes for a single conversion are a wash - the same clip in, the
        same bytes out, whichever loop fills them - so this case pins what did
        change: the frames live in one buffer, and the conversion adds nothing
        on the Python side.  A per-frame numpy copy (the thing that made the
        seven call sites expensive) would push tracemalloc to ~99 MB here and
        fail the first assertion instead of quietly costing a copy per frame.
        """
        image = torch.rand(64, 540, 960, 3)
        started = tracemalloc.is_tracing()
        if not started:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            frames = _support.frames_view(image)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            if not started:
                tracemalloc.stop()
        self.assertLess(peak, 2 ** 20, "the frames are one torch buffer, not Python objects")
        self.assertEqual(len(frames), 64)
        self.assertEqual(sum(frame.nbytes for frame in frames), 64 * 540 * 960 * 3)
        self.assertEqual(len({id(frame.base) for frame in frames}), 1)


class Nodes(unittest.TestCase):
    """The call sites, run both ways: the same tensor, the same return values."""

    def setUp(self):
        torch.manual_seed(7)
        self.image = torch.rand(9, 48, 64, 3)
        self.boxes = torch.tensor([[8.0, 6.0, 40.0, 44.0]] * 9)

    def _both_ways(self, call):
        shipped = _support.frames_view
        try:
            _support.frames_view = per_frame
            before = call()
        finally:
            _support.frames_view = shipped
            _support._FRAMES.entries.clear()
        return before, call()

    def test_the_static_check_reads_the_clip_the_same_way(self):
        before, after = self._both_ways(
            lambda: perception.FlowHMRStaticCameraCheck.execute(self.image).args)
        self.assertEqual(before, after)

    def test_the_box_drawing_reads_the_clip_the_same_way(self):
        before, after = self._both_ways(
            lambda: visualize.FlowHMRDrawBoxes.execute(self.image, self.boxes, 2).args)
        self.assertEqual(len(before), len(after))
        self.assertEqual(before[0].numpy().tobytes(), after[0].numpy().tobytes())


if __name__ == "__main__":
    unittest.main()
