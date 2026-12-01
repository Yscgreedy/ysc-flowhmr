"""One answer, one empty: a message quotes the cache drop that already happened.

vram.require() and vram.climb() drop the cache inside reserve() when the first
look was short, and the number they report is read straight after that drop.
Reading it through a second soft_empty_cache emptied the same allocator again just
to write a sentence, and nodes/_support.free_memory() did the same on every
release: comfy.model_management.soft_empty_cache already synchronises, empties and
collects the IPC blocks under ComfyUI, so the torch.cuda.empty_cache behind it was
the same work twice.

No card, no weights: vram.info and vram.soft_empty_cache are replaced here.

    python -m unittest tests.test_cache_drop_count
"""

import contextlib
import importlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]
GIB = 2 ** 30

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)
if "ysc_flowhmr.nodes" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr.nodes", ROOT / "nodes" / "__init__.py",
        submodule_search_locations=[str(ROOT / "nodes")])
    sys.modules["ysc_flowhmr.nodes"] = importlib.util.module_from_spec(spec)

support = importlib.import_module("ysc_flowhmr.nodes._support")
vram = importlib.import_module("ysc_flowhmr.flowhmr_core.vram")

ROOM = {"total": 8 * GIB, "torch_free": 6 * GIB, "torch": torch.__version__,
        "source": "comfy", "device": "cuda:0"}


def room(free, after_drop=None):
    """A vram.info() answering 'free', then 'after_drop' once the cache was emptied."""
    reads = {"n": 0}

    def read(device=None):
        reads["n"] += 1
        return {**ROOM, "free": free if reads["n"] == 1 or after_drop is None else after_drop}

    return read


class OneCacheDrop(unittest.TestCase):

    def setUp(self):
        self.drops = []
        self.info, self.empty = vram.info, vram.soft_empty_cache
        vram.soft_empty_cache = lambda: self.drops.append(1)

    def tearDown(self):
        vram.info, vram.soft_empty_cache = self.info, self.empty

    def test_free_memory_empties_the_cache_once(self):
        support.free_memory()
        self.assertEqual(len(self.drops), 1)

    def test_free_memory_leaves_the_torch_call_to_comfy(self):
        emptied = []
        empty_cache = torch.cuda.empty_cache
        torch.cuda.empty_cache = lambda *args, **kwargs: emptied.append(1)
        try:
            support.free_memory()
        finally:
            torch.cuda.empty_cache = empty_cache
        self.assertEqual(len(self.drops), 1)
        self.assertEqual(emptied, [], "comfy's soft_empty_cache already empties and collects")

    def test_a_refusal_does_not_empty_the_cache_a_second_time(self):
        vram.info = room(1 * GIB, after_drop=2 * GIB)
        with self.assertRaises(vram.Budget) as caught:
            vram.require(12 * GIB, "the FlowHMR checkpoint")
        self.assertEqual(len(self.drops), 1, "reserve() dropped it; the message must not")
        self.assertIn("2.00 GiB", str(caught.exception), "the message reads the post-drop number")

    def test_a_skipped_rung_empties_the_cache_once(self):
        vram.info = room(1 * GIB)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(vram.Budget):
                vram.climb("test", (8, 4), lambda level: level, measure=lambda level: 8 * GIB)
        self.assertEqual(len(self.drops), 2, "one per rung, not one per rung plus a message")


if __name__ == "__main__":
    unittest.main()
