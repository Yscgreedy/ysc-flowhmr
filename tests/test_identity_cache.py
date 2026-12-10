"""The cache key moves when the build does, and a miss says why.

A key over the inputs alone cannot tell two builds apart: patch the decode, re-run
the same clip, and the stale tokens come back as a hit.  These cases pin the other
half - the build is in the key, a miss names which of absent / identity-changed /
shape-mismatch happened, and a file the release before this one wrote still reads.
Fixtures and temporary folders only: no weights, no model, no GPU, and the node is
driven with 'sam3d' unwired so a miss asks for the model instead of loading it.

    python tests/test_identity_cache.py
"""

import importlib
import importlib.util
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]
RELEASE_CACHE = ROOT.parents[1] / "output" / "flowhmr_tokens"


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


PINNED = ("ysc_flowhmr", "ysc_flowhmr.nodes", "ysc_flowhmr.flowhmr_core")


def _import_pinned(*names):
    """Import 'names' with the package skeleton pinned, then put sys.modules back.

    discover imports every test file into one process, so a skeleton left behind
    here becomes the next module's package.
    """
    kept = {name: sys.modules.get(name) for name in PINNED + names}
    if "ysc_flowhmr" not in sys.modules:
        _register("ysc_flowhmr", ROOT)
        _register("ysc_flowhmr.nodes", ROOT / "nodes")
        _register("ysc_flowhmr.flowhmr_core", ROOT / "flowhmr_core")
    try:
        return tuple(importlib.import_module(name) for name in names)
    finally:
        for name, module in kept.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _bootstrap():
    """Import what the cases need, and resolve the plugin version while pinned.

    identity.digest() imports the parent package to read __version__, so it is
    called here: later the skeleton is gone and that import would run the node
    registry for real.
    """
    identity, tokens, perception = _import_pinned(
        "ysc_flowhmr.flowhmr_core.identity",
        "ysc_flowhmr.flowhmr_core.tokens",
        "ysc_flowhmr.nodes.perception")
    identity.digest()
    return identity, tokens, perception


comfy_stub.install(ROOT)
identity, tokens, perception = _bootstrap()

PROBE = "test.probe"
HEXES = set("0123456789abcdef")
# What the release before this one wrote: no schema_version, no key, no build.
LEGACY_KEYS = ("created", "fps", "frames", "hand_boxes", "source", "tokens")


def _frames(count=4, size=16):
    """A clip's frames in the layout image_to_frames hands the key: HWC uint8."""
    return [np.full((size, size, 3), index, dtype=np.uint8) for index in range(count)]


def _image(frames):
    """The same clip as a ComfyUI IMAGE, so a case and the node see one input."""
    return torch.from_numpy(np.stack(frames)).float() / 255.0


def _intrinsic():
    return np.array([[10.0, 0.0, 8.0], [0.0, 10.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _boxes(count):
    """Pixel boxes, above the 1.5 the node reads as normalised coordinates."""
    return np.array([[2.0, 2.0, 12.0, 14.0]] * count, dtype=np.float32)


def _camera(count):
    return np.repeat(_intrinsic()[None], count, axis=0)


def _names(count=4, *, hand_stride=1, salt=""):
    """The key of the default clip, the way the node asks for it: no checkpoint wired."""
    return tokens.keys(_frames(count), _boxes(count), _camera(count), "", hand_stride, salt)


def _tokens(frames=4):
    return torch.arange(frames * tokens.FEATURE_DIM, dtype=torch.float32).reshape(frames, tokens.FEATURE_DIM)


def _previous_release_file(path, frames=4):
    """Exactly what the release before this one wrote: six members, no provenance."""
    with open(path, "wb") as handle:
        np.savez(handle,
                 tokens=_tokens(frames).numpy(),
                 hand_boxes=np.zeros((frames, 2, 4), dtype=np.float32),
                 frames=np.int64(frames),
                 fps=np.float32(30.0),
                 source=np.array("sam3d"),
                 created=np.array("2026-11-23T16:39:09"))
    return Path(path)


class Register(unittest.TestCase):
    """identity: one tree, one digest, and it moves when the tree does."""

    def test_the_same_tree_hashes_the_same_twice(self):
        first, second = identity.digest(), identity.digest()
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)
        self.assertEqual(int(first, 16) >= 0, True)

    def test_a_registered_field_moves_it_and_leaves_it_alone_afterwards(self):
        before = identity.digest()
        identity.register(PROBE, lambda: b"probe")
        try:
            moved = identity.digest()
        finally:
            identity.unregister(PROBE)
        self.assertNotEqual(moved, before)
        self.assertEqual(identity.digest(), before, "unregistering has to put the tree back")

    def test_the_code_hash_notices_a_changed_byte(self):
        """The hashing tool on a temporary tree: an overwritten file is another build."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            module = root / "module.py"
            module.write_bytes(b"x = 1\n")
            with mock.patch.object(identity, "ROOT", root), \
                    mock.patch.object(identity, "CODE_FILES", ("module.py",)), \
                    mock.patch.object(identity, "CODE_PENDING", ()), \
                    mock.patch.object(identity, "CODE_DIRS", ()):
                first = identity.describe()["fields"]["code"]["sha256"]
                module.write_bytes(b"x = 2\n")
                second = identity.describe()["fields"]["code"]["sha256"]
                module.unlink()
                missing = identity.describe()["fields"]["code"]["sha256"]
                sizes = identity.describe()["files"]
        self.assertNotEqual(first, second, "an edited module must not hash the same")
        self.assertNotEqual(second, missing, "a deleted module is not the module")
        self.assertEqual(sizes, {"module.py": None})


class Key(unittest.TestCase):
    """tokens.keys(): the name carries the clip and the build."""

    def test_the_same_clip_keys_the_same_twice(self):
        self.assertEqual(_names(), _names())
        self.assertEqual(len(_names()["key"]), 32)

    def test_the_key_is_not_the_previous_release_name_for_the_clip(self):
        names = _names()
        self.assertNotEqual(names["key"], names["inputs"], "the build has to be in the key")
        self.assertTrue(set(names["inputs"]) <= HEXES)

    def test_an_edited_build_renames_the_file(self):
        before = _names()
        identity.register(PROBE, lambda: b"probe")
        try:
            after = _names()
        finally:
            identity.unregister(PROBE)
        self.assertEqual(before["inputs"], after["inputs"], "the clip did not change")
        self.assertNotEqual(before["identity"], after["identity"])
        self.assertNotEqual(before["key"], after["key"])
        self.assertNotEqual(f"{before['key']}.npz", f"{after['key']}.npz")

    def test_the_rest_of_the_fields_still_move_it(self):
        names = _names()
        other_box = tokens.keys(_frames(), _boxes(4) * 2, _camera(4), "", 1, "")
        self.assertNotEqual(names["key"], other_box["key"])
        self.assertNotEqual(names["key"], _names(hand_stride=2)["key"])
        self.assertNotEqual(names["key"], _names(salt="another graph")["key"])


class Files(unittest.TestCase):
    """save/read, the provenance a miss reads back, and the old layout."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_saved_file_records_the_key_and_reads_back_bit_for_bit(self):
        names = _names()
        path = self.root / f"{names['key']}.npz"
        tokens.save(path, _tokens(), torch.zeros(4, 2, 4), names=names)
        payload, info = tokens.read(path)
        self.assertEqual(info["frames"], 4)
        self.assertEqual(info["identity"], names["identity"])
        self.assertEqual(info["inputs"], names["inputs"])
        self.assertEqual(info["keys"], sorted(tokens.FIELDS))
        self.assertEqual(float((payload["tokens"] - _tokens()).abs().max()), 0.0)

    def test_a_file_from_the_previous_release_still_reads(self):
        names = _names()
        path = self.root / f"{names['inputs']}.npz"
        _previous_release_file(path)
        payload, info = tokens.read(path)
        self.assertEqual(info["frames"], 4)
        self.assertEqual(info["identity"], "", "the old file records no build to report")
        self.assertEqual(info["inputs"], "")
        self.assertEqual(payload["tokens"].shape, (4, tokens.FEATURE_DIM))
        self.assertEqual(float((payload["tokens"] - _tokens()).abs().max()), 0.0)

    def test_the_previous_release_file_is_not_a_hit_for_this_build(self):
        names = _names()
        _previous_release_file(self.root / f"{names['inputs']}.npz")
        self.assertFalse((self.root / f"{names['key']}.npz").is_file())
        self.assertEqual(tokens.why_miss(self.root, names), "identity-changed")

    def test_another_builds_file_is_found_by_the_clip_it_holds(self):
        names = _names()
        identity.register(PROBE, lambda: b"probe")
        try:
            other = _names()
            tokens.save(self.root / f"{other['key']}.npz", _tokens(), torch.zeros(4, 2, 4),
                        names=other)
        finally:
            identity.unregister(PROBE)
        self.assertEqual(tokens.why_miss(self.root, names), "identity-changed")

    def test_nothing_on_disk_is_an_absent_miss(self):
        self.assertEqual(tokens.why_miss(self.root, _names()), "absent")
        self.assertEqual(tokens.why_miss(self.root / "not-made-yet", _names()), "absent")

    def test_a_neighbour_that_cannot_be_read_does_not_break_the_miss(self):
        (self.root / "junk.npz").write_bytes(b"not an archive")
        self.assertEqual(tokens.why_miss(self.root, _names()), "absent")

    def test_a_half_written_file_is_not_read_as_a_clip(self):
        names = _names()
        (self.root / f"{names['key']}.part.npz").write_bytes(b"half")
        self.assertEqual(tokens.why_miss(self.root, names), "absent")


class NodeReport(unittest.TestCase):
    """SAM3DFeatureExtract's cache report: identity, key, hit, and why not."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.output = Path(self._tmp.name)
        self.cache = self.output / tokens.CACHE_DIR
        self.cache.mkdir()
        # The module global the node reads, not sys.modules["folder_paths"]: another
        # test file may have replaced the stub after this one imported the node.
        patcher = mock.patch.object(perception.folder_paths, "get_output_directory",
                                    return_value=str(self.output))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.frames = _frames()
        self.image = _image(self.frames)
        self.boxes = torch.from_numpy(_boxes(len(self.frames)))
        self.intrinsic = torch.from_numpy(_intrinsic())
        self.node = perception.SAM3DFeatureExtract

    def _extract(self):
        """read_only cache_mode: a hit returns, a miss fails without loading weights."""
        return self.node.execute(self.image, self.boxes, "model.ckpt", "auto", 1,
                                 cache_mode="read_only", intrinsics=self.intrinsic).args

    def _write(self, names, frames=4):
        tokens.save(self.cache / f"{names['key']}.npz",
                    torch.zeros(frames, tokens.FEATURE_DIM), torch.zeros(frames, 2, 4), names=names)

    def test_a_cold_clip_says_absent(self):
        with self.assertRaises(FileNotFoundError) as caught:
            self._extract()
        self.assertIn("hit:no | reason:absent", str(caught.exception))
        self.assertIn(f"identity {_names()['identity'][:12]}", str(caught.exception))

    def test_a_written_file_is_a_hit_and_the_report_says_which_build_and_key(self):
        names = _names()
        self._write(names)
        _, hand_boxes, report = self._extract()
        self.assertEqual(tuple(hand_boxes.shape), (4, 2, 4))
        lines = report.splitlines()
        self.assertTrue(lines[0].startswith("cache hit |"), lines[0])
        self.assertEqual(lines[1],
                         f"identity {names['identity'][:12]} | key {names['key'][:12]} | hit:yes | reason:-")

    def test_an_edited_build_is_a_miss_that_says_identity_changed(self):
        self._write(_names())
        identity.register(PROBE, lambda: b"probe")
        try:
            with self.assertRaises(FileNotFoundError) as caught:
                self._extract()
        finally:
            identity.unregister(PROBE)
        self.assertIn("hit:no | reason:identity-changed", str(caught.exception))

    def test_a_file_with_the_wrong_frame_count_says_shape_mismatch(self):
        self._write(_names(), frames=2)
        with self.assertRaises(ValueError) as caught:
            self._extract()
        self.assertIn(str(self.cache), str(caught.exception), "the node must look in this folder")
        self.assertIn("hit:no | reason:shape-mismatch", str(caught.exception))


class Coverage(unittest.TestCase):
    """What a build change has to reach: the modules that write a number or a time."""

    def test_the_cache_the_seams_and_the_timeline_are_covered(self):
        covered = set(identity.code_files())
        for name in ("flowhmr_core/tokens.py", "flowhmr_core/vram.py", "flowhmr_core/metrics.py",
                     "flowhmr_core/segment.py", "flowhmr_core/worker/runner.py",
                     "flowhmr_core/worker/protocol.py"):
            self.assertIn(name, covered)

    def test_a_pending_module_joins_when_it_lands(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "flowhmr_core").mkdir()
            with mock.patch.object(identity, "ROOT", root), \
                    mock.patch.object(identity, "CODE_FILES", ()), \
                    mock.patch.object(identity, "CODE_PENDING", ("flowhmr_core/seam.py",)), \
                    mock.patch.object(identity, "CODE_DIRS", ()):
                self.assertEqual(identity.code_files(), ())
                (root / "flowhmr_core" / "seam.py").write_bytes(b"x = 1\n")
                self.assertEqual(identity.code_files(), ("flowhmr_core/seam.py",))

    def test_one_covered_byte_moves_the_digest_and_putting_it_back_restores_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            module = root / "module.py"
            module.write_bytes(b"x = 1\n")
            with mock.patch.object(identity, "ROOT", root), \
                    mock.patch.object(identity, "CODE_FILES", ("module.py",)), \
                    mock.patch.object(identity, "CODE_PENDING", ()), \
                    mock.patch.object(identity, "CODE_DIRS", ()):
                first = identity.digest()
                module.write_bytes(b"x = 1  # one comment line\n")
                moved = identity.digest()
                module.write_bytes(b"x = 1\n")
                self.assertEqual(identity.digest(), first, "putting the line back restores the digest")
        self.assertNotEqual(moved, first)


class ReleaseFile(unittest.TestCase):
    """The layout the release before this one wrote: pinned here, not looked for.

    This case used to scan the cache folder the node writes to for a 32 hex name
    and assert the file had no identity.  That folder belongs to whoever ran the
    pipeline, so the case asserted on the machine: the first time this build wrote
    an entry of its own - a cache file that carries its build - the scan found it
    and discover and the gate's clean group went red with no code change.  The
    fixture is therefore written here, in a temporary folder, in the old six
    member layout; the real folder is read only by the second case, and only for
    the entries of that layout.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_the_previous_release_layout_reads_without_a_build(self):
        """Six members, no schema_version, no identity: what an old file reports."""
        path = _previous_release_file(self.root / f"{'0' * 32}.npz")
        payload, info = tokens.read(path)
        self.assertEqual(info["frames"], 4)
        self.assertEqual(info["frames"], payload["tokens"].shape[0])
        self.assertEqual(payload["tokens"].shape[-1], tokens.FEATURE_DIM)
        self.assertEqual(float((payload["tokens"] - _tokens()).abs().max()), 0.0)
        self.assertEqual(info["identity"], "", "the old file records no build to report")
        self.assertEqual(info["inputs"], "", "and no key it was written under")
        self.assertEqual(info["keys"], list(LEGACY_KEYS))

    def test_a_previous_release_file_this_machine_has_still_reads(self):
        """The optional half: an old entry that is really there, if one is.

        An entry carrying a build was written by this build, not by the previous
        release, so it is named on the console and skipped rather than asserted
        on - that is exactly the file that used to turn this case red.
        """
        old, newer = _previous_release_files()
        if not old:
            self.skipTest(f"no cache file of the previous release under {RELEASE_CACHE}"
                          + (f": {len(newer)} entry(s) there carry this build" if newer else ""))
        for path in old:
            with self.subTest(file=path.name):
                payload, info = tokens.read(path)
                with np.load(path, allow_pickle=False) as archive:
                    stored = torch.from_numpy(np.ascontiguousarray(archive["tokens"], dtype=np.float32))
                self.assertEqual(info["frames"], payload["tokens"].shape[0])
                self.assertEqual(payload["tokens"].shape[-1], tokens.FEATURE_DIM)
                self.assertEqual(float((payload["tokens"] - stored).abs().max()), 0.0)
                self.assertEqual(info["identity"], "", "the old file records no build")
                self.assertEqual(info["keys"], list(LEGACY_KEYS))


def _previous_release_files(root=None):
    """The entries of the real cache folder, split by whether they carry a build.

    An entry is a name of 32 hex characters and nothing else; the user-named
    copies in the same folder are not entries of the cache and are left out.  A
    file with 'identity' in it was written by this build - its layout is not the
    previous release's, so it is reported instead of checked.
    """
    root = RELEASE_CACHE if root is None else Path(root)
    if not root.is_dir():
        return [], []
    old, newer = [], []
    for path in sorted(Path(root).glob("*.npz")):
        if len(path.stem) != 32 or not set(path.stem) <= HEXES:
            continue
        try:
            with np.load(path, allow_pickle=False) as archive:
                carries_build = "identity" in archive.files
        except (OSError, ValueError, zipfile.BadZipFile):
            continue  # a neighbour that cannot be read is not an entry either
        if carries_build:
            newer.append(path)
            print(f"cache {path.name}: written by this build, not by the previous release - skipped")
        else:
            old.append(path)
    return old, newer


if __name__ == "__main__":
    unittest.main()
