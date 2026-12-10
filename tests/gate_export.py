"""The E3 export gate: one truth source, and views that add nothing to it.

    python tests/gate_export.py
    python -m unittest discover -s tests -p "gate_export.py"

Three promises are pinned here.

The round trip: `read_npz(save_npz(x))` gives x back bit for bit, including the raw
6D rotation.  `rot6d` is the truth (D-09); `poses` is the compatibility view the
desktop app reads, and a file that only has it comes back through one
re-orthonormalisation per joint - the test says so instead of pretending the two
paths agree.

The frame: the file is written in the desktop app's convention - the root turned
180 degrees about Y, and the translation and the root path rotated with it - so
`poses`, `trans`, `rot6d`, `pelvis_world` and `smooth_root_pos` describe one
pose in one frame, and the reader takes the yaw off again.  A file that says the
root twice, 180 degrees apart, is the bug this pins shut.

The views: a GLB, CSV or JSON rebuilt from the npz alone is byte-identical to the
one exported from the motion when it is rebuilt on the device that export ran on,
so no derived view carries information the parameters do not have.  A rebuild on
another device lands a ulp away - the shape blend rounds differently there - and
that case is pinned as 2 ulp, the same fact the contract records.

The container: the glTF rules the export group already checks, plus the same
validator run against two deliberately broken files - a scalar accessor min/max
and a signed JOINTS_0 - so a broken check is caught instead of trusted.  The
validators come from `tests/gate.py`: this file supplies the cases, not a second
opinion about what glTF means.

The Blender case imports the GLB and asks for the rig back: one armature, 52
bones, one root, 52 vertex groups, one armature modifier.  It skips, saying what
it needs, when Blender is not at the path below.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import comfy_stub
import gate

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(os.environ["FLOWHMR_BLENDER"]) if os.environ.get("FLOWHMR_BLENDER") \
    else Path(shutil.which("blender") or "")
NO_BLENDER = f"no Blender at {BLENDER}" if BLENDER.name \
    else "no Blender: set FLOWHMR_BLENDER to the executable"
BODY_FILES = ("flowhmr_body/smplh/neutral/model.npz", "flowhmr_body/smplh/SMPLH_NEUTRAL.npz")
NO_BODY = "neutral SMPL-H model not found: set FLOWHMR_MODELS_ROOT to the models folder"


def _register(name, directory):
    """Put a package in sys.modules without running its __init__ (the node registry)."""
    if name in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(name, directory / "__init__.py",
                                                  submodule_search_locations=[str(directory)])
    sys.modules[name] = importlib.util.module_from_spec(spec)


comfy_stub.install(ROOT)
_register("ysc_flowhmr", ROOT)
_register("ysc_flowhmr.nodes", ROOT / "nodes")

export = importlib.import_module("ysc_flowhmr.flowhmr_core.export")
geometry = importlib.import_module("ysc_flowhmr.flowhmr_core.geometry")
smpl = importlib.import_module("ysc_flowhmr.flowhmr_core.smpl")
version = importlib.import_module("ysc_flowhmr.version")
exporting = importlib.import_module("ysc_flowhmr.nodes.exporting")


def _body_file():
    root = gate._models_root()
    if root is None:
        return None
    for relative in BODY_FILES:
        path = root / relative
        if path.is_file():
            return path
    return None


BODY_FILE = _body_file()
BODY = None if BODY_FILE is None else smpl.load_body(BODY_FILE)


def _motion(frames=12, fps=30.0, spans=None):
    """A deterministic clip.  Its rot6d is a raw 6D on purpose: not a rotation."""
    grid = np.arange(frames * smpl.NUM_JOINTS * 6, dtype=np.float32).reshape(1, frames, smpl.NUM_JOINTS, 6)
    rot6d = torch.from_numpy(np.sin(grid * 0.11).astype(np.float32) * 0.6)
    rot6d[..., 0] += 0.8
    rot6d[..., 3] += 0.8
    trans = torch.from_numpy(np.arange(frames * 3, dtype=np.float32).reshape(1, frames, 3) * 0.01 - 0.2)
    shapes = torch.from_numpy(np.arange(16, dtype=np.float32).reshape(1, 1, 16) * 0.01)
    return {
        "rot6d": rot6d,
        "shapes": shapes,
        "trans": trans,
        "fps": fps,
        "body_reference": "neutral",
        "foot_contacts": torch.full((1, frames, 4), 0.25),
        "ground": torch.full((1, frames), -0.03),
        "take_id": 3,
        "segment_index": 1,
        "segment_bounds": spans if spans is not None else [[0, frames // 2], [frames // 2, frames]],
    }


def _framed_motion(frames=6):
    """The same clip with the root path, which the writer also turns into the file's frame."""
    motion = _motion(frames=frames)
    motion["pelvis_world"] = motion["trans"] * 2.0
    motion["smooth_root_pos"] = motion["trans"] * 3.0
    return motion


def _on(motion, device):
    """The same motion with every tensor on `device`."""
    return {key: value.to(device) if torch.is_tensor(value) else value
            for key, value in motion.items()}


def _archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


class NpzRoundTrip(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "motion.npz"
        self.motion = _motion()

    def _rewrite(self, name, change):
        payload = _archive(self.path)
        change(payload)
        path = Path(self.folder.name) / name
        np.savez(path, **payload)
        return path

    def test_read_write_gives_back_every_value_bit_for_bit(self):
        export.save_npz(self.motion, BODY, self.path, 30.0)
        back, info = export.read_npz(self.path)
        for key in ("rot6d", "shapes", "trans", "foot_contacts", "ground"):
            with self.subTest(key=key):
                self.assertEqual(back[key].dtype, self.motion[key].dtype)
                self.assertTrue(np.array_equal(back[key].numpy(), self.motion[key].numpy()))
        self.assertEqual(back["fps"], 30.0)
        self.assertEqual(back["body_reference"], "neutral")
        self.assertEqual(back["take_id"], 3)
        self.assertEqual(back["segment_index"], 1)
        self.assertEqual(back["segment_bounds"], [[0, 6], [6, 12]])
        self.assertEqual(info["truth"], "rot6d")

    def test_the_file_holds_one_frame_for_the_rotation_and_the_root_path(self):
        """The root, the pose and the root path are turned together, and the reader turns them back."""
        motion = _framed_motion()
        export.save_npz(motion, BODY, self.path, 30.0)
        payload = _archive(self.path)
        yaw = torch.as_tensor(export.YAW_180)

        # poses is the axis-angle view of the rotations rot6d carries: one pose,
        # written twice, not the model's pose beside the file's.
        matrices = geometry.rot6d_to_rotation_matrix(torch.as_tensor(payload["rot6d"]))
        from_poses = geometry.angle_axis_to_rotation_matrix(
            torch.as_tensor(payload["poses"]).reshape(-1, 3)).reshape(matrices.shape)
        self.assertTrue(torch.allclose(from_poses, matrices, atol=1e-5),
                        "the file's poses and its rot6d are 180 degrees apart")
        self.assertTrue(np.array_equal(payload["Rh"], payload["poses"][:, 0, :]))

        # The root is the model's root yawed, and only the root: a child joint is
        # body relative and stays where the network put it.
        model = geometry.rot6d_to_rotation_matrix(motion["rot6d"][0])
        self.assertTrue(torch.allclose(matrices[:, 0], (export._yaw_matrix(
            matrices.device, matrices.dtype) @ model[:, 0]), atol=1e-6))
        self.assertTrue(torch.equal(matrices[:, 1:], model[:, 1:]))
        self.assertTrue(np.array_equal(payload["rot6d"][:, 1:, :], motion["rot6d"][0][:, 1:, :].numpy()))

        # Every position the writer puts in the file takes the same yaw.
        for key in ("trans", "pelvis_world", "smooth_root_pos"):
            with self.subTest(key=key):
                self.assertTrue(np.array_equal(payload[key], (motion[key][0] * yaw).numpy()),
                                f"{key} is in another frame than the root")

        # One round trip restores the frame, bit for bit, for both channels it reads back.
        back, info = export.read_npz(self.path)
        self.assertEqual(info["schema_version"], export.SCHEMA_VERSION)
        self.assertEqual(info["truth"], "rot6d")
        for key in ("rot6d", "trans"):
            with self.subTest(key=key):
                self.assertTrue(np.array_equal(back[key].numpy(), motion[key].numpy()),
                                f"{key} did not come back out of the export frame")

    def test_the_declared_fields_are_the_keys_the_writer_wrote(self):
        export.save_npz(self.motion, BODY, self.path, 30.0)
        self.assertEqual(tuple(_archive(self.path)), export.npz_fields(self.motion))

    def test_the_file_names_the_layout_and_the_build(self):
        export.save_npz(self.motion, BODY, self.path, 30.0)
        payload = _archive(self.path)
        self.assertEqual(int(payload["schema_version"]), export.SCHEMA_VERSION)
        self.assertEqual(str(payload["producer_version"]), version.__version__)
        _, info = export.read_npz(self.path)
        self.assertEqual(info["schema_version"], export.SCHEMA_VERSION)
        self.assertEqual(info["producer_version"], version.__version__)

    def test_poses_is_a_view_and_never_the_source_of_the_rotations(self):
        export.save_npz(self.motion, BODY, self.path, 30.0)
        blanked = self._rewrite("blanked_poses.npz", lambda payload: (
            payload.update(poses=np.zeros_like(payload["poses"]), Rh=np.zeros_like(payload["Rh"]))))
        back, info = export.read_npz(blanked)
        self.assertEqual(info["truth"], "rot6d")
        self.assertTrue(np.array_equal(back["rot6d"].numpy(), self.motion["rot6d"].numpy()),
                        "poses must not feed the raw rotation when rot6d is present")
        payload = _archive(self.path)
        payload.pop("rot6d")
        only_poses = Path(self.folder.name) / "only_poses.npz"
        np.savez(only_poses, **payload)
        derived, info = export.read_npz(only_poses)
        self.assertEqual(info["truth"], "poses")
        self.assertFalse(np.array_equal(derived["rot6d"].numpy(), self.motion["rot6d"].numpy()),
                         "poses alone cannot reproduce the raw 6D: that is why rot6d is the truth")

    def test_a_file_written_before_the_schema_still_reads(self):
        """No stamp means the desktop app's file, and its rot6d is this build's own.

        The desktop app never wrote rot6d, so one in an unstamped file came from a
        build that put it in the file's frame - still undone on the way in.
        """
        export.save_npz(self.motion, BODY, self.path, 30.0)
        legacy = self._rewrite("pre_e3.npz", lambda payload: (
            payload.pop("schema_version"), payload.pop("producer_version")))
        back, info = export.read_npz(legacy)
        self.assertIsNone(info["schema_version"])
        self.assertIsNone(info["producer_version"])
        self.assertEqual(info["truth"], "rot6d")
        self.assertTrue(np.array_equal(back["rot6d"].numpy(), self.motion["rot6d"].numpy()))

    def test_a_layout_1_file_reads_in_the_frame_it_was_written_in(self):
        """Layout 1 kept rot6d in the model frame while poses and trans were yawed.

        The reader leaves such a root alone: a clip written by the release before
        this one still comes back bit for bit, which is the one thing a layout
        change has to keep.
        """
        motion = _framed_motion()
        export.save_npz(motion, BODY, self.path, 30.0)
        payload = _archive(self.path)
        payload["rot6d"] = export._yaw_rot6d(torch.as_tensor(payload["rot6d"])).numpy()
        payload["schema_version"] = np.int64(1)
        older = Path(self.folder.name) / "layout_1.npz"
        np.savez(older, **payload)
        back, info = export.read_npz(older)
        self.assertEqual(info["schema_version"], 1)
        for key in ("rot6d", "trans"):
            with self.subTest(key=key):
                self.assertTrue(np.array_equal(back[key].numpy(), motion[key].numpy()))

    def test_a_file_from_another_tool_reads_through_poses(self):
        export.save_npz(self.motion, BODY, self.path, 30.0)
        payload = _archive(self.path)
        external = Path(self.folder.name) / "external.npz"
        np.savez(external, poses=payload["poses"], betas=payload["betas"], trans=payload["trans"])
        back, info = export.read_npz(external)
        self.assertEqual(info["truth"], "poses")
        self.assertEqual(info["frames"], 12)
        self.assertEqual(back["rot6d"].shape, self.motion["rot6d"].shape)

    def test_a_layout_this_build_does_not_know_is_refused(self):
        export.save_npz(self.motion, BODY, self.path, 30.0)
        future = self._rewrite("future.npz", lambda payload: payload.update(
            schema_version=np.int64(export.SCHEMA_VERSION + 1)))
        with self.assertRaises(ValueError) as caught:
            export.read_npz(future)
        self.assertIn(str(export.SCHEMA_VERSION + 1), str(caught.exception))


@unittest.skipIf(BODY is None, NO_BODY)
class DerivedViewTest(unittest.TestCase):
    """GLB / CSV / JSON are rebuilt from the npz alone: no view owns a number."""

    def test_every_view_matches_the_one_exported_from_the_motion(self):
        motion = _motion(frames=10)
        # Byte identity is a same-device promise: save_glb blends the shape on
        # the body's device, so the rebuild belongs where the export ran.
        device = motion["rot6d"].device
        body = BODY.to(device)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            direct = {
                "GLB": export.save_glb(motion, body, folder / "direct.glb", 30.0),
                "CSV": export.save_joints_csv(motion, body, folder / "direct.csv"),
                "JSON": export.save_json(motion, body, folder / "direct.json", 30.0),
            }
            npz = export.save_npz(motion, body, folder / "motion.npz", 30.0)
            back = _on(export.read_npz(npz)[0], device)
            rebuilt = {
                "GLB": export.save_glb(back, body, folder / "rebuilt.glb", back["fps"]),
                "CSV": export.save_joints_csv(back, body, folder / "rebuilt.csv"),
                "JSON": export.save_json(back, body, folder / "rebuilt.json", back["fps"]),
            }
            for kind, path in direct.items():
                with self.subTest(view=kind):
                    self.assertEqual(Path(path).read_bytes(), Path(rebuilt[kind]).read_bytes(),
                                     f"{kind} rebuilt from the npz differs from the direct export")


def _float_view(path):
    """Every float32 value in a GLB, in the order the file stores them."""
    gltf, binary = gate._glb_chunks(Path(path).read_bytes())
    chunks = [gate._accessor(gltf, binary, index).astype(np.float32).ravel()
              for index, accessor in enumerate(gltf["accessors"])
              if accessor["componentType"] == 5126]
    return np.concatenate(chunks)


def _ulp(values):
    """One float32 step at the largest magnitude in the buffer: 1.19e-7 near 1.0."""
    return float(np.spacing(np.float32(np.abs(values).max())))


@unittest.skipIf(BODY is None, NO_BODY)
@unittest.skipUnless(torch.cuda.is_available(),
                     "no CUDA device here: a decode writes its npz on one")
class CrossDeviceRebuildTest(unittest.TestCase):
    """A rebuild on the other device: 2 ulp, and that is a record, not a wider gate.

    The npz carries parameters, not the floats of one machine.  `read_npz` hands
    back cpu tensors and `save_glb` blends the shape vector on the body's device,
    so a consumer on cpu rebuilding a cuda export runs a different sequence of
    roundings: 3381 of 119434 floats on the G2 clip, max |d| 1.19e-7, 3404 binary
    bytes (docs/contracts/motion_schema.md, "When a rebuilt view is bit for bit").

    This case records that difference.  It is not the same-device promise made
    looser - `DerivedViewTest` still asks for the bytes - and 2 ulp of the largest
    magnitude in the file is the rounding of one float32 add, not room to drift.
    A value that is a cancellation (a 1e-5 child offset, a quaternion component
    near zero) sits many representable steps away while inside that same step of
    the numbers it was subtracted from, which is why the bound is measured
    against the file's largest magnitude rather than each value's own.
    """

    def test_a_cpu_rebuild_of_a_cuda_export_agrees_to_two_ulp(self):
        motion = _on(_motion(frames=6), "cuda")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            cuda = BODY.to("cuda")
            direct = export.save_glb(motion, cuda, folder / "cuda.glb", 30.0)
            npz = export.save_npz(motion, cuda, folder / "motion.npz", 30.0)
            # No move here on purpose: this is the cpu consumer, the one the
            # contract says is 2 ulp away rather than bit for bit.
            rebuilt = export.save_glb(export.read_npz(npz)[0], BODY, folder / "cpu.glb", 30.0)
            direct_values, rebuilt_values = _float_view(direct), _float_view(rebuilt)
        self.assertEqual(direct_values.shape, rebuilt_values.shape,
                         "the rebuild changed how many floats the file carries")
        difference = np.abs(direct_values.astype(np.float64) - rebuilt_values.astype(np.float64))
        moved, ceiling = int((difference > 0).sum()), 2.0 * _ulp(direct_values)
        self.assertLessEqual(float(difference.max()), ceiling,
                             f"{moved}/{difference.size} floats moved, max |d| "
                             f"{float(difference.max()):.3e} is past 2 ulp ({ceiling:.3e})")
        self.assertGreater(moved, 0,
                           "nothing moved: this is no longer a cross-device rebuild, "
                           "check that the export still ran on cuda")


@unittest.skipIf(BODY is None, NO_BODY)
class GlbSpecTest(unittest.TestCase):
    """The export group's own glTF checks, on a good file and on two broken ones."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        try:
            cls.probe = Path(gate._probe_glb(cls.folder.name))
        except gate.Skip as reason:
            raise unittest.SkipTest(str(reason)) from reason

    def _violations_for(self, name, change):
        gltf, binary = gate._glb_chunks(self.probe.read_bytes())
        change(gltf)
        path = Path(self.folder.name) / name
        export._write_glb(gltf, binary, path)
        return gate._glb_violations(path)

    def test_the_probe_glb_passes_the_export_checks(self):
        self.assertEqual(gate._glb_violations(self.probe), [])

    def test_a_scalar_accessor_min_max_is_caught(self):
        def scalar(gltf):
            attributes = gltf["meshes"][0]["primitives"][0]["attributes"]
            accessor = gltf["accessors"][attributes["POSITION"]]
            accessor["min"], accessor["max"] = accessor["min"][0], accessor["max"][0]
        broken = self._violations_for("scalar_minmax.glb", scalar)
        self.assertTrue(any("POSITION min" in line for line in broken), broken)
        self.assertTrue(any("POSITION max" in line for line in broken), broken)

    def test_a_signed_joints_accessor_is_caught(self):
        def signed(gltf):
            attributes = gltf["meshes"][0]["primitives"][0]["attributes"]
            gltf["accessors"][attributes["JOINTS_0"]]["componentType"] = 5122
        broken = self._violations_for("signed_joints.glb", signed)
        self.assertTrue(any("JOINTS_0" in line for line in broken), broken)


@unittest.skipIf(BODY is None, NO_BODY)
class ExportReportTest(unittest.TestCase):
    """The Export node says which schema, which truth and which fields it wrote."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_the_export_report_names_schema_producer_truth_and_fields(self):
        motion = _motion(frames=8)
        path, report = exporting.FlowHMRExport.execute(
            motion, BODY, "npz", str(Path(self.folder.name) / "motion.npz"), 0).args
        self.assertTrue(Path(path).is_file(), report)
        self.assertIn(f"schema {export.SCHEMA_VERSION}", report)
        self.assertIn(f"producer {version.__version__}", report)
        self.assertIn("truth rot6d", report)
        for field in export.npz_fields(motion):
            self.assertIn(field, report)

    def test_three_spans_print_as_three_intervals(self):
        motion = _motion(frames=48, spans=[[0, 16], [16, 32], [32, 48]])
        _, report = exporting.FlowHMRExport.execute(
            motion, BODY, "npz", str(Path(self.folder.name) / "takes.npz"), 0).args
        self.assertIn("spans [0,16) [16,32) [32,48)", report)

    def test_the_load_report_names_which_side_of_the_schema_the_file_is_on(self):
        motion = _motion(frames=8)
        npz = export.save_npz(motion, BODY, Path(self.folder.name) / "motion.npz", 30.0)
        _, report = exporting.FlowHMRLoadMotionNPZ.execute(npz).args
        self.assertIn(f"schema {export.SCHEMA_VERSION}", report)
        self.assertIn("truth rot6d", report)
        payload = _archive(npz)
        payload.pop("schema_version")
        payload.pop("producer_version")
        legacy = Path(self.folder.name) / "pre_e3.npz"
        np.savez(legacy, **payload)
        _, legacy_report = exporting.FlowHMRLoadMotionNPZ.execute(str(legacy)).args
        self.assertIn("schema none", legacy_report)


BLENDER_SCRIPT = '''\
import json
import sys
from pathlib import Path

import bpy

arguments = sys.argv[sys.argv.index("--") + 1:]
glb, out = Path(arguments[0]), Path(arguments[1])
for existing in list(bpy.data.objects):
    bpy.data.objects.remove(existing, do_unlink=True)
bpy.ops.import_scene.gltf(filepath=str(glb))
armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
# The glTF importer adds an icosphere as the bone display shape; the mesh this
# file is about is the one the armature modifier binds.
skinned = [obj for obj in meshes if any(modifier.type == "ARMATURE" for modifier in obj.modifiers)]
armature = armatures[0] if armatures else None
mesh = skinned[0] if skinned else None
facts = {
    "armatures": len(armatures),
    "skinned_meshes": len(skinned),
    "bones": len(armature.data.bones) if armature else 0,
    "roots": sum(1 for bone in armature.data.bones if bone.parent is None) if armature else 0,
    "vertex_groups": len(mesh.vertex_groups) if mesh else 0,
    "armature_modifiers": sum(1 for modifier in mesh.modifiers if modifier.type == "ARMATURE") if mesh else 0,
}
out.write_text(json.dumps(facts))
'''


@unittest.skipIf(BODY is None, NO_BODY)
@unittest.skipUnless(BLENDER.is_file(), NO_BLENDER)
class BlenderRigTest(unittest.TestCase):
    """The GLB has to import as a rig, not as loose empties and a static mesh."""

    def test_the_glb_imports_as_one_rig_with_52_bones(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            glb = Path(export.save_glb(_motion(frames=6), BODY, folder / "rig.glb", 30.0))
            script = folder / "probe.py"
            script.write_text(BLENDER_SCRIPT, encoding="utf-8")
            out = folder / "rig.json"
            result = subprocess.run(
                [str(BLENDER), "-b", "--factory-startup", "--python", str(script),
                 "--", str(glb), str(out)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-2000:])
            facts = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(facts["armatures"], 1)
        self.assertEqual(facts["skinned_meshes"], 1)
        self.assertEqual(facts["bones"], smpl.NUM_JOINTS)
        self.assertEqual(facts["roots"], 1)
        self.assertEqual(facts["vertex_groups"], smpl.NUM_JOINTS)
        self.assertEqual(facts["armature_modifiers"], 1)


if __name__ == "__main__":
    unittest.main()
