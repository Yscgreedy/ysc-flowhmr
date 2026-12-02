"""Motion writers: SMPL-H NPZ, joints JSON/CSV, and a skeleton GLB, plus the
NPZ reader that makes the export a round trip.

The upstream desktop app negotiates FBX, VMD and VRMA through the Autodesk and
MMD runtimes.  Inside ComfyUI the useful interchange formats are the raw SMPL-H
parameters (NPZ), plain joint data (JSON/CSV), and a self-contained animated GLB
that any glTF viewer can open.
"""

import importlib.util
import json
import struct
import weakref
from pathlib import Path

import numpy as np

import torch

from .geometry import (angle_axis_to_rotation_matrix, rotation_matrix_to_angle_axis,
                       rotation_matrix_to_rot6d, rot6d_to_rotation_matrix)
from .motionops import TRANS_HINT, require_keys
from .rig_names import PROFILES, bone_names
from .smpl import JOINT_NAMES


def _producer_version():
    """The pack's __version__, read from version.py by path.

    export.py is imported as ysc_flowhmr.flowhmr_core.export by the node layer and
    as flowhmr_core.export where the plugin root is on sys.path (worker_boot.py
    does that for the child process), so a parent-package import would resolve in
    only one of the two.
    """
    path = Path(__file__).resolve().parents[1] / "version.py"
    spec = importlib.util.spec_from_file_location("_flowhmr_version", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.__version__


PRODUCER_VERSION = _producer_version()

# The npz layout this build writes.  A file without the key is the layout the
# desktop app and this pack wrote before the schema was declared; it still
# reads.  A different number is refused rather than guessed at: a reader that
# does not know what changed would hand back a motion that measures wrong.
#
# Layout 1 wrote poses and trans in the export frame below but left rot6d in the
# model frame, so a reader that took the truth source got the root 180 degrees
# from the view beside it.  Layout 2 has one frame: every key is in it, and the
# root yaw comes off again on the way back.
SCHEMA_VERSION = 2
LAYOUTS = (1, SCHEMA_VERSION)

# Every key save_npz writes, and the channels it writes only when the motion
# carries them.  The export report prints this list and the gate compares it
# with the archive it just wrote, so the declaration cannot drift from the file.
NPZ_FIELDS = ("poses", "betas", "trans", "Rh", "mocap_framerate", "num_frames",
              "gender", "body_reference", "fps", "joint_names", "rot6d",
              "schema_version", "producer_version")
NPZ_OPTIONAL_FIELDS = ("foot_contacts", "local_joints_positions", "smooth_root_pos",
                       "pelvis_world", "ground", "take_id", "segment_index", "segment_bounds")

# FlowHMR predicts in a left-handed frame (+X left, +Y up, +Z forward).  Every
# exporter turns the result 180 degrees about Y, which is what the desktop app
# does before writing npz/FBX, so files stay interchangeable with it.  The npz
# keeps that frame for every key it holds - the root rotation, the translation and
# the root path - and read_npz turns all three back, so the file is a view of the
# motion and not a second one beside it.
YAW_180 = np.asarray([-1.0, 1.0, -1.0], dtype=np.float32)

# Top-4 skinning influences depend only on body.lbs_weights, which is static per
# loaded SMPL-H body instance.
_SKIN_CACHE = weakref.WeakKeyDictionary()


def _yaw_matrix(device, dtype):
    return torch.diag(torch.tensor([-1.0, 1.0, -1.0], device=device, dtype=dtype))


def _export_rotation(matrices):
    """Turn the root 180 degrees about Y for the SMPL parameter files.

    This is the desktop app's convention: the root rotation composes with the
    yaw and the translation is rotated, so the npz it writes matches theirs.
    """
    yaw = _yaw_matrix(matrices.device, matrices.dtype)
    root = yaw @ matrices[:, 0]
    return torch.cat([root[:, None], matrices[:, 1:]], dim=1)


def _yaw_rot6d(rot6d):
    """The yaw on a root rotation, in 6D, without leaving the raw vector.

    The 6D form holds the first two columns of the matrix, zipped the way
    `rot6d_to_rotation_matrix` reads them, and (Y R)[:, j] is Y on column j: the two
    columns are turned in place, so the number never goes through an
    orthonormalisation.  Y is its own inverse, so this is also the way back.
    """
    yaw = _yaw_matrix(rot6d.device, rot6d.dtype)
    root = (yaw @ rot6d[..., 0, :].reshape(-1, 3, 2)).reshape(*rot6d.shape[:-2], 6)
    return torch.cat([root.unsqueeze(-2), rot6d[..., 1:, :]], dim=-2)


def _conjugate(matrices):
    """Same yaw applied to every joint, as a change of basis: Y R Y^T.

    The skinned GLB needs this instead of the composition above: the mesh and
    the rest skeleton are rotated too, so a conjugated rotation keeps
    Y * (LBS result) exactly equal to the LBS of the rotated mesh.
    """
    yaw = _yaw_matrix(matrices.device, matrices.dtype)
    return yaw @ matrices @ yaw.transpose(-1, -2)


def _root_track(motion):
    """The root translation: 'trans' when a pass wrote one, else the decoded pelvis."""
    trans = motion.get("trans")
    if trans is not None:
        return trans
    return require_keys(motion, ("pelvis_world",), hint=TRANS_HINT)["pelvis_world"]


def smplh_params(motion, body, index=0):
    """Extract one motion from the batch as SMPL-H parameters in metres/radians."""
    rot6d = motion["rot6d"][index]
    shapes = motion["shapes"]
    shapes = (shapes[0] if shapes.shape[0] == 1 else shapes[index])
    trans = _root_track(motion)[index]
    if trans.shape[0] == 1:
        trans = trans.expand(rot6d.shape[0], -1)
    matrices = _export_rotation(rot6d_to_rotation_matrix(rot6d))
    # Through the quaternion: at a half turn sin(theta) is zero and R - R^T has no
    # antisymmetric part left, so a Rodrigues formula has no axis to read there.
    poses = rotation_matrix_to_angle_axis(matrices.reshape(-1, 3, 3)).reshape(matrices.shape[0], -1, 3)
    return {
        "poses": poses.detach().cpu().numpy().astype(np.float32),
        "betas": shapes.reshape(-1)[: body.num_betas].detach().cpu().numpy().astype(np.float32),
        "trans": (trans * torch.tensor(YAW_180, device=trans.device)).detach().cpu().numpy().astype(np.float32),
    }


def npz_fields(motion):
    """The keys save_npz writes for this motion, in the order it writes them."""
    return NPZ_FIELDS + tuple(name for name in NPZ_OPTIONAL_FIELDS if name in motion)


def save_npz(motion, body, path, fps=30.0, index=0):
    """SMPL-H npz with the same keys the desktop app writes, so either end can read it.

    `rot6d` rides along beside `poses`: axis-angle cannot hold the network's
    un-normalised 6D vector, and the re-orthonormalisation a reader would have to
    do costs a per-frame wobble that shows up in slip and jitter.  Keeping the
    raw rotation is what makes read(write(x)) give back x bit for bit, and it is
    why the schema names `rot6d` the truth and `poses` the compatibility view.
    Both are written in the export frame below - the root rotation turned with the
    translation and the root path - so the file never holds two poses.
    `schema_version` and `producer_version` date the layout and the build.
    """
    params = smplh_params(motion, body, index)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    reference = str(motion.get("body_reference", body.variant))
    payload = {
        "poses": params["poses"],
        "betas": params["betas"],
        "trans": params["trans"],
        "Rh": params["poses"][:, 0, :],
        # A float rate: 29.97 rounded to the int 30 is the one field a mocap
        # importer reads for timing.  Readers of the older files still work, the
        # field is only a label and nothing here parses it back.
        "mocap_framerate": np.float64(float(fps)),
        "num_frames": np.int64(params["poses"].shape[0]),
        "gender": np.array(reference),
        "body_reference": np.array(reference),
        "fps": np.float32(fps),
        "joint_names": np.array(JOINT_NAMES),
        "rot6d": _yaw_rot6d(motion["rot6d"][index]).detach().cpu().numpy().astype(np.float32),
        "schema_version": np.int64(SCHEMA_VERSION),
        "producer_version": np.array(PRODUCER_VERSION),
    }
    for name in ("foot_contacts", "local_joints_positions", "smooth_root_pos", "pelvis_world", "ground"):
        if name in motion:
            value = motion[name][index]
            if name in ("smooth_root_pos", "pelvis_world"):
                # Positions on the root path: the same frame trans is written in.
                value = value * torch.tensor(YAW_180, device=value.device)
            payload[name] = value.detach().cpu().numpy().astype(np.float32)
    # Which take the clip is and where its cuts are, so a file can still be
    # named and re-cut after it left the graph.
    for name in ("take_id", "segment_index"):
        if name in motion:
            payload[name] = np.int64(int(motion[name]))
    if motion.get("segment_bounds"):
        payload["segment_bounds"] = np.asarray(motion["segment_bounds"], dtype=np.int64).reshape(-1, 2)
    np.savez(path, **payload)
    return str(path)


def _schema_version(payload, path):
    """The layout version save_npz stamped, or None for a file written before E3.

    An unknown number is refused: the same keys may mean something else in a
    layout this build does not know, and guessing would hand back a motion that
    measures wrong instead of an error.
    """
    if "schema_version" not in payload:
        return None
    try:
        version = int(np.asarray(payload["schema_version"]).reshape(-1)[0])
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path.name}: schema_version {payload['schema_version']!r} is not an integer") from error
    if version not in LAYOUTS:
        raise ValueError(f"{path.name}: schema_version {version} is not a layout this build reads "
                         f"({', '.join(str(layout) for layout in LAYOUTS)}); write the file again with this build")
    return version


def read_npz(path, index=0, fps=0.0):
    """Inverse of save_npz: a motion dict from an SMPL-H npz, plus its summary.

    `rot6d` is the truth and is read as stored.  A file without it - one
    written by another tool - is rebuilt from `poses`, which costs one
    re-orthonormalisation per joint; the summary says which path was taken.  The
    file is one frame: the writer yaws the root 180 degrees about Y, and rotates
    the translation and the root path the same way.  The yaw is its own inverse,
    so it comes off the root and the translation on the way back - whether the
    rotation was read from rot6d or rebuilt from poses.  Layout 1 has no yaw on
    its rot6d and is read as it was written.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    for key in ("poses", "trans"):
        if key not in payload:
            raise ValueError(f"{path.name} has no {key!r}: not an SMPL-H motion npz")
    version = _schema_version(payload, path)
    poses = torch.as_tensor(np.asarray(payload["poses"], dtype=np.float32))
    if poses.dim() == 3:
        poses = poses.unsqueeze(0)
    if poses.dim() != 4 or poses.shape[2] != len(JOINT_NAMES) or poses.shape[3] != 3:
        raise ValueError(f"{path.name}: poses must be (frames, {len(JOINT_NAMES)}, 3), "
                         f"got {tuple(poses.shape[1:])}")
    if not 0 <= index < poses.shape[0]:
        raise IndexError(f"{path.name} holds {poses.shape[0]} motion(s), cannot pick {index}")
    frames = poses.shape[1]

    if "rot6d" in payload:
        rot6d = torch.as_tensor(np.asarray(payload["rot6d"], dtype=np.float32))
        rot6d = rot6d.unsqueeze(0) if rot6d.dim() == 3 else rot6d
        if version != 1:
            # Layout 1 kept rot6d in the model frame.  A file without a version is
            # the desktop app's, which never carried rot6d, so a rot6d here came
            # from a build that wrote it in the file's frame.
            rot6d = _yaw_rot6d(rot6d)
    else:
        matrices = angle_axis_to_rotation_matrix(poses.reshape(-1, 3)).reshape(
            poses.shape[0], frames, len(JOINT_NAMES), 3, 3)
        yaw = _yaw_matrix(matrices.device, matrices.dtype)
        matrices = torch.cat([(yaw @ matrices[:, :, 0]).unsqueeze(2), matrices[:, :, 1:]], dim=2)
        rot6d = rotation_matrix_to_rot6d(matrices)
    if rot6d.dim() != 4 or rot6d.shape[1] != frames:
        raise ValueError(f"{path.name}: rot6d must be (frames, {len(JOINT_NAMES)}, 6), "
                         f"got {tuple(rot6d.shape)}")
    rot6d = rot6d[index:index + 1]

    trans = torch.as_tensor(np.asarray(payload["trans"], dtype=np.float32))
    trans = trans.unsqueeze(0) if trans.dim() == 2 else trans
    if trans.shape[1] != frames:
        raise ValueError(f"{path.name}: trans has {trans.shape[1]} rows but poses have {frames}")
    trans = trans[index:index + 1] * torch.as_tensor(YAW_180)

    betas = torch.as_tensor(np.asarray(payload.get("betas", np.zeros(16)), dtype=np.float32))
    betas = betas.reshape(1, -1) if betas.dim() == 1 else betas
    shapes = betas[index:index + 1].reshape(1, 1, -1)

    motion = {
        "rot6d": rot6d,
        "root_rot6d": rot6d[:, :, 0],
        "body_rot6d": rot6d[:, :, 1:],
        "shapes": shapes,
        "trans": trans,
    }
    load_fps = float(fps) if fps and float(fps) > 0 else float(payload.get("fps", 30.0))
    motion["fps"] = load_fps
    for key, shape in (("foot_contacts", (frames, 4)), ("ground", (frames,))):
        if key in payload:
            value = torch.as_tensor(np.asarray(payload[key], dtype=np.float32))
            value = value.unsqueeze(0) if value.dim() == len(shape) else value
            motion[key] = value[index:index + 1]
    for key in ("take_id", "segment_index"):
        if key in payload:
            motion[key] = int(np.asarray(payload[key]).reshape(-1)[0])
    if "segment_bounds" in payload:
        spans = np.asarray(payload["segment_bounds"], dtype=np.int64).reshape(-1, 2)
        motion["segment_bounds"] = spans.tolist()
    reference = str(payload.get("body_reference", payload.get("gender", "neutral")))
    motion["body_reference"] = reference
    summary = {
        "file": path.name,
        "frames": frames,
        "seconds": round(frames / load_fps, 3),
        "fps": round(load_fps, 3),
        "body_reference": reference,
        "contacts": "foot_contacts" in motion,
        "ground": "ground" in motion,
        "schema_version": version,
        "producer_version": (str(payload["producer_version"])
                             if "producer_version" in payload else None),
        "truth": "rot6d" if "rot6d" in payload else "poses",
        "keys": sorted(payload.keys()),
    }
    return motion, summary


def _identity_joints(motion, body, index):
    """FK on the body device: the motion may live on CUDA while the body is on CPU."""
    device = body.device
    return body.joints(motion["rot6d"][index:index + 1].to(device), motion["shapes"].to(device),
                       _root_track(motion)[index:index + 1].to(device))


def save_json(motion, body, path, fps=30.0, index=0, include_joints=True):
    params = smplh_params(motion, body, index)
    payload = {
        "fps": float(fps),
        "frames": int(params["poses"].shape[0]),
        "joint_names": list(JOINT_NAMES),
        "poses": params["poses"].tolist(),
        "betas": params["betas"].tolist(),
        "trans": params["trans"].tolist(),
    }
    if include_joints:
        joints = _identity_joints(motion, body, index)
        joints = joints[0] * torch.tensor(YAW_180, device=joints.device)
        payload["joints"] = joints.detach().cpu().numpy().astype(np.float32).tolist()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return str(path)


def save_joints_csv(motion, body, path, index=0):
    joints = _identity_joints(motion, body, index)[0]
    joints = joints * torch.tensor(YAW_180, device=joints.device)
    frames = joints.shape[0]
    rows = ["frame,joint,x,y,z"]
    values = joints.detach().cpu().numpy()
    for frame in range(frames):
        for joint, name in enumerate(JOINT_NAMES):
            x, y, z = values[frame, joint]
            rows.append(f"{frame},{name},{x:.6f},{y:.6f},{z:.6f}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows), encoding="utf-8")
    return str(path)


def _quat(matrix):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(matrix).as_quat().astype(np.float32)


def _rest_vertices(body, shapes, scale):
    """Bind-pose mesh: template plus the predicted shape blend, in the export frame."""
    from .lbs_function import blend_shapes
    betas = shapes.reshape(1, -1)[:, :body.num_betas].to(body.v_template.device, body.v_template.dtype)
    vertices = body.v_template + blend_shapes(betas, body.shapedirs)[0]
    return vertices.cpu().numpy() * scale * YAW_180


def _skin(body):
    """Four bone influences per vertex, renormalised, for JOINTS_0 / WEIGHTS_0."""
    cached = _SKIN_CACHE.get(body)
    if cached is not None:
        return cached
    weights = body.lbs_weights.cpu().numpy()
    influence = min(4, weights.shape[1])
    if weights.shape[1] > influence:
        part = np.argpartition(-weights, influence - 1, axis=1)[:, :influence]
        vals = np.take_along_axis(weights, part, axis=1)
        sub = np.argsort(-vals, axis=1, kind="stable")
        order = np.take_along_axis(part, sub, axis=1)
    else:
        order = np.argsort(-weights, axis=1)[:, :influence]
    picked = np.take_along_axis(weights, order, axis=1)
    picked = picked / np.maximum(picked.sum(axis=1, keepdims=True), 1e-8)
    if influence < 4:
        pad = 4 - influence
        order = np.pad(order, ((0, 0), (0, pad)))
        picked = np.pad(picked, ((0, 0), (0, pad)))
    result = (order.astype(np.uint16), picked.astype(np.float32))
    try:
        _SKIN_CACHE[body] = result
    except TypeError:
        pass
    return result


def save_glb(motion, body, path, fps=30.0, index=0, scale=1.0, rig="smplh"):
    """Skinned GLB: the SMPL-H mesh plus one animated node per joint.

    glTF only promotes a node to a bone when a skin references it, so a
    skeleton-only file imports as loose empties and cannot be retargeted.
    """
    rot6d = motion["rot6d"][index]
    shapes = motion["shapes"]
    shapes = shapes[0] if shapes.shape[0] == 1 else shapes[index]
    frames = rot6d.shape[0]
    matrices = _conjugate(rot6d_to_rotation_matrix(rot6d)).detach().cpu().numpy()
    quats = _quat(matrices.reshape(-1, 3, 3)).reshape(frames, -1, 4)

    from .lbs_function import blend_shapes
    parents = body.parents.cpu().numpy()
    betas = shapes.reshape(1, -1)[:, :body.num_betas].to(body.j_template.device, body.j_template.dtype)
    j_rest = body.j_template + blend_shapes(betas, body.j_shapedirs)[0]
    rest = j_rest.cpu().numpy() * scale * YAW_180
    trans = motion.get("trans")
    if trans is not None:
        trans = trans[index].cpu().numpy() * scale
        trans = np.repeat(trans[:1], frames, axis=0) if trans.shape[0] == 1 else trans
    else:
        trans = np.zeros((frames, 3), dtype=np.float32)

    times = (np.arange(frames, dtype=np.float32) / float(fps))
    # Root translation walks the skeleton; children keep their rest offsets.
    root_translations = (rest[0:1] + trans * YAW_180).astype(np.float32)
    child_offsets = np.zeros((len(parents), 3), dtype=np.float32)
    for joint in range(1, len(parents)):
        child_offsets[joint] = (rest[joint] - rest[parents[joint]]).astype(np.float32)

    vertices = _rest_vertices(body, shapes, scale)
    faces = body.faces.cpu().numpy().astype(np.uint32).reshape(-1)
    influences, influence_weights = _skin(body)

    buffers, views, accessors = [], [], []
    total_bytes = 0

    def add_accessor(array, component_type, accessor_type, min_max=False):
        nonlocal total_bytes
        dtype = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[component_type]
        data = np.ascontiguousarray(array, dtype=dtype)
        pad = (-total_bytes) % 4
        if pad:
            buffers.append(b"\x00" * pad)
            total_bytes += pad
        offset = total_bytes
        raw = data.tobytes()
        buffers.append(raw)
        total_bytes += len(raw)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": data.nbytes})
        accessor = {"bufferView": len(views) - 1, "componentType": component_type,
                    "count": int(data.shape[0]) if data.ndim else 1, "type": accessor_type}
        if min_max:
            # glTF wants arrays here even for scalar accessors.
            accessor["min"] = np.atleast_1d(data.min(axis=0)).tolist()
            accessor["max"] = np.atleast_1d(data.max(axis=0)).tolist()
        accessors.append(accessor)
        return len(accessors) - 1

    time_accessor = add_accessor(times, 5126, "SCALAR", min_max=True)
    nodes, channels, samplers = [], [], []

    names = bone_names(rig, JOINT_NAMES)
    root_node = 0
    nodes.append({"name": names[0], "children": [
        joint for joint in range(1, len(parents)) if parents[joint] == 0]})
    for joint in range(1, len(parents)):
        nodes.append({
            "name": names[joint],
            "translation": child_offsets[joint].tolist(),
            "children": [child for child in range(1, len(parents)) if parents[child] == joint],
        })

    rot_accessor = add_accessor(quats[:, 0], 5126, "VEC4")
    samplers.append({"input": time_accessor, "output": rot_accessor, "interpolation": "LINEAR"})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": root_node, "path": "rotation"}})

    trans_accessor = add_accessor(root_translations, 5126, "VEC3", min_max=True)
    samplers.append({"input": time_accessor, "output": trans_accessor, "interpolation": "LINEAR"})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": root_node, "path": "translation"}})

    for joint in range(1, len(parents)):
        accessor = add_accessor(quats[:, joint], 5126, "VEC4")
        samplers.append({"input": time_accessor, "output": accessor, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": joint, "path": "rotation"}})

    position = add_accessor(vertices, 5126, "VEC3", min_max=True)
    joints_accessor = add_accessor(influences, 5123, "VEC4")
    weights_accessor = add_accessor(influence_weights, 5126, "VEC4")
    indices_accessor = add_accessor(faces, 5125, "SCALAR")
    bind = np.zeros((len(parents), 4, 4), dtype=np.float32)
    bind[:, :3, :3] = np.eye(3)
    bind[:, :3, 3] = -rest
    bind[:, 3, 3] = 1.0
    bind_accessor = add_accessor(bind.transpose(0, 2, 1).reshape(len(parents), 16), 5126, "MAT4")

    mesh_node = len(nodes)
    nodes.append({"name": "SMPLH_mesh", "mesh": 0, "skin": 0})

    binary = b"".join(buffers)
    gltf = {
        "asset": {"version": "2.0", "generator": "ysc-flowhmr", "extras": {"rig": rig}},
        "scene": 0,
        "scenes": [{"nodes": [root_node, mesh_node]}],
        "nodes": nodes,
        "meshes": [{"name": "SMPLH", "primitives": [{
            "attributes": {"POSITION": position, "JOINTS_0": joints_accessor,
                           "WEIGHTS_0": weights_accessor},
            "indices": indices_accessor, "mode": 4}]}],
        "skins": [{"name": "SMPLH", "joints": list(range(len(parents))),
                   "inverseBindMatrices": bind_accessor, "skeleton": root_node}],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(binary)}],
        "animations": [{
            "name": "motion",
            "channels": channels,
            "samplers": samplers,
            "extras": {"fps": float(fps), "frames": int(frames)},
        }],
    }
    return _write_glb(gltf, binary, Path(path))


def _write_glb(gltf, binary, path):
    json_chunk = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((4 - len(json_chunk) % 4) % 4)
    binary += b"\x00" * ((4 - len(binary) % 4) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<III", 0x46546C67, 2, total))
        handle.write(struct.pack("<II", len(json_chunk), 0x4E4F534A))
        handle.write(json_chunk)
        handle.write(struct.pack("<II", len(binary), 0x004E4942))
        handle.write(binary)
    return str(path)
