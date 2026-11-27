"""SMPL-H body model: loading, joints, and skinned vertices.

FlowHMR predicts 6D rotations for the 52 SMPL-H joints plus 16 shape
coefficients.  Everything downstream (preview, export, retarget) starts from
the arrays loaded here.
"""

import pickle
from pathlib import Path

import numpy as np
import torch

from .geometry import rot6d_to_rotation_matrix
from .lbs_function import batch_rigid_transform, blend_shapes, lbs

NUM_JOINTS = 52
NUM_VERTS = 6890

JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_index1", "left_index2", "left_index3", "left_middle1", "left_middle2", "left_middle3",
    "left_pinky1", "left_pinky2", "left_pinky3", "left_ring1", "left_ring2", "left_ring3",
    "left_thumb1", "left_thumb2", "left_thumb3",
    "right_index1", "right_index2", "right_index3", "right_middle1", "right_middle2", "right_middle3",
    "right_pinky1", "right_pinky2", "right_pinky3", "right_ring1", "right_ring2", "right_ring3",
    "right_thumb1", "right_thumb2", "right_thumb3",
)


def _dense(value):
    if hasattr(value, "todense"):
        value = value.todense()
    return np.asarray(value, dtype=np.float32)


def _rest_arrays(raw):
    """Normalise the two on-disk SMPL-H layouts to one dict of arrays."""
    faces = raw["f"] if "f" in raw else raw["faces"]
    arrays = {
        "v_template": _dense(raw["v_template"]),
        "J_regressor": _dense(raw["J_regressor"]),
        "weights": _dense(raw["weights"]),
        "posedirs": _dense(raw["posedirs"]),
        "shapedirs": _dense(raw["shapedirs"]),
        "faces": np.asarray(faces, dtype=np.int64),
    }
    kintree = np.asarray(raw["kintree_table"])
    arrays["parents"] = kintree[0] if kintree.ndim == 2 else kintree
    return arrays


def load_smplh(path):
    """Read a neutral `.npz` or a MANO-bundle `.pkl` SMPL-H file."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            raw = {key: archive[key] for key in archive.files}
    elif path.suffix.lower() == ".pkl":
        with open(path, "rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
    else:
        raise ValueError(f"Unsupported SMPL-H format: {path.name}")

    arrays = _rest_arrays(raw)
    if arrays["v_template"].shape != (NUM_VERTS, 3):
        raise ValueError(f"Unexpected SMPL-H template shape {arrays['v_template'].shape}")
    if arrays["J_regressor"].shape[0] != NUM_JOINTS or arrays["weights"].shape != (NUM_VERTS, NUM_JOINTS):
        raise ValueError("SMPL-H file is not the 52 joint layout FlowHMR expects")
    return arrays


class SMPLHBody:
    """Rest-pose arrays plus the two forward passes the node layer needs."""

    def __init__(self, arrays, device="cpu", source="", variant="neutral"):
        parents = torch.as_tensor(arrays["parents"]).long().clone()
        parents[0] = -1
        j_regressor = torch.as_tensor(arrays["J_regressor"])
        shapedirs = torch.as_tensor(arrays["shapedirs"])
        v_template = torch.as_tensor(arrays["v_template"])
        posedirs = torch.as_tensor(arrays["posedirs"]).reshape(-1, arrays["posedirs"].shape[-1]).T.contiguous()

        self.v_template = v_template.to(device)
        self.shapedirs = shapedirs.to(device)
        self.posedirs = posedirs.to(device)
        self.j_template = (j_regressor @ v_template).to(device)
        self.j_shapedirs = torch.einsum("jv,vdb->jdb", j_regressor, shapedirs).to(device)
        self.lbs_weights = torch.as_tensor(arrays["weights"]).to(device)
        self.J_regressor = j_regressor.to(device)
        self.parents = parents.to(device)
        self.faces = torch.as_tensor(arrays["faces"])
        self.source = source
        self.variant = variant

    num_joints = NUM_JOINTS
    num_verts = NUM_VERTS

    @property
    def num_betas(self):
        return self.shapedirs.shape[-1]

    @property
    def device(self):
        return self.v_template.device

    def to(self, device):
        if str(self.device) == str(device):
            return self
        clone = object.__new__(SMPLHBody)
        for key, value in vars(self).items():
            setattr(clone, key, value.to(device) if torch.is_tensor(value) else value)
        return clone

    def _expand_shapes(self, shapes, batch):
        shapes = shapes.reshape(batch, -1)
        if shapes.shape[0] == 1 and batch > 1:
            shapes = shapes.expand(batch, -1)
        return shapes

    def joints(self, rot6d, shapes, trans=None):
        """rot6d (B,T,52,6) -> posed joints (B,T,52,3)."""
        batch, frames = rot6d.shape[:2]
        rot_mats = rot6d_to_rotation_matrix(rot6d).reshape(batch * frames, NUM_JOINTS, 3, 3)
        j_rest = self.j_template[None] + blend_shapes(self._expand_shapes(shapes, batch), self.j_shapedirs)
        j_flat = j_rest[:, None].expand(batch, frames, NUM_JOINTS, 3).reshape(batch * frames, NUM_JOINTS, 3)
        posed, _ = batch_rigid_transform(rot_mats, j_flat, self.parents, dtype=rot_mats.dtype)
        posed = posed.reshape(batch, frames, NUM_JOINTS, 3)
        if trans is not None:
            posed = posed + trans[:, :, None, :]
        return posed

    def vertices(self, rot6d, shapes, trans=None, chunk=48):
        """Skinned vertices (B,T,6890,3).  Chunked over frames to bound workspace."""
        return self.vertices_subset(rot6d, shapes, trans=trans, vertex_ids=None, chunk=chunk)

    def vertices_subset(self, rot6d, shapes, trans=None, vertex_ids=None, chunk=48):
        """Skinned vertices (B,T,V_sub,3) for a subset (or all) of template vertices."""
        batch, frames = rot6d.shape[:2]
        rot_mats = rot6d_to_rotation_matrix(rot6d).reshape(batch * frames, NUM_JOINTS, 3, 3)
        shapes = self._expand_shapes(shapes, batch)
        j_rest = self.j_template[None] + blend_shapes(shapes, self.j_shapedirs)
        j_flat = j_rest[:, None].expand(batch, frames, NUM_JOINTS, 3).reshape(batch * frames, NUM_JOINTS, 3)

        if vertex_ids is not None:
            ids = torch.as_tensor(vertex_ids, dtype=torch.long, device=self.device)
            v_tmpl = self.v_template[ids]
            s_dirs = self.shapedirs[ids]
            weights = self.lbs_weights[ids]
        else:
            v_tmpl = self.v_template
            s_dirs = self.shapedirs
            weights = self.lbs_weights

        # Shape blend depends only on per-clip betas, not on frame pose.
        v_shaped_rest = v_tmpl[None] + blend_shapes(shapes, s_dirs)
        v_shaped_flat = v_shaped_rest[:, None].expand(batch, frames, v_tmpl.shape[0], 3).reshape(
            batch * frames, v_tmpl.shape[0], 3
        )
        flat_shapes = shapes[:, None].expand(batch, frames, shapes.shape[-1]).reshape(batch * frames, -1)

        chunks = []
        for start in range(0, batch * frames, chunk):
            stop = min(start + chunk, batch * frames)
            verts, _, _, _ = lbs(
                flat_shapes[start:stop],
                rot_mats[start:stop],
                v_tmpl,
                s_dirs,
                self.posedirs,
                self.J_regressor,
                self.parents,
                weights,
                pose2rot=False,
                J_shaped=j_flat[start:stop],
                use_shape_blending=False,
                use_pose_blending=False,
                v_shaped=v_shaped_flat[start:stop],
            )
            chunks.append(verts)
        verts = torch.cat(chunks, dim=0).reshape(batch, frames, v_tmpl.shape[0], 3)
        if trans is not None:
            verts = verts + trans[:, :, None, :]
        return verts


def load_body(path, device="cpu", variant="neutral"):
    path = Path(path)
    return SMPLHBody(load_smplh(path), device=device, source=path.name, variant=variant)


def rodrigues_to_axis_angle(rot_mats):
    """Rotation matrices (...,3,3) -> axis-angle vectors (...,3)."""
    trace = rot_mats[..., 0, 0] + rot_mats[..., 1, 1] + rot_mats[..., 2, 2]
    angle = torch.acos(((trace - 1.0) / 2.0).clamp(-1.0, 1.0))
    axis = torch.stack([
        rot_mats[..., 2, 1] - rot_mats[..., 1, 2],
        rot_mats[..., 0, 2] - rot_mats[..., 2, 0],
        rot_mats[..., 1, 0] - rot_mats[..., 0, 1],
    ], dim=-1)
    denom = (2.0 * torch.sin(angle)).clamp_min(1e-6)
    return axis / denom.unsqueeze(-1) * angle.unsqueeze(-1)


def rot6d_to_axis_angle(rot6d):
    return rodrigues_to_axis_angle(rot6d_to_rotation_matrix(rot6d))