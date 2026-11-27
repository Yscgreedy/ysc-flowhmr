"""SMPL-H forward passes exposed as separate nodes."""

import torch

from ..flowhmr_core import motionops
from ..flowhmr_core.smpl import JOINT_NAMES

CATEGORY = "YSC/FlowHMR/Body"


def _motion_device(motion):
    return motion["rot6d"].device


class FlowHMRMotionToJoints:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "body": ("FLOWHMR_BODY",),
                "index": ("INT", {"default": 0, "min": 0, "max": 63, "step": 1}),
            },
        }

    RETURN_TYPES = ("JOINTS", "STRING")
    RETURN_NAMES = ("joints", "report")
    FUNCTION = "forward"
    CATEGORY = CATEGORY

    def forward(self, motion, body, index):
        rot6d = _pick(motion["rot6d"], index)
        shapes = _pick(motion["shapes"], index, keep_leading=True)
        trans = motion.get("trans")
        trans = None if trans is None else _pick(trans, index)
        body = body.to(rot6d.device)
        with torch.inference_mode():
            joints = body.joints(rot6d, shapes, trans)
        report = (f"joints {tuple(joints.shape)}  "
                  f"root y {float(joints[0, 0, 0, 1]):.3f}  travel {float(motionops.summarize(motion)['travel_m']):.3f} m")
        return (joints, report)


class FlowHMRMotionToMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "body": ("FLOWHMR_BODY",),
                "index": ("INT", {"default": 0, "min": 0, "max": 63, "step": 1}),
                "chunk": ("INT", {"default": 48, "min": 1, "max": 360, "step": 1}),
            },
        }

    RETURN_TYPES = ("MESH", "FACE_LIST", "STRING")
    RETURN_NAMES = ("vertices", "faces", "report")
    FUNCTION = "forward"
    CATEGORY = CATEGORY

    def forward(self, motion, body, index, chunk):
        rot6d = _pick(motion["rot6d"], index)
        shapes = _pick(motion["shapes"], index, keep_leading=True)
        trans = motion.get("trans")
        trans = None if trans is None else _pick(trans, index)
        body = body.to(rot6d.device)
        with torch.inference_mode():
            vertices = body.vertices(rot6d, shapes, trans, chunk=chunk)
        return (vertices.detach().cpu(),
                body.faces.cpu().long().tolist(),
                f"vertices {tuple(vertices.shape)}  faces {body.faces.shape[0]}")


class FlowHMRMotionBodyShape:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"motion": ("FLOWHMR_MOTION",)}}

    RETURN_TYPES = ("TENSOR", "FLOAT", "STRING")
    RETURN_NAMES = ("betas", "height_hint", "report")
    FUNCTION = "shape"
    CATEGORY = CATEGORY

    def shape(self, motion):
        shapes = motion["shapes"]
        shapes = shapes[0] if shapes.shape[0] == 1 else shapes[0]
        betas = shapes.reshape(-1).detach().cpu().float()
        # Beta 0 is the dominant height axis in SMPL; a rough hint for scaling.
        height = 1.70 + float(betas[0]) * 0.10
        return (betas, height, f"betas {tuple(betas.shape)}  mean {float(betas.mean()):.4f}")


class FlowHMRJointSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "joints": ("JOINTS",),
                "names": ("STRING", {"default": "pelvis,left_wrist,right_wrist,left_ankle,right_ankle"}),
            },
        }

    RETURN_TYPES = ("TENSOR", "STRING")
    RETURN_NAMES = ("selected", "resolved")
    FUNCTION = "select"
    CATEGORY = CATEGORY

    def select(self, joints, names):
        wanted = [name.strip() for name in names.split(",") if name.strip()]
        resolved, index = [], []
        for name in wanted:
            if name.isdigit():
                index.append(int(name))
                resolved.append(JOINT_NAMES[int(name)])
            elif name in JOINT_NAMES:
                index.append(JOINT_NAMES.index(name))
                resolved.append(name)
            else:
                raise ValueError(f"Unknown joint {name!r}")
        return (joints[..., index, :], ", ".join(resolved))


def _pick(value, index, keep_leading=False):
    if index >= value.shape[0]:
        raise IndexError(f"batch is {value.shape[0]}, cannot pick {index}")
    picked = value[index:index + 1]
    return picked if keep_leading or picked.dim() > 2 else picked[0]
