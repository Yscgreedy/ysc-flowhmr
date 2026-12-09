"""SMPL-H forward passes exposed as separate nodes."""

import torch

from comfy_api.latest import io

from ..flowhmr_core import motionops, truncation
from ..flowhmr_core.lbs_function import blend_shapes
from ..flowhmr_core.smpl import JOINT_NAMES

CATEGORY = "YSC/FlowHMR/Body"

MOTION = io.Custom("FLOWHMR_MOTION")
BODY = io.Custom("FLOWHMR_BODY")
JOINTS = io.Custom("JOINTS")
TENSOR = io.Custom("TENSOR")
MESH = io.Custom("MESH")
FACES = io.Custom("FACE_LIST")
SUBJECT_PROFILE = io.Custom("FLOWHMR_SUBJECT_PROFILE")


def _motion_device(motion):
    return motion["rot6d"].device


class FlowHMRToSMPLH(io.ComfyNode):
    """Put a decoded motion on the SMPL-H rest skeleton with locked shapes.

    The decode's `to_smplh` normally runs in the sampler node.  This node is the
    same step exposed for a motion that arrived from a file or from another
    shot: a subject profile replaces the betas before the rest pelvis and the
    root translation are rebuilt, so the body does not change size between two
    shots of the same person.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRToSMPLH",
            display_name="Motion To SMPL-H",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion", tooltip="Decoded motion; its pelvis_world track is turned into the root translation."),
                BODY.Input("body", tooltip="SMPL-H body the betas are shaped against."),
                SUBJECT_PROFILE.Input("subject_profile", optional=True,
                                      tooltip="Lock the betas to another shot's subject before the rest joints and trans are rebuilt."),
            ],
            outputs=[
                MOTION.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, subject_profile=None) -> io.NodeOutput:
        motion = motionops.require_keys(
            motion, ("rot6d", "shapes"),
            hint="Motion To SMPL-H needs a decoded motion: wire FlowHMR Decode Latent")
        pelvis = motion.get("pelvis_world")
        result = truncation.apply_subject_profile_shapes(motion, subject_profile) if subject_profile else dict(motion)
        shapes = result["shapes"]
        if pelvis is not None:
            device = body.j_template.device
            dtype = body.j_template.dtype
            rest = (body.j_template[None]
                    + blend_shapes(shapes.reshape(shapes.shape[0], -1).to(device=device, dtype=dtype),
                                   body.j_shapedirs))
            result["trans"] = pelvis.to(device) - rest[:, 0:1, :]
        locked = subject_profile is not None
        return io.NodeOutput(result,
                             f"SMPL-H | shapes {'locked' if locked else 'as decoded'} | "
                             f"trans {'rebuilt' if pelvis is not None else 'kept'} | "
                             f"frames {result['rot6d'].shape[1]}")


class FlowHMRMotionToJoints(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionToJoints",
            display_name="Motion To Joints",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion"),
                BODY.Input("body"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
            ],
            outputs=[
                JOINTS.Output("joints"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, index) -> io.NodeOutput:
        rot6d = _pick(motion["rot6d"], index)
        shapes = _pick(motion["shapes"], index, keep_leading=True)
        trans = motion.get("trans")
        trans = None if trans is None else _pick(trans, index)
        body = body.to(rot6d.device)
        with torch.inference_mode():
            joints = body.joints(rot6d, shapes, trans)
        report = (f"joints {tuple(joints.shape)}  "
                  f"root y {float(joints[0, 0, 0, 1]):.3f}  travel {float(motionops.summarize(motion)['travel_m']):.3f} m")
        return io.NodeOutput(joints, report)


class FlowHMRMotionToMesh(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionToMesh",
            display_name="Motion To Mesh",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion"),
                BODY.Input("body"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
                io.Int.Input("chunk", default=48, min=1, max=360, step=1),
            ],
            outputs=[
                MESH.Output("vertices"),
                FACES.Output("faces"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, index, chunk) -> io.NodeOutput:
        rot6d = _pick(motion["rot6d"], index)
        shapes = _pick(motion["shapes"], index, keep_leading=True)
        trans = motion.get("trans")
        trans = None if trans is None else _pick(trans, index)
        body = body.to(rot6d.device)
        with torch.inference_mode():
            vertices = body.vertices(rot6d, shapes, trans, chunk=chunk)
        return io.NodeOutput(vertices.detach().cpu(),
                             body.faces.cpu().long().tolist(),
                             f"vertices {tuple(vertices.shape)}  faces {body.faces.shape[0]}")


class FlowHMRMotionBodyShape(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionBodyShape",
            display_name="Motion Body Shape",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion"),
            ],
            outputs=[
                TENSOR.Output("betas"),
                io.Float.Output("height_hint"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion) -> io.NodeOutput:
        shapes = motion["shapes"]
        shapes = shapes[0] if shapes.shape[0] == 1 else shapes[0]
        betas = shapes.reshape(-1).detach().cpu().float()
        # Beta 0 is the dominant height axis in SMPL; a rough hint for scaling.
        height = 1.70 + float(betas[0]) * 0.10
        return io.NodeOutput(betas, height, f"betas {tuple(betas.shape)}  mean {float(betas.mean()):.4f}")


class FlowHMRJointSelector(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRJointSelector",
            display_name="Joint Selector",
            category=CATEGORY,
            inputs=[
                JOINTS.Input("joints"),
                io.String.Input("names", default="pelvis,left_wrist,right_wrist,left_ankle,right_ankle"),
            ],
            outputs=[
                TENSOR.Output("selected"),
                io.String.Output("resolved"),
            ],
        )

    @classmethod
    def execute(cls, joints, names) -> io.NodeOutput:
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
        return io.NodeOutput(joints[..., index, :], ", ".join(resolved))


def _pick(value, index, keep_leading=False):
    if index >= value.shape[0]:
        raise IndexError(f"batch is {value.shape[0]}, cannot pick {index}")
    picked = value[index:index + 1]
    return picked if keep_leading or picked.dim() > 2 else picked[0]
