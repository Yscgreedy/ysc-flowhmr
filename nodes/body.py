"""SMPL-H forward passes exposed as separate nodes."""

import torch

from comfy_api.latest import io

from ..flowhmr_core import motionops

CATEGORY = "YSC/FlowHMR/Body"

MOTION = io.Custom("FLOWHMR_MOTION")
BODY = io.Custom("FLOWHMR_BODY")
JOINTS = io.Custom("JOINTS")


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


def _pick(value, index, keep_leading=False):
    if index >= value.shape[0]:
        raise IndexError(f"batch is {value.shape[0]}, cannot pick {index}")
    picked = value[index:index + 1]
    return picked if keep_leading or picked.dim() > 2 else picked[0]
