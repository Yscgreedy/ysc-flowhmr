"""Foot contact IK: plan the plants, deskate the root, solve the legs."""

import torch

from comfy_api.latest import io

from ..flowhmr_core import motionops
from ..flowhmr_core.contact_adv import MODES, apply_contact_adv, format_report

CATEGORY = "YSC/FlowHMR/Postprocess"

Motion = io.Custom("FLOWHMR_MOTION")
Body = io.Custom("FLOWHMR_BODY")
Tensor = io.Custom("TENSOR")
Visibility = io.Custom("FLOWHMR_VISIBILITY")


class FlowHMRFootContactIK(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRFootContactIK",
            display_name="Motion Foot Contact IK",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion", tooltip="Decoded motion from FlowHMR Decode Latent (or Load Motion NPZ); the IK needs its rot6d, shapes and trans intact."),
                Body.Input("body", tooltip="SMPL-H body of that motion: reach and knee flex are solved against its rest skeleton, and the ground track against its skinned feet."),
                io.Float.Input("release", default=0.65, min=0.0, max=1.0, step=0.01, optional=True,
                               tooltip="Contact confidence a segment must reach to count as a plant. FlowHMR clips are often saturated, so the geometry gates do most of the work."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Blend between the input legs and the solved ones. 1.0 plants the foot fully."),
                io.Boolean.Input("plant", default=True, optional=True,
                                 tooltip="Rotate the legs so a planted ankle stays where the segment started."),
                io.Boolean.Input("fix_skate", default=False, optional=True,
                                 tooltip="Move the root back over its plants (RGBMocap shift: 0.06 s smoothing, 12 cm cap). Leave off for a standing clip: the IK already removes the slide, while the shift follows the weight shift and costs root motion."),
                io.Combo.Input("floor_mode", options=["auto", "fixed"], default="auto", optional=True,
                               tooltip="auto measures the ground from the slow foot samples; fixed uses floor_height for every frame."),
                io.Float.Input("floor_height", default=0.0, min=-10.0, max=10.0, step=0.01, optional=True,
                               tooltip="Foot joint height of the ground when floor_mode is fixed, in metres."),
                io.Float.Input("pelvis_drop", default=0.05, min=-0.25, max=0.25, step=0.01, optional=True,
                               tooltip="How far the root may sink to keep a plant reachable. 0 leaves out-of-reach plants at their residual error; negative sinks the whole clip instead."),
                io.Float.Input("max_knee_flex", default=160.0, min=90.0, max=175.0, step=1.0, optional=True),
                io.Combo.Input("contact_adv", options=list(MODES), default="off", optional=True,
                               tooltip="The second half of this pass, one stage at a time. levels: hold the point the prediction says is down, so a toe plant is pinned at the toe (slip p95 -55% on the captured clip, at the cost of letting the ankle roll). root: a root least squares inside a 3 cm/s band, for a long shot whose root drifts. anchor: let a plant the leg cannot reach roll instead of sliding. full: root + levels. off is the pass this node has always run, bit for bit."),
                Visibility.Input("visibility", optional=True,
                                 tooltip="Part visibility. A foot below the in-frame gate is not planted and cannot sink the pelvis or pull the root; unwired, the motion's own visibility key is read."),
            ],
            outputs=[
                Motion.Output("motion"),
                io.String.Output("report"),
                Tensor.Output("ground"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, release=0.65, strength=1.0, plant=True, fix_skate=False,
                floor_mode="auto", floor_height=0.0, pelvis_drop=0.05, max_knee_flex=160.0,
                contact_adv="off", visibility=None) -> io.NodeOutput:
        motion = motionops.require_keys(
            motion, ("rot6d", "shapes", "trans"),
            hint="Motion Foot Contact IK solves a decoded motion: wire FlowHMR Decode Latent (or FlowHMR Load Motion NPZ) into motion")
        with torch.inference_mode():
            result, report = apply_contact_adv(
                motion, body, contact_adv, release=release, strength=strength, plant=plant,
                deskate=fix_skate, floor_mode=floor_mode, floor_height=floor_height,
                pelvis_drop=pelvis_drop, max_knee_flex=max_knee_flex, visibility=visibility)
        return io.NodeOutput(result, format_report(report), result["ground"])
