"""Sole leveling node."""

from comfy_api.latest import io

from ..flowhmr_core import motionops, sole

CATEGORY = "YSC/FlowHMR/Postprocess"

Motion = io.Custom("FLOWHMR_MOTION")
Body = io.Custom("FLOWHMR_BODY")
Visibility = io.Custom("FLOWHMR_VISIBILITY")


class FlowHMRSoleLevel(io.ComfyNode):
    """Flatten planted soles, with a guard that keeps the contact timing intact."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRSoleLevel",
            display_name="Motion Sole Level",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion", tooltip="Motion after Motion Foot Contact IK: its ground track is the plane the soles are levelled onto, and without one the clip floor is used."),
                Body.Input("body", tooltip="SMPL-H body of that motion: the heel and forefoot probes come from its LBS weights and rest shape."),
                io.Float.Input("strength", default=0.6, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="How far the sole is turned onto the ground plane. 0 returns the input untouched."),
                io.Float.Input("max_residual_deg", default=6.0, min=0.0, max=20.0, step=0.5, optional=True,
                               tooltip="Pitch cap for the heel-toe gap left above strength 0.6."),
                io.Boolean.Input("guard", default=True, optional=True,
                                 tooltip="Re-check the contact mask after leveling and revert any span it changes. Only turn this off when the feet are deliberately rolled."),
                Visibility.Input("visibility", optional=True,
                                 tooltip="Part visibility. A foot below the in-frame gate is not a support span, so its ankle is left as decoded; unwired, the motion's own visibility key is read."),
            ],
            outputs=[
                Motion.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, strength=0.6, max_residual_deg=6.0, guard=True,
                visibility=None) -> io.NodeOutput:
        motion = motionops.require_keys(
            motion, ("rot6d", "shapes"),
            hint="Motion Sole Level levels a decoded motion: wire FlowHMR Decode Latent (or FlowHMR Load Motion NPZ) into motion")
        body = body.to(motion["rot6d"].device)
        leveled, metrics = sole.level_soles(motion, body, strength, max_residual_deg, guard,
                                            visibility=visibility)
        return io.NodeOutput(leveled, sole.report(metrics))
