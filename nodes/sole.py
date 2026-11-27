"""Sole leveling node."""

from ..flowhmr_core import motionops, sole

CATEGORY = "YSC/FlowHMR/Postprocess"


class FlowHMRSoleLevel:
    """Flatten planted soles, with a guard that keeps the contact timing intact."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION", {"tooltip": "Motion after Motion Foot Contact IK: its ground track is the plane the soles are levelled onto, and without one the clip floor is used."}),
                "body": ("FLOWHMR_BODY", {"tooltip": "SMPL-H body of that motion: the heel and forefoot probes come from its LBS weights and rest shape."}),
            },
            "optional": {
                "strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "How far the sole is turned onto the ground plane. 0 returns the input untouched."}),
                "max_residual_deg": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 20.0, "step": 0.5,
                                               "tooltip": "Pitch cap for the heel-toe gap left above strength 0.6."}),
                "guard": ("BOOLEAN", {"default": True,
                                      "tooltip": "Re-check the contact mask after leveling and revert any span it changes. Only turn this off when the feet are deliberately rolled."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "STRING")
    RETURN_NAMES = ("motion", "report")
    FUNCTION = "apply"
    CATEGORY = CATEGORY

    def apply(self, motion, body, strength=0.6, max_residual_deg=6.0, guard=True):
        motion = motionops.require_keys(
            motion, ("rot6d", "shapes"),
            hint="Motion Sole Level levels a decoded motion: wire FlowHMR Decode Latent (or FlowHMR Load Motion NPZ) into motion")
        body = body.to(motion["rot6d"].device)
        leveled, metrics = sole.level_soles(motion, body, strength, max_residual_deg, guard)
        return (leveled, sole.report(metrics))
