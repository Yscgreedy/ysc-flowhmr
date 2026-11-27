"""Sole leveling node."""

from ..flowhmr_core import sole

CATEGORY = "YSC/FlowHMR/Postprocess"


class FlowHMRSoleLevel:
    """Flatten planted soles, with a guard that keeps the contact timing intact."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "body": ("FLOWHMR_BODY",),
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
        body = body.to(motion["rot6d"].device)
        leveled, metrics = sole.level_soles(motion, body, strength, max_residual_deg, guard)
        return (leveled, sole.report(metrics))
