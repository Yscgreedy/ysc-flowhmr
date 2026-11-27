"""Foot contact IK: plan the plants, deskate the root, solve the legs."""

import torch

from ..flowhmr_core import contact, motionops

CATEGORY = "YSC/FlowHMR/Postprocess"


class FlowHMRFootContactIK:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION", {"tooltip": "Decoded motion from FlowHMR Decode Latent (or Load Motion NPZ); the IK needs its rot6d, shapes and trans intact."}),
                "body": ("FLOWHMR_BODY", {"tooltip": "SMPL-H body of that motion: reach and knee flex are solved against its rest skeleton, and the ground track against its skinned feet."}),
            },
            "optional": {
                "release": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Contact confidence a segment must reach to count as a plant. FlowHMR clips are often saturated, so the geometry gates do most of the work."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "Blend between the input legs and the solved ones. 1.0 plants the foot fully."}),
                "plant": ("BOOLEAN", {"default": True,
                                      "tooltip": "Rotate the legs so a planted ankle stays where the segment started."}),
                "fix_skate": ("BOOLEAN", {"default": False,
                                          "tooltip": "Move the root back over its plants (RGBMocap shift: 0.06 s smoothing, 12 cm cap). Leave off for a standing clip: the IK already removes the slide, while the shift follows the weight shift and costs root motion."}),
                "floor_mode": (["auto", "fixed"], {"default": "auto",
                                                   "tooltip": "auto measures the ground from the slow foot samples; fixed uses floor_height for every frame."}),
                "floor_height": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.01,
                                           "tooltip": "Foot joint height of the ground when floor_mode is fixed, in metres."}),
                "pelvis_drop": ("FLOAT", {"default": 0.05, "min": -0.25, "max": 0.25, "step": 0.01,
                                          "tooltip": "How far the root may sink to keep a plant reachable. 0 leaves out-of-reach plants at their residual error; negative sinks the whole clip instead."}),
                "max_knee_flex": ("FLOAT", {"default": 160.0, "min": 90.0, "max": 175.0, "step": 1.0}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "STRING", "TENSOR")
    RETURN_NAMES = ("motion", "report", "ground")
    FUNCTION = "apply"
    CATEGORY = CATEGORY

    def apply(self, motion, body, release=0.65, strength=1.0, plant=True, fix_skate=False,
              floor_mode="auto", floor_height=0.0, pelvis_drop=0.05, max_knee_flex=160.0):
        motion = motionops.require_keys(
            motion, ("rot6d", "shapes", "trans"),
            hint="Motion Foot Contact IK solves a decoded motion: wire FlowHMR Decode Latent (or FlowHMR Load Motion NPZ) into motion")
        with torch.inference_mode():
            result, report = contact.apply_contact_ik(
                motion, body, release=release, strength=strength, plant=plant, deskate=fix_skate,
                floor_mode=floor_mode, floor_height=floor_height, pelvis_drop=pelvis_drop,
                max_knee_flex=max_knee_flex)
        return (result, contact.format_report(report), result["ground"])