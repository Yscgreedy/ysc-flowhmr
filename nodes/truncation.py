"""Truncation nodes: part visibility and the cross-shot subject profile."""

import numpy as np
import torch

from comfy_api.latest import io

from ..flowhmr_core import sam2_adapter, truncation
from . import _support

CATEGORY = "YSC/FlowHMR/Perception"

MOTION = io.Custom("FLOWHMR_MOTION")
BODY = io.Custom("FLOWHMR_BODY")
SEGMENTS = io.Custom("FLOWHMR_SEGMENTS")
BOXES = io.Custom("FLOWHMR_BOXES")
VISIBILITY = io.Custom("FLOWHMR_VISIBILITY")
SUBJECT_PROFILE = io.Custom("FLOWHMR_SUBJECT_PROFILE")


class FlowHMRVisibilityMask(io.ComfyNode):
    """Per-part visibility scores for a shot whose subject leaves the frame."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRVisibilityMask",
            display_name="FlowHMR Part Visibility",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image", tooltip="Frames the boxes were tracked on; its resolution is the boundary reference."),
                SEGMENTS.Input("segments", optional=True,
                               tooltip="SAM 2.1 person masks. Feed this or boxes, not both; the person selector picks the subject."),
                BOXES.Input("boxes", optional=True,
                            tooltip="Tracked or virtual full-body boxes, the fallback when no SAM 2 mask is wired."),
                io.Int.Input("person", default=0, min=0, max=5, step=1, optional=True),
                io.Float.Input("margin_ratio", default=0.02, min=0.0, max=0.25, step=0.005, optional=True,
                               tooltip="Boundary band as a fraction of image width/height; a box inside it is treated as truncated."),
            ],
            outputs=[
                VISIBILITY.Output("visibility"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, image, segments=None, boxes=None, person=0, margin_ratio=0.02) -> io.NodeOutput:
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        foreign = None
        if segments is not None:
            index = int(person)
            if index >= segments["areas"].shape[0]:
                raise IndexError(f"segments hold {segments['areas'].shape[0]} people, cannot take person {index}")
            tracks = np.asarray(segments["mask_boxes"][index], dtype=np.float32)
            width, height = int(segments["width"]), int(segments["height"])
            foreign = segments.get("foreign")
            if foreign is not None:
                foreign = np.asarray(foreign)[index]
            elif segments["areas"].shape[0] > 1:
                foreign = sam2_adapter.foreign_fraction(segments)[index]
        elif boxes is not None:
            tracks = _support.boxes_to_xyxy(boxes, width, height, clamp=False).numpy()
        else:
            raise ValueError("wire SAM 2.1 segments or tracked boxes: visibility needs a person box per frame")
        visibility = truncation.compute_visibility(
            tracks, (width, height), foreign=foreign, margin_ratio=float(margin_ratio))
        return io.NodeOutput(visibility, _visibility_report(visibility))


class FlowHMRSubjectProfile(io.ComfyNode):
    """Median shapes and proportions that may cross a shot boundary."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRSubjectProfile",
            display_name="FlowHMR Subject Profile",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion", tooltip="Decoded motion whose shapes carry the subject's betas."),
                BODY.Input("body", tooltip="SMPL-H body the motion was decoded with: the proportions come from its shaped neutral template."),
                VISIBILITY.Input("visibility", optional=True,
                                 tooltip="Part visibility; only in-frame / high-confidence frames vote on the median shape. Unwired, the whole clip votes."),
                io.Boolean.Input("include_floor_ref", default=True, optional=True,
                                 tooltip="Carry the motion's ground track median as the cross-shot floor reference."),
                io.Boolean.Input("include_lower_prior", default=True, optional=True,
                                 tooltip="Carry the first and last lower-body-visible pose as the lower-body seed."),
            ],
            outputs=[
                SUBJECT_PROFILE.Output("subject_profile"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, visibility=None, include_floor_ref=True,
                include_lower_prior=True) -> io.NodeOutput:
        if visibility is None:
            visibility = motion.get("visibility")
        floor_ref = None
        if include_floor_ref:
            ground = motion.get("ground")
            if torch.is_tensor(ground) and ground.numel():
                floor_ref = round(float(ground.float().median()), 6)
            elif ground is not None and np.asarray(ground).size:
                floor_ref = round(float(np.median(np.asarray(ground, dtype=np.float32))), 6)
        profile = truncation.extract_subject_profile(
            motion, body, visibility=visibility, floor_ref=floor_ref)
        if not include_floor_ref:
            profile["floor_ref"] = None
        if not include_lower_prior:
            profile["lower_prior"] = None
        return io.NodeOutput(profile, _profile_report(profile))


def _visibility_report(visibility):
    edge = np.asarray(visibility["edge_truncated"], dtype=bool)
    names = ("left", "top", "right", "bottom")
    edges = ", ".join(f"{name} {int(edge[:, index].sum())}" for index, name in enumerate(names))
    parts = " ".join(f"{part} {float(np.mean(visibility[part])):.2f}"
                     for part in truncation.VISIBILITY_PARTS)
    return (f"visibility | {len(edge)} frames | in-frame {float(np.mean(visibility['in_frame'])):.2f} | "
            f"edges {edges} | {parts}")


def _profile_report(profile):
    proportions = profile["proportions"]
    floor = profile.get("floor_ref")
    floor_text = "-" if floor is None else f"{float(floor):+.3f}"
    return (f"subject profile | height {proportions['height_m']:.3f} m | "
            f"shoulder {proportions['shoulder_width_m']:.3f} m | "
            f"head-pelvis {proportions['head_to_pelvis_m']:.3f} m | "
            f"shapes |{float(profile['shapes'].abs().mean()):.4f}| | "
            f"floor {floor_text} | "
            f"lower prior {'yes' if profile.get('lower_prior') else 'no'}")
