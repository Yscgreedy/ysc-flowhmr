"""Measurement nodes: quality numbers for a decoded motion."""

import math

import numpy as np
import torch

from comfy_api.latest import io

from ..flowhmr_core import metrics, motionops, sam2_adapter
from . import _support

CATEGORY = "YSC/FlowHMR/Metrics"

Motion = io.Custom("FLOWHMR_MOTION")
Body = io.Custom("FLOWHMR_BODY")
Camera = io.Custom("FLOWHMR_CAMERA")
Intrinsics = io.Custom("FLOWHMR_INTRINSICS")
Segments = io.Custom("FLOWHMR_SEGMENTS")
Boxes = io.Custom("FLOWHMR_BOXES")
Tensor = io.Custom("TENSOR")
Visibility = io.Custom("FLOWHMR_VISIBILITY")
SubjectProfile = io.Custom("FLOWHMR_SUBJECT_PROFILE")


class FlowHMRMotionMetrics(io.ComfyNode):
    """Report every metric without touching the motion that is measured."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionMetrics",
            display_name="FlowHMR Motion Metrics",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion", tooltip="Decoded motion to measure; floor_mode 'motion' also reads the ground track Motion Foot Contact IK writes."),
                Body.Input("body", tooltip="SMPL-H body the motion was decoded with: skinning, bone lengths and the reprojection all read it."),
                Motion.Input("reference", optional=True),
                io.Combo.Input("floor_mode", options=["auto", "fixed", "motion"], default="auto", optional=True,
                               tooltip="auto measures against the clip's own support plane, so an un-aligned clip does not read as underground; fixed uses floor; motion uses the per-frame ground track Foot Contact IK writes, which is the only plane that stays right when the ground moves."),
                io.Float.Input("floor", default=0.0, min=-10.0, max=10.0, step=0.01, optional=True,
                               tooltip="Ground height in metres, read only when floor_mode is fixed."),
                Camera.Input("camera", optional=True,
                             tooltip="Camera the motion was conditioned on; its rotation is used for the reprojection."),
                Intrinsics.Input("intrinsics", optional=True,
                                 tooltip="Pinhole K in pixels; without it the diagonal focal of the frame is assumed."),
                Segments.Input("segments", optional=True,
                               tooltip="SAM 2.1 person masks; drives the reprojection IoU."),
                io.Int.Input("person", default=0, min=0, max=5, step=1, optional=True),
                Boxes.Input("boxes", optional=True,
                            tooltip="Tracked person boxes, the fallback when there are no masks: overlap of the projected silhouette box instead of a mask IoU."),
                Visibility.Input("visibility", optional=True,
                                 tooltip="Part visibility. Adds an in-frame metric row and restricts the reprojection IoU to frames the whole body is in."),
                SubjectProfile.Input("subject_profile", optional=True,
                                     tooltip="Cross-shot subject profile; its measured height becomes the reprojection reference instead of 1.70 m."),
            ],
            outputs=[
                io.String.Output("report"),
                io.Float.Output("slip_p95_cm"),
                io.Float.Output("penetration_cm"),
                io.Float.Output("jitter"),
                io.Float.Output("body_tilt_deg"),
                io.Float.Output("reprojection_iou"),
                Tensor.Output("reprojection_series"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, reference=None, floor_mode="auto", floor=0.0,
                camera=None, intrinsics=None, segments=None, person=0, boxes=None,
                visibility=None, subject_profile=None) -> io.NodeOutput:
        motion = motionops.require_keys(
            motion, ("rot6d", "shapes"),
            hint="FlowHMR Decode Latent (or FlowHMR Load Motion NPZ) writes the motion this node measures")
        if floor_mode == "motion":
            plane = motionops.require_ground(motion).float()
        elif floor_mode == "fixed":
            plane = float(floor)
        else:
            plane = None
        body = body.to(motion["rot6d"].device)
        masks, person_boxes = None, boxes
        if segments is not None:
            index = int(person)
            count = int(segments["frames"])
            masks = np.stack([sam2_adapter.frame_mask(segments, index, frame) for frame in range(count)])
            person_boxes = segments["mask_boxes"][index]
        rotation = None if camera is None else camera.get("rotation")
        # Skinning a whole clip is pure inference and the largest allocation here.
        if visibility is None:
            visibility = motion.get("visibility")
        with torch.inference_mode():
            values, report = metrics.summarize(motion, body, float(motion.get("fps", 30.0)), plane, reference)
            if visibility is not None:
                split = metrics.summarize_with_visibility(
                    motion, body, visibility, float(motion.get("fps", 30.0)), plane)
                in_frame = split["in_frame"]
                report += (f"\n  in-frame {in_frame['visible_ratio'] * 100:.0f}% of joints | "
                           f"jitter {in_frame['jitter']:.3g} | accel {in_frame['accel_mean']:.3g} "
                           f"m/s^2 | root accel {in_frame['root_accel']:.3g} m/s^2")
            overlap = None
            if masks is not None or person_boxes is not None:
                overlap = metrics.reprojection(body, motion, intrinsics, rotation, masks, person_boxes,
                                               visibility=visibility,
                                               subject_profile=subject_profile)
        iou, series = -1.0, torch.zeros(0)
        if overlap is not None:
            report += (f"\n  reprojection IoU  {overlap['median']:.3f} median  {overlap['p5']:.3f} p5  "
                       f"[{overlap['source']}, {overlap['frames']} frames, body at {overlap['depth_m']:.2f} m "
                       f"for a {overlap['reference_m']:.2f} m reference]")
            if "in_frame_iou" in overlap:
                report += (f"\n  in-frame IoU     {overlap['in_frame_iou']:.3f} over "
                           f"{overlap['in_frame_frames']} frames")
            iou, series = overlap["median"], overlap["series"]
        # Last line on purpose: the rows above are the measurement, this says how
        # far those rows have been checked.
        report += (f"\n  calibration: {values['calibration']['status']} "
                   f"(source: {values['calibration']['source']})")
        return io.NodeOutput(report, values["slip_p95_cm"], values["penetration_max_cm"], values["jitter"],
                             values["body_tilt_median_deg"], float(iou), series)

    # tests/test_metrics_analytic.py and tests/test_motion_contract.py still name the
    # V1 entry point; it is this call under the schema's name.

class FlowHMRScaleToIoU(io.ComfyNode):
    """Pick the body scale whose silhouette matches the person mask best.

    A single view cannot tell a small person close to the camera from a tall one
    far away, so the reconstruction's metric size has no absolute anchor.  What
    it does have is the image: sweeping the shape vector and reprojecting says
    which body height fits the mask, which is the "scale to height" rule a point
    cloud or a retarget rig needs.  The support plane is left untouched - the
    floor does not move when the body is resized - so Floor Align(series) is the
    next node and it pulls the new feet back onto that floor.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRScaleToIoU",
            display_name="FlowHMR Scale To IoU",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                Body.Input("body"),
                Segments.Input("segments"),
                io.Int.Input("person", default=0, min=0, max=5, step=1, optional=True),
                Camera.Input("camera", optional=True),
                Intrinsics.Input("intrinsics", optional=True),
                io.Float.Input("min_scale", default=0.9, min=0.5, max=1.5, step=0.01, optional=True),
                io.Float.Input("max_scale", default=1.1, min=0.5, max=1.5, step=0.01, optional=True),
                io.Int.Input("steps", default=7, min=3, max=21, step=2, optional=True,
                             tooltip="Coarse grid over the range; the best cell is then bisected by refine."),
                io.Int.Input("refine", default=4, min=0, max=10, step=1, optional=True,
                             tooltip="Ternary search steps around the best coarse cell; 0 keeps the grid answer."),
            ],
            outputs=[
                Motion.Output("motion"),
                io.Float.Output("scale"),
                io.Float.Output("iou"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, segments, person=0, camera=None, intrinsics=None,
                min_scale=0.9, max_scale=1.1, steps=7, refine=4) -> io.NodeOutput:
        body = body.to(motion["rot6d"].device)
        index = int(person)
        frames = int(segments["frames"])
        masks = np.stack([sam2_adapter.frame_mask(segments, index, frame) for frame in range(frames)])
        boxes = segments["mask_boxes"][index]
        rotation = None if camera is None else camera.get("rotation")

        pbar = _support.Progress(max(int(steps), 3) + int(refine) + 1)

        def score(factor):
            scaled = motionops.scale_body(motion, body, factor)
            with torch.inference_mode():
                overlap = metrics.reprojection(
                    body, scaled, intrinsics, rotation, masks, boxes,
                    max_frames=24, raster_scale=0.5,
                )
            pbar.update()
            return float(overlap["median"])

        grid = np.linspace(float(min_scale), float(max_scale), max(int(steps), 3))
        curve = [(round(float(factor), 4), score(float(factor))) for factor in grid]
        best_scale, best_iou = max(curve, key=lambda item: item[1])
        if refine:
            span = float(grid[1] - grid[0])
            low = max(float(min_scale), best_scale - span)
            high = min(float(max_scale), best_scale + span)
            phi = (math.sqrt(5.0) - 1.0) * 0.5
            left = high - phi * (high - low)
            right = low + phi * (high - low)
            f_left = score(left)
            f_right = score(right)
            for _ in range(int(refine) - 1):
                if f_left < f_right:
                    low = left
                    left = right
                    f_left = f_right
                    right = low + phi * (high - low)
                    f_right = score(right)
                else:
                    high = right
                    right = left
                    f_right = f_left
                    left = high - phi * (high - low)
                    f_left = score(left)
            middle = (low + high) * 0.5
            value = score(middle)
            candidates = [(left, f_left), (right, f_right), (middle, value)]
            cand_scale, cand_iou = max(candidates, key=lambda item: item[1])
            if cand_iou > best_iou:
                best_scale, best_iou = cand_scale, cand_iou
        scaled = motionops.scale_body(motion, body, best_scale)
        height = motionops.body_height(scaled, body)
        report = (f"scale to IoU | best {best_scale:.3f} at IoU {best_iou:.3f} | "
                  f"body {motionops.body_height(motion, body):.3f} -> {height:.3f} m | "
                  f"{frames} frames, {len(curve)} coarse + {int(refine)} refined probes")
        report += "\n  curve: " + "  ".join(f"{factor:.2f}:{value:.3f}" for factor, value in curve)
        report += "\n  ground kept: the floor does not move with the body, so Floor Align(series) is next."
        return io.NodeOutput(scaled, round(float(best_scale), 4), round(float(best_iou), 4), report)
