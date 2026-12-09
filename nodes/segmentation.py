"""SAM 2.1 segmentation nodes: identity that survives two people crossing."""

import numpy as np
import torch

from comfy_api.latest import io

from ..flowhmr_core import body_boxes, paths as core_paths, sam2_adapter
from . import _cache, _support

CATEGORY = "YSC/FlowHMR/Perception"
PALETTE = ((0.20, 1.00, 0.35), (0.30, 0.55, 1.00), (1.00, 0.65, 0.15),
           (1.00, 0.30, 0.55), (0.65, 0.35, 1.00), (0.20, 0.95, 0.95))

SAM2 = io.Custom("FLOWHMR_SAM2")
SEGMENTS = io.Custom("FLOWHMR_SEGMENTS")
DETECTIONS = io.Custom("FLOWHMR_DETECTIONS")
BOXES = io.Custom("FLOWHMR_BOXES")
SUBJECT_PROFILE = io.Custom("FLOWHMR_SUBJECT_PROFILE")


class SAM2Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SAM2Loader",
            display_name="SAM 2.1 Loader",
            category=CATEGORY,
            inputs=[
                io.Combo.Input("checkpoint",
                               options=_support.model_choices(core_paths.FOLDER_PERCEPTION, core_paths.SAM2_CKPT)),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto"),
            ],
            outputs=[
                SAM2.Output("sam2"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, checkpoint, device) -> io.NodeOutput:
        path = _support.resolve_model_file(core_paths.FOLDER_PERCEPTION, checkpoint, core_paths.SAM2_CKPT)
        path = _support.require(path, f"SAM 2.1 checkpoint not found under models/{core_paths.FOLDER_PERCEPTION}")
        target = _support.torch_device(device)
        key = ("sam2", path, str(target))
        model = _cache.get(key) or _cache.put(key, sam2_adapter.load_predictor(path, target))
        return io.NodeOutput(model, f"sam 2.1 | {path} | {target}")


class FlowHMRSAM2Segment(io.ComfyNode):
    """Propagate one box per person from an anchor frame; keeps ids through a crossing."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRSAM2Segment",
            display_name="SAM 2.1 Person Segment",
            category=CATEGORY,
            inputs=[
                SAM2.Input("sam2"),
                io.Image.Input("image"),
                DETECTIONS.Input("detections", optional=True,
                                 tooltip="All-person detections, read when boxes is not wired."),
                io.Int.Input("anchor_frame", default=-1, min=-1, max=4095, step=1,
                             tooltip="-1 picks the opening frame where the people are furthest apart."),
                io.Int.Input("people", default=0, min=0, max=len(PALETTE), step=1,
                             tooltip="0 keeps every person found in the opening frames, up to the limit."),
                io.Combo.Input("precision", options=["bfloat16", "float32"], default="bfloat16"),
                BOXES.Input("boxes", optional=True,
                            tooltip="Tracked subject boxes from Person Tracker. When wired, only this subject is segmented as person 0 (faster and avoids multi-person index mismatch)."),
                io.Boolean.Input("offload_after", default=False, optional=True,
                                 tooltip="Move SAM 2.1 weights back to CPU after segmentation."),
            ],
            outputs=[
                SEGMENTS.Output("segments"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, sam2, image, detections=None, anchor_frame=-1, people=0,
                precision="bfloat16", boxes=None, offload_after=False) -> io.NodeOutput:
        frames = _support.frames_view(image)
        if boxes is not None:
            height, width = frames[0].shape[:2]
            box_arr = _support.boxes_to_xyxy(boxes, width, height).numpy()
            count = len(frames)
            anchor = 0 if int(anchor_frame) < 0 else min(max(int(anchor_frame), 0), count - 1)
            row = min(anchor, len(box_arr) - 1)
            prompts = box_arr[row:row + 1].astype(np.float32)
            anchor_boxes = prompts
        elif detections is not None:
            count = min(len(frames), len(detections))
            boxes_by_frame = [detections[index]["boxes"].detach().cpu().numpy() for index in range(count)]
            wanted = int(people) or _people(boxes_by_frame)
            anchor = int(anchor_frame) if anchor_frame >= 0 else _auto_anchor(boxes_by_frame, wanted)
            anchor = min(max(anchor, 0), count - 1)
            prompts = _prompts(boxes_by_frame[anchor], wanted)
            anchor_boxes = boxes_by_frame[anchor]
        else:
            raise ValueError("FlowHMRSAM2Segment needs either boxes (tracked subject) or detections")
        if len(prompts) == 0:
            raise RuntimeError(f"no person detected on frame {anchor}: nothing to segment")
        if len(prompts) > sam2_adapter.MAX_PEOPLE:
            raise RuntimeError(f"{len(prompts)} people asked for, the limit is {sam2_adapter.MAX_PEOPLE}")
        target = getattr(sam2, "device", _support.torch_device("auto"))
        if str(target) == "cpu":
            target = _support.torch_device("auto")
        sam2.to(target)
        try:
            segments = sam2_adapter.segment_with_fallback(sam2, frames, anchor, prompts, precision)
        finally:
            if offload_after:
                sam2.to("cpu")
                _support.free_memory()
        guard = sam2_adapter.guard_collisions(segments)
        segments["detection_boxes"] = anchor_boxes
        lines = [f"people {len(prompts)} | anchor {segments['anchor']}/{count} | "
                 f"size {segments['width']}x{segments['height']} | {segments['precision']} | "
                 f"worst overlap {guard['worst_iou']:.2f}/{guard['worst_cover']:.2f} | "
                 f"{_frame_source(segments)}"]
        for index in range(len(prompts)):
            covered = int(segments["areas"][index].sum())
            lines.append(f"  person {index}: prompt {[round(float(v), 1) for v in prompts[index]]} "
                         f"visible {int((segments['areas'][index] > 0).sum())}/{count} frames, "
                         f"{covered / 1e6:.2f} Mpx total")
        return io.NodeOutput(segments, "\n".join(lines))


class FlowHMRMaskBodyBoxes(io.ComfyNode):
    """Turn one person's SAM 2.1 masks into body-sized crops the estimator can use."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMaskBodyBoxes",
            display_name="SAM 2.1 Body Boxes",
            category=CATEGORY,
            inputs=[
                SEGMENTS.Input("segments"),
                io.Int.Input("person", default=0, min=0, max=len(PALETTE) - 1, step=1),
                BOXES.Input("detector_boxes", optional=True,
                            tooltip="Tracked boxes for this person; unioned into reliable frames."),
                SUBJECT_PROFILE.Input("subject_profile", optional=True,
                                      tooltip="Cross-shot subject proportions. A truncated frame is scaled from them instead of waiting for a full-body frame that never comes."),
                io.Boolean.Input("allow_virtual", default=True, optional=True,
                                 tooltip="When a frame touches the image edge, emit an unclamped virtual full-body crop instead of a tight half-body crop. Off restores the historical policy exactly."),
            ],
            outputs=[
                BOXES.Output("boxes"),
                io.String.Output("report"),
                io.Mask.Output("mask"),
            ],
        )

    @classmethod
    def execute(cls, segments, person, detector_boxes=None, subject_profile=None,
                allow_virtual=True) -> io.NodeOutput:
        index = int(person)
        if index >= segments["areas"].shape[0]:
            raise IndexError(f"segments hold {segments['areas'].shape[0]} people, cannot take person {index}")
        _annotate(segments)
        result = body_boxes.build(
            segments["mask_boxes"][index], segments["reliable"][index],
            None if detector_boxes is None else detector_boxes.detach().cpu().numpy(),
            image_size=(segments["width"], segments["height"]),
            subject_profile=subject_profile,
            fps=float(segments.get("fps", 30.0)),
            allow_virtual=bool(allow_virtual))
        boxes = np.array(result.boxes, dtype=np.float32, copy=True)
        if not result.ready.any():
            raise RuntimeError(f"person {index} never reached a reliable full-body frame; "
                               "try another anchor frame or drop the SAM 2 path for this clip")
        ready = np.flatnonzero(result.ready)
        boxes[: ready[0]] = boxes[ready[0]]
        masks = np.stack([sam2_adapter.frame_mask(segments, index, frame).astype(np.float32)
                          for frame in range(segments["frames"])], axis=0)
        report = (f"{body_boxes.summarize(result)} | anchor {segments['anchor']} | "
                  f"masks {body_boxes.BODY_POLICY_VERSION}")
        return io.NodeOutput(torch.from_numpy(boxes), report, torch.from_numpy(masks))


class FlowHMRMaskOverlay(io.ComfyNode):
    """Tint one person's mask over the frames, to check identity before sampling."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMaskOverlay",
            display_name="SAM 2.1 Mask Overlay",
            category="YSC/FlowHMR/Visualize",
            inputs=[
                SEGMENTS.Input("segments"),
                io.Image.Input("image"),
                io.Int.Input("person", default=0, min=0, max=len(PALETTE) - 1, step=1),
                io.Float.Input("alpha", default=0.45, min=0.0, max=1.0, step=0.05),
            ],
            outputs=[
                io.Image.Output("image"),
            ],
        )

    @classmethod
    def execute(cls, segments, image, person, alpha) -> io.NodeOutput:
        _annotate(segments)
        frames = _support.frames_view(image)
        colour = np.asarray(PALETTE[int(person) % len(PALETTE)], dtype=np.float32)
        result = []
        for frame in range(min(len(frames), segments["frames"])):
            canvas = frames[frame].astype(np.float32) / 255.0
            mask = sam2_adapter.frame_mask(segments, int(person), frame)
            canvas[mask] = canvas[mask] * (1.0 - alpha) + colour * alpha
            box = segments["mask_boxes"][int(person), frame]
            if np.isfinite(box).all():
                _outline(canvas, box, colour)
            result.append(np.clip(canvas * 255.0, 0, 255).astype(np.uint8))
        return io.NodeOutput(_support.frames_to_image(result))


def _outline(canvas, box, colour):
    height, width = canvas.shape[:2]
    left, top, right, bottom = [int(round(value)) for value in box]
    left, top = max(left, 0), max(top, 0)
    right, bottom = min(right, width), min(bottom, height)
    if right <= left or bottom <= top:
        return
    thickness = max(1, min(height, width) // 400)
    canvas[top:top + thickness, left:right] = colour
    canvas[bottom - thickness:bottom, left:right] = colour
    canvas[top:bottom, left:left + thickness] = colour
    canvas[top:bottom, right - thickness:right] = colour


def _annotate(segments):
    """Cache the two derived arrays on the segments dict for the next node."""
    if "reliable" in segments:
        return
    segments["foreign"] = sam2_adapter.foreign_fraction(segments)
    segments["reliable"] = sam2_adapter.reliability(segments, segments["foreign"])


def _frame_source(segments):
    """Which frames the masks came out of: a lossy re-encode moves the mask box."""
    source = segments["frame_source"]
    written = segments["frame_bytes"]
    if not written:
        return f"mask frames {source}"
    return f"mask frames {source} {written / 2 ** 20:.1f} MB temp"


def _people(boxes_by_frame):
    counts = [len(boxes) for boxes in boxes_by_frame[:24]] or [0]
    return max(1, min(max(counts), sam2_adapter.MAX_PEOPLE))


def _auto_anchor(boxes_by_frame, people):
    best, best_score = 0, -1.0
    for frame, boxes in enumerate(boxes_by_frame[:24]):
        if len(boxes) < people:
            continue
        picked = _prompts(boxes, people)
        score = (min(sam2_adapter.separation(picked[i], picked[j])
                     for i in range(len(picked)) for j in range(i + 1, len(picked)))
                 if len(picked) > 1 else 1.0)
        if score > best_score:
            best, best_score = frame, score
    return best


def _prompts(boxes, people):
    boxes = np.asarray(boxes, dtype=np.float32)
    if len(boxes) == 0:
        return []
    if len(boxes) > people:
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[np.argsort(-area)[:people]]
    return boxes[np.argsort(boxes[:, 0])]
