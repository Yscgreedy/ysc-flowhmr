"""Causal full-body crop boxes for partly visible people.

Ported from the desktop runtime module sam2_body_boxes (Apache-2.0), same policy
(BODY_POLICY_VERSION causal_union_nohold_v2): no held crop.  Every frame follows
the current visible mask; body SCALE comes from the most recent reliable
full-body observation, never a stale POSITION.  Height is trusted and unlimited,
width is bounded by the arm-span prior, and a mask that grows past that bound on
one side pulls the stale opposite side in.

Why it matters here: SAM 3D Body needs a body-sized crop.  Handing it a tight box
around the visible half of somebody standing behind another dancer makes the
estimator invent a smooth generic motion, which is exactly the artifact the
crossing path exists to remove.
"""

from dataclasses import dataclass

import numpy as np

BODY_POLICY_VERSION = "causal_union_nohold_v2"
# Arm span is about body height, so crop width is bounded by the trusted height.
ARM_SPAN_RATIO = 1.05


@dataclass(frozen=True)
class BodyBoxes:
    boxes: np.ndarray
    states: np.ndarray
    references: np.ndarray
    ready: np.ndarray


def _valid(boxes):
    return np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)


def _union(first, second):
    return np.concatenate((np.minimum(first[:2], second[:2]),
                           np.maximum(first[2:], second[2:])))


def _body_scale_box(reference, mask, extent):
    """Body-scale crop centred on the current mask; returns (box, clamped)."""
    mask_size = mask[2:] - mask[:2]
    height = float(max(extent[1], mask_size[1]))
    limit = height * ARM_SPAN_RATIO
    requested = float(max(extent[0], mask_size[0]))
    centre = float((mask[0] + mask[2]) * 0.5)
    top = float(min(reference[1], mask[1]))
    bottom = float(max(reference[3], mask[3]))
    if requested <= limit or mask_size[0] > limit:
        width = requested
        clamped = False
    else:
        left_overflow = max(0.0, float(reference[0] - mask[0]))
        right_overflow = max(0.0, float(mask[2] - reference[2]))
        width = limit
        clamped = True
        if right_overflow > 0 and left_overflow <= 0:
            box = np.asarray([mask[2] - width, top, mask[2], bottom], dtype=np.float32)
            return _union(box, mask), clamped
        if left_overflow > 0 and right_overflow <= 0:
            box = np.asarray([mask[0], top, mask[0] + width, bottom], dtype=np.float32)
            return _union(box, mask), clamped
    box = np.asarray([centre - width * 0.5, top, centre + width * 0.5, bottom], dtype=np.float32)
    return _union(box, mask), clamped


def build(mask_boxes, reliable, detector_boxes=None):
    """Full-body crop boxes using only observations up to each frame.

    mask_boxes: (T, 4) current visible mask bounds, NaN rows when absent.
    reliable:   (T,) full-body visibility flags from the segmentation step.
    detector_boxes: optional (T, 4) matched raw boxes, unioned in and used when
        the mask is missing.
    """
    masks = np.asarray(mask_boxes, dtype=np.float32)
    count = len(masks)
    flags = np.asarray(reliable, dtype=bool)
    if flags.shape != (count,):
        raise ValueError("reliable must contain one flag per frame")
    detectors = (np.full_like(masks, np.nan) if detector_boxes is None
                 else np.asarray(detector_boxes, dtype=np.float32))
    has_mask, has_detector = _valid(masks), _valid(detectors)
    reliable = flags & has_mask
    boxes = np.full_like(masks, np.nan)
    references = np.full_like(masks, np.nan)
    states = np.empty(count, dtype="<U10")
    ready = np.zeros(count, dtype=bool)
    reference = extent = last = None
    for frame in range(count):
        if reference is None and not reliable[frame]:
            if has_mask[frame]:
                boxes[frame] = masks[frame]
            states[frame] = "not_ready"
            continue
        if reliable[frame]:
            box = _union(masks[frame], detectors[frame]) if has_detector[frame] else masks[frame].copy()
            reference, extent = box.copy(), box[2:] - box[:2]
            boxes[frame], states[frame] = box, "visible"
        elif has_mask[frame]:
            boxes[frame], _clamped = _body_scale_box(reference, masks[frame], extent)
            states[frame] = "estimated"
        elif has_detector[frame]:
            boxes[frame] = detectors[frame].copy()
            states[frame] = "detector"
        else:
            boxes[frame] = np.array(last if last is not None else reference, dtype=np.float32)
            states[frame] = "fallback"
        references[frame] = reference
        ready[frame] = True
        last = boxes[frame].copy()
    return BodyBoxes(boxes, states, references, ready)


def summarize(result):
    states, counts = np.unique(result.states, return_counts=True)
    ready = int(np.count_nonzero(result.ready))
    first = int(np.argmax(result.ready)) if result.ready.any() else -1
    detail = " ".join(f"{name} {count}" for name, count in zip(states, counts))
    return f"ready {ready}/{len(result.ready)} first {first} | {detail}"
