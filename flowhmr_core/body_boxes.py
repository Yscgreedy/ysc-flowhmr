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

A second failure is a shot that never contains a full body at all: a waist-up
interview, a close-up, a dancer whose feet never enter the frame.  The legacy
policy waited for a reliable full-body frame and marked the whole clip
``not_ready``.  `extrapolate_virtual_boxes` instead measures the body from the
current shot's visible pixels and the subject's own proportions and extends the
crop beyond the image edge, so the estimator still receives a full-body frame.
The virtual scale and centre are passed through a causal One-Euro filter so a
breath or a raised arm cannot make the crop pump.
"""

from dataclasses import dataclass

import numpy as np

from .truncation import _size_for_boxes, edge_contact

BODY_POLICY_VERSION = "causal_union_nohold_v2"
# Arm span is about body height, so crop width is bounded by the trusted height.
ARM_SPAN_RATIO = 1.05
# A full-body crop is narrower than the arm span: arms at the sides need roughly
# half the body height, and a little padding keeps the hands inside the crop.
VIRTUAL_WIDTH_RATIO = 0.55
VIRTUAL_WIDTH_PADDING = 1.06
VIRTUAL_HEIGHT_PADDING = 1.04
VIRTUAL_DEFAULT_HEAD_TO_PELVIS = 0.48
VIRTUAL_DEFAULT_SHOULDER_WIDTH = 0.24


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


class OneEuroFilter:
    """Causal low-pass whose cutoff rises with the signal's own speed.

    The standard One-Euro filter: a slow signal gets a low cutoff and is
    smoothed hard, a fast one raises its cutoff and keeps its edge.  It is
    causal on purpose - a body-size track cannot use a frame that has not
    arrived - and it works on a scalar or on the last axis of a vector.

    ``fps`` is the sampling rate when timestamps are not supplied.  ``reset``
    clears the state so one clip's last sample cannot seed the next.
    """

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0, fps=30.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.fps = float(fps) if float(fps) > 0.0 else 30.0
        self.reset()

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-9))

    def reset(self):
        self._value = None
        self._derivative = None
        self._stamp = None
        return self

    def __call__(self, value, timestamp=None):
        current = np.asarray(value, dtype=np.float64)
        dtype = np.asarray(value).dtype
        if self._value is None:
            self._value = current.copy()
            self._derivative = np.zeros_like(current)
            self._stamp = timestamp
            return current.astype(dtype, copy=False)
        if timestamp is None:
            dt = 1.0 / self.fps
            self._stamp = None
        else:
            dt = 1.0 / self.fps if self._stamp is None else max(float(timestamp) - self._stamp, 1e-6)
            self._stamp = timestamp
        derivative = (current - self._value) / dt
        alpha_d = self._alpha(self.d_cutoff, dt)
        self._derivative = alpha_d * derivative + (1.0 - alpha_d) * self._derivative
        cutoff = self.min_cutoff + self.beta * np.abs(self._derivative)
        alpha = self._alpha(cutoff, dt)
        self._value = alpha * current + (1.0 - alpha) * self._value
        return self._value.astype(dtype, copy=False)

    def filter(self, series, timestamps=None):
        """Filter one sequence along axis 0 and return a copy in its own dtype."""
        array = np.asarray(series)
        self.reset()
        rows = []
        for index in range(len(array)):
            stamp = None if timestamps is None else timestamps[index]
            rows.append(self(array[index], stamp))
        return np.stack(rows, axis=0).astype(array.dtype, copy=False)


def detect_edge_truncation(mask_boxes, image_size, margin_ratio=0.02):
    """(T, 4) bool left/top/right/bottom boundary contact for every frame.

    A box whose edge is within ``margin_ratio`` of the image edge is touching
    it: the person continues outside the frame there, so this is not a
    trustworthy full-body observation.  Missing boxes are all False.
    """
    return edge_contact(np.asarray(mask_boxes, dtype=np.float32), image_size, margin_ratio)


def _interp(values):
    """Fill NaNs from the nearest valid samples, holding the ends."""
    array = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(array)
    if not valid.any():
        return np.zeros_like(array)
    if valid.all():
        return array
    index = np.arange(len(array))
    return np.interp(index, index[valid], array[valid])


def _proportions(subject_profile):
    """Anatomical ratios as fractions of height, profile first and fallback second."""
    if subject_profile and isinstance(subject_profile.get("proportions"), dict):
        values = subject_profile["proportions"]
        height = float(values.get("height_m") or 0.0)
        if height > 1e-3:
            head = values.get("head_to_pelvis_m")
            shoulder = values.get("shoulder_width_m")
            ankle = values.get("pelvis_to_ankle_m")
            return {
                "head": float(head) / height if head else VIRTUAL_DEFAULT_HEAD_TO_PELVIS,
                "head_joint": float(head) / height if head else VIRTUAL_DEFAULT_HEAD_TO_PELVIS,
                "shoulder": float(shoulder) / height if shoulder else VIRTUAL_DEFAULT_SHOULDER_WIDTH,
                "ankle": float(ankle) / height if ankle else 0.51,
            }
    return {"head": VIRTUAL_DEFAULT_HEAD_TO_PELVIS,
            "head_joint": VIRTUAL_DEFAULT_HEAD_TO_PELVIS,
            "shoulder": VIRTUAL_DEFAULT_SHOULDER_WIDTH,
            "ankle": 0.51}


def _keypoint_height(keypoints_2d, ratios):
    """Full-body height in pixels from head/pelvis or shoulder landmarks."""
    points = np.asarray(keypoints_2d, dtype=np.float64)
    if points.ndim == 2:
        points = points[None]
    if points.ndim != 3 or points.shape[-1] < 2:
        return None

    def column(index):
        if index >= points.shape[1]:
            return np.full(points.shape[0], np.nan)
        return points[:, index]

    head, pelvis = column(15), column(0)
    shoulder_a, shoulder_b = column(16), column(17)
    estimates = []
    span = np.abs(head[:, 1] - pelvis[:, 1])
    good = np.isfinite(span) & (span > 2.0)
    if good.any():
        estimates.append(np.nanmedian(span[good] / max(ratios["head_joint"], 0.08)))
    width = np.linalg.norm(shoulder_a - shoulder_b, axis=-1)
    good = np.isfinite(width) & (width > 2.0)
    if good.any():
        estimates.append(np.nanmedian(width[good] / max(ratios["shoulder"], 0.05)))
    return float(estimates[0]) if estimates else None


def extrapolate_virtual_boxes(mask_boxes, image_size, *, keypoints_2d=None, subject_profile=None,
                              margin_ratio=0.02, fps=30.0, min_cutoff=1.0, beta=0.05):
    """Unclamped full-body crops for frames whose person leaves the image.

    Returns ``(boxes, virtual)``: ``boxes`` is (T, 4) float32 and ``virtual`` is
    (T,) bool for every frame that touched an image edge and was extrapolated.
    Non-virtual frames keep the input box bit for bit.

    The scale is measured in *this shot's* pixels.  Head-to-pelvis or shoulder
    landmarks are divided by the subject's own proportion ratio; without them
    the visible mask geometry is divided by the same ratios, falling back to
    head-to-pelvis 0.48 and shoulder width 0.24 of height.  The result is then
    padded and allowed to cross the image edge: a waist-up frame with a
    ``y2 > height`` crop is a full body to the estimator, not a torso to zoom
    into.  Scale and centre are One-Euro filtered over time, causally.
    """
    boxes = np.asarray(mask_boxes, dtype=np.float32)
    if boxes.ndim == 3:
        boxes = boxes[0]
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"mask_boxes must be (T, 4), got {boxes.shape}")
    count = len(boxes)
    virtual = np.zeros(count, dtype=bool)
    width, height = _size_for_boxes(image_size, boxes)
    if width <= 0 or height <= 0:
        raise ValueError(f"image_size must be positive, got {image_size!r}")
    valid = _valid(boxes)
    edge = detect_edge_truncation(boxes, (width, height), margin_ratio)
    virtual = valid & edge.any(axis=1)
    if not virtual.any():
        return boxes.copy(), virtual

    ratios = _proportions(subject_profile)
    landmarks = None
    if keypoints_2d is not None:
        landmarks = np.asarray(keypoints_2d, dtype=np.float64)
        finite = landmarks[np.isfinite(landmarks)]
        if finite.size and float(np.max(np.abs(finite))) <= 1.5:
            landmarks = landmarks.copy()
            landmarks[..., 0] *= width
            landmarks[..., 1] *= height
    kp_height = _keypoint_height(landmarks, ratios) if landmarks is not None else None
    height_est = np.full(count, np.nan, dtype=np.float64)
    centre_x = np.full(count, np.nan, dtype=np.float64)
    centre_y = np.full(count, np.nan, dtype=np.float64)
    for frame in np.flatnonzero(virtual):
        x1, y1, x2, y2 = [float(value) for value in boxes[frame]]
        visible_w, visible_h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        left, top, right, bottom = edge[frame]
        if kp_height is not None:
            estimate = kp_height
        elif bottom and not top:
            # A waist-up frame is roughly head-to-pelvis; a little more visible
            # body only makes the estimate taller, never shorter.
            estimate = max(visible_h / max(ratios["head"], 0.20),
                           visible_w / max(ratios["shoulder"] * 1.8, 0.45))
        elif top and not bottom:
            estimate = max(visible_h / max(1.0 - ratios["head"] * 0.55, 0.55),
                           visible_w / max(ratios["shoulder"] * 1.8, 0.45))
        elif top and bottom:
            estimate = max(visible_h, visible_w / 0.45)
        else:
            estimate = visible_h
        if landmarks is not None and landmarks.ndim == 3 and landmarks.shape[0] > frame:
            pelvis, hips = landmarks[frame, 0], landmarks[frame, [1, 2]]
            value = float(np.nanmean(hips[:, 0])) if np.isfinite(hips[:, 0]).any() else float(pelvis[0])
            if np.isfinite(value):
                centre_x[frame] = value
        if not np.isfinite(centre_x[frame]):
            centre_x[frame] = (x1 + x2) * 0.5
        estimate = max(estimate, visible_h)
        height_est[frame] = estimate
        if bottom and not top:
            centre_y[frame] = y1 + estimate * 0.5
        elif top and not bottom:
            centre_y[frame] = y2 - estimate * 0.5
        else:
            centre_y[frame] = (y1 + y2) * 0.5

    height_est = _interp(height_est)
    centre_x = _interp(centre_x)
    centre_y = _interp(centre_y)
    smooth_h = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, fps=fps).filter(height_est)
    smooth_x = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, fps=fps).filter(centre_x)
    smooth_y = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, fps=fps).filter(centre_y)

    result = boxes.copy()
    pad = max(1.0, 0.01 * float(np.nanmax(smooth_h)))
    for frame in np.flatnonzero(virtual):
        x1, y1, x2, y2 = [float(value) for value in boxes[frame]]
        full_h = max(float(smooth_h[frame]) * VIRTUAL_HEIGHT_PADDING, y2 - y1)
        full_w = max(x2 - x1, full_h * VIRTUAL_WIDTH_RATIO) * VIRTUAL_WIDTH_PADDING
        cx = float(smooth_x[frame])
        cy = float(smooth_y[frame])
        left, top, right, bottom = edge[frame]
        new_x1, new_x2 = cx - full_w * 0.5, cx + full_w * 0.5
        new_y1, new_y2 = cy - full_h * 0.5, cy + full_h * 0.5
        # The whole point is a crop the estimator can treat as a full body:
        # make the truncated direction reach past the image edge even when the
        # visible fraction happened to equal the estimated height.
        if bottom:
            new_y2 = max(new_y2, height + pad)
            new_y1 = min(new_y1, new_y2 - full_h)
        if top:
            new_y1 = min(new_y1, -pad)
            new_y2 = max(new_y2, new_y1 + full_h)
        if left:
            new_x1 = min(new_x1, -pad)
            new_x2 = max(new_x2, new_x1 + full_w)
        if right:
            new_x2 = max(new_x2, width + pad)
            new_x1 = min(new_x1, new_x2 - full_w)
        result[frame] = np.asarray([new_x1, new_y1, new_x2, new_y2], dtype=np.float32)
    return result, virtual


def build(mask_boxes, reliable, detector_boxes=None, *, image_size=None, keypoints_2d=None,
          subject_profile=None, fps=30.0, allow_virtual=False):
    """Full-body crop boxes using only observations up to each frame.

    mask_boxes: (T, 4) current visible mask bounds, NaN rows when absent.
    reliable:   (T,) full-body visibility flags from the segmentation step.
    detector_boxes: optional (T, 4) matched raw boxes, unioned in and used when
        the mask is missing.

    With ``image_size`` and ``allow_virtual=True`` the policy becomes
    edge-aware: a box touching an image edge is not a full-body reference, and
    a truncated frame is served by `extrapolate_virtual_boxes` (state
    ``"virtual"``, ``ready=True``).  A clip with no full-body frame at all
    therefore still produces crops instead of ``not_ready``.  Without those two
    arguments the historical policy runs unchanged, bit for bit.
    """
    masks = np.asarray(mask_boxes, dtype=np.float32)
    count = len(masks)
    flags = np.asarray(reliable, dtype=bool)
    if flags.shape != (count,):
        raise ValueError("reliable must contain one flag per frame")
    detectors = (np.full_like(masks, np.nan) if detector_boxes is None
                 else np.asarray(detector_boxes, dtype=np.float32))
    has_mask, has_detector = _valid(masks), _valid(detectors)
    if image_size is None or not allow_virtual:
        return _build_legacy(masks, flags, detectors, has_mask, has_detector, count)

    source = masks.copy()
    source[~has_mask] = detectors[~has_mask]
    width, height = _size_for_boxes(image_size, source)
    if width <= 0 or height <= 0:
        raise ValueError(f"image_size must be positive, got {image_size!r}")
    source_valid = has_mask | has_detector
    edge = (detect_edge_truncation(source, (width, height))
            if source_valid.any() else np.zeros((count, 4), dtype=bool))
    full = flags & has_mask & ~edge.any(axis=1)
    virtual_boxes, virtual_flag = extrapolate_virtual_boxes(
        source, (width, height), keypoints_2d=keypoints_2d,
        subject_profile=subject_profile, fps=fps)

    boxes = np.full_like(masks, np.nan)
    references = np.full_like(masks, np.nan)
    states = np.empty(count, dtype="<U10")
    ready = np.zeros(count, dtype=bool)
    reference = extent = last = None
    for frame in range(count):
        if full[frame]:
            box = (_union(masks[frame], detectors[frame]) if has_detector[frame]
                   else masks[frame].copy())
            reference, extent = box.copy(), box[2:] - box[:2]
            boxes[frame], states[frame], ready[frame] = box, "visible", True
        elif source_valid[frame]:
            if virtual_flag[frame]:
                box = virtual_boxes[frame].copy()
                boxes[frame], states[frame], ready[frame] = box, "virtual", True
                # A virtual crop is a full-body scale observation: the frames
                # after it can use it instead of zooming into the next torso.
                reference, extent = box.copy(), box[2:] - box[:2]
            elif reference is not None and has_mask[frame]:
                boxes[frame], _clamped = _body_scale_box(reference, masks[frame], extent)
                states[frame], ready[frame] = "estimated", True
            elif has_detector[frame]:
                boxes[frame], states[frame], ready[frame] = detectors[frame].copy(), "detector", True
            else:
                box = virtual_boxes[frame].copy()
                boxes[frame], states[frame], ready[frame] = box, "estimated", True
                reference, extent = box.copy(), box[2:] - box[:2]
        elif reference is not None or last is not None:
            boxes[frame] = np.array(last if last is not None else reference, dtype=np.float32)
            states[frame], ready[frame] = "fallback", True
        else:
            states[frame] = "not_ready"
        references[frame] = reference if reference is not None else np.full(4, np.nan, dtype=np.float32)
        if ready[frame]:
            last = boxes[frame].copy()
    return BodyBoxes(boxes, states, references, ready)


def _build_legacy(masks, flags, detectors, has_mask, has_detector, count):
    """The pre-Issue-8 policy, kept bit for bit for callers that do not opt in."""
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
