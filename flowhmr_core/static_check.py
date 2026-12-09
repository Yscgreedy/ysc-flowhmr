"""Static-shot check: does the background actually stand still?

A shot declared fixed is only worth a fixed-camera refinement when nothing in
the frame moves; upstream re-fits such a camera and rejects the fit when the
background drifts anyway (multishot/fixed_camera_refinement.py).  We only warn,
because the estimate stays usable - the user just learns the shot moves.

A cut is not motion, and it is not a fixed shot either: the pixel mean jumps in
one frame, so a percentile over the clip never sees it.  Those frames are
reported on their own and keep the shot from being called static.
"""

import cv2
import numpy as np

MAX_CORNERS = 200
QUALITY = 0.01
MIN_DISTANCE = 12.0
BLOCK_SIZE = 3
MIN_TRACKED = 20
BOX_MARGIN_PCT = 4.0
EDGE_PCT = 10.0
FRACTION_LIMIT = 0.3
CUT_DIFF_THRESHOLD = 25.0
CUT_SHIFT_MULTIPLIER = 3.0


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else np.ascontiguousarray(frame)


def _box_rows(*groups):
    """Finite xyxy rows from box groups: a single (4,) box, a stack (N,4) or None."""
    rows = []
    for group in groups:
        if group is None:
            continue
        array = np.asarray(group, dtype=np.float32)
        if array.size == 0:
            continue
        if array.ndim == 1:
            array = array.reshape(1, -1)
        rows.extend(row for row in array.reshape(-1, 4) if np.isfinite(row).all())
    return rows


def _detection_rows(detections, index):
    """The xyxy rows of one frame of ``detections``: a {"boxes": ...} entry or the boxes."""
    entry = detections[min(index, len(detections) - 1)]
    return _box_rows(entry.get("boxes") if isinstance(entry, dict) else entry)


def _corner_mask(height, width, boxes):
    """255 where corners are allowed: the outer border, or everything outside the boxes.

    ``boxes`` is one xyxy box, a stack of them, or None.  Side performers are
    bodies too: a group dance puts several dancers in the sampled background and
    every one of their boxes has to be cut out, or the floor they cover reads as
    camera motion.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    rows = _box_rows(boxes)
    if not rows:
        edge = max(1, int(round(EDGE_PCT / 100.0 * min(height, width))))
        mask[:edge] = mask[-edge:] = 255
        mask[:, :edge] = mask[:, -edge:] = 255
        return mask
    mask[:] = 255
    # The margin drops silhouette corners too: they ride the body and would read
    # as camera motion on a subject that only breathes.
    margin = int(round(BOX_MARGIN_PCT / 100.0 * min(height, width)))
    for b in rows:
        left = max(0, int(round(float(b[0]))) - margin)
        top = max(0, int(round(float(b[1]))) - margin)
        right = min(width, int(round(float(b[2]))) + margin)
        bottom = min(height, int(round(float(b[3]))) + margin)
        mask[top:bottom, left:right] = 0
    return mask


def _pair_diff(stacked, index):
    """Mean absolute pixel difference between frame ``index - 1`` and ``index``.

    One pair at a time: a 1080p clip does not fit in float32 as a whole.
    """
    pair = np.asarray(stacked[index - 1:index + 1], dtype=np.float32)
    if float(pair.max()) <= 1.0:
        pair = pair * 255.0
    return float(np.abs(pair[1] - pair[0]).mean())


def _detect_cuts(stacked, cut_diff_threshold=CUT_DIFF_THRESHOLD):
    """Hard cuts between adjacent frames -> ([frame index...], largest mean jump).

    ``stacked`` is the clip as (T,H,W,3) or (T,H,W), scaled 0..255 or 0..1.  A
    cut changes the whole frame at once: s3_pose goes from a full shot to a
    waist-up close-up at f=53, a single frame of it, so 1.4% of the clip moves
    and the p95 verdict never notices.
    """
    if stacked.ndim < 3 or len(stacked) < 2:
        return [], 0.0
    diffs = np.array([_pair_diff(stacked, index) for index in range(1, len(stacked))])
    cut_frames = [int(i + 1) for i in np.flatnonzero(diffs >= cut_diff_threshold)]
    return cut_frames, float(diffs.max())


def background_shift(frames, threshold_pct=1.5, box=None, detections=None,
                     cut_diff_threshold=CUT_DIFF_THRESHOLD):
    """Tracked background drift and hard cuts for a clip.

    Returns {median_px, p95_px, fraction_moving, max_px, is_static, status,
    cut_frames, has_cut, max_frame_diff}.

    frames: (T,H,W,3) uint8 RGB.  box: person xyxy in pixels (4,) or (T,4), so
    corners on the subject are ignored rather than counted as camera motion; without
    a box the outer 10% border is used.  detections: one entry per frame, either
    {"boxes": (N,4)} or an (N,4) stack, for a shot with more than one body; every
    box in the two frames a displacement is measured between is cut out.
    Frame-to-frame displacements are reduced to one median per frame before any
    percentile, because a single LK outlier on a specular highlight must not
    decide the verdict.

    Frames next to a cut are dropped from the drift statistics (the jump there is
    a different shot, not motion) and a shot that cuts is never reported static.
    Frames with fewer than MIN_TRACKED corners (blank, defocused, motion-blurred)
    are skipped.  When no frame has enough background corners the status is
    "insufficient" and the shot is not called moving: no evidence is not proof
    of motion.  p95_px is then -1.0.
    """
    stacked = np.asarray(frames)
    height, width = int(stacked.shape[1]), int(stacked.shape[2])
    limit = float(threshold_pct) / 100.0 * min(height, width)
    cut_frames, max_diff = _detect_cuts(stacked, cut_diff_threshold)
    cuts = set(cut_frames)
    box_arr = None if box is None else np.asarray(box, dtype=np.float32)
    per_frame = box_arr is not None and box_arr.ndim == 2
    stacked_boxes = per_frame or detections is not None
    static_mask = None if stacked_boxes else _corner_mask(height, width, box_arr)
    medians = []
    previous = _gray(stacked[0])
    for index in range(1, stacked.shape[0]):
        current = _gray(stacked[index])
        if index in cuts:
            previous = current
            continue
        if stacked_boxes:
            boxes = [box_arr] if box_arr is not None and not per_frame else []
            if per_frame:
                boxes = [box_arr[min(index - 1, len(box_arr) - 1)], box_arr[min(index, len(box_arr) - 1)]]
            if detections is not None:
                boxes.extend(_detection_rows(detections, index - 1))
                boxes.extend(_detection_rows(detections, index))
            mask = _corner_mask(height, width, boxes)
        else:
            mask = static_mask
        corners = cv2.goodFeaturesToTrack(previous, MAX_CORNERS, QUALITY, MIN_DISTANCE,
                                          mask=mask, blockSize=BLOCK_SIZE)
        if corners is None or len(corners) < MIN_TRACKED:
            previous = current
            continue
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
        kept = status.reshape(-1) == 1
        previous = current
        if int(kept.sum()) < MIN_TRACKED:
            continue
        step = np.linalg.norm(tracked.reshape(-1, 2)[kept] - corners.reshape(-1, 2)[kept], axis=1)
        median = float(np.median(step))
        # LK across a cut invents motion between two unrelated frames; only a
        # jump in the pixels as well makes it a cut rather than a fast pan.
        if (median > limit * CUT_SHIFT_MULTIPLIER
                and _pair_diff(stacked, index) >= cut_diff_threshold * 0.6):
            cuts.add(index)
            continue
        medians.append(median)
    cut_frames = sorted(cuts)
    has_cut = bool(cut_frames)
    medians = np.asarray(medians)
    result = {"max_px": float(medians.max()) if len(medians) else 0.0,
              "max_frame_diff": max_diff, "cut_frames": cut_frames, "has_cut": has_cut}
    if len(medians) < 2:
        return {**result, "median_px": 0.0, "p95_px": -1.0, "fraction_moving": 0.0,
                "is_static": not has_cut, "status": "insufficient"}
    p95 = float(np.percentile(medians, 95))
    fraction = float((medians > limit).mean())
    return {**result, "median_px": float(np.median(medians)), "p95_px": p95,
            "fraction_moving": fraction,
            "is_static": not (has_cut or p95 > limit or fraction > FRACTION_LIMIT),
            "status": "ok"}
