"""Static-shot check: does the background actually stand still?

A shot declared fixed is only worth a fixed-camera refinement when nothing in
the frame moves; upstream re-fits such a camera and rejects the fit when the
background drifts anyway (multishot/fixed_camera_refinement.py).  We only warn,
because the estimate stays usable - the user just learns the shot moves.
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


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else np.ascontiguousarray(frame)


def _corner_mask(height, width, box, box2=None):
    """255 where corners are allowed: the outer border, or everything outside the person box(es)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if box is None:
        edge = max(1, int(round(EDGE_PCT / 100.0 * min(height, width))))
        mask[:edge] = mask[-edge:] = 255
        mask[:, :edge] = mask[:, -edge:] = 255
        return mask
    mask[:] = 255
    # The margin drops silhouette corners too: they ride the body and would read
    # as camera motion on a subject that only breathes.
    margin = int(round(BOX_MARGIN_PCT / 100.0 * min(height, width)))
    for b in (box, box2):
        if b is None or not np.isfinite(b).all():
            continue
        left = max(0, int(round(float(b[0]))) - margin)
        top = max(0, int(round(float(b[1]))) - margin)
        right = min(width, int(round(float(b[2]))) + margin)
        bottom = min(height, int(round(float(b[3]))) + margin)
        mask[top:bottom, left:right] = 0
    return mask


def background_shift(frames, threshold_pct=1.5, box=None):
    """Tracked background drift -> {median_px, p95_px, fraction_moving, is_static, status}.

    frames: (T,H,W,3) uint8 RGB.  box: person xyxy in pixels (4,) or (T,4), so
    corners on the subject are ignored rather than counted as camera motion; without
    a box the outer 10% border is used.  Frame-to-frame displacements are reduced to
    one median per frame before any percentile, because a single LK outlier on a
    specular highlight must not decide the verdict.

    Frames with fewer than MIN_TRACKED corners (blank, defocused, motion-blurred)
    are skipped.  When no frame has enough background corners the status is
    "insufficient" and the shot is not called moving: no evidence is not proof
    of motion.  p95_px is then -1.0.
    """
    stacked = np.asarray(frames)
    height, width = int(stacked.shape[1]), int(stacked.shape[2])
    limit = float(threshold_pct) / 100.0 * min(height, width)
    box_arr = None if box is None else np.asarray(box, dtype=np.float32)
    per_frame = box_arr is not None and box_arr.ndim == 2
    static_mask = None if per_frame else _corner_mask(height, width, box_arr)
    medians = []
    previous = _gray(stacked[0])
    for index in range(1, stacked.shape[0]):
        current = _gray(stacked[index])
        if per_frame:
            b_prev = box_arr[min(index - 1, len(box_arr) - 1)]
            b_curr = box_arr[min(index, len(box_arr) - 1)]
            mask = _corner_mask(height, width, b_prev, b_curr)
        else:
            mask = static_mask
        corners = cv2.goodFeaturesToTrack(previous, MAX_CORNERS, QUALITY, MIN_DISTANCE,
                                          mask=mask, blockSize=BLOCK_SIZE)
        if corners is None or len(corners) < MIN_TRACKED:
            previous = current
            continue
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
        kept = status.reshape(-1) == 1
        if int(kept.sum()) >= MIN_TRACKED:
            step = np.linalg.norm(tracked.reshape(-1, 2)[kept] - corners.reshape(-1, 2)[kept], axis=1)
            medians.append(float(np.median(step)))
        previous = current
    if len(medians) < 2:
        return {"median_px": 0.0, "p95_px": -1.0, "fraction_moving": 0.0,
                "is_static": True, "status": "insufficient"}
    medians = np.asarray(medians)
    p95 = float(np.percentile(medians, 95))
    fraction = float((medians > limit).mean())
    return {"median_px": float(np.median(medians)), "p95_px": p95, "fraction_moving": fraction,
            "is_static": not (p95 > limit or fraction > FRACTION_LIMIT), "status": "ok"}
