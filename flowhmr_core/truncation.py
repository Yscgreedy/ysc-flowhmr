"""Part visibility and cross-shot subject profiles for truncated people.

A shot that only ever shows somebody from the waist up is not a broken decode:
the visible half is still a valid measurement, and the hidden half is the part a
later pass is allowed to reconstruct.  This module is the contract for saying
which is which.

`compute_visibility` turns the per-frame person box, an optional SAM 2 mask or
foreign-occlusion track, and the optional 2D/3D joints into one continuous
``[0, 1]`` score per body part.  `parts_to_joints_52` expands that score onto the
52 SMPL-H joints, which is the form the latent inpainting pass of Issue #9 reads.

`extract_subject_profile` is the other half: one body's identity (median betas
and the proportions they imply) that may cross a shot boundary, plus the optional
floor / lower-body / appearance anchors a later shot can start from.  The
proportions are computed from the *current* body model and those betas, never
from another shot's pixels, so an extrapolated full-body box is always scaled by
what this shot actually shows.
"""

from __future__ import annotations

import numpy as np
import torch

from .lbs_function import blend_shapes
from .motionops import DERIVED_KEYS

VISIBILITY_PARTS = ("upper_body", "lower_body", "left_foot", "right_foot",
                    "left_hand", "right_hand")
EDGE_NAMES = ("left", "top", "right", "bottom")
# The SMPL-H joint ranges each part owns.  Root (0) is shared by both body
# halves and the wrists belong to both the arm and its hand; the reductions
# below combine those overlaps rather than dropping one side.
PART_JOINTS = {
    "upper_body": (0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21),
    "lower_body": (0, 1, 2, 4, 5, 7, 8, 10, 11),
    "left_foot": (7, 10),
    "right_foot": (8, 11),
    "left_hand": tuple(range(22, 37)),
    "right_hand": tuple(range(37, 52)),
}
NUM_JOINTS = 52
# Anatomical fallbacks, as fractions of total body height.  They are only used
# when neither the subject profile nor the visible landmarks can say better.
FALLBACK_HEAD_TO_PELVIS = 0.48
FALLBACK_SHOULDER_WIDTH = 0.24
FALLBACK_TORSO = 0.30
FALLBACK_SHOULDER_HEIGHT = 0.94
FALLBACK_PELVIS_TO_ANKLE = 0.51
NEAR_PLANE_M = 0.05
VISIBILITY_GATE = 0.05


def _as_wh(image_size):
    """(width, height) from the tuple the node layer passes."""
    width, height = float(image_size[0]), float(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"image_size must be positive, got {image_size!r}")
    return width, height


def _boxes(mask_boxes):
    """(T, 4) float boxes in pixels; a (P, T, 4) stack keeps its first person."""
    array = mask_boxes.detach().cpu().numpy() if torch.is_tensor(mask_boxes) else np.asarray(mask_boxes)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 3:
        if array.shape[-1] != 4:
            raise ValueError(f"mask_boxes must end in 4 values, got {array.shape}")
        array = array[0]
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"mask_boxes must be (T, 4) or (P, T, 4), got {array.shape}")
    return array


def _size_for_boxes(image_size, boxes):
    """(width, height), swapping an unambiguous (height, width) caller.

    The public contract is (width, height), matching `_support.boxes_to_xyxy`.
    A caller that followed SAM 3D's `(height, width)` container instead is
    detected when its boxes fit the swapped axes and not the given ones, so a
    portrait clip does not report every frame as horizontally truncated.  A
    square or ambiguous frame has no difference and keeps the given order.
    """
    width, height = _as_wh(image_size)
    array = np.asarray(boxes, dtype=np.float64)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2 or array.shape[1] != 4:
        return width, height
    valid = np.isfinite(array).all(axis=1) & (array[:, 2:] > array[:, :2]).all(axis=1)
    if not valid.any():
        return width, height
    picked = array[valid]
    if float(np.max(np.abs(picked))) <= 1.5:
        return width, height
    max_x = float(np.max(picked[:, [0, 2]]))
    max_y = float(np.max(picked[:, [1, 3]]))
    fits_given = max_x <= width + 1e-3 and max_y <= height + 1e-3
    fits_swapped = max_x <= height + 1e-3 and max_y <= width + 1e-3
    if not fits_given and fits_swapped:
        return height, width
    return width, height


def _pixel_boxes(boxes, image_size):
    """Normalised boxes (max <= 1.5) become pixels; everything else is left alone."""
    boxes = np.asarray(boxes, dtype=np.float32).copy()
    width, height = _size_for_boxes(image_size, boxes)
    finite = boxes[np.isfinite(boxes)]
    if finite.size and float(np.max(np.abs(finite))) <= 1.5:
        boxes[:, [0, 2]] *= width
        boxes[:, [1, 3]] *= height
    return boxes


def edge_scores(mask_boxes, image_size, margin_ratio=0.02):
    """(T, 4) float scores in [0, 1]: 1 safe, 0 touching/crossing an edge.

    Columns are left / top / right / bottom, the same order
    `detect_edge_truncation` uses for its booleans.
    """
    raw = _boxes(mask_boxes)
    width, height = _size_for_boxes(image_size, raw)
    boxes = _pixel_boxes(raw, (width, height))
    count = len(boxes)
    scores = np.ones((count, 4), dtype=np.float32)
    valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    if not valid.any():
        return np.zeros_like(scores)
    margin = max(float(margin_ratio), 0.0)
    margin_x = max(margin * width, 1e-6)
    margin_y = max(margin * height, 1e-6)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    scores[:, 0] = np.clip(x1 / margin_x, 0.0, 1.0)
    scores[:, 1] = np.clip(y1 / margin_y, 0.0, 1.0)
    scores[:, 2] = np.clip((width - x2) / margin_x, 0.0, 1.0)
    scores[:, 3] = np.clip((height - y2) / margin_y, 0.0, 1.0)
    scores[~valid] = 0.0
    return scores.astype(np.float32, copy=False)


def edge_contact(mask_boxes, image_size, margin_ratio=0.02):
    """(T, 4) bool left/top/right/bottom contact, the boundary test alone."""
    raw = _boxes(mask_boxes)
    width, height = _size_for_boxes(image_size, raw)
    boxes = _pixel_boxes(raw, (width, height))
    margin_x = max(float(margin_ratio) * width, 1e-6)
    margin_y = max(float(margin_ratio) * height, 1e-6)
    valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    contact = np.zeros((len(boxes), 4), dtype=bool)
    contact[:, 0] = boxes[:, 0] < margin_x
    contact[:, 1] = boxes[:, 1] < margin_y
    contact[:, 2] = (width - boxes[:, 2]) < margin_x
    contact[:, 3] = (height - boxes[:, 3]) < margin_y
    contact[~valid] = False
    return contact


def _series(value, count, default):
    """One (T,) float series from a scalar, a (T,) track, or a dict entry."""
    if value is None:
        return np.full(count, default, dtype=np.float32)
    array = np.asarray(value, dtype=np.float32)
    array = np.squeeze(array)
    if array.ndim == 0:
        return np.full(count, float(array), dtype=np.float32)
    if array.ndim == 1:
        if len(array) == count:
            return array.astype(np.float32, copy=False)
        if len(array) == 1:
            return np.full(count, float(array[0]), dtype=np.float32)
    if array.ndim >= 2:
        # A batch axis is not part of the visibility contract; average the takes.
        flat = array.reshape(-1, array.shape[-1]) if array.shape[-1] == count else array.reshape(len(array), -1)
        if flat.shape[-1] == count:
            return np.mean(flat, axis=0).astype(np.float32)
    raise ValueError(f"visibility series must hold {count} frames, got {np.shape(value)}")


def _foreign_for(foreign, part, count):
    """Occlusion fraction for one part, accepting a scalar, (T,6) or (T,4) track."""
    if foreign is None:
        return np.zeros(count, dtype=np.float32)
    array = np.asarray(foreign, dtype=np.float32)
    if array.ndim == 0:
        return np.full(count, float(array), dtype=np.float32)
    if array.ndim == 1:
        return _series(array, count, 0.0)
    if array.ndim >= 2:
        if array.shape[-1] == len(VISIBILITY_PARTS):
            return _series(array[..., VISIBILITY_PARTS.index(part)], count, 0.0)
        if part in ("left_foot", "right_foot") and array.shape[-1] >= 2:
            column = 0 if part == "left_foot" else 1
            return _series(array[..., column], count, 0.0)
        if array.ndim == 2 and array.shape[-1] == count and array.shape[0] == 1:
            return _series(array[0], count, 0.0)
        return _series(np.mean(array, axis=-1), count, 0.0)
    raise ValueError(f"foreign must be a scalar or a track, got {array.shape}")


def _mask_presence(masks, part, count):
    """Per-frame (T,) presence of a part mask; a full person mask gates every part."""
    if masks is None:
        return np.ones(count, dtype=np.float32)
    if isinstance(masks, dict) and not torch.is_tensor(masks):
        value = masks.get(part)
        if value is None and part in ("left_foot", "right_foot"):
            value = masks.get("lower_body")
        if value is None and part in ("left_hand", "right_hand"):
            value = masks.get("upper_body")
        return _mask_presence(value, part, count) if value is not None else np.ones(count, dtype=np.float32)
    array = masks.detach().cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)
    if array.ndim == 2:
        array = array[None]
    if array.ndim == 3:
        if array.shape[0] == 1 and count > 1:
            array = np.repeat(array, count, axis=0)
        if array.shape[0] != count:
            raise ValueError(f"masks hold {array.shape[0]} frames, expected {count}")
        return (array.reshape(count, -1).max(axis=1) > 0.5).astype(np.float32)
    if array.ndim == 1:
        return _series(array, count, 1.0)
    raise ValueError(f"masks must be (T, H, W) or a part dict, got {array.shape}")


def _project(joints_3d, intrinsic, rotation, width, height):
    """(T, J, 2) pixel joints from a predicted world, matching metrics.reprojection."""
    world = np.asarray(joints_3d, dtype=np.float64)
    if world.ndim == 2:
        world = world[None]
    if world.ndim != 3 or world.shape[-1] != 3:
        raise ValueError(f"joints_3d must be (T, J, 3), got {world.shape}")
    count = world.shape[0]
    if rotation is None:
        rot = np.eye(3, dtype=np.float64)[None]
    else:
        rot = rotation.detach().cpu().numpy() if torch.is_tensor(rotation) else np.asarray(rotation)
        rot = np.asarray(rot, dtype=np.float64).reshape(-1, 3, 3)
        if rot.shape[0] == 1:
            rot = np.repeat(rot, count, axis=0)
        if rot.shape[0] != count:
            raise ValueError(f"rotation has {rot.shape[0]} frames, the joints have {count}")
    camera = np.einsum("tij,tvj->tvi", rot, world)
    if intrinsic is None:
        focal = float(np.hypot(width, height))
        matrix = np.array([[focal, 0.0, width / 2.0],
                           [0.0, focal, height / 2.0],
                           [0.0, 0.0, 1.0]], dtype=np.float64)[None]
    else:
        matrix = intrinsic.detach().cpu().numpy() if torch.is_tensor(intrinsic) else np.asarray(intrinsic)
        matrix = np.asarray(matrix, dtype=np.float64).reshape(-1, 3, 3)
        if matrix.shape[0] == 1:
            matrix = np.repeat(matrix, count, axis=0)
        if matrix.shape[0] != count:
            raise ValueError(f"intrinsic has {matrix.shape[0]} frames, the joints have {count}")
    z = np.maximum(camera[..., 2], 1e-6)
    u = matrix[:, 0, 2][:, None] - matrix[:, 0, 0][:, None] * camera[..., 0] / z
    v = matrix[:, 1, 2][:, None] - matrix[:, 1, 1][:, None] * camera[..., 1] / z
    return np.stack([u, v], axis=-1), camera[..., 2]


def _joint_tracks(points, width, height, depth=None):
    """(T, 52) joint visibility in [0, 1] from 2D pixels (or projected 3D)."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3 or array.shape[-1] < 2:
        raise ValueError(f"keypoints must be (T, J, 2), got {array.shape}")
    count = array.shape[0]
    joints = np.zeros((count, NUM_JOINTS), dtype=np.float32)
    inside = (np.isfinite(array).all(axis=-1) & (array[..., 0] >= 0.0)
              & (array[..., 0] <= width) & (array[..., 1] >= 0.0)
              & (array[..., 1] <= height))
    if depth is not None:
        inside &= np.asarray(depth) > NEAR_PLANE_M
    available = min(array.shape[1], NUM_JOINTS)
    joints[:, :available] = inside[:, :available]
    if available < NUM_JOINTS:
        joints[:, available:] = joints[:, :1]
    return joints


def _part_from_joints(joints, part):
    """Mean joint visibility over the joints a part owns."""
    indices = PART_JOINTS[part]
    return joints[:, list(indices)].mean(axis=1).astype(np.float32)


def compute_visibility(mask_boxes, image_size, *, masks=None, foreign=None,
                       keypoints_2d=None, joints_3d=None, intrinsic=None,
                       rotation=None, margin_ratio=0.02):
    """Per-part visibility for a clip whose subject may leave the frame.

    Parameters
    ----------
    mask_boxes : (T, 4) or (P, T, 4)
        Tracked person boxes in pixels, or normalised when every value is at
        most 1.5.  A missing frame is NaN.
    image_size : (width, height)
        Video resolution.
    masks : (T, H, W) or dict[str, (T, H, W)], optional
        A person mask track, or one mask track per part.  An empty mask means
        the part was not visible on that frame.
    foreign : scalar, (T,), (T, 4) or (T, 6), optional
        Occlusion fraction from another person.  Six columns use
        ``VISIBILITY_PARTS`` order; two columns are the two feet.
    keypoints_2d : (T, J, 2), optional
        SMPL-H 2D joints (the SAM 3D auxiliary ``pred_keypoints_2d``).  Joints
        outside the frame gate the part they belong to.
    joints_3d : (T, J, 3), optional
        Predicted world joints; they are projected with ``intrinsic`` and
        ``rotation`` when the 2D track is absent.
    intrinsic, rotation : optional
        OpenCV intrinsic (3, 3 or T, 3, 3) and camera rotation (3, 3 or T, 3, 3).
    margin_ratio : float
        Boundary band as a fraction of the image width/height (0.02 = 2%).

    Returns
    -------
    dict
        ``{part: (T,) float32}`` for every name in ``VISIBILITY_PARTS``, plus
        ``edge_truncated`` (T, 4) bool left/top/right/bottom and ``in_frame``
        (T,) float32 overall ratio.  Values are continuous in [0, 1].
    """
    raw = _boxes(mask_boxes)
    width, height = _size_for_boxes(image_size, raw)
    boxes = _pixel_boxes(raw, (width, height))
    count = len(boxes)
    valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    scores = edge_scores(boxes, (width, height), margin_ratio)
    contact = edge_contact(boxes, (width, height), margin_ratio)
    left, top, right, bottom = scores[:, 0], scores[:, 1], scores[:, 2], scores[:, 3]
    centre_x = (boxes[:, 0] + boxes[:, 2]) * 0.5
    margin_x = max(float(margin_ratio) * width, 1e-6)
    # A side edge only cuts the torso when the body's own centre is at it; a
    # hand reaching the edge must not mark the whole body as half out of frame.
    left_body = np.where(centre_x <= margin_x, left, 1.0).astype(np.float32)
    right_body = np.where(centre_x >= width - margin_x, right, 1.0).astype(np.float32)

    base = {
        "upper_body": np.minimum(np.minimum(top, left_body), right_body),
        "lower_body": np.minimum(np.minimum(bottom, left_body), right_body),
        "left_foot": np.minimum(bottom, left_body),
        "right_foot": np.minimum(bottom, right_body),
        "left_hand": np.minimum(left, bottom),
        "right_hand": np.minimum(right, bottom),
    }
    present: np.ndarray | None = None
    for part in VISIBILITY_PARTS:
        value = base[part].astype(np.float32)
        value = value * (1.0 - np.clip(_foreign_for(foreign, part, count), 0.0, 1.0))
        value = value * np.clip(_mask_presence(masks, part, count), 0.0, 1.0)
        base[part] = value
    if masks is not None and not isinstance(masks, dict):
        present = _mask_presence(masks, "upper_body", count)
        for part in VISIBILITY_PARTS:
            base[part] = base[part] * present

    joints = None
    if keypoints_2d is not None:
        points = np.asarray(keypoints_2d, dtype=np.float64)
        finite = points[np.isfinite(points)]
        if finite.size and float(np.max(np.abs(finite))) <= 1.5:
            points = points.copy()
            points[..., 0] *= width
            points[..., 1] *= height
        joints = _joint_tracks(points, width, height)
    elif joints_3d is not None:
        pixels, depth = _project(joints_3d, intrinsic, rotation, width, height)
        joints = _joint_tracks(pixels, width, height, depth)
    if joints is not None:
        for part in VISIBILITY_PARTS:
            base[part] = base[part] * _part_from_joints(joints, part)

    for part in VISIBILITY_PARTS:
        base[part] = np.clip(base[part], 0.0, 1.0).astype(np.float32, copy=False)
        base[part][~valid] = 0.0

    if joints is not None:
        in_frame = joints[:, :NUM_JOINTS].mean(axis=1).astype(np.float32)
    else:
        stacked = np.stack([base[part] for part in VISIBILITY_PARTS], axis=-1)
        in_frame = stacked.mean(axis=-1).astype(np.float32)
    in_frame[~valid] = 0.0

    result = dict(base)
    result["edge_truncated"] = contact.astype(bool, copy=False)
    result["in_frame"] = np.clip(in_frame, 0.0, 1.0).astype(np.float32, copy=False)
    return result


def _visibility_series(visibility, part):
    """One part's (T,) track, or None when there is no visibility."""
    if visibility is None:
        return None
    if isinstance(visibility, dict):
        value = visibility.get(part)
        if value is None and part in ("left_foot", "right_foot"):
            value = visibility.get("lower_body")
        if value is None and part in ("left_hand", "right_hand"):
            value = visibility.get("upper_body")
        if value is None:
            value = visibility.get("in_frame")
        return value
    return visibility


def part_visibility(visibility, part, batch=None, frames=None, device=None, dtype=torch.float32):
    """Normalise one visibility entry to a (B, T) tensor, or None.

    The contract stores one (T,) float32 track per part.  This helper also
    accepts a tensor, a (B, T) batch, and a missing dict key (falling back to
    ``lower_body`` for the feet and ``upper_body`` for the hands), which is what
    lets every postprocess pass read the same dict without its own parser.
    """
    value = _visibility_series(visibility, part)
    if value is None:
        return None
    array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    array = np.asarray(array, dtype=np.float32)
    while array.ndim > 2 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim == 0:
        array = np.full((1, 1), float(array), dtype=np.float32)
    elif array.ndim == 1:
        array = array[None]
    elif array.ndim == 2:
        if frames is not None and array.shape[1] != frames and array.shape[0] == frames:
            array = array.T
    elif array.ndim >= 3:
        # A per-joint or per-foot track: reduce to one visibility per frame.
        if part in ("left_foot", "right_foot") and array.shape[-1] >= 2:
            array = array[..., 0 if part == "left_foot" else 1]
        else:
            array = array.mean(axis=-1)
        if array.ndim == 1:
            array = array[None]
    if frames is not None and array.shape[1] != frames:
        if array.shape[1] == 1:
            array = np.repeat(array, frames, axis=1)
        else:
            raise ValueError(f"{part} visibility has {array.shape[1]} frames, expected {frames}")
    if batch is None:
        batch = array.shape[0]
    if array.shape[0] == 1 and batch > 1:
        array = np.repeat(array, batch, axis=0)
    elif array.shape[0] != batch:
        raise ValueError(f"{part} visibility has batch {array.shape[0]}, expected {batch}")
    tensor = torch.as_tensor(np.clip(array, 0.0, 1.0), dtype=dtype)
    return tensor if device is None else tensor.to(device)


def foot_visibility(visibility, batch=None, frames=None, device=None, dtype=torch.float32):
    """(B, T, 2) left/right foot visibility, or None when there is no mask."""
    left = part_visibility(visibility, "left_foot", batch, frames, device, dtype)
    right = part_visibility(visibility, "right_foot", batch, frames, device, dtype)
    if left is None and right is None:
        return None
    if left is None:
        left = right
    if right is None:
        right = left
    return torch.stack([left, right], dim=-1)


def hand_visibility(visibility, batch=None, frames=None, device=None, dtype=torch.float32):
    """(B, T, 2) left/right hand visibility, or None when there is no mask."""
    left = part_visibility(visibility, "left_hand", batch, frames, device, dtype)
    right = part_visibility(visibility, "right_hand", batch, frames, device, dtype)
    if left is None and right is None:
        return None
    if left is None:
        left = right
    if right is None:
        right = left
    return torch.stack([left, right], dim=-1)


def parts_to_joints_52(visibility):
    """(T, 52) float32 per-joint visibility following the SMPL-H layout.

    Root and the spine are shared between the two body halves, the ankles and
    feet follow their own foot score, and the wrists require both the arm and
    its hand.  Missing parts stay at one so a caller that only knows about the
    feet does not black out the rest of the body.
    """
    if torch.is_tensor(visibility):
        array = visibility.detach().cpu().numpy()
        if array.ndim == 2 and array.shape[-1] == NUM_JOINTS:
            return np.clip(array, 0.0, 1.0).astype(np.float32)
    tracks = {}
    count = None
    for part in VISIBILITY_PARTS:
        value = None if not isinstance(visibility, dict) else visibility.get(part)
        if value is None:
            continue
        array = np.asarray(value.detach().cpu().numpy() if torch.is_tensor(value) else value, dtype=np.float32)
        array = np.squeeze(array)
        if array.ndim == 0:
            array = array.reshape(1)
        if array.ndim != 1:
            raise ValueError(f"{part} visibility must be one track, got {array.shape}")
        tracks[part] = np.clip(array, 0.0, 1.0)
        count = len(array) if count is None else count
    if count is None:
        raise ValueError("visibility holds no part scores")
    for part in VISIBILITY_PARTS:
        tracks.setdefault(part, np.ones(count, dtype=np.float32))
        if len(tracks[part]) != count:
            raise ValueError(f"{part} visibility has {len(tracks[part])} frames, expected {count}")

    upper, lower = tracks["upper_body"], tracks["lower_body"]
    left_foot, right_foot = tracks["left_foot"], tracks["right_foot"]
    left_hand, right_hand = tracks["left_hand"], tracks["right_hand"]
    result = np.ones((count, NUM_JOINTS), dtype=np.float32)
    result[:, 0] = np.maximum(upper, lower)
    result[:, [1, 2, 3, 4, 5, 6]] = lower[:, None]
    result[:, [7, 10]] = left_foot[:, None]
    result[:, [8, 11]] = right_foot[:, None]
    result[:, [9, 12, 13, 14, 15, 16, 17, 18, 19]] = upper[:, None]
    result[:, [20]] = np.minimum(upper, left_hand)[:, None]
    result[:, [21]] = np.minimum(upper, right_hand)[:, None]
    result[:, 22:37] = left_hand[:, None]
    result[:, 37:52] = right_hand[:, None]
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def _shape_samples(motion):
    """(B, T, D) betas from a motion whose shapes may be constant or per frame."""
    if "shapes" not in motion:
        raise ValueError("motion has no shapes: a subject profile needs the SMPL-H betas")
    raw = motion["shapes"]
    tensor = raw.detach().cpu().float() if torch.is_tensor(raw) else torch.as_tensor(np.asarray(raw), dtype=torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.reshape(1, 1, -1)
    elif tensor.ndim == 2:
        tensor = tensor.reshape(tensor.shape[0], 1, -1)
    elif tensor.ndim != 3:
        raise ValueError(f"shapes must be (B, T, D) or (B, 1, D), got {tuple(tensor.shape)}")
    return tensor


def _overall_visibility(visibility, batch, frames):
    """(B, T) overall visibility from the dict or a raw track."""
    if visibility is None:
        return None
    if isinstance(visibility, dict) and "in_frame" in visibility:
        source = visibility["in_frame"]
        return part_visibility({"in_frame": source}, "in_frame", batch, frames)
    if isinstance(visibility, dict):
        stacked = [part_visibility(visibility, part, batch, frames) for part in VISIBILITY_PARTS]
        stacked = [value for value in stacked if value is not None]
        if not stacked:
            return None
        return torch.stack(stacked, dim=-1).mean(dim=-1)
    return part_visibility(visibility, "in_frame", batch, frames)


def overall_visibility(visibility, batch=None, frames=None, device=None, dtype=torch.float32):
    """(B, T) overall in-frame score from a visibility dict or raw track."""
    if visibility is None:
        return None
    if batch is None:
        batch = 1
    if frames is None:
        frames = 1
    value = _overall_visibility(visibility, batch, frames)
    if value is None:
        return None
    value = value.to(dtype=dtype)
    return value if device is None else value.to(device)


def _confidence_series(confidence, batch, frames):
    if confidence is None:
        return None
    array = confidence.detach().cpu().numpy() if torch.is_tensor(confidence) else np.asarray(confidence)
    array = np.asarray(array, dtype=np.float32).squeeze()
    if array.ndim == 0:
        array = np.full((1, 1), float(array), dtype=np.float32)
    elif array.ndim == 1:
        array = array[None]
    if array.shape[0] == 1 and batch > 1:
        array = np.repeat(array, batch, axis=0)
    if array.shape[1] != frames:
        if array.shape[1] == 1:
            array = np.repeat(array, frames, axis=1)
        else:
            raise ValueError(f"confidence has {array.shape[1]} frames, expected {frames}")
    return torch.as_tensor(np.clip(array, 0.0, 1.0), dtype=torch.float32)


def _lower_prior(motion, visibility):
    """First/last lower-body-visible pose, the seed a later shot may reuse."""
    lower = part_visibility(visibility, "lower_body") if visibility is not None else None
    if lower is None:
        return None
    valid = torch.nonzero((lower[0] > 0.5).to(torch.bool), as_tuple=False).flatten()
    if valid.numel() == 0:
        return None
    first, last = int(valid[0]), int(valid[-1])
    prior = {"frames": (first, last), "lower_body_visibility": [float(lower[0, first]), float(lower[0, last])]}
    for key in ("foot_contacts", "rot6d", "trans"):
        value = motion.get(key)
        if torch.is_tensor(value) and value.dim() >= 2 and value.shape[1] > max(first, last):
            picked = value[:, [first, last]]
            prior[key] = picked.detach().cpu() if key != "rot6d" else picked.detach().cpu()
    return prior


def extract_subject_profile(motion, body, *, visibility=None, confidence=None,
                            floor_ref=None, lower_prior=None, appearance_anchor=None):
    """One subject's shapes and proportions, robust to a truncated shot.

    The median beta is taken over frames the visibility mask says are in frame
    and the optional per-frame confidence trusts; with neither it is the median
    over the clip.  The proportions come from the body model's own neutral
    template after those betas, so they are the size this shot measured and not
    a copy of another shot's pixel extents.

    The returned dict always carries ``floor_ref``, ``lower_prior`` and
    ``appearance_anchor`` so Issue #9 can pass them across a shot boundary; any
    of them may be None.  A ``lower_prior`` is derived from the first and last
    lower-body-visible frames when the caller does not supply one.
    """
    samples = _shape_samples(motion)
    batch, sample_frames, _ = samples.shape
    frames = sample_frames
    rotations = motion.get("rot6d")
    if torch.is_tensor(rotations) and rotations.dim() >= 2:
        frames = int(rotations.shape[1])
    if sample_frames == 1 and frames > 1:
        samples = samples.expand(batch, frames, -1)
    elif sample_frames != frames:
        raise ValueError(f"shapes hold {sample_frames} frames, the motion has {frames}")
    weight = _overall_visibility(visibility, batch, frames)
    trust = _confidence_series(confidence, batch, frames)
    if weight is None:
        weight = torch.ones((batch, frames), dtype=torch.float32)
    if trust is not None:
        weight = weight * trust
    selected = weight >= 0.5
    if not bool(selected.any()):
        selected = torch.ones_like(selected)
    parts = []
    for item in range(batch):
        picked = samples[item][selected[item]]
        if picked.numel() == 0:
            picked = samples[item]
        parts.append(torch.median(picked, dim=0).values)
    shapes = torch.median(torch.stack(parts), dim=0).values.to(torch.float32)
    width = min(int(shapes.numel()), 16)
    shapes = torch.cat([shapes[:width], torch.zeros(16 - width, dtype=torch.float32)]).reshape(16)

    proportions = _proportions(body, shapes)
    prior = lower_prior if lower_prior is not None else _lower_prior(motion, visibility)
    return {
        "shapes": shapes,
        "proportions": proportions,
        "floor_ref": floor_ref,
        "lower_prior": prior,
        "appearance_anchor": appearance_anchor,
    }


def _proportions(body, shapes):
    """Scalar proportions from the shaped neutral template, in metres and ratios."""
    device = getattr(body.j_template, "device", torch.device("cpu"))
    dtype = getattr(body.j_template, "dtype", torch.float32)
    betas = shapes.to(device=device, dtype=dtype).reshape(1, -1)
    joints = (body.j_template[None] + blend_shapes(betas, body.j_shapedirs))[0].double()
    top = float(joints[:, 1].max())
    bottom = float(joints[:, 1].min())
    if getattr(body, "v_template", None) is not None and getattr(body, "shapedirs", None) is not None:
        vertices = (body.v_template[None].to(device=device, dtype=dtype)
                    + blend_shapes(betas, body.shapedirs))[0].double()
        # A model whose template carries only a body part still has the joint
        # skeleton as the height reference; a full SMPL-H template wins because
        # the top of the skull is above joint 15.
        top = max(top, float(vertices[:, 1].max()))
        bottom = min(bottom, float(vertices[:, 1].min()))
    height = max(top - bottom, 1e-3)
    pelvis = joints[0]
    neck = joints[12]
    shoulders = joints[[16, 17]]
    ankles = joints[[7, 8]]
    shoulder_mid = shoulders.mean(dim=0)
    return {
        "height_m": round(height, 6),
        "torso_to_height": round(float((neck[1] - pelvis[1]) / height), 6),
        "shoulder_to_height": round(float((shoulder_mid[1] - bottom) / height), 6),
        "head_to_pelvis_m": round(float(top - pelvis[1]), 6),
        "shoulder_width_m": round(float((shoulders[1] - shoulders[0]).norm()), 6),
        "pelvis_to_ankle_m": round(float((ankles - pelvis).norm(dim=-1).mean()), 6),
    }


def apply_subject_profile_shapes(motion, subject_profile):
    """Shallow copy of a motion with its betas locked to a subject profile.

    Derived keys are cleared so the next ``to_smplh`` / export recomputes the
    rest joints, root translation and depth from the locked shape instead of
    carrying values that describe the old body.
    """
    result = dict(motion)
    if not subject_profile or subject_profile.get("shapes") is None:
        return result
    shapes = subject_profile["shapes"]
    tensor = shapes.detach().cpu().float() if torch.is_tensor(shapes) else torch.as_tensor(
        np.asarray(shapes), dtype=torch.float32)
    tensor = tensor.reshape(-1)
    current = motion.get("shapes")
    batch = int(current.shape[0]) if torch.is_tensor(current) and current.dim() >= 2 else 1
    if torch.is_tensor(current) and current.shape[-1] != tensor.numel():
        width = int(current.shape[-1])
        tensor = torch.cat([tensor[:width], torch.zeros(max(0, width - tensor.numel()),
                                                        dtype=tensor.dtype)]).reshape(width)
    device = current.device if torch.is_tensor(current) else torch.device("cpu")
    dtype = current.dtype if torch.is_tensor(current) else torch.float32
    result["shapes"] = tensor.reshape(1, 1, -1).expand(batch, 1, -1).to(device=device, dtype=dtype).clone()
    for key in DERIVED_KEYS:
        result.pop(key, None)
    return result
