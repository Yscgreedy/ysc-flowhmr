"""Quality measurements for a decoded FlowHMR motion.

Every function here only reads the motion dict, so a metrics node can sit on any
branch of a graph without changing what it reports.  Units follow what the
optimization passes are judged by: centimetres for foot contact artefacts, the
metres per second of the finite differences above them, and degrees for world
tilt.
"""

import math

import cv2
import numpy as np
import torch

from .truncation import foot_visibility, overall_visibility, parts_to_joints_52

# foot_contacts order is left ankle / left toe / right ankle / right toe.
FOOT_POINTS = (7, 10, 8, 11)
SHOULDER_JOINTS = (16, 17)
HIP_JOINTS = (1, 2)
# SMPL-H puts the 22 body joints first and the 30 hand joints after them.  A mean
# over all 52 spends 30 of them on hands that barely move in a decoded clip, so a
# shaking torso reads 22/52 of itself; the hands keep a row of their own.
BODY_JOINTS = 22
# Vertex ids are cheap, but a full skinned mesh per frame is not: bound the peak
# by skinning a window of frames at a time and keeping only the foot minimum.
VERTEX_CHUNK = 96
# FlowHMR predicts a root-centred world: the camera conditioning carries rotation
# only, so the body sits at the origin with no absolute depth.  A reprojection
# therefore parks it at the depth a person of this height must stand at to fill
# the mask, the one depth that does not cancel the metric scale being measured:
# a body whose betas make it 9% larger projects 9% larger.
REFERENCE_HEIGHT_M = 1.70
# Closer than this a projected triangle crosses the camera plane: it projects
# through the origin and fills the frame with a fan that is not the silhouette.
NEAR_PLANE_M = 0.05

# (key, label, unit, marker) for the report.  "<" marks a number to push down;
# body tilt has no marker: leaning is not wrong by itself, it is the reading that
# tells the phase 1 passes which failure mode they moved.
ROWS = (
    ("slip_p95_cm", "foot slip p95", "cm", "<"),
    ("penetration_max_cm", "penetration", "cm", "<"),
    ("float_cm", "clip float", "cm", ""),
    ("jitter", "jitter", "m/s^3", "<"),
    ("accel_mean", "accel mean", "m/s^2", "<"),
    ("root_accel", "root accel", "m/s^2", "<"),
    ("finger_jitter", "finger jitter", "m/s^3", ""),
    ("body_tilt_median_deg", "body tilt median", "deg", ""),
    ("body_tilt_p95_deg", "body tilt p95", "deg", ""),
)

# What the rows above have been checked against, carried in every result so a
# report can never claim more than it has.  "analytic-only": every row recovers
# a closed-form value on synthetic motion (tests/test_metrics_analytic.py) and
# nothing has set a scale or a threshold from an outside tool, so two runs of
# this pack are comparable with each other and not with another pipeline.
# "externally-validated" is the other status, and it is only reached by writing
# the comparison into docs/metrics.md and naming the dataset and date here.
CALIBRATION = {
    "status": "analytic-only",
    "dataset": None,
    "date": "2026-12-01",
    "source": "docs/metrics.md",
    "notes": "closed forms on synthetic motion; no external tool comparison yet",
}


def _median(values):
    """Middle of the samples, averaged over the two middle values when the count is even.

    That is numpy's default and the reading every external median uses; torch.median
    returns the lower middle instead, and a report that mixes the two conventions
    disagrees with itself.
    """
    return float(torch.quantile(values.flatten().to(torch.float64), 0.5))


def contact_mask(joints, foot_contacts, threshold=0.5, floor_tol=0.05, swing_speed=1.5, fps=30.0):
    """(B,T,4) bool: which foot point is planted on the ground.

    The contact channels are probabilities, and on real FlowHMR exports they sit
    near 1 on every frame, so a threshold alone calls a whole clip planted.  Two
    geometric gates decide instead, both evaluated per foot:

    * height: the foot's lowest point is within floor_tol of the clip floor.  The
      test is per foot because the ankle joint sits ~6 cm above the toe joint in
      SMPL-H; compared point by point, every ankle slot would be rejected.  The
      floor is the fifth percentile of those per-frame minima, the reading
      penetration takes of its support plane: one noisy frame must not define the
      ground under every other frame.
    * swing_speed: the foot moves at most this many metres per second, which is
      swing_speed/fps metres per frame.  A swing leg covers 20-50 cm per frame at
      30 fps, so a 1.5 m/s ceiling removes it.  A speed and not a per-frame
      distance is what keeps the gate the same for one clip sampled at 24 or 60
      fps; it only excludes swing, because slip is measured separately and is far
      below it.

    Without contacts the only remaining signal is the same speed gate, applied to
    each foot point on its own.

    fps is the sampling rate the gate converts with.  A caller that does not pass
    it gets the 30 fps reference the gate used to be written against.
    """
    feet = joints[..., list(FOOT_POINTS), :]
    step = None
    if feet.shape[1] > 1:
        step = (feet[:, 1:, :, [0, 2]] - feet[:, :-1, :, [0, 2]]).norm(dim=-1)
        # entry t answers "did the point move between t-1 and t"; frame 0 borrows frame 1.
        step = torch.cat([step[:, :1], step], dim=1)
    swing = float(swing_speed) / float(fps)
    if foot_contacts is None:
        if step is None:
            # no frame pair, so nothing can be shown to be still.
            return torch.zeros(*feet.shape[:3], dtype=torch.bool, device=joints.device)
        return step <= swing
    low = feet[..., 1].unflatten(-1, (2, 2)).amin(dim=-1)
    still = torch.ones_like(low, dtype=torch.bool)
    if step is not None:
        still = (step <= swing).unflatten(-1, (2, 2)).amax(dim=-1)
    floor = torch.quantile(low.float().reshape(low.shape[0], -1), 0.05, dim=1)
    planted = foot_contacts.to(joints.device) > threshold
    return planted & ((low <= floor[:, None, None] + floor_tol) & still).repeat_interleave(2, dim=-1)


def slip_cm(joints, contact, fps):
    """Foot travel between two frames where the same point stays planted, in cm.

    Only pairs are counted: a foot that lifts and lands elsewhere did not slide,
    it stepped.  Travel is scaled to a 30 fps reference so a clip sampled
    elsewhere stays comparable; at 30 fps it is the raw per-frame slip.

    No planted pair means the clip was not measured, not that it has no slip: the
    row is NaN, which is how a float says "no reading", and "pairs" says how many
    samples there were.  The report prints "-" for it and the reference delta
    carries the NaN through, so nothing downstream reads a clean zero.
    """
    feet = joints[..., list(FOOT_POINTS), :][..., [0, 2]]
    step = (feet[:, 1:] - feet[:, :-1]).norm(dim=-1) * (100.0 * float(fps) / 30.0)
    held = (contact[:, 1:] & contact[:, :-1]).reshape(-1)
    values = step.reshape(-1)[held].float()
    if values.numel() == 0:
        return {"p95": math.nan, "mean": math.nan, "max": math.nan, "pairs": 0}
    return {
        "p95": round(float(torch.quantile(values, 0.95)), 4),
        "mean": round(float(values.mean()), 4),
        "max": round(float(values.max()), 4),
        "pairs": int(values.numel()),
    }


def penetration(body, motion, floor=None):
    """Deepest skinned foot vertex below the support plane, in cm.

    floor=None derives the plane from the clip: the fifth percentile of the
    per-frame foot minimum, per clip in the batch.  A real export is often not
    floor aligned, and pinning the plane to 0 would then report every frame as
    10 cm underground.  The percentile instead of the plain minimum keeps one
    noisy frame from redefining the ground, so a genuine dip still shows.  A float
    pins the plane, which is what an absolute check needs; a (batch, frames)
    tensor is the per-frame ground track Foot Contact IK writes, which is what a
    clip whose support plane moves should be measured against.

    Only vertices dominated by the foot joints are skinned: hands resting on the
    ground and self intersections are real but out of scope here, and the full
    6890 vertices per frame is seconds of work on a long clip.

    float_cm is the typical frame above that plane: positive means the clip
    hovers, negative means it sinks.  It is the counterpart of penetration,
    which by construction cannot report a clip that never touches anything.
    """
    feet = torch.nonzero(body.lbs_weights[:, list(FOOT_POINTS)].sum(dim=-1) > 0.5, as_tuple=True)[0]
    trans = motion.get("trans")
    lowest = []
    for start in range(0, motion["rot6d"].shape[1], VERTEX_CHUNK):
        stop = start + VERTEX_CHUNK
        verts = body.vertices_subset(motion["rot6d"][:, start:stop], motion["shapes"],
                                     None if trans is None else trans[:, start:stop],
                                     vertex_ids=feet)
        lowest.append(verts[..., 1].amin(dim=-1))
    lowest = torch.cat(lowest, dim=1)
    if floor is None:
        # One plane per clip in the batch: pooling them would put one clip's
        # ground under another clip's feet.
        floor = torch.quantile(lowest.float(), 0.05, dim=1)[:, None]
    elif torch.is_tensor(floor):
        floor = floor.to(device=lowest.device, dtype=lowest.dtype).reshape(lowest.shape)
    depth = (floor - lowest).clamp_min(0.0).reshape(-1)
    return {
        "max_cm": round(float(depth.max()) * 100.0, 4),
        "frames_over_1cm": int((depth > 0.01).sum()),
        "count": int((depth > 0.0).sum()),
        # Unrounded: the reference clip is measured against this exact plane, and
        # rounding it here would move every delta by up to half a tenth of a mm.
        "floor": _median(floor) if torch.is_tensor(floor) else float(floor),
        "float_cm": round(_median(lowest - floor) * 100.0, 4),
    }


def smoothness(joints, fps, weights=None):
    """Pose roughness per frame, in metric units of the finite differences.

    jitter is the third difference in m/s^3, accel_mean the second in m/s^2, and
    root_accel is the second difference on the root joint alone: they separate
    body shake from a walking root.  Both averages run over the 22 body joints,
    because the 30 hand joints are 57% of the skeleton and a still hand would
    otherwise read as a smooth body; the hands keep a diagnostic row of their own.

    A second difference needs three frames and a third needs four, so a 3 frame
    clip still reports the two accelerations instead of zeroing every row.

    jitter is the bare third difference: it is not the /10-scaled
    evaluation/metrics.compute_jitter of the upstream code, and the two numbers
    are no longer the same quantity (docs/metrics.md section 4).

    ``weights`` is an optional (B, T, 52) in [0, 1] joint mask.  It reweights the
    per-joint norms so a shot's in-frame half can be measured without the
    invisible joints pulling the mean; without it the arithmetic is the
    historical one, bit for bit.
    """
    pose = joints.double()
    values = {"jitter": 0.0, "accel_mean": 0.0, "root_accel": 0.0, "finger_jitter": 0.0}
    if weights is None:
        if pose.shape[1] >= 3:
            second = pose[:, 2:] - 2 * pose[:, 1:-1] + pose[:, :-2]
            values["accel_mean"] = round(
                float(second[:, :, :BODY_JOINTS].norm(dim=-1).mean()) * float(fps) ** 2, 6)
            values["root_accel"] = round(
                float(second[:, :, 0].norm(dim=-1).mean()) * float(fps) ** 2, 6)
        if pose.shape[1] >= 4:
            third = pose[:, 3:] - 3 * pose[:, 2:-1] + 3 * pose[:, 1:-2] - pose[:, :-3]
            values["jitter"] = round(
                float(third[:, :, :BODY_JOINTS].norm(dim=-1).mean()) * float(fps) ** 3, 6)
            values["finger_jitter"] = round(
                float(third[:, :, BODY_JOINTS:].norm(dim=-1).mean()) * float(fps) ** 3, 6)
        return values
    weights = torch.as_tensor(weights, dtype=torch.float64, device=joints.device)
    if weights.dim() == 2:
        weights = weights[None]
    if weights.shape[0] == 1 and pose.shape[0] > 1:
        weights = weights.expand(pose.shape[0], -1, -1)

    def weighted(norm, mask):
        total = mask.sum()
        if float(total) <= 0.0:
            return 0.0
        return float((norm * mask).sum() / total)

    if pose.shape[1] >= 3:
        second = pose[:, 2:] - 2 * pose[:, 1:-1] + pose[:, :-2]
        body = second[:, :, :BODY_JOINTS].norm(dim=-1)
        values["accel_mean"] = round(weighted(body, weights[:, 2:, :BODY_JOINTS]) * float(fps) ** 2, 6)
        values["root_accel"] = round(weighted(second[:, :, 0].norm(dim=-1),
                                               weights[:, 2:, 0]) * float(fps) ** 2, 6)
    if pose.shape[1] >= 4:
        third = pose[:, 3:] - 3 * pose[:, 2:-1] + 3 * pose[:, 1:-2] - pose[:, :-3]
        values["jitter"] = round(weighted(third[:, :, :BODY_JOINTS].norm(dim=-1),
                                           weights[:, 3:, :BODY_JOINTS]) * float(fps) ** 3, 6)
        values["finger_jitter"] = round(weighted(third[:, :, BODY_JOINTS:].norm(dim=-1),
                                                  weights[:, 3:, BODY_JOINTS:]) * float(fps) ** 3, 6)
    return values


def body_tilt(joints):
    """Angle between the hip-to-shoulder axis and world +Y, in degrees.

    A ground truth free check that the body is not leaning into the floor: no
    reference motion can tell whether the horizon was lost, world up cannot.
    Neck to pelvis is not exactly +Y in the SMPL-H neutral rest pose (the
    shoulders sit behind the hips), so the absolute number carries a ~4.2 degree
    offset and only the delta against a reference is meaningful.
    """
    axis = joints[..., list(SHOULDER_JOINTS), :].mean(dim=-2) - joints[..., list(HIP_JOINTS), :].mean(dim=-2)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    tilt = torch.acos(axis[..., 1].clamp(-1.0, 1.0)).reshape(-1).float() * (180.0 / torch.pi)
    return {
        "median_deg": round(_median(tilt), 4),
        "p95_deg": round(float(torch.quantile(tilt, 0.95)), 4),
    }


def summarize(motion, body, fps=30.0, floor=None, reference=None, *, joint_weights=None,
              contact_visibility=None):
    """Return (metrics, report) for one motion, optionally against a reference.

    Every reported number is calibrated to a phase 1 change: slip and
    penetration move in cm, the finite differences in m/s^2 and m/s^3, and with a
    reference each row also carries its signed delta so a pass that helps one row
    and hurts another is visible instead of averaged away.  floor=None measures
    against the clip's own support plane; the report always prints which plane it
    used.  A row nobody measured is NaN, and its delta prints "-".

    ``joint_weights`` and ``contact_visibility`` are the in-frame split used by
    :func:`summarize_with_visibility`; both default to None, which is the exact
    historical arithmetic and the exact historical key set.
    """
    fps = float(fps)
    rot6d = motion["rot6d"]
    joints = body.joints(rot6d, motion["shapes"], motion.get("trans"))
    contact = contact_mask(joints, motion.get("foot_contacts"), fps=fps)
    if contact_visibility is not None:
        v_foot = foot_visibility(contact_visibility, contact.shape[0], contact.shape[1],
                                 contact.device, torch.float32)
        if v_foot is not None:
            contact = contact & (v_foot > 0.05).repeat_interleave(2, dim=-1)
    slip = slip_cm(joints, contact, fps)
    depth = penetration(body, motion, floor)
    rough = smoothness(joints, fps, joint_weights)
    tilt = body_tilt(joints)

    if floor is None:
        floor_mode = "auto"
    elif torch.is_tensor(floor):
        floor_mode = "motion"
    else:
        floor_mode = "fixed"
    metrics = {
        "frames": int(rot6d.shape[1]),
        "seconds": round(rot6d.shape[1] / fps, 3),
        "batch": int(rot6d.shape[0]),
        "fps": round(fps, 3),
        "floor_mode": floor_mode,
        "floor_m": round(depth["floor"], 4),
        "float_cm": depth["float_cm"],
        "contact_ratio": round(float(contact.float().mean()), 3),
        "slip_p95_cm": slip["p95"],
        "slip_mean_cm": slip["mean"],
        "slip_max_cm": slip["max"],
        "slip_pairs": slip["pairs"],
        "penetration_max_cm": depth["max_cm"],
        "penetration_frames_over_1cm": depth["frames_over_1cm"],
        "penetration_frames": depth["count"],
        "jitter": rough["jitter"],
        "accel_mean": rough["accel_mean"],
        "root_accel": rough["root_accel"],
        "finger_jitter": rough["finger_jitter"],
        "body_tilt_median_deg": tilt["median_deg"],
        "body_tilt_p95_deg": tilt["p95_deg"],
        # Copy, so a caller editing the result cannot change the next report.
        "calibration": dict(CALIBRATION),
    }
    if reference is not None:
        # Same plane for both, otherwise the delta compares two different grounds:
        # a per-frame track has to go through as it came, not flattened to a median.
        baselines, _ = summarize(reference, body, fps, floor)
        metrics["relative"] = {}
        for key, _label, _unit, _marker in ROWS:
            if math.isnan(metrics[key]) or math.isnan(baselines[key]):
                # A row neither side measured has a delta of "-", not a number.
                metrics["relative"][key] = {"delta": None, "percent": None}
                continue
            delta = round(metrics[key] - baselines[key], 6)
            percent = None if not baselines[key] else round(delta / abs(baselines[key]) * 100.0, 2)
            metrics["relative"][key] = {"delta": delta, "percent": percent}
    return metrics, _report(metrics)


def summarize_with_visibility(motion, body, visibility, fps=30.0, floor=None):
    """Split the joint metrics into full-body and in-frame readings.

    ``full_body`` is :func:`summarize` exactly as every existing caller reads
    it.  ``in_frame`` re-runs the same measurement with the per-joint visibility
    from :mod:`flowhmr_core.truncation` as a weight on smoothness and on the
    contact mask, plus ``visible_ratio``: the mean joint weight over the clip.
    That is the number a truncated shot should be judged by, while the
    full-body row stays comparable with every earlier report.
    """
    full_body, _ = summarize(motion, body, fps, floor)
    frames = int(motion["rot6d"].shape[1])
    batch = int(motion["rot6d"].shape[0])
    joints = parts_to_joints_52(visibility)
    weights = torch.from_numpy(joints).to(dtype=torch.float32)
    if weights.shape[0] != frames:
        index = np.linspace(0, weights.shape[0] - 1, frames).round().astype(int)
        weights = weights[index]
    weights = weights[None].expand(batch, -1, -1)
    in_frame, _ = summarize(motion, body, fps, floor, joint_weights=weights,
                            contact_visibility=visibility)
    in_frame["visible_ratio"] = round(float(weights.mean()), 4)
    return {"full_body": full_body, "in_frame": in_frame}


def reprojection(body, motion, intrinsic=None, rotation=None, masks=None, boxes=None,
                 reference_height=REFERENCE_HEIGHT_M, max_frames=None, raster_scale=1.0,
                 visibility=None, subject_profile=None):
    """Silhouette overlap of the skinned mesh against the source frames.

    `masks` are the per-frame person masks (frames, H, W); without them the
    metric falls back to the overlap of the projected silhouette box with
    `boxes`, the tracked person box.  `intrinsic` is OpenCV layout, (3, 3) or
    (frames, 3, 3); without it the upstream diagonal focal of the frame size is
    used, which is the intrinsic SAM 3D Body was conditioned on.

    Translating the silhouette to the mask costs nothing that is being measured;
    scaling it to fit would cancel the size itself, so the depth comes from the
    reference height and only its position is aligned.

    ``subject_profile`` may supply ``proportions["height_m"]`` as that reference,
    which is the body this shot actually measured.  ``visibility`` adds
    ``in_frame_iou`` / ``in_frame_frames``: the same overlap restricted to the
    frames the whole body is in the image.  Without ``visibility`` no extra key
    is added, so every existing caller sees the historical dict.
    """
    if subject_profile and isinstance(subject_profile.get("proportions"), dict):
        measured = subject_profile["proportions"].get("height_m")
        if measured is not None and float(measured) > 0.0:
            reference_height = float(measured)
    # One silhouette against one mask track: every slab of the motion is sliced to
    # the first clip, not just rot6d, or a (2,T) motion skins against a (1,T) pass.
    rot6d = motion["rot6d"][0:1]
    shapes = motion["shapes"][0:1]
    trans = motion.get("trans")
    trans = None if trans is None else trans[0:1]
    total = int(rot6d.shape[1])
    visible_series = None
    if visibility is not None:
        visible = overall_visibility(visibility, 1, total)
        if visible is not None:
            visible_series = visible[0].detach().cpu().numpy().astype(np.float32)
    picks = None
    if max_frames is not None and total > int(max_frames):
        picks = np.linspace(0, total - 1, max(int(max_frames), 1)).round().astype(int)
        rot6d = rot6d[:, picks]
        if trans is not None and trans.shape[1] > 1:
            trans = trans[:, picks]

    # The body model chunks the skinning pass; the silhouette needs float64 only
    # for the projection, so the stack is converted once.
    verts = body.vertices(rot6d, shapes, trans)[0]
    verts = verts.double().cpu().numpy()
    frames = verts.shape[0]
    if masks is not None:
        masks = np.asarray(masks)
        if picks is not None:
            masks = masks[picks]
        height_px, width_px = int(masks.shape[1]), int(masks.shape[2])
    elif intrinsic is not None:
        first = _intrinsic(intrinsic, total)[0]
        width_px, height_px = int(round(2.0 * first[0, 2])), int(round(2.0 * first[1, 2]))
    else:
        raise ValueError("reprojection needs a person mask or camera intrinsics for the frame size")
    k = _intrinsic(intrinsic, total, width_px, height_px)
    if picks is not None:
        k = k[picks]
    boxes = _person_boxes(boxes, masks, width_px, height_px)
    if picks is not None and boxes.shape[0] == total:
        boxes = boxes[picks]
    heights = boxes[:, 3] - boxes[:, 1]
    placed = np.isfinite(heights) & (heights > 1.0)
    if not placed.any():
        raise ValueError("no usable person box in the frames: cannot place the body in front of the camera")
    person_px = float(np.median(heights[placed]))
    depth = float(np.median(k[:, 0, 0])) * float(reference_height) / person_px

    if rotation is None:
        camera_space = verts.copy()
    else:
        rotation = _rotation(rotation, total)
        if picks is not None:
            rotation = rotation[picks]
        camera_space = np.einsum("tij,tvj->tvi", rotation, verts)
    camera_space[..., 2] += depth
    z = np.maximum(camera_space[..., 2], 1e-3)
    # +X is left and +Y is up in the predicted world, so both image axes flip.
    points = np.stack([k[:, 0, 2][:, None] - k[:, 0, 0][:, None] * camera_space[..., 0] / z,
                       k[:, 1, 2][:, None] - k[:, 1, 1][:, None] * camera_space[..., 1] / z], axis=-1)

    anchor = int(np.argmin(np.abs(heights - person_px)))
    projected = _bbox(points[anchor])
    if projected is not None and np.isfinite(boxes[anchor]).all():
        points += 0.5 * (boxes[anchor, :2] + boxes[anchor, 2:] - projected[:2] - projected[2:])

    r_scale = float(raster_scale)
    if 0.0 < r_scale < 1.0:
        width_px = max(16, int(round(width_px * r_scale)))
        height_px = max(16, int(round(height_px * r_scale)))
        points = points * r_scale
        boxes = boxes * r_scale
        if masks is not None:
            masks = np.stack([
                cv2.resize(masks[i].astype(np.uint8), (width_px, height_px), interpolation=cv2.INTER_NEAREST)
                for i in range(frames)
            ])

    faces = body.faces.cpu().numpy().astype(np.int32)
    canvas = np.empty((height_px, width_px), np.uint8)
    series = np.full(frames, np.nan, dtype=np.float64)
    for frame in range(frames):
        # A face with a vertex closer than the near plane projects through the
        # camera origin: its fan is not the silhouette, it is the whole frame.
        front = camera_space[frame][faces][..., 2].min(axis=1) > NEAR_PLANE_M
        poly = np.clip(np.round(points[frame]), -1e4, 1e4).astype(np.int32)
        canvas[:] = 0
        cv2.fillPoly(canvas, poly[faces[front]], 1)
        silhouette = canvas.astype(bool)
        if masks is not None:
            target = masks[frame].astype(bool)
            union = int(np.count_nonzero(silhouette | target))
            series[frame] = np.count_nonzero(silhouette & target) / union if union else np.nan
            continue
        box = boxes[frame]
        outer = _bbox(points[frame])
        if outer is None or not np.isfinite(box).all():
            continue
        intersection = float(np.prod(np.maximum(0.0, np.minimum(outer[2:], box[2:])
                                             - np.maximum(outer[:2], box[:2]))))
        union = float(np.prod(outer[2:] - outer[:2]) + np.prod(box[2:] - box[:2]) - intersection)
        series[frame] = intersection / union if union > 0 else np.nan

    valid = series[np.isfinite(series)]
    if valid.size == 0:
        raise ValueError("reprojection matched no frame: check that the mask and the motion share frames")
    result = {
        "source": "mask" if masks is not None else "box",
        "frames": frames,
        "series": torch.from_numpy(np.nan_to_num(series, nan=0.0).astype(np.float32)),
        "median": round(float(np.median(valid)), 4),
        "p5": round(float(np.quantile(valid, 0.05)), 4),
        "mean": round(float(valid.mean()), 4),
        "depth_m": round(depth, 4),
        "reference_m": float(reference_height),
        "person_px": round(person_px, 2),
    }
    if visible_series is not None:
        if picks is not None:
            visible_series = visible_series[picks]
        if len(visible_series) == frames:
            inside = visible_series >= 0.5
        else:
            inside = np.ones(frames, dtype=bool)
        result["in_frame_frames"] = int(inside.sum())
        chosen = series[inside & np.isfinite(series)]
        result["in_frame_iou"] = (round(float(np.median(chosen)), 4)
                                   if chosen.size else float("nan"))
    return result


def _intrinsic(intrinsic, frames, width=0, height=0):
    if intrinsic is None:
        focal = float(np.hypot(height, width))
        matrix = np.array([[[focal, 0.0, width / 2.0],
                            [0.0, focal, height / 2.0],
                            [0.0, 0.0, 1.0]]], dtype=np.float64)
    else:
        matrix = intrinsic.detach().cpu().numpy() if torch.is_tensor(intrinsic) else np.asarray(intrinsic)
        matrix = np.asarray(matrix, dtype=np.float64).reshape(-1, 3, 3)
    if matrix.shape[0] == 1:
        matrix = np.repeat(matrix, frames, axis=0)
    if matrix.shape[0] != frames:
        raise ValueError(f"intrinsics have {matrix.shape[0]} frames, the motion has {frames}")
    return matrix


def _rotation(rotation, frames):
    matrix = rotation.detach().cpu().numpy() if torch.is_tensor(rotation) else np.asarray(rotation)
    matrix = np.asarray(matrix, dtype=np.float64).reshape(-1, 3, 3)
    if matrix.shape[0] != frames:
        raise ValueError(f"camera rotation has {matrix.shape[0]} frames, the motion has {frames}")
    return matrix


def _person_boxes(boxes, masks, width, height):
    if boxes is not None:
        boxes = boxes.detach().cpu().numpy() if torch.is_tensor(boxes) else np.asarray(boxes)
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
        if float(np.nanmax(boxes)) <= 1.5:
            boxes[:, [0, 2]] *= width
            boxes[:, [1, 3]] *= height
        return boxes
    count = masks.shape[0]
    boxes = np.full((count, 4), np.nan, dtype=np.float64)
    for frame in range(count):
        rows = np.flatnonzero(masks[frame].any(axis=1))
        if rows.size == 0:
            continue
        columns = np.flatnonzero(masks[frame].any(axis=0))
        boxes[frame] = [columns[0], rows[0], columns[-1] + 1, rows[-1] + 1]
    return boxes


def _bbox(points):
    finite = np.isfinite(points).all(axis=-1)
    if not finite.any():
        return None
    picked = points[finite]
    return np.array([picked[:, 0].min(), picked[:, 1].min(),
                     picked[:, 0].max(), picked[:, 1].max()], dtype=np.float64)


def _number(value):
    """Three significant digits, scientific only where the fixed form is noise."""
    if math.isnan(value):
        return "-"
    if value == 0:
        return "0"
    if abs(value) < 1e-3:
        return f"{value:.2e}"
    return f"{value:.3g}"


def _report(metrics):
    lines = [
        f"FlowHMR motion metrics | {metrics['batch']}x{metrics['frames']} frames "
        f"@ {metrics['fps']} fps | floor {metrics['floor_mode']} {metrics['floor_m']} m | "
        f"contact slots {metrics['contact_ratio'] * 100:.0f}%",
        "  '<' means lower is better; body tilt is a diagnostic without a target.",
    ]
    for key, label, unit, marker in ROWS:
        note = ""
        if key == "penetration_max_cm":
            note = (f"  ({metrics['penetration_frames_over_1cm']} of "
                    f"{metrics['frames'] * metrics['batch']} frames deeper than 1 cm)")
        elif key == "float_cm":
            note = "  (median lowest foot above the plane; negative = sinking)"
        elif key == "slip_p95_cm":
            pairs = metrics["slip_pairs"]
            note = (f"  ({pairs} planted frame pairs)" if pairs
                    else "  (no frame pair planted at both ends: not measured)")
        lines.append(f"  {label:<20} {_number(metrics[key]):>10} {unit:<6} {marker}{note}")
    relative = metrics.get("relative")
    if relative:
        lines.append("  relative to reference:")
        for key, label, unit, marker in ROWS:
            item = relative[key]
            delta = "-" if item["delta"] is None else f"{item['delta']:+.3g}"
            percent = "" if item["percent"] is None else f" {item['percent']:+.1f}%"
            lines.append(f"  {label:<20} {_number(metrics[key]):>10} {unit:<6} "
                         f"delta {delta}{percent} {marker}")
    return "\n".join(line.rstrip() for line in lines)