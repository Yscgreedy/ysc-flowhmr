"""Quality measurements for a decoded FlowHMR motion.

Every function here only reads the motion dict, so a metrics node can sit on any
branch of a graph without changing what it reports.  Units follow what the
optimization passes are judged by: centimetres for foot contact artefacts,
millimetres for skeleton damage and degrees for world tilt.
"""

import cv2
import numpy as np
import torch

from .lbs_function import blend_shapes

# foot_contacts order is left ankle / left toe / right ankle / right toe.
FOOT_POINTS = (7, 10, 8, 11)
SHOULDER_JOINTS = (16, 17)
HIP_JOINTS = (1, 2)
# Vertex ids are cheap, but a full skinned mesh per frame is not: bound the peak
# by skinning a window of frames at a time and keeping only the foot minimum.
VERTEX_CHUNK = 96
# FlowHMR predicts a root-centred world: the camera conditioning carries rotation
# only, so the body sits at the origin with no absolute depth.  A reprojection
# therefore parks it at the depth a person of this height must stand at to fill
# the mask, the one depth that does not cancel the metric scale being measured:
# a body whose betas make it 9% larger projects 9% larger.
REFERENCE_HEIGHT_M = 1.70

# (key, label, unit, marker) for the report.  "<" marks a number to push down;
# body tilt has no marker: leaning is not wrong by itself, it is the reading that
# tells the phase 1 passes which failure mode they moved.
ROWS = (
    ("slip_p95_cm", "foot slip p95", "cm", "<"),
    ("penetration_max_cm", "penetration", "cm", "<"),
    ("float_cm", "clip float", "cm", ""),
    ("jitter", "jitter", "m/s^3", "<"),
    ("jerk", "jerk", "m/s^2", "<"),
    ("root_accel", "root accel", "m/s^2", "<"),
    ("body_tilt_median_deg", "body tilt median", "deg", ""),
    ("body_tilt_p95_deg", "body tilt p95", "deg", ""),
    ("bone_error_mean_mm", "bone error mean", "mm", "<"),
    ("bone_error_max_mm", "bone error max", "mm", "<"),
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
    "date": "2026-11-29",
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


def contact_mask(joints, foot_contacts, threshold=0.5, floor_tol=0.05, swing_speed=0.05):
    """(B,T,4) bool: which foot point is planted on the ground.

    The contact channels are probabilities, and on real FlowHMR exports they sit
    near 1 on every frame, so a threshold alone calls a whole clip planted.  Two
    geometric gates decide instead, both evaluated per foot:

    * height: the foot's lowest point is within floor_tol of the clip floor.  The
      test is per foot because the ankle joint sits ~6 cm above the toe joint in
      SMPL-H; compared point by point, every ankle slot would be rejected.
    * swing_speed: the foot moves at most this many metres per frame.  A swing
      leg covers 20-50 cm per frame, so a loose 5 cm ceiling removes it.  This
      only excludes swing: slip is measured separately and is far below it.

    Without contacts the only remaining signal is that a planted point moves far
    slower than the clip median.
    """
    feet = joints[..., list(FOOT_POINTS), :]
    if foot_contacts is None:
        if feet.shape[1] < 2:
            # no frame pair, so nothing can be shown to be still.
            return torch.zeros(*feet.shape[:3], dtype=torch.bool, device=joints.device)
        step = (feet[:, 1:, :, [0, 2]] - feet[:, :-1, :, [0, 2]]).norm(dim=-1)
        # A gate, not a report value, but it takes the same median reading as the
        # report: one convention per module.  Switching it moved no contact mask
        # and no reported row on the 28 real exports and the synthetic fixtures.
        planted = step <= 0.05 * _median(step)
        # entry t answers "did the point move between t-1 and t"; frame 0 borrows frame 1.
        return torch.cat([planted[:, :1], planted], dim=1)
    low = feet[..., 1].unflatten(-1, (2, 2)).amin(dim=-1)
    still = torch.ones_like(low, dtype=torch.bool)
    if feet.shape[1] > 1:
        step = (feet[:, 1:, :, [0, 2]] - feet[:, :-1, :, [0, 2]]).norm(dim=-1)
        still = torch.cat([step[:, :1], step], dim=1).unflatten(-1, (2, 2)).amax(dim=-1) <= swing_speed
    grounded = low <= low.amin(dim=(1, 2), keepdim=True) + floor_tol
    planted = foot_contacts.to(joints.device) > threshold
    return planted & (grounded & still).repeat_interleave(2, dim=-1)


def slip_cm(joints, contact, fps):
    """Foot travel between two frames where the same point stays planted, in cm.

    Only pairs are counted: a foot that lifts and lands elsewhere did not slide,
    it stepped.  Travel is scaled to a 30 fps reference so a clip sampled
    elsewhere stays comparable; at 30 fps it is the raw per-frame slip.
    """
    feet = joints[..., list(FOOT_POINTS), :][..., [0, 2]]
    step = (feet[:, 1:] - feet[:, :-1]).norm(dim=-1) * (100.0 * float(fps) / 30.0)
    held = (contact[:, 1:] & contact[:, :-1]).reshape(-1)
    values = step.reshape(-1)[held].float()
    if values.numel() == 0:
        return {"p95": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "p95": round(float(torch.quantile(values, 0.95)), 4),
        "mean": round(float(values.mean()), 4),
        "max": round(float(values.max()), 4),
    }


def penetration(body, motion, floor=None):
    """Deepest skinned foot vertex below the support plane, in cm.

    floor=None derives the plane from the clip: the fifth percentile of the
    per-frame foot minimum.  A real export is often not floor aligned, and
    pinning the plane to 0 would then report every frame as 10 cm underground.
    The percentile instead of the plain minimum keeps one noisy frame from
    redefining the ground, so a genuine dip still shows.  A float pins the plane,
    which is what an absolute check needs; a (batch, frames) tensor is the
    per-frame ground track Foot Contact IK writes, which is what a clip whose
    support plane moves should be measured against.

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
        floor = torch.quantile(lowest.float().reshape(-1), 0.05)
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


def smoothness(joints, fps):
    """Pose roughness per frame, in metric units of the finite differences.

    jitter keeps upstream evaluation/metrics.compute_jitter's four point stencil
    and its /10 scale so numbers stay comparable with published FlowHMR runs.
    jerk is the three point stencil (second difference, m/s^2) and root_accel is
    the same stencil on the root joint alone: they separate body shake from a
    walking root.
    """
    if joints.shape[1] < 4:
        return {"jitter": 0.0, "jerk": 0.0, "root_accel": 0.0}
    pose = joints.double()
    jitter = (pose[:, 3:] - 3 * pose[:, 2:-1] + 3 * pose[:, 1:-2] - pose[:, :-3])
    jerk = pose[:, 2:] - 2 * pose[:, 1:-1] + pose[:, :-2]
    root = jerk[:, :, 0]
    return {
        "jitter": round(float(jitter.norm(dim=-1).mean()) * float(fps) ** 3 / 10.0, 6),
        "jerk": round(float(jerk.norm(dim=-1).mean()) * float(fps) ** 2, 6),
        "root_accel": round(float(root.norm(dim=-1).mean()) * float(fps) ** 2, 6),
    }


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


def bone_error(body, motion):
    """Per bone length error against the shaped rest skeleton, in mm.

    Rotations cannot stretch a bone, so any error above the float noise floor
    means an upstream stage (IK, retarget, blend) damaged the skeleton.  The
    rest side is the same shaped skeleton the forward pass poses, which makes
    this a self consistency check and blind to a wrong shape vector.
    """
    # Reshape by the shape batch: a (1,1,16) vector broadcasts over a larger
    # batch, and splitting it per motion batch would read the wrong betas.
    betas = motion["shapes"].reshape(motion["shapes"].shape[0], -1).to(body.j_template.dtype)
    rest = (body.j_template[None] + blend_shapes(betas, body.j_shapedirs)).double()
    posed = body.joints(motion["rot6d"], motion["shapes"], motion.get("trans")).double()
    parents = body.parents[1:]
    posed_lengths = (posed[..., 1:, :] - posed[..., parents, :]).norm(dim=-1)
    rest_lengths = (rest[..., 1:, :] - rest[..., parents, :]).norm(dim=-1)
    error = (posed_lengths - rest_lengths.unsqueeze(1)).abs() * 1000.0
    return {
        "mean_mm": round(float(error.mean()), 6),
        "max_mm": round(float(error.max()), 6),
    }


def summarize(motion, body, fps=30.0, floor=None, reference=None):
    """Return (metrics, report) for one motion, optionally against a reference.

    Every reported number is calibrated to a phase 1 change: slip and
    penetration move in cm, skeleton damage in mm, and with a reference each
    row also carries its signed delta so a pass that helps one row and hurts
    another is visible instead of averaged away.  floor=None measures against
    the clip's own support plane; the report always prints which plane it used.
    """
    fps = float(fps)
    rot6d = motion["rot6d"]
    joints = body.joints(rot6d, motion["shapes"], motion.get("trans"))
    contact = contact_mask(joints, motion.get("foot_contacts"))
    slip = slip_cm(joints, contact, fps)
    depth = penetration(body, motion, floor)
    rough = smoothness(joints, fps)
    tilt = body_tilt(joints)
    bones = bone_error(body, motion)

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
        "penetration_max_cm": depth["max_cm"],
        "penetration_frames_over_1cm": depth["frames_over_1cm"],
        "penetration_frames": depth["count"],
        "jitter": rough["jitter"],
        "jerk": rough["jerk"],
        "root_accel": rough["root_accel"],
        "body_tilt_median_deg": tilt["median_deg"],
        "body_tilt_p95_deg": tilt["p95_deg"],
        "bone_error_mean_mm": bones["mean_mm"],
        "bone_error_max_mm": bones["max_mm"],
        # Copy, so a caller editing the result cannot change the next report.
        "calibration": dict(CALIBRATION),
    }
    if reference is not None:
        # Same plane for both, otherwise the delta compares two different grounds.
        baselines, _ = summarize(reference, body, fps, depth["floor"])
        metrics["relative"] = {}
        for key, _label, _unit, _marker in ROWS:
            delta = round(metrics[key] - baselines[key], 6)
            percent = None if not baselines[key] else round(delta / abs(baselines[key]) * 100.0, 2)
            metrics["relative"][key] = {"delta": delta, "percent": percent}
    return metrics, _report(metrics)


def reprojection(body, motion, intrinsic=None, rotation=None, masks=None, boxes=None,
                 reference_height=REFERENCE_HEIGHT_M, max_frames=None, raster_scale=1.0):
    """Silhouette overlap of the skinned mesh against the source frames.

    `masks` are the per-frame person masks (frames, H, W); without them the
    metric falls back to the overlap of the projected silhouette box with
    `boxes`, the tracked person box.  `intrinsic` is OpenCV layout, (3, 3) or
    (frames, 3, 3); without it the upstream diagonal focal of the frame size is
    used, which is the intrinsic SAM 3D Body was conditioned on.

    Translating the silhouette to the mask costs nothing that is being measured;
    scaling it to fit would cancel the size itself, so the depth comes from the
    reference height and only its position is aligned.
    """
    rot6d = motion["rot6d"][0:1]
    total = int(rot6d.shape[1])
    picks = None
    if max_frames is not None and total > int(max_frames):
        picks = np.linspace(0, total - 1, max(int(max_frames), 1)).round().astype(int)
        rot6d = rot6d[:, picks]
        trans = motion.get("trans")
        if trans is not None and trans.shape[1] > 1:
            trans = trans[:, picks]
    else:
        trans = motion.get("trans")

    # The body model chunks the skinning pass; the silhouette needs float64 only
    # for the projection, so the stack is converted once.
    verts = body.vertices(rot6d, motion["shapes"], trans)[0]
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
        poly = np.clip(np.round(points[frame]), -1e4, 1e4).astype(np.int32)
        canvas[:] = 0
        cv2.fillPoly(canvas, poly[faces], 1)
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
    return {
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
                    f"{metrics['frames']} frames deeper than 1 cm)")
        elif key == "float_cm":
            note = "  (median lowest foot above the plane; negative = sinking)"
        lines.append(f"  {label:<20} {_number(metrics[key]):>10} {unit:<6} {marker}{note}")
    relative = metrics.get("relative")
    if relative:
        lines.append("  relative to reference:")
        for key, label, unit, marker in ROWS:
            item = relative[key]
            percent = "" if item["percent"] is None else f" {item['percent']:+.1f}%"
            lines.append(f"  {label:<20} {_number(metrics[key]):>10} {unit:<6} "
                         f"delta {item['delta']:+.3g}{percent} {marker}")
    return "\n".join(line.rstrip() for line in lines)