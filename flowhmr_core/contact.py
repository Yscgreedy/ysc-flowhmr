"""Foot contact planning and closed-form leg IK for a decoded motion.

The upstream RGBMocap correction is four coupled steps, and they are kept apart
here so each one can be measured on its own: turn the predicted contacts into a
stable binary mask, estimate the ground, remove horizontal root drift while a
foot is planted, then rotate the leg so a planted ankle stays where it landed.
Root height is the only free variable for reach, so a target that cannot be
touched sinks the pelvis instead of stretching a bone.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

from . import kinematics as K
from .geometry import rot6d_to_rotation_matrix, rotation_matrix_to_rot6d
from .lbs_function import blend_shapes
from .motionops import DERIVED_KEYS, TRANS_HINT, blend_rot6d, require_keys
from .truncation import VISIBILITY_GATE, foot_visibility

# foot_contacts order is left ankle / left toe / right ankle / right toe.
FOOT_POINTS = (7, 10, 8, 11)
ANKLES = (7, 8)

SPEED_LIMIT = 0.7            # m/s a planted point may still drift
VERTICAL_LIMIT = 0.8         # m/s a planted point may still rise or drop
SOLE_SPREAD_LIMIT = 0.12     # m of height difference between one foot's ankle and toe
FLOOR_CLEARANCE = 0.10       # m above the estimated ground a planted foot may sit
FLOOR_SLOW_SPEED = 0.15      # m/s a sample may move and still show where the ground is
FOOT_WEIGHT = 0.5            # LBS weight a vertex needs before it counts as foot skin
FLOOR_WINDOW_SECONDS = 0.5   # s of fallback when a frame has no slow sample at all
CONTACT_ON = 0.6             # hysteresis entry, from get_foot_detect
CONTACT_OFF = 0.4            # hysteresis release
MIN_SEGMENT_SECONDS = 1.0 / 15.0  # shortest plant worth keeping
MAX_GAP_SECONDS = 0.1        # largest dropout between two plants that gets bridged
RELEASE = 0.65               # confidence a segment's peak needs to count as a plant
TV_LAMBDA = 0.02             # total-variation weight of the ground track
TV_ITERATIONS = 60
SLIP_REFERENCE_FPS = 30.0    # slip is scaled to this rate so clips stay comparable
SHIFT_LIMIT = 0.12           # m of horizontal root correction, the RGBMocap cap
SHIFT_SIGMA_SECONDS = 0.06   # Gaussian that turns the per-frame anchor offset into a path
FADE_SECONDS = 0.10          # s of smoothstep a plant is entered and left over


def contact_probability(joints, foot_contacts=None, fps=30.0, floor=None):
    """Per point contact probability and the binary mask it thresholds to.

    With a prediction the probability is the four predicted channels; without
    one it is the horizontal foot speed, which is the only signal left and is
    labelled as such in the report.  A frame only survives as contact when the
    geometry agrees: the foot moves slower than 0.7 m/s, rises or drops slower
    than 0.8 m/s, keeps its ankle and toe within 12 cm in height, and -- once a
    ground estimate exists -- stays within 10 cm of it.  That last gate is what
    keeps a foot that is merely held still in mid-air out of the plants.
    """
    batch, frames = joints.shape[:2]
    points = joints.double()[..., list(FOOT_POINTS), :]
    step = torch.zeros_like(points)
    step[:, 1:] = points[:, 1:] - points[:, :-1]
    if frames > 1:
        step[:, 0] = step[:, 1]
    height = points[..., 1].reshape(batch, frames, 2, 2)
    low = height.min(dim=-1).values
    rise = torch.zeros_like(low)
    rise[:, 1:] = low[:, 1:] - low[:, :-1]
    if frames > 1:
        rise[:, 0] = rise[:, 1]
    speed = step[..., [0, 2]].reshape(batch, frames, 2, 2, 2).mean(dim=-2).norm(dim=-1) * float(fps)

    if foot_contacts is None:
        # Normalised against the speed limit rather than the clip maximum: a
        # standing clip would otherwise score its own fastest frame as airborne.
        prob = (1.0 - speed / SPEED_LIMIT).clamp(0.0, 1.0)
        prob = prob.unsqueeze(-1).expand(batch, frames, 2, 2).reshape(batch, frames, 4)
    else:
        prob = foot_contacts.double().to(joints.device).clamp(0.0, 1.0)

    near = torch.ones_like(speed, dtype=torch.bool)
    if floor is not None:
        near = (low - floor.unsqueeze(-1)) < FLOOR_CLEARANCE
    gate = (speed < SPEED_LIMIT) & (rise.abs() * float(fps) < VERTICAL_LIMIT) \
        & ((height.max(dim=-1).values - low) < SOLE_SPREAD_LIMIT) & near
    gate = gate.repeat_interleave(2, dim=-1)
    return prob, _morph(_hysteresis(prob) & gate, gate, _frames(MIN_SEGMENT_SECONDS, fps),
                        _frames(MAX_GAP_SECONDS, fps))


def sole_ground(body, motion, contact, chunk=48):
    """Per-frame sole plane in metres, from the skinned feet of a planted frame.

    The foot joints sit two to three centimetres above the sole, so a track
    measured on them is not the plane Floor Align lifts a clip onto or Metrics
    measures penetration against.  This one is the lowest foot vertex on the
    frames a foot is down, which is the same quantity both of those read, and it
    is what lets the three agree on one ground.  A quantile is not used here: a
    few hundred skin vertices have a lower twentieth above the sole, while four
    joint heights do not.
    """
    rot6d = motion["rot6d"]
    frames = rot6d.shape[1]
    trans = motion.get("trans")
    if trans is not None and trans.shape[1] == 1:
        trans = trans.expand(-1, frames, -1)
    feet = torch.nonzero(body.lbs_weights[:, list(FOOT_POINTS)].sum(dim=-1) > FOOT_WEIGHT,
                         as_tuple=True)[0]
    heights = []
    for start in range(0, frames, chunk):
        stop = start + chunk
        verts = body.vertices_subset(rot6d[:, start:stop], motion["shapes"],
                                     None if trans is None else trans[:, start:stop],
                                     vertex_ids=feet)
        heights.append(verts[..., 1])
    lowest = torch.cat(heights, dim=1).double().amin(dim=-1).unsqueeze(-1)
    planted = contact.reshape(contact.shape[0], frames, 4).any(dim=-1).unsqueeze(-1)
    window = _frames(FLOOR_WINDOW_SECONDS, float(motion.get("fps", 30.0)))
    return _series_track(lowest, planted.expand_as(lowest), window).squeeze(-1)


def _series_track(heights, slow, window):
    """Follow a support plane through time from per-frame candidates and samples.

    Runs on CPU NumPy in a single transfer: the series is T x 4 scalars, and
    running hundreds of per-frame quantiles and TV steps on CUDA spends its time
    in kernel launch and host syncs rather than arithmetic.
    """
    heights_np = heights.detach().cpu().numpy().astype(np.float64, copy=False)
    slow_np = slow.detach().cpu().numpy().astype(bool, copy=False)
    batch, frames = heights_np.shape[:2]
    track = np.empty((batch, frames), dtype=np.float64)
    for item in range(batch):
        series = _floor_track_np(heights_np[item], slow_np[item], window)
        padded = np.pad(series, (1, 1), mode="edge")
        smoothed = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
        track[item] = _tv1d_denoise_l2_np(smoothed, TV_LAMBDA, TV_ITERATIONS)
    return torch.from_numpy(track).to(dtype=torch.float64, device=heights.device)


def floor_series(joints, contact=None, fps=30.0):
    """Per frame ground height, tracked as a smooth step function of time.

    Only frames where a foot point barely moves can see the ground, so those are
    the samples; their 0.2 quantile is the ground because a lifted foot never
    reports lower than a planted one.  A frame without any slow sample borrows
    the surrounding window, the neighbourhood mean removes single frame spikes
    and the total-variation pass turns the track into the few plateaus a real
    floor has, without a global median assuming the ground never moves.

    "Barely moves" and "the surrounding window" are seconds, not frames: the same
    clip at 60 fps has twice as many frames of them and must read the same ground.
    """
    batch, frames = joints.shape[:2]
    points = joints.double()[..., list(FOOT_POINTS), :]
    heights = points[..., 1]
    step = torch.zeros_like(points)
    step[:, 1:] = points[:, 1:] - points[:, :-1]
    if frames > 1:
        step[:, 0] = step[:, 1]
    slow = step[..., [0, 2]].norm(dim=-1) < FLOOR_SLOW_SPEED / float(fps)
    if contact is not None:
        slow = slow & contact
    return _series_track(heights, slow, _frames(FLOOR_WINDOW_SECONDS, fps))


def fix_skate(trans, joints, targets, active, fps=30.0):
    """Root correction that moves the body back over the feet it planted.

    This is the RGBMocap shift, not the representation-side cumulated-step tool:
    the mean anchor offset over the planted feet gives one correction per frame,
    it is interpolated across the flight frames, softened with a 0.06 s Gaussian
    and capped at 12 cm of horizontal travel.  The cap is what keeps a real walk
    from being read as drift, so beyond it the legs are expected to absorb the
    rest.  Vertical is untouched: a sink is not a slide.
    """
    batch, frames = trans.shape[:2]
    points = joints.double()[..., list(ANKLES), :]
    support = active.any(dim=-1)
    weight = active.double()
    total = weight.sum(dim=-1, keepdim=True).clamp_min(1.0)
    drift = (((targets - points) * weight.unsqueeze(-1)).sum(dim=2) / total).cpu().numpy()
    shift = np.zeros((batch, frames, 3), dtype=np.float64)
    sigma = max(1.0, SHIFT_SIGMA_SECONDS * float(fps))
    for item in range(batch):
        planted = np.flatnonzero(support[item].cpu().numpy())
        if planted.size == 0:
            continue
        for axis in (0, 2):
            values = np.interp(np.arange(frames), planted, drift[item, planted, axis])
            shift[item, :, axis] = gaussian_filter1d(values, sigma, mode="nearest")
        norm = np.linalg.norm(shift[item][:, [0, 2]], axis=1)
        shift[item][:, [0, 2]] *= np.minimum(1.0, SHIFT_LIMIT / np.maximum(norm, 1e-8))[:, None]
    return trans + torch.as_tensor(shift, dtype=trans.dtype, device=trans.device)


def prune_segments(contact, prob, release=RELEASE):
    """Drop plants whose confidence never reaches the release threshold.

    The channels stay high for a frame or two around a real step and the
    hysteresis is deliberately loose, so a segment's peak -- not its mean --
    decides whether the foot was really resting on something.
    """
    if release <= 0.0:
        return contact
    batch, frames = contact.shape[:2]
    feet = contact.reshape(batch, frames, 2, 2).any(dim=-1)
    peak = prob.reshape(batch, frames, 2, 2).amax(dim=-1)
    result = contact.clone()
    for item in range(batch):
        for foot in range(2):
            for start, end in _runs(feet[item, :, foot]):
                if float(peak[item, start:end, foot].max()) < release:
                    result[item, start:end, foot * 2:foot * 2 + 2] = False
    return result


def plant_targets(joints, contact):
    """One fixed anchor per contact segment: the ankle position of its first frame.

    Upstream integrates a rolling anchor that drifts along with the foot inside
    the segment; a fixed anchor is the simplification used here, and it is what
    removes intra-segment slide completely instead of damping it.  The active
    mask marks the frames and feet the solver may rotate.
    """
    batch, frames = contact.shape[:2]
    feet = contact.reshape(batch, frames, 2, 2).any(dim=-1)
    ankles = joints.double()[..., list(ANKLES), :]
    targets = ankles.clone()
    active = torch.zeros((batch, frames, 2), dtype=torch.bool, device=joints.device)
    for item in range(batch):
        for foot in range(2):
            for start, end in _runs(feet[item, :, foot]):
                targets[item, start:end, foot] = ankles[item, start, foot]
                active[item, start:end, foot] = True
    return targets, active


def apply_contact_ik(motion, body, release=RELEASE, strength=1.0, plant=True, deskate=False,
                     floor_mode="auto", floor_height=0.0, pelvis_drop=0.05,
                     max_knee_flex=K.KNEE_FLEX_LIMIT_DEG, visibility=None):
    """Contact-corrected copy of the motion plus the numbers that judge it.

    Planting runs the leg IK and deskating moves the root back over the plants;
    with both off this only measures.  Strength blends the solved legs and the
    root height back toward the input.  Pelvis drop caps how far the root may
    sink to keep a plant reachable; a negative value instead sinks the whole clip
    by that much and leaves the cap at zero.  Everything is computed in float64
    and cast back at the end.  The ankle error is measured twice, once after the
    root correction and once after the IK, so the pair shows what the deskate
    left for the legs to fix.  Report numbers aggregate the batch: counts,
    segments and unreachable foot-frames are totals, errors are the worst case.

    Deskate is off by default.  The IK already removes the foot slide, and the
    shift -- which on a standing clip is the pose's own weight shift -- costs root
    acceleration and travel for no slip gain; the report carries the measured
    trade per clip.

    ``visibility`` is the optional :mod:`flowhmr_core.truncation` dict (or a
    (T,) / (B, T, 2) foot track).  When a foot is below the in-frame gate its
    predicted contact is not planted, the pelvis drop it would have asked for is
    removed, and the deskate shift cannot follow it.  A truncated shot therefore
    keeps the visible upper body where the image puts it instead of sinking it to
    reach a foot nobody can see.  ``None`` runs the historical arithmetic bit for
    bit; when omitted the motion's own ``visibility`` key is read.
    """
    if visibility is None:
        visibility = motion.get("visibility")
    motion = require_keys(motion, ("trans",), hint=TRANS_HINT)
    rot6d = motion["rot6d"]
    dtype, device = rot6d.dtype, rot6d.device
    batch, frames = rot6d.shape[:2]
    fps = float(motion.get("fps", 30.0))
    body = body.to(device)
    shapes = motion["shapes"]
    trans = motion["trans"].double()
    # Skinning needs one dtype throughout, so the forward pass runs on the input
    # tensors and every measurement after it is float64.
    joints = body.joints(rot6d, shapes, motion["trans"]).double()
    v_foot = foot_visibility(visibility, batch, frames, device, torch.float64)

    if floor_mode == "auto":
        floor = floor_series(joints, None, fps)
    else:
        floor = torch.full((batch, frames), float(floor_height), dtype=torch.float64, device=device)
    prob, contact = contact_probability(joints, motion.get("foot_contacts"), fps, floor)
    contact = prune_segments(contact, prob, release)
    if v_foot is not None:
        gate = (v_foot > VISIBILITY_GATE).repeat_interleave(2, dim=-1)
        contact = contact & gate
    slip_before = _slip_cm(joints, contact, fps)

    trans_out = trans.clone()
    targets, active = plant_targets(joints, contact)
    if deskate:
        trans_out = fix_skate(trans, joints, targets, active, fps)
        joints = joints + (trans_out - trans)[:, :, None, :]
        # The foot follows the corrected root; keeping the pre-shift anchor would
        # pull it back and cancel the shift.
        targets, active = plant_targets(joints, contact)

    roots = list(joints[..., 0, :].unbind(dim=0))
    local = rot6d_to_rotation_matrix(rot6d.double()).reshape(batch * frames, 52, 3, 3)
    rest = (body.j_template[None] + blend_shapes(shapes.to(body.j_template.dtype).reshape(batch, -1),
                                                 body.j_shapedirs)).double()
    bias = min(float(pelvis_drop), 0.0)
    cap = max(float(pelvis_drop), 0.0)
    drop = torch.zeros((batch, frames), dtype=torch.float64, device=device)
    solved = local.clone()
    error_before = []
    unreachable = 0
    flex = 0.0
    reach = 0.0
    for item in range(batch):
        posed = solved[item * frames:(item + 1) * frames]
        if plant and bool(active[item].any()):
            span = K.leg_lengths(rest[item]).sum(dim=-1) * K.REACH_MARGIN
            hips = joints[item][:, [1, 2], :].clone()
            need = K.reach_drop(rest[item], hips, targets[item]) * active[item]
            drop[item] = _envelope(need.amax(dim=-1), fps, cap)
            if v_foot is not None:
                drop[item] = drop[item] * v_foot[item].amax(dim=-1)
            hips[..., 1] -= (drop[item] - bias)[:, None]
            unreachable += int((active[item] & ((targets[item] - hips).norm(dim=-1) > span)).sum())
            roots[item] = roots[item].clone()
            roots[item][:, 1] -= drop[item] - bias
        positions, world = K.forward_kinematics(rest[item], roots[item], posed, body.parents)
        if plant and bool(active[item].any()):
            error_before.append((positions[:, list(ANKLES)] - targets[item]).norm(dim=-1))
            posed, report = K.solve_legs(rest[item], roots[item], posed, body.parents, positions,
                                         world, targets[item], active[item], max_flex_deg=max_knee_flex)
            flex = max(flex, report["max_knee_flex_deg"])
            reach = max(reach, report["max_reach_error_mm"])
        solved[item * frames:(item + 1) * frames] = posed

    # A frame with nothing planted, a disabled plant or a zero strength must come
    # back bit for bit, so only the frames the solver actually published are cut.
    solved_frames = active.any(dim=-1) if plant and float(strength) > 0.0 else torch.zeros_like(active[..., 0])
    fixed = rotation_matrix_to_rot6d(solved.reshape(batch, frames, 52, 3, 3)).to(dtype)
    if 0.0 < float(strength) < 1.0:
        fixed = blend_rot6d(rot6d, fixed, float(strength))
    # Planted frames stay hard-locked so the foot does not slide inside a plant or
    # at the end of the clip; the boundary correction decays over the adjacent
    # swing frames after a plant ends instead of snapping in one frame.
    published = publish_legs(rot6d, fixed, active, max(1, round(FADE_SECONDS * fps))) if bool(solved_frames.any()) else rot6d.clone()
    # Strength is the one number that says how much of the solve lands on the
    # clip, and the root it sinks is part of the solve: at zero the motion has to
    # come back as it went in, a negative pelvis_drop included.
    trans_out[..., 1] = trans_out[..., 1] - (drop - bias) * float(strength)

    result = dict(motion)
    result["rot6d"] = published.to(dtype)
    result["root_rot6d"] = result["rot6d"][:, :, 0]
    result["body_rot6d"] = result["rot6d"][:, :, 1:]
    result["trans"] = trans_out.to(dtype)
    for key in DERIVED_KEYS:
        result.pop(key, None)

    final, bone = [], 0.0
    for item in range(batch):
        posed, _ = K.forward_kinematics(rest[item], rest[item][0] + result["trans"][item].double(),
                                        rot6d_to_rotation_matrix(result["rot6d"][item].double()),
                                        body.parents)
        final.append(posed)
        bone = max(bone, _bone_error_mm(posed, rest[item], body.parents))
    final = torch.stack(final)
    # The ground the delivered feet stand on, measured after the solve from the
    # same slow-sample quantile the floor gate uses.  Every pass downstream reads
    # this one track instead of re-deriving its own plane.
    ground = sole_ground(body, result, contact)
    result["ground"] = ground.to(dtype)
    ankle_error = (final[..., list(ANKLES), :] - targets).norm(dim=-1)
    planted = bool(active.any())
    before_p95, before_max = _p95_max(torch.stack(error_before)[active] if error_before else None)
    after_p95, after_max = _p95_max(ankle_error[active] if planted else None)

    feet = contact.reshape(batch, frames, 2, 2).any(dim=-1)
    segments = [sum(len(_runs(feet[item, :, foot])) for item in range(batch)) for foot in range(2)]
    report = {
        "batch": batch,
        "frames": frames,
        "fps": round(fps, 3),
        "contact_source": "predicted" if motion.get("foot_contacts") is not None else "foot speed",
        "floor_mode": floor_mode,
        "floor_m": round(float(floor.median()), 4),
        "ground_m_median": round(float(ground.median()), 4),
        "ground_m_span_mm": round(float(ground.max() - ground.min()) * 1000.0, 3),
        "contact_frames": int(feet.any(dim=-1).sum()),
        "contact_ratio": round(float(feet.double().mean()), 4),
        "segments": segments,
        "ik_frames": int(solved_frames.sum()),
        "slip_before_p95_cm": round(slip_before, 4),
        "slip_p95_cm": round(_slip_cm(final, contact, fps), 4),
        "ankle_error_before_p95_mm": round(before_p95, 4),
        "ankle_error_before_max_mm": round(before_max, 4),
        "ankle_error_p95_mm": round(after_p95, 4),
        "ankle_error_max_mm": round(after_max, 4),
        "reach_error_max_mm": round(reach, 4),
        "bone_error_max_mm": round(bone, 6),
        "knee_flex_max_deg": round(flex, 3),
        "unreachable_frames": unreachable,
        "pelvis_drop_max_mm": round(float((drop - bias).max()) * 1000.0 * float(strength), 3),
        "deskate_shift_max_mm": round(float((trans_out - trans)[..., [0, 2]].norm(dim=-1).max()) * 1000.0, 3),
        "root_accel_before": round(_root_accel(trans, fps), 4),
        "root_accel_after": round(_root_accel(trans_out, fps), 4),
        "travel_before_m": round(_travel(trans), 4),
        "travel_after_m": round(_travel(trans_out), 4),
        "strength": float(strength),
        "release": float(release),
    }
    notes = []
    if motion.get("foot_contacts") is None:
        notes.append("no foot_contacts in the motion: confidence from horizontal foot speed")
    if plant:
        notes.append("fixed-anchor plants (upstream integrates a rolling anchor)")
    else:
        notes.append("plant disabled: only root drift and measurements were applied")
    if deskate:
        notes.append(f"deskate moved the root up to {report['deskate_shift_max_mm']:.1f} mm: "
                     f"root accel {report['root_accel_before']:.3f} -> {report['root_accel_after']:.3f} m/s^2, "
                     f"travel {report['travel_before_m']:.3f} -> {report['travel_after_m']:.3f} m")
    else:
        notes.append("fix_skate off: root path untouched; enable it only for a whole-clip drift, "
                     "a standing weight shift would be paid as root motion")
    if float(pelvis_drop) < 0.0:
        notes.append(f"negative pelvis_drop sinks the clip by {-bias:.3f} m")
    if float(pelvis_drop) == 0.0 and plant:
        notes.append("pelvis drop disabled: unreachable plants keep their reach error")
    if unreachable and not deskate:
        notes.append(f"{unreachable} planted foot-frames are out of reach; fix_skate or pelvis_drop can recover them")
    report["notes"] = notes
    return result, report


def format_report(report):
    lines = [
        f"contact IK | {report['batch']}x{report['frames']} frames @ {report['fps']} fps | "
        f"contacts {report['contact_source']} | floor {report['floor_m']:+.3f} m ({report['floor_mode']})",
        f"  planted    {report['contact_frames']} frames, {report['contact_ratio'] * 100:.0f}% of slots, "
        f"segments L{report['segments'][0]} R{report['segments'][1]}",
        f"  slip p95   {report['slip_before_p95_cm']:.3f} -> {report['slip_p95_cm']:.3f} cm",
        f"  ankle err  {report['ankle_error_before_p95_mm']:.3f}/{report['ankle_error_before_max_mm']:.3f} -> "
        f"{report['ankle_error_p95_mm']:.3f}/{report['ankle_error_max_mm']:.3f} mm p95/max",
        f"  bones      {report['bone_error_max_mm']:.2e} mm max, knee flex {report['knee_flex_max_deg']:.1f} deg",
        f"  reach      {report['unreachable_frames']} foot-frames beyond the leg, "
        f"pelvis drop {report['pelvis_drop_max_mm']:.1f} mm",
        f"  ground     sole plane median {report['ground_m_median']:+.4f} m, "
        f"span {report['ground_m_span_mm']:.1f} mm (Floor Align series, Metrics floor_mode motion)",
    ]
    for note in report["notes"]:
        lines.append(f"  note: {note}")
    return "\n".join(lines)


def _hysteresis(prob, on=CONTACT_ON, off=CONTACT_OFF):
    """Two thresholds: a noisy probability cannot chatter on one of them.

    Runs on CPU NumPy in one transfer instead of issuing per-frame tiny kernels
    on CUDA.
    """
    values = prob.detach().cpu().numpy()
    batch, frames, channels = values.shape
    contact = np.zeros((batch, frames, channels), dtype=bool)
    state = np.zeros((batch, channels), dtype=bool)
    for frame in range(frames):
        row = values[:, frame]
        state |= row > on
        state &= ~(row < off)
        contact[:, frame] = state
    return torch.from_numpy(contact).to(device=prob.device)


def _morph(contact, gate, min_len, max_gap):
    """Drop plants shorter than min_len and bridge dropouts the gate still allows.

    The gate is what said the foot was on the ground, and the mask is that gate
    already ANDed with the confidence, so the frames between two plants are the
    ones either signal rejected.  Only a hole the gate accepts on every frame is a
    dropout worth closing; one frame it rejects is the foot in the air, and
    bridging it would pin a swing frame to the ground.
    """
    contact_np = contact.detach().cpu().numpy()
    gate_np = gate.detach().cpu().numpy()
    batch, frames, channels = contact_np.shape
    result = np.zeros((batch, frames, channels), dtype=bool)
    for item in range(batch):
        for channel in range(channels):
            held = [(start, end) for start, end in _runs_seq(contact_np[item, :, channel].tolist())
                    if end - start >= min_len]
            merged = []
            for start, end in held:
                if (merged and start - merged[-1][1] <= max_gap
                        and bool(gate_np[item, merged[-1][1]:start, channel].all())):
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((start, end))
            for start, end in merged:
                result[item, start:end, channel] = True
    return torch.from_numpy(result).to(device=contact.device)


def publish_legs(rot6d, fixed, active, fade):
    """Publish solved leg chains on planted frames and decay exits into swing frames.

    Planted frames keep `fixed` bit for bit so fading never injects slide while a
    foot is on the ground (or at the clip end where the plant never lifted).
    After an internal plant ends at `end < frames`, the boundary correction delta
    decays over up to `fade` unplanted frames via smoothstep; unplanted frames
    whose boundary delta is identity or outside the fade window keep `rot6d`
    bit for bit.
    """
    published = rot6d.clone()
    batch, frames = rot6d.shape[:2]
    pred_m = rot6d_to_rotation_matrix(rot6d.double())
    fix_m = rot6d_to_rotation_matrix(fixed.double())
    eye = torch.eye(3, dtype=torch.float64, device=rot6d.device)
    for foot, chain in enumerate(K.LEGS):
        if not bool(active[..., foot].any()):
            continue
        for joint in chain:
            published[..., joint, :] = torch.where(active[..., foot, None], fixed[..., joint, :],
                                                   rot6d[..., joint, :])
        if fade <= 0:
            continue
        for item in range(batch):
            runs = _runs(active[item, :, foot])
            for index, (_start, end) in enumerate(runs):
                next_start = runs[index + 1][0] if index + 1 < len(runs) else frames
                if end >= frames or end >= next_start:
                    continue
                span = min(int(fade), next_start - end)
                step = torch.arange(1, span + 1, dtype=torch.float64, device=rot6d.device)
                phase = (1.0 - step / (int(fade) + 1)).clamp(0.0, 1.0)
                weight = (phase * phase * (3.0 - 2.0 * phase))[:, None].to(rot6d.dtype)
                for joint in chain:
                    delta = pred_m[item, end - 1, joint].transpose(-1, -2) @ fix_m[item, end - 1, joint]
                    if (delta - eye).abs().max() < 1e-7:
                        continue
                    target_m = pred_m[item, end:end + span, joint] @ delta.unsqueeze(0)
                    target_6d = rotation_matrix_to_rot6d(target_m).to(rot6d.dtype)
                    published[item, end:end + span, joint] = blend_rot6d(
                        published[item, end:end + span, joint], target_6d, weight)
    return published


def _frames(seconds, fps):
    """A constant written in seconds, in frames, and never shorter than one."""
    return max(1, int(round(float(seconds) * float(fps))))


def _runs_seq(values):
    """(start, end) of every truthy run in a Python sequence, end exclusive."""
    runs, start = [], None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def _runs(flags):
    """(start, end) of every True run, end exclusive."""
    return _runs_seq(flags.detach().cpu().tolist())


def _floor_track_np(heights, slow, window_frames):
    """Ground candidate per frame from the slow samples of one clip (CPU NumPy)."""
    frames = heights.shape[0]
    track = np.empty(frames, dtype=np.float64)
    for frame in range(frames):
        mask = slow[frame]
        if mask.any():
            track[frame] = np.quantile(heights[frame][mask], 0.2)
            continue
        start = max(0, frame - window_frames)
        block = slow[start:frame + 1]
        if block.any():
            track[frame] = np.quantile(heights[start:frame + 1][block], 0.2)
        elif frame > 0:
            track[frame] = track[frame - 1]
        else:
            track[frame] = np.quantile(heights[frame], 0.1)
    return track


def _floor_track(heights, slow, window_frames):
    """Ground candidate per frame from the slow samples of one clip."""
    track = _floor_track_np(
        heights.detach().cpu().numpy().astype(np.float64, copy=False),
        slow.detach().cpu().numpy().astype(bool, copy=False),
        window_frames,
    )
    return torch.from_numpy(track).to(dtype=heights.dtype, device=heights.device)


def _tv1d_denoise_l2_np(signal, lam=TV_LAMBDA, iterations=TV_ITERATIONS):
    """1D total-variation denoise (Chambolle-Pock) on CPU NumPy.

    The primal step subtracts the dual divergence; adding it turns the iteration
    into a descent on the wrong side and the answer oscillates by 2*lambda, which
    is invisible on a long ground track and ruinous on a 48 frame one.
    """
    signal = np.asarray(signal, dtype=np.float64)
    length = signal.shape[0]
    if length <= 1:
        return signal.copy()
    x = signal.copy()
    previous = x.copy()
    p = np.zeros(length - 1, dtype=np.float64)
    divergence = np.empty(length, dtype=np.float64)
    tau, sigma, theta = 0.5, 0.5, 1.0
    inv_denom = 1.0 / (1.0 + tau)
    for _ in range(iterations):
        np.clip(p + sigma * (previous[1:] - previous[:-1]), -lam, lam, out=p)
        divergence[0] = -p[0]
        if length > 2:
            divergence[1:-1] = p[:-1] - p[1:]
        divergence[-1] = p[-1]
        nxt = (x - tau * divergence + tau * signal) * inv_denom
        previous = nxt + theta * (nxt - x)
        x = nxt
    return x


def _tv1d_denoise_l2(signal, lam=TV_LAMBDA, iterations=TV_ITERATIONS):
    """1D total-variation denoise (Chambolle-Pock), the upstream estimator."""
    denoised = _tv1d_denoise_l2_np(signal.detach().cpu().numpy(), lam=lam, iterations=iterations)
    return torch.from_numpy(denoised).to(dtype=signal.dtype, device=signal.device)


def _envelope(need, fps, cap):
    """Dilate then soften a reach requirement so the root sinks before it must.

    The dilation is a 0.1 s maximum filter, which turns a single frame that needs
    relief into a short plateau; the 0.03 s Gaussian takes the corners off that
    plateau.  Taking the maximum against the raw requirement afterwards keeps the
    peak from being smoothed below what the leg actually needs.
    """
    window = max(1, int(round(0.1 * float(fps))))
    window += 1 - window % 2  # max_pool1d needs an odd kernel to stay frame aligned
    squeezed = F.max_pool1d(need.reshape(1, 1, -1), window, stride=1, padding=window // 2).reshape(-1)
    smoothed = torch.as_tensor(gaussian_filter1d(squeezed.cpu().numpy(), 0.03 * float(fps), mode="nearest"),
                               dtype=need.dtype, device=need.device)
    return torch.maximum(smoothed, need).clamp(0.0, float(cap))


def _slip_cm(joints, contact, fps):
    """p95 horizontal travel of a planted ankle between two frames, in centimetres."""
    frames = contact.shape[1]
    feet = contact.reshape(contact.shape[0], frames, 2, 2).any(dim=-1)
    ankles = joints[..., list(ANKLES), :][..., [0, 2]]
    step = (ankles[:, 1:] - ankles[:, :-1]).norm(dim=-1) * (100.0 * float(fps) / SLIP_REFERENCE_FPS)
    values = step[(feet[:, 1:] & feet[:, :-1])]
    if values.numel() == 0:
        return 0.0
    return float(torch.quantile(values.float(), 0.95))


def _bone_error_mm(posed, rest, parents):
    """Largest bone-length change against the shaped rest skeleton, in millimetres."""
    parent = parents[1:]
    posed = (posed[..., 1:, :] - posed[..., parent, :]).norm(dim=-1)
    wanted = (rest[1:] - rest[parent]).norm(dim=-1)
    return float((posed - wanted).abs().max()) * 1000.0


def _root_accel(trans, fps):
    """Mean root acceleration from the three point stencil, the metrics definition."""
    if trans.shape[1] < 3:
        return 0.0
    accel = trans[:, 2:] - 2.0 * trans[:, 1:-1] + trans[:, :-2]
    return float(accel.norm(dim=-1).mean()) * float(fps) ** 2


def _travel(trans):
    """Total horizontal root travel in metres."""
    if trans.shape[1] < 2:
        return 0.0
    return float((trans[:, 1:] - trans[:, :-1])[..., [0, 2]].norm(dim=-1).sum(dim=-1).mean())


def _p95_max(values):
    """(p95, max) of millimetres, and zeros for a clip with nothing planted."""
    if values is None or values.numel() == 0:
        return 0.0, 0.0
    values = values.double() * 1000.0
    return float(torch.quantile(values, 0.95)), float(values.max())
