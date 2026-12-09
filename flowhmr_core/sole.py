"""Flatten support-foot soles without moving the legs.

Ported from upstream flowhmr/utils/runtime_sole_alignment.py.  The decoded
ankle keeps whatever pitch the motion had in the air, so a planted foot can
stand on its heel or on its toe.  The skinned sole is measured from two probe
patches, the ankle local rotation turns that plane normal up while the foot
keeps its heading, and nothing else on the skeleton moves: the ankle joint
position, every bone length, and the root path stay as they were.

Contact timing is what the downstream foot locks read, so a span whose
planted / unplanted mask would change is reverted to the input, the way
upstream _keep_contact_timing does.
"""

import math
import weakref

import torch

from . import kinematics as K
from .geometry import (angle_axis_to_rotation_matrix, rotation_matrix_to_angle_axis,
                       rotation_matrix_to_rot6d, rot6d_to_rotation_matrix)
from .motionops import DERIVED_KEYS, blend_rot6d, smoothstep
from .truncation import VISIBILITY_GATE, foot_visibility

ANKLES = (7, 8)
TOES = (10, 11)
CONTACT_SCALE = 0.6  # contact probability that makes a foot a support candidate
CONTACT_BAND = 0.05  # how close to the clip floor a sole has to be to count, in metres
SLIDE_LIMIT = 0.15  # m/s; without contact channels a foot this still counts as planted
PROBE_POOL = 48  # plantar candidates kept per patch
PROBE_COUNT = 24  # vertices averaged into one probe point
REFERENCE_STRENGTH = 0.6  # strength at which the leveling target is reached exactly

# Probe vertex indices depend only on the static rest template and LBS weights of
# a body model, so caching them per body instance avoids re-sorting on every clip.
_FOOT_POOLS_CACHE = weakref.WeakKeyDictionary()


def _foot_pools(body):
    """Heel and forefoot probe patches, plus the whole foot, per foot.

    Membership comes from the LBS weights -- only vertices the ankle and toe
    joints actually move can describe a sole -- and the split from which of the
    two joints is nearer, which separates the heel from the ball of the foot
    without depending on how the rest pose happens to be oriented.
    """
    device = body.v_template.device
    cached = _FOOT_POOLS_CACHE.get(body)
    if cached is not None and cached[0] == device:
        return cached[1]
    rest = body.j_template
    template = body.v_template
    weights = body.lbs_weights
    pools = []
    for ankle, toe in zip(ANKLES, TOES):
        foot = torch.nonzero((weights[:, ankle] + weights[:, toe]) > 0.5, as_tuple=False).flatten()
        to_ankle = (template[foot] - rest[ankle]).norm(dim=-1)
        to_toe = (template[foot] - rest[toe]).norm(dim=-1)
        patches = []
        for rear in (to_ankle <= to_toe, to_ankle > to_toe):
            ids = foot[rear]
            # Only the plantar side ever touches down, so keep the lowest ones.
            patches.append(ids[template[ids, 1].argsort()][:PROBE_POOL])
        pools.append((patches[0], patches[1], foot))
    try:
        _FOOT_POOLS_CACHE[body] = (device, pools)
    except TypeError:
        pass
    return pools


def _sample(body, rot6d, shapes, trans, pools):
    """Skin one pose stack and reduce it to heel / forefoot probes and the lowest sole point."""
    all_ids = torch.unique(torch.cat([foot for _, _, foot in pools]))
    verts = body.vertices_subset(rot6d, shapes, trans, vertex_ids=all_ids)
    heel, fore, low = [], [], []
    for heel_ids, fore_ids, foot_ids in pools:
        h_local = torch.searchsorted(all_ids, heel_ids)
        f_local = torch.searchsorted(all_ids, fore_ids)
        all_local = torch.searchsorted(all_ids, foot_ids)
        for patch, ids in ((heel, h_local), (fore, f_local)):
            height = verts[:, :, ids, 1]
            pick = height.topk(PROBE_COUNT, dim=-1, largest=False).indices
            points = verts[:, :, ids]
            averaged = torch.gather(points, 2, pick.unsqueeze(-1).expand(-1, -1, -1, 3)).mean(dim=2)
            patch.append(averaged.to(torch.float64))
        low.append(verts[:, :, all_local, 1].amin(dim=-1).to(torch.float64))
    return torch.stack(heel, dim=2), torch.stack(fore, dim=2), torch.stack(low, dim=2)


def _support(contacts, low, center, fps, floor):
    """Planted mask per frame and foot, measured against the support plane.

    `floor` is a constant (batch, 1, 1) clip floor or the per-frame ground track
    (batch, frames, 1) Foot Contact IK writes.  FlowHMR's contact channels mean
    "touching", not "carrying weight", so a foot also has to sit inside the band
    above the floor; without channels it has to be low and still instead.
    """
    near = low <= floor + CONTACT_BAND
    if contacts is not None:
        press = contacts[..., :4].reshape(contacts.shape[0], contacts.shape[1], 2, 2).amax(dim=-1)
        return (press > CONTACT_SCALE) & near
    speed = (center[:, 1:] - center[:, :-1]).norm(dim=-1) * fps
    speed = torch.cat([speed[:, :1], speed], dim=1)
    return near & (speed < SLIDE_LIMIT)


def _runs(flags):
    """Yield (start, end) for every run of True in a list of booleans."""
    start = None
    for index, flag in enumerate(flags):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            yield start, index
            start = None
    if start is not None:
        yield start, len(flags)


def _plan(support, line, fps):
    """Support spans long enough to correct, plus the smoothstep weight over each.

    A span shorter than two fades cannot ramp in and out without spending its
    whole length turning, so it is left alone rather than half levelled.
    """
    fade = max(2, round(0.10 * fps))
    minimum = max(2 * fade + 1, round(0.22 * fps))
    ramp = torch.zeros(support.shape, dtype=torch.float64, device=support.device)
    spans = []
    usable = support & (line[..., [0, 2]].norm(dim=-1) > 0.05)
    for batch in range(support.shape[0]):
        for foot in range(len(ANKLES)):
            for start, end in _runs(usable[batch, :, foot].tolist()):
                if end - start < minimum:
                    continue
                spans.append((batch, foot, start, end))
                ramp[batch, start:end, foot] = smoothstep(end - start, fade).to(ramp.dtype)
    return spans, ramp


def _world(body, local, roots):
    """World rotations for a flat stack of local rotations."""
    _, world = K.forward_kinematics(body.j_template.to(local.dtype), roots, local, body.parents)
    return world


def _update_ankle_world(world, rot6d_flat):
    """Update only ankle world rotations from their unchanged knee parents.

    level_soles modifies only the two ankle joints (7, 8), so every ancestor
    keeps its initial world rotation and a full 52-joint FK is unnecessary.
    """
    updated = world.clone()
    for foot, ankle in enumerate(ANKLES):
        knee = K.LEGS[foot][1]
        updated[:, ankle] = world[:, knee] @ rot6d_to_rotation_matrix(rot6d_flat[:, ankle])
    return updated


def _sole_frame(heel, fore, world, ankle):
    """Foot long axis, ankle side axis, and the sole normal they span."""
    forward = K.normalize(fore - heel)
    side = world[:, ankle, :, 0]
    side = K.normalize(side - (side * forward).sum(dim=-1, keepdim=True) * forward)
    return forward, side, K.normalize(torch.cross(forward, side, dim=-1))


def _level(rot6d, heel, fore, world, weight):
    """Turn each ankle so its sole normal points up; weight blends back to the input."""
    result = rot6d.clone()
    up = torch.tensor([0.0, 1.0, 0.0], dtype=rot6d.dtype, device=rot6d.device)
    for foot, ankle in enumerate(ANKLES):
        active = torch.nonzero(weight[:, foot] > 0, as_tuple=False).flatten()
        if active.numel() == 0:
            continue
        forward, side, normal = _sole_frame(heel[active, foot], fore[active, foot], world[active], ankle)
        # Keep the toe direction: only pitch and roll are levelled, the heading stays.
        heading = K.normalize(torch.stack((forward[:, 0], torch.zeros_like(forward[:, 0]), forward[:, 2]), dim=-1))
        source = torch.stack((side, normal, forward), dim=-1)
        level = up.expand_as(heading)
        target = torch.stack((torch.cross(level, heading, dim=-1), level, heading), dim=-1)
        wanted = (target @ source.transpose(-1, -2)) @ world[active, ankle]
        parent = world[active, K.LEGS[foot][1]].transpose(-1, -2)
        target6 = rotation_matrix_to_rot6d(parent @ wanted)
        # blend_rot6d works in float32; the result is promoted back to the frame dtype.
        result[active, ankle] = blend_rot6d(rot6d[active, ankle], target6,
                                            weight[active, foot].unsqueeze(-1)).to(rot6d.dtype)
    return result


def _residual(rot6d, heel, fore, world, weight, max_deg):
    """Take out the heel-toe height gap the leveling pass left on the real skin.

    The target frame assumes a rigid foot, but the sole is skinned, so a small
    pitch the probe points actually show can survive; this closes it without
    rotating past the level pose.
    """
    result = rot6d.clone()
    limit = math.radians(float(max_deg))
    for foot, ankle in enumerate(ANKLES):
        active = torch.nonzero(weight[:, foot] > 0, as_tuple=False).flatten()
        if active.numel() == 0:
            continue
        line = fore[active, foot] - heel[active, foot]
        span = line[..., [0, 2]].norm(dim=-1)
        axis = K.normalize(torch.stack((line[:, 2], torch.zeros_like(span), -line[:, 0]), dim=-1))
        # Keep half a millimetre of clearance: the lowest skin vertex moves with the foot.
        error = torch.sign(line[:, 1]) * (line[:, 1].abs() - 0.0005).clamp_min(0.0)
        pitch = torch.atan2(error, span.clamp_min(0.05)).clamp(-limit, limit)
        # The pitch is the full residual; how much of it lands is the one blend
        # below, the same weight the leveling pass used.  Weighting both would
        # square it, so half a span would get a quarter of its correction.
        turn = angle_axis_to_rotation_matrix(axis * pitch.unsqueeze(-1))
        wanted = turn @ world[active, ankle]
        parent = world[active, K.LEGS[foot][1]].transpose(-1, -2)
        target6 = rotation_matrix_to_rot6d(parent @ wanted)
        result[active, ankle] = blend_rot6d(rot6d[active, ankle], target6,
                                            weight[active, foot].unsqueeze(-1)).to(rot6d.dtype)
    return result


def level_soles(motion, body, strength=0.6, max_residual_deg=6.0, guard=True, visibility=None):
    """Level planted soles; returns the motion and the diagnostics behind report().

    ``visibility`` gates the support mask by the left/right foot tracks: a foot
    the shot does not contain cannot be a support span, so its ankle is left as
    the decoder wrote it.  ``None`` runs the historical arithmetic bit for bit;
    when omitted the motion's own ``visibility`` key is read.
    """
    if visibility is None:
        visibility = motion.get("visibility")
    rotations = motion["rot6d"]
    batch, frames, joints = rotations.shape[:3]
    dtype = rotations.dtype
    strength = min(max(float(strength), 0.0), 1.0)
    metrics = {"frames": frames, "spans": 0, "corrected_pct": 0.0, "angle_deg_p50": 0.0, "floor_source": "clip",
               "angle_deg_p95": 0.0, "angle_deg_max": 0.0, "normal_p50_before": 0.0,
               "normal_p50_after": 0.0, "normal_p95_before": 0.0, "normal_p95_after": 0.0,
               "sole_mm_p95": 0.0, "reverted": 0, "revert_reason": ""}
    if strength <= 0 or frames < 2:
        return dict(motion), metrics

    body = body.to(rotations.device)
    fps = float(motion.get("fps", 30.0))
    skin = body.v_template.dtype
    shapes = motion["shapes"].to(skin)
    trans = motion.get("trans")
    trans = torch.zeros((batch, 1, 3), dtype=skin, device=rotations.device) if trans is None else trans.to(skin)
    if trans.shape[1] == 1:
        trans = trans.expand(batch, frames, 3)

    # The skinning pass runs in the body's dtype; everything measured from it is
    # promoted to float64 for the rotation math.
    pools = _foot_pools(body)
    heel, fore, low = _sample(body, rotations.to(skin), shapes, trans, pools)
    # A moving support plane is what a clip with a ramp or a step needs; the clip
    # floor stays the fallback for a motion that never went through the IK.
    ground = motion.get("ground")
    if ground is None:
        floor = low.amin(dim=(1, 2), keepdim=True)
    else:
        floor = ground.to(device=low.device, dtype=low.dtype)[..., None]
        metrics["floor_source"] = "motion"
    support = _support(motion.get("foot_contacts"), low, (heel + fore) * 0.5, fps, floor)
    v_foot = foot_visibility(visibility, batch, frames, support.device, torch.float64)
    if v_foot is not None:
        support = support & (v_foot > VISIBILITY_GATE)
    spans, ramp = _plan(support, fore - heel, fps)
    metrics["spans"] = len(spans)
    if not spans:
        return dict(motion), metrics

    original = rotations.to(torch.float64).reshape(batch, frames, joints, 6)
    base = original.reshape(batch * frames, joints, 6)
    roots = trans.reshape(batch * frames, 3).to(torch.float64)
    weight = strength * ramp
    world = _world(body, rot6d_to_rotation_matrix(base), roots)
    kept = _level(base, heel.reshape(-1, 2, 3), fore.reshape(-1, 2, 3), world,
                  weight.reshape(-1, 2)).reshape(batch, frames, joints, 6)

    active = torch.nonzero(weight.amax(dim=-1).any(dim=0), as_tuple=False).flatten()
    post_heel, post_fore, post_low = heel.clone(), fore.clone(), low.clone()
    if active.numel():
        post_heel[:, active], post_fore[:, active], post_low[:, active] = _sample(
            body, kept[:, active].to(skin), shapes, trans[:, active], pools)

    boost = 0.0 if strength <= REFERENCE_STRENGTH else (strength - REFERENCE_STRENGTH) / (1.0 - REFERENCE_STRENGTH)
    if boost > 0 and active.numel():
        world_kept = _update_ankle_world(world, kept.reshape(-1, joints, 6))
        residual = 0.85 * boost * ramp
        kept = _residual(kept.reshape(-1, joints, 6), post_heel.reshape(-1, 2, 3), post_fore.reshape(-1, 2, 3),
                         world_kept, residual.reshape(-1, 2), max_residual_deg).reshape(batch, frames, joints, 6)
        touched = torch.nonzero(residual.amax(dim=-1).any(dim=0), as_tuple=False).flatten()
        if touched.numel():
            post_heel[:, touched], post_fore[:, touched], post_low[:, touched] = _sample(
                body, kept[:, touched].to(skin), shapes, trans[:, touched], pools)

    if guard:
        planted = _support(motion.get("foot_contacts"), post_low, (post_heel + post_fore) * 0.5, fps, floor)
        changed = planted != support
        margin = max(2, round(0.15 * fps))
        names = ("L", "R")
        reasons = []
        for item, foot, start, end in spans:
            if not bool(changed[item, max(0, start - margin):min(frames, end + margin), foot].any()):
                continue
            reasons.append(f"{names[foot]} {start}-{end}")
            kept[item, start:end, ANKLES[foot]] = original[item, start:end, ANKLES[foot]]
            weight[item, start:end, foot] = 0.0
            post_heel[item, start:end, foot] = heel[item, start:end, foot]
            post_fore[item, start:end, foot] = fore[item, start:end, foot]
            post_low[item, start:end, foot] = low[item, start:end, foot]
        metrics["reverted"] = len(reasons)
        metrics["revert_reason"] = ", ".join(reasons)

    selected = (weight > 0).reshape(-1, 2)
    if not bool(selected.any()):
        return dict(motion), metrics

    correction = torch.zeros(batch * frames, 2, dtype=torch.float64, device=rotations.device)
    tilt_before = torch.zeros_like(correction)
    tilt_after = torch.zeros_like(correction)
    world_final = _update_ankle_world(world, kept.reshape(-1, joints, 6))
    heel_flat, fore_flat = post_heel.reshape(-1, 2, 3), post_fore.reshape(-1, 2, 3)
    up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=rotations.device)
    for foot, ankle in enumerate(ANKLES):
        _, _, before = _sole_frame(heel.reshape(-1, 2, 3)[:, foot], fore.reshape(-1, 2, 3)[:, foot], world, ankle)
        _, _, after = _sole_frame(heel_flat[:, foot], fore_flat[:, foot], world_final, ankle)
        tilt_before[:, foot] = torch.rad2deg(torch.acos((before * up).sum(dim=-1).clamp(-1.0, 1.0)))
        tilt_after[:, foot] = torch.rad2deg(torch.acos((after * up).sum(dim=-1).clamp(-1.0, 1.0)))
        relative = world_final[:, ankle] @ world[:, ankle].transpose(-1, -2)
        correction[:, foot] = torch.rad2deg(rotation_matrix_to_angle_axis(relative).norm(dim=-1))

    angles = correction[selected]
    support_flat = support.reshape(-1, 2)
    keep = support_flat if bool(support_flat.any()) else torch.ones_like(support_flat)
    metrics["corrected_pct"] = round(float(selected.any(dim=-1).to(torch.float64).mean()) * 100.0, 2)
    metrics["angle_deg_p50"] = round(float(angles.quantile(0.5)), 3)
    metrics["angle_deg_p95"] = round(float(angles.quantile(0.95)), 3)
    metrics["angle_deg_max"] = round(float(angles.max()), 3)
    metrics["normal_p50_before"] = round(float(tilt_before[keep].quantile(0.5)), 3)
    metrics["normal_p50_after"] = round(float(tilt_after[keep].quantile(0.5)), 3)
    metrics["normal_p95_before"] = round(float(tilt_before[keep].quantile(0.95)), 3)
    metrics["normal_p95_after"] = round(float(tilt_after[keep].quantile(0.95)), 3)
    metrics["sole_mm_p95"] = round(float(((post_low - floor) * 1000.0).reshape(-1, 2)[keep].quantile(0.95)), 2)

    result = dict(motion)
    leveled = kept.to(dtype)
    result["rot6d"] = leveled
    result["root_rot6d"] = leveled[:, :, 0]
    result["body_rot6d"] = leveled[:, :, 1:]
    for key in DERIVED_KEYS:
        result.pop(key, None)
    return result, metrics


def report(metrics):
    text = (f"frames {metrics['frames']} | floor {metrics['floor_source']} | "
            f"corrected {metrics['corrected_pct']:.1f}% | "
            f"angle p50 {metrics['angle_deg_p50']:.2f} p95 {metrics['angle_deg_p95']:.2f} "
            f"max {metrics['angle_deg_max']:.2f} deg | "
            f"normal p50 {metrics['normal_p50_before']:.2f} -> {metrics['normal_p50_after']:.2f} "
            f"p95 {metrics['normal_p95_before']:.2f} -> {metrics['normal_p95_after']:.2f} deg | "
            f"sole p95 {metrics['sole_mm_p95']:.1f} mm | spans {metrics['spans']} | "
            f"reverted {metrics['reverted']}")
    if metrics["revert_reason"]:
        text += f" ({metrics['revert_reason']})"
    return text
