"""The second half of the contact correction: root drift, rolling anchors, contact levels.

flowhmr_core/contact.py pins every plant to the position its ankle had on the
first frame of the segment.  Three things that costs on a long shot, and one
stage here for each:

* a root that drifts.  Inside one plant the root walks away from the pinned foot,
  the leg runs out of reach, the pelvis sinks to cover what it can and the rest
  is read as slip.  root_least_squares solves the horizontal correction that
  makes the planted frames still -- one least squares over the whole clip, so the
  shift may accumulate past the 12 cm fix_skate has to cap itself at.
* a foot that keeps travelling inside its plant.  rolling_anchor lets the anchor
  roll with the foot it is trying to hold, by at most 'slack' metres over the
  plant and at most 'rate' metres per second, so a plant the root has outrun
  stops pulling the leg out of its socket.
* a prediction that drops one of the four channels for a frame.  multi_level_contacts
  grades each planted foot as ankle, toe or sole and merges the two channels of a
  foot by that priority, so a solid sole contact is not cut in two by a dropout.

contact.py is not edited.  mode "off" is contact.apply_contact_ik statement for
statement and returns its bits, which is what the D-10 switch defaults to.
"""

import torch

from . import contact as C
from . import kinematics as K
from .geometry import rotation_matrix_to_rot6d, rot6d_to_rotation_matrix
from .lbs_function import blend_shapes
from .motionops import DERIVED_KEYS, TRANS_HINT, blend_rot6d, require_keys
from .truncation import VISIBILITY_GATE, foot_visibility

# A foot contact is graded, not just counted: the ankle and the toe are two
# points and only one of them is on the ground at a heel strike or a toe off.
LEVEL_NONE, LEVEL_TOE, LEVEL_ANKLE, LEVEL_SOLE = 0, 1, 2, 3
LEVEL_NAMES = ("none", "toe", "ankle", "sole")

# The switch the D-10 decision is about.  Every stage can be measured alone so
# the A/B table shows what each one buys instead of one number for three changes.
MODES = ("off", "root", "anchor", "levels", "full")
STAGES = {
    "off": (),
    "root": ("root",),
    "anchor": ("anchor",),
    "levels": ("levels",),
    "full": ("root", "levels"),
}

# How far inside one plant the anchor may follow the foot (m), and how fast (m/s).
# 3 cm is a little more than a shoe sole and less than a step; 5 cm/s is the band
# a decoder drift lives in.
ROLLING_SLACK = 0.03
ROLLING_RATE = 0.05
# Smoothness of the root path between two plants, and the band the correction is
# allowed to move in: at 3 cm/s a drift is removed exactly while a body's own sway
# (8 cm/s on the captured fixture) or a walk (1.4 m/s) is left alone.
LS_SMOOTH = 0.02
LS_RATE = 0.03
LS_ITERATIONS = 200
LS_RIDGE = 1e-8
# Frames of dropout a level may bridge, the same order as contact.MAX_GAP_SECONDS.
LEVEL_GAP = 2


def root_least_squares(trans, contact, fps, *, smooth=LS_SMOOTH, plant_weight=1.0,
                       max_rate=LS_RATE, iterations=LS_ITERATIONS, visibility=None):
    """Horizontal root track whose planted frames do not move, by least squares.

    The unknown is a correction path d on X and Z; the objective is

        sum over frame pairs   w_t * |(d_t - d_t-1) + (x_t - x_t-1)|^2
      + smooth * sum           |d_t - 2 d_t-1 + d_t-2|^2

    so a pair with both frames planted asks the corrected root to stand still and
    'smooth' is what the flight phases between plants are interpolated with.  w_t
    counts the feet planted on both frames, so a double support pair weighs twice
    a single support one.  The normal equations are banded and symmetric positive
    definite; they are solved with conjugate gradients, every iteration one pass
    over the frame axis, so a 2000 frame clip costs the same per iteration as a 48
    frame one and no stage of it loops per frame.

    'max_rate' is the band the correction may live in: a step up to max_rate / fps
    is drift and is removed exactly, and past it the weight falls off smoothly to
    nothing at twice the band, so a drift a shade too fast is damped rather than
    dropped while a body's own sway or a walk -- both far faster -- keeps every
    bit of its motion.  Neither a clamp nor a cut will do here: a clamp turns a
    walk into a constant backwards drag, and a cut leaves a step in the path that
    is bigger than the correction it removed.  None or 0 removes the band.
    Vertical is never touched: a sink is not a slide.

    A clip with no frame pair planted, or shorter than two frames, comes back as a
    clone, and the input tensor is never modified.
    """
    batch, frames = trans.shape[:2]
    if frames < 3:
        return trans.clone()
    horizontal = trans.double()[..., [0, 2]]
    feet = _feet(contact)
    v_foot = foot_visibility(visibility, batch, frames, trans.device, torch.float64)
    pairs = feet[:, 1:] & feet[:, :-1]
    if v_foot is None:
        held = pairs.sum(dim=-1).double() * (0.5 * float(plant_weight))
    else:
        # A pair only asks the root to stand still when both frames can see the
        # foot; an off-screen foot otherwise pulls the visible body towards a
        # hallucinated plant.
        visible = torch.minimum(v_foot[:, 1:], v_foot[:, :-1])
        held = (pairs * visible).sum(dim=-1).double() * (0.5 * float(plant_weight))
    if not bool(held.any()):
        return trans.clone()
    offset = _offset_path(horizontal[:, 1:] - horizontal[:, :-1], held, float(smooth),
                          int(iterations))
    # The path is defined up to a constant; the clip's first frame is the one that
    # does not move, the same anchor contact.plant_targets uses.
    offset = offset - offset[:, :1]
    if max_rate is not None and float(max_rate) > 0.0:
        band = float(max_rate) / float(fps)
        step = offset[:, 1:] - offset[:, :-1]
        offset = torch.cat([offset[:, :1], offset[:, :1] + (step * _band_weight(step, band)).cumsum(dim=1)],
                           dim=1)
    result = trans.clone()
    result[..., [0, 2]] = (horizontal + offset).to(trans.dtype)
    return result


def _band_weight(step, band):
    """How much of a correction step the band keeps: all of it, none past twice the band.

    The shoulder is a smoothstep, so the weight and its first difference are
    continuous at both ends and the path has no corner where the fade starts or
    stops.
    """
    over = (step.norm(dim=-1, keepdim=True) / band - 1.0).clamp(0.0, 1.0)
    return 1.0 - over * over * (3.0 - 2.0 * over)


def rolling_anchor(joints, contact, trans, fps, *, slack=ROLLING_SLACK, rate=ROLLING_RATE,
                   levels=None, visibility=None):
    """Per plant ankle targets that roll with the foot, capped in distance and speed.

    contact.plant_targets freezes a plant at the ankle position of its first
    frame.  That is the strongest anti-slide answer there is and it is also what
    a long shot pays for: whatever the foot does inside the plant has to be
    absorbed by the leg, and once the root has run a few metres the leg cannot.

    Here the anchor starts in the same place and follows the part of the foot's
    travel the root did not already carry -- a foot that moves exactly with the
    root is being carried, not skating, and the root's own motion is
    root_least_squares's business -- clamped to 'rate' metres per second at every
    frame and to 'slack' metres over the whole plant.  The vertical channel never
    rolls: a foot that lifts is leaving, not sliding.

    'levels' decides which point of the foot is anchored: a toe plant is held at
    the toe (the ankle target is shifted by the foot's own offset, and the solver
    keeps the ankle's world orientation, so a rigid foot follows exactly), every
    other plant at the ankle, which is what contact.py does for all of them.  A
    leg IK can only move the ankle, so a toe that was never the target is free to
    keep sliding, and it is the toe the slip row measures.

    slack=0 without levels gives contact.plant_targets back bit for bit, which is
    what the A/B package measures against.  Returns (targets (B,T,2,3), active).
    """
    batch, frames = joints.shape[:2]
    feet = _feet(contact)
    ankles = joints.double()[..., list(C.ANKLES), :]
    start = _run_start(feet)
    index = start.unsqueeze(-1).expand(-1, -1, 2, 3)
    point = ankles
    if levels is not None:
        # One point per plant, chosen from the level the plant started on: base
        # and offset have to name the same point or the ankle target lands a foot
        # length away from the anchor.
        toe = joints.double()[..., [C.FOOT_POINTS[1], C.FOOT_POINTS[3]], :]
        named = torch.gather(levels, 1, start)
        point = torch.where((named == LEVEL_TOE).unsqueeze(-1), toe, ankles)
    base = torch.gather(point, 1, index)
    active = feet.clone()
    v_foot = foot_visibility(visibility, batch, frames, joints.device, torch.float64)
    if v_foot is not None:
        active = active & (v_foot > VISIBILITY_GATE)
    # A frame that is not planted keeps the ankle it already has, the same thing
    # contact.plant_targets does, so slack=0 without levels is that function bit
    # for bit.  The foot's own offset puts the ankle target where the anchored
    # point -- ankle or toe -- lands on the anchor.
    offset = ankles - point
    targets = torch.where(active.unsqueeze(-1), base + offset, ankles)
    if float(slack) <= 0.0 or not bool(feet.any()):
        return targets, active
    root = trans.double()
    if root.shape[1] == 1:
        root = root.expand(-1, frames, -1)
    root = root.unsqueeze(2).expand(-1, -1, 2, -1)
    root_start = torch.gather(root, 1, index)
    travel = (point - base) - (root - root_start)
    travel[..., 1] = 0.0
    limit = float(rate) / float(fps) if rate is not None and float(rate) > 0.0 else float("inf")
    step = torch.zeros_like(travel)
    step[:, 1:] = (travel[:, 1:] - travel[:, :-1]).clamp(-limit, limit)
    # Where the leg can already reach the pin, rolling only spends slide for
    # nothing: the anchor rolls where the target is outside the leg it belongs to,
    # measured from the joints' own bone lengths so no rest skeleton is needed.
    hip = joints.double()[..., [1, 2], :]
    knee = joints.double()[..., [4, 5], :]
    reach = ((hip - knee).norm(dim=-1) + (knee - ankles).norm(dim=-1)) * K.REACH_MARGIN
    far = (targets - hip).norm(dim=-1) > reach
    step = torch.where(far.unsqueeze(-1), step, torch.zeros_like(step))
    # A plant's roll starts at zero on its own first frame, so the cumsum below
    # has to be rebased at every run start.
    step = torch.where(_run_starts(feet).unsqueeze(-1), torch.zeros_like(step), step)
    path = torch.cumsum(step, dim=1)
    path = path - torch.gather(path, 1, start.unsqueeze(-1).expand_as(path))
    rolled = base + path.clamp(-float(slack), float(slack)) + offset
    # Only the ground plane is anchored at the level's point: the ankle keeps the
    # height its plant started at, because an ankle-only IK that honours a toe
    # target vertically digs the heel in as soon as the foot pitches.
    ankle_start = torch.gather(ankles, 1, index)
    rolled[..., 1] = ankle_start[..., 1]
    return torch.where(active.unsqueeze(-1), rolled, ankles), active


def multi_level_contacts(joints, contact, fps, *, gap=LEVEL_GAP, floor=None):
    """Grade every foot frame as sole / ankle / toe, then merge the channels by priority.

    A foot has two contact points and they disagree at the ends of a step: the
    ankle channel is up and the toe channel down when the heel is off, the other
    way round at a heel strike.  Pinning the ankle on a heel-off frame holds a
    foot down that is already rolling, so which point is down is worth knowing
    before anything is pinned.

    The prediction names the point and the geometry gates the foot: both channels
    up is "sole", toe only is "toe", ankle only is "ankle" -- that is the
    priority, sole then toe then ankle.  Geometry cannot name a point, because
    the ankle joint sits about six centimetres above the toe joint in SMPL-H at
    rest, so a height test cannot tell a flat foot from a heel raised by the same
    six centimetres; it can say whether the foot is on the track at all (within
    FLOOR_CLEARANCE and slower than SPEED_LIMIT) and it can recover a foot the
    channels dropped entirely.

    The returned mask is what the anchor stage plants on: every frame the
    channels give, plus the frames the geometry grades as a solid sole contact (a
    dropout, not a foot in the air), plus a hole of up to 'gap' frames inside a
    run.  That is contact.py's morphological bridge, done per level rather than
    per channel, so a one frame dropout cannot cut a plant in two.

    'floor' is the plane those frames are graded against, and it is the one the
    caller gated the mask on: a fixed floor_height has to stay fixed here too, or
    the geometry names a drop a second time against a plane nobody is standing on.
    """
    batch, frames = joints.shape[:2]
    points = joints.double()[..., list(C.FOOT_POINTS), :].reshape(batch, frames, 2, 2, 3)
    height = points[..., 1]
    if floor is None:
        floor = C.floor_series(joints, None, fps)
    step = torch.zeros_like(points)
    step[:, 1:] = points[:, 1:] - points[:, :-1]
    if frames > 1:
        step[:, 0] = step[:, 1]
    slow = (step[..., [0, 2]].norm(dim=-1) * float(fps)) < C.SPEED_LIMIT
    down = ((height - floor[..., None, None]) < C.FLOOR_CLEARANCE) & slow
    supported = down.any(dim=-1)
    channels = contact.reshape(batch, frames, 2, 2)
    level = torch.zeros((batch, frames, 2), dtype=torch.long, device=joints.device)

    def grade(mask, value):
        return torch.where(mask, torch.full_like(level, value), level)

    level = grade(channels[..., 0] & ~channels[..., 1], LEVEL_ANKLE)
    level = grade(channels[..., 1] & ~channels[..., 0], LEVEL_TOE)
    level = grade(channels[..., 0] & channels[..., 1], LEVEL_SOLE)
    level = torch.where(supported, level, torch.zeros_like(level))
    # Only where the prediction said nothing at all may the geometry name a point.
    level = grade((level == LEVEL_NONE) & down.all(dim=-1), LEVEL_SOLE)
    if int(gap) > 0:
        level = _bridge(level, int(gap), supported)
    planted = level > LEVEL_NONE
    merged = torch.zeros((batch, frames, len(C.FOOT_POINTS)), dtype=torch.bool, device=joints.device)
    merged[..., 0::2] = planted
    merged[..., 1::2] = planted
    return level, merged


def apply_contact_adv(motion, body, mode="off", *, release=C.RELEASE, strength=1.0, plant=True,
                      deskate=False, floor_mode="auto", floor_height=0.0, pelvis_drop=0.05,
                      max_knee_flex=K.KNEE_FLEX_LIMIT_DEG, slack=ROLLING_SLACK,
                      rate=ROLLING_RATE, smooth=LS_SMOOTH, max_rate=LS_RATE, gap=LEVEL_GAP,
                      visibility=None):
    """Contact corrected copy of the motion, with the second-half stages switched by mode.

    mode "off" is contact.apply_contact_ik with the same arguments and nothing
    else: the default the D-10 decision has not flipped, and a caller that never
    turns it on gets the bits it got before.  Every other mode runs the stages
    its name lists -- root before the legs (it moves the whole body, so the
    targets have to be read after it), levels before the plant (they decide which
    foot frames are planted at all), the anchor last (it is the target).

    The report carries the same keys contact.py's does, so the A/B table reads
    one schema for both sides, plus what the extra stages did.

    ``visibility`` gates the same feet as contact.py before every stage runs:
    an off-screen foot contributes no plant to the root least squares, no rolling
    anchor and no pelvis drop, so the visible upper body is never pulled down by
    a foot the frame does not contain.  ``None`` runs the historical arithmetic
    bit for bit; when omitted the motion's own ``visibility`` key is read.
    """
    if mode not in STAGES:
        raise ValueError(f"mode {mode!r} is not one of {', '.join(MODES)}")
    if visibility is None:
        visibility = motion.get("visibility")
    if mode == "off":
        return C.apply_contact_ik(motion, body, release=release, strength=strength, plant=plant,
                                  deskate=deskate, floor_mode=floor_mode,
                                  floor_height=floor_height, pelvis_drop=pelvis_drop,
                                  max_knee_flex=max_knee_flex, visibility=visibility)
    stages = STAGES[mode]
    motion = require_keys(motion, ("trans",), hint=TRANS_HINT)
    rot6d = motion["rot6d"]
    dtype, device = rot6d.dtype, rot6d.device
    batch, frames = rot6d.shape[:2]
    fps = float(motion.get("fps", 30.0))
    body = body.to(device)
    shapes = motion["shapes"]
    trans = motion["trans"].double()
    joints = body.joints(rot6d, shapes, motion["trans"]).double()
    v_foot = foot_visibility(visibility, batch, frames, device, torch.float64)

    if floor_mode == "auto":
        floor = C.floor_series(joints, None, fps)
    else:
        floor = torch.full((batch, frames), float(floor_height), dtype=torch.float64, device=device)
    prob, mask = C.contact_probability(joints, motion.get("foot_contacts"), fps, floor)
    mask = C.prune_segments(mask, prob, release)
    levels = None
    if "levels" in stages:
        levels, mask = multi_level_contacts(joints, mask, fps, gap=gap, floor=floor)
    if v_foot is not None:
        gate = v_foot > VISIBILITY_GATE
        mask = mask & gate.repeat_interleave(2, dim=-1)
        if levels is not None:
            levels = torch.where(gate, levels, torch.zeros_like(levels))
    slip_before = C._slip_cm(joints, mask, fps)
    shifted = trans
    if "root" in stages:
        shifted = root_least_squares(trans, mask, fps, smooth=smooth, max_rate=max_rate,
                                     visibility=v_foot)
        joints = body.joints(rot6d, shapes, shifted.to(dtype)).double()
    if "anchor" in stages or "levels" in stages:
        # The level names the point that is standing on the ground; the anchor is
        # that point, and only the anchor stage lets it roll.
        targets, active = rolling_anchor(joints, mask, shifted, fps,
                                         slack=slack if "anchor" in stages else 0.0,
                                         rate=rate, levels=levels, visibility=v_foot)
    else:
        targets, active = C.plant_targets(joints, mask)

    trans_out = shifted.clone()
    if deskate:
        trans_out = C.fix_skate(shifted, joints, targets, active, fps)
        joints = joints + (trans_out - shifted)[:, :, None, :]
        # The foot follows the corrected root; keeping the pre-shift anchor would
        # pull it back and cancel the shift.
        if "anchor" in stages or "levels" in stages:
            targets, active = rolling_anchor(joints, mask, trans_out, fps,
                                             slack=slack if "anchor" in stages else 0.0,
                                             rate=rate, levels=levels, visibility=v_foot)
        else:
            targets, active = C.plant_targets(joints, mask)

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
            drop[item] = C._envelope(need.amax(dim=-1), fps, cap)
            if v_foot is not None:
                drop[item] = drop[item] * v_foot[item].amax(dim=-1)
            hips[..., 1] -= (drop[item] - bias)[:, None]
            unreachable += int((active[item] & ((targets[item] - hips).norm(dim=-1) > span)).sum())
            roots[item] = roots[item].clone()
            roots[item][:, 1] -= drop[item] - bias
        positions, world = K.forward_kinematics(rest[item], roots[item], posed, body.parents)
        if plant and bool(active[item].any()):
            error_before.append((positions[:, list(C.ANKLES)] - targets[item]).norm(dim=-1))
            posed, solved_report = K.solve_legs(rest[item], roots[item], posed, body.parents,
                                                positions, world, targets[item], active[item],
                                                max_flex_deg=max_knee_flex)
            flex = max(flex, solved_report["max_knee_flex_deg"])
            reach = max(reach, solved_report["max_reach_error_mm"])
        solved[item * frames:(item + 1) * frames] = posed

    solved_frames = active.any(dim=-1) if plant and float(strength) > 0.0 else torch.zeros_like(active[..., 0])
    fixed = rotation_matrix_to_rot6d(solved.reshape(batch, frames, 52, 3, 3)).to(dtype)
    if 0.0 < float(strength) < 1.0:
        fixed = blend_rot6d(rot6d, fixed, float(strength))
    published = C.publish_legs(rot6d, fixed, active, max(1, round(C.FADE_SECONDS * fps))) if bool(solved_frames.any()) else rot6d.clone()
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
        bone = max(bone, C._bone_error_mm(posed, rest[item], body.parents))
    final = torch.stack(final)
    ground = C.sole_ground(body, result, mask)
    result["ground"] = ground.to(dtype)
    ankle_error = (final[..., list(C.ANKLES), :] - targets).norm(dim=-1)
    planted = bool(active.any())
    before_p95, before_max = C._p95_max(torch.stack(error_before)[active] if error_before else None)
    after_p95, after_max = C._p95_max(ankle_error[active] if planted else None)
    feet = _feet(mask)
    segments = [sum(len(C._runs(feet[item, :, foot])) for item in range(batch)) for foot in range(2)]
    fixed_anchor = C.plant_targets(joints, mask)[0]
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
        "slip_p95_cm": round(C._slip_cm(final, mask, fps), 4),
        "ankle_error_before_p95_mm": round(before_p95, 4),
        "ankle_error_before_max_mm": round(before_max, 4),
        "ankle_error_p95_mm": round(after_p95, 4),
        "ankle_error_max_mm": round(after_max, 4),
        "reach_error_max_mm": round(reach, 4),
        "bone_error_max_mm": round(bone, 6),
        "knee_flex_max_deg": round(flex, 3),
        "unreachable_frames": unreachable,
        "pelvis_drop_max_mm": round(float((drop - bias).max()) * 1000.0 * float(strength), 3),
        "deskate_shift_max_mm": round(float((trans_out - shifted)[..., [0, 2]].norm(dim=-1).max()) * 1000.0, 3),
        "root_accel_before": round(C._root_accel(trans, fps), 4),
        "root_accel_after": round(C._root_accel(trans_out, fps), 4),
        "travel_before_m": round(C._travel(trans), 4),
        "travel_after_m": round(C._travel(trans_out), 4),
        "strength": float(strength),
        "release": float(release),
        "mode": mode,
        "stages": list(stages),
        "slack_m": float(slack),
        "anchor_roll_max_mm": round(float((targets - fixed_anchor)[..., [0, 2]].norm(dim=-1)[active].max()) * 1000.0, 3)
        if bool(active.any()) else 0.0,
        "root_shift_max_mm": round(float((shifted - trans)[..., [0, 2]].norm(dim=-1).max()) * 1000.0, 3),
        "level_frames": _level_counts(levels),
    }
    notes = []
    if motion.get("foot_contacts") is None:
        notes.append("no foot_contacts in the motion: confidence from horizontal foot speed")
    if not plant:
        notes.append("plant disabled: only root drift and measurements were applied")
    if "root" in stages:
        notes.append(f"root least squares moved the root up to {report['root_shift_max_mm']:.1f} mm "
                     f"(band {float(max_rate or 0.0):g} m/s, smooth {float(smooth):g})")
    else:
        notes.append("root path untouched: a drifting clip keeps its skate")
    if "anchor" in stages:
        notes.append(f"rolling anchors rolled up to {float(slack) * 1000.0:.1f} mm / "
                     f"{float(rate) * 100.0:.1f} cm/s inside a plant")
    else:
        notes.append("fixed-anchor plants (upstream integrates a rolling anchor)")
    if "levels" in stages:
        notes.append(f"contact levels ankle / toe / sole, merged sole > toe > ankle, "
                     f"holes of {int(gap)} frame bridged")
    if deskate:
        notes.append(f"deskate moved the root up to {report['deskate_shift_max_mm']:.1f} mm")
    if unreachable:
        notes.append(f"{unreachable} planted foot-frames are out of reach")
    report["notes"] = notes
    return result, report


def format_report(report):
    """contact.format_report plus what the extra stages did."""
    lines = [C.format_report(report)]
    if report.get("mode", "off") != "off":
        levels = report["level_frames"]
        lines.append(f"  stages     {report['mode']}: {', '.join(report['stages'])} | levels "
                     f"sole {levels['sole']} ankle {levels['ankle']} toe {levels['toe']} "
                     f"({levels['frames']} foot-frames)")
        lines.append(f"  drift      root shift {report['root_shift_max_mm']:.1f} mm max, "
                     f"anchor roll {report['anchor_roll_max_mm']:.1f} mm max")
    return "\n".join(lines)


def _feet(contact):
    """(B,T,2): is this foot planted at all, the per-foot reading every stage shares."""
    return contact.reshape(contact.shape[0], contact.shape[1], 2, 2).any(dim=-1)


def _run_starts(flags):
    """(B,T,F): first frame of the planted run each frame belongs to."""
    previous = torch.zeros_like(flags)
    previous[:, 1:] = flags[:, :-1]
    return flags & ~previous


def _run_start(flags):
    """(B,T,F): index of the first frame of the run each frame sits in.

    cummax over "this frame starts a run" is the whole segment map: inside a run
    the largest such index seen is the run's own first frame, and the frames
    before the first run borrow frame zero, which no caller reads because they
    are not planted.
    """
    batch, frames, feet = flags.shape
    index = torch.arange(frames, device=flags.device).reshape(1, frames, 1).expand(batch, frames, feet)
    return torch.cummax(torch.where(_run_starts(flags), index, torch.full_like(index, -1)), dim=1) \
        .values.clamp_min(0)


def _bridge(level, gap, supported=None):
    """Fill a hole of up to gap frames between two runs of one foot, at the higher level.

    When `supported` is given, every frame in the hole must also pass the
    geometry gate so a fast swing between two plants is never pinned to the floor.
    """
    batch, frames, _ = level.shape
    result = level.clone()
    for item in range(batch):
        for foot in range(2):
            runs = C._runs(result[item, :, foot] > LEVEL_NONE)
            for before, after in zip(runs, runs[1:]):
                hole = after[0] - before[1]
                if 0 < hole <= gap and (supported is None or bool(supported[item, before[1]:after[0], foot].all())):
                    result[item, before[1]:after[0], foot] = torch.maximum(
                        result[item, before[1] - 1, foot], result[item, after[0], foot])
    return result


def _offset_path(delta, weight, smooth, iterations):
    """CG on (D'WD + smooth * L'L + ridge) d = -D'W delta, for the horizontal path."""
    batch, pairs, _ = delta.shape
    frames = pairs + 1
    shape = (batch, frames, 2)
    offset = torch.zeros(shape, dtype=delta.dtype, device=delta.device)
    right = torch.zeros_like(offset)
    weighted = delta * weight.unsqueeze(-1)
    right[:, :-1] += weighted
    right[:, 1:] -= weighted
    scale = _diagonal(weight, smooth, frames)
    residual = right.clone()
    direction = residual / scale
    rz = (residual * direction).sum(dim=(1, 2))
    stop = rz * 1e-14 + 1e-30
    for _ in range(iterations):
        applied = _operator(direction, weight, smooth)
        step = rz / (direction * applied).sum(dim=(1, 2)).clamp_min(1e-30)
        offset = offset + step[:, None, None] * direction
        residual = residual - step[:, None, None] * applied
        preconditioned = residual / scale
        following = (residual * preconditioned).sum(dim=(1, 2))
        if bool((following <= stop).all()):
            break
        direction = preconditioned + (following / rz.clamp_min(1e-30))[:, None, None] * direction
        rz = following
    return offset


def _operator(path, weight, smooth):
    """The system of root_least_squares applied to a path, on the frame axis."""
    result = torch.zeros_like(path)
    first = (path[:, 1:] - path[:, :-1]) * weight.unsqueeze(-1)
    result[:, :-1] -= first
    result[:, 1:] += first
    if path.shape[1] > 2:
        second = (path[:, 2:] - 2.0 * path[:, 1:-1] + path[:, :-2]) * smooth
        result[:, :-2] += second
        result[:, 1:-1] -= 2.0 * second
        result[:, 2:] += second
    return result + LS_RIDGE * path


def _diagonal(weight, smooth, frames):
    """Main diagonal of the same system, which is the Jacobi preconditioner."""
    diag = torch.zeros((weight.shape[0], frames), dtype=weight.dtype, device=weight.device)
    diag[:, :-1] += weight
    diag[:, 1:] += weight
    if frames > 2:
        stencil = torch.full((frames,), 6.0 * smooth, dtype=weight.dtype, device=weight.device)
        stencil[0] = stencil[-1] = smooth
        stencil[1] = stencil[-2] = 5.0 * smooth
        diag = diag + stencil
    return (diag + LS_RIDGE).unsqueeze(-1)


def _level_counts(levels):
    """How many foot-frames each level covers, for the report."""
    counts = {"frames": 0, "sole": 0, "ankle": 0, "toe": 0}
    if levels is None:
        return counts
    counts["frames"] = int((levels > LEVEL_NONE).sum())
    for index, name in enumerate(LEVEL_NAMES[1:], start=1):
        counts[name] = int((levels == index).sum())
    return counts
