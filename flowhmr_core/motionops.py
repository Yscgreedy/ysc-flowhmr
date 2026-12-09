"""Timeline cleanup applied to a decoded FlowHMR motion.

Every function takes and returns the same motion dict the pipeline produces
(rot6d / trans / shapes / pelvis_world / foot_contacts), so nodes stay small
and composable.
"""

import math

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .geometry import (
    quaternion_to_rotation_matrix,
    rot6d_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    rotation_matrix_to_rot6d,
)
from .lbs_function import blend_shapes

# World-space fields computed before smoothing no longer match the smoothed
# translation, so they are dropped rather than silently left stale.
DERIVED_KEYS = ("local_joints_positions", "smooth_root_pos", "pelvis_world")
# Per-frame support plane, in metres above the world origin: the one ground
# definition every pass after Foot Contact IK shares.
GROUND_KEY = "ground"
FLOOR_MODES = ("median", "min", "series")
FINGER_START = 22
# Gross cap on each finger joint's total rotation, in MANO order:
# index / middle / pinky / ring (MCP, PIP, DIP) then thumb (CMC, MCP, IP).
FINGER_LIMITS_DEG = (100, 120, 100, 100, 120, 100, 100, 120, 100, 100, 120, 100, 70, 80, 90)
# What the rest of the code would raise a bare KeyError over.
GROUND_HINT = ("floor_mode 'motion' measures against the per-frame ground track Motion Foot Contact IK "
               "writes: wire that node upstream, or set floor_mode to fixed")
TRANS_HINT = ("this pass reads the root track: hand it the motion a decode produced, or keep 'trans' "
              "through the node that dropped it")


def require_keys(motion, keys, *, hint):
    """Fail on the keys a caller is about to read, naming the ones that are gone.

    The motion dict travels between nodes as a bare dict, so a pass that skipped an
    upstream node otherwise surfaces as a KeyError from the middle of the arithmetic.
    `hint` says which node puts the keys back.
    """
    missing = [key for key in keys if key not in motion]
    if missing:
        raise ValueError(f"motion is missing {','.join(missing)}: {hint}")
    return motion


def require_ground(motion):
    """The per-frame support plane, or the two ways out of not having one."""
    require_keys(motion, (GROUND_KEY,), hint=GROUND_HINT)
    return motion[GROUND_KEY]


def _filter_quats(quat, sigma_frames, radius, keep=None):
    if sigma_frames <= 0 or radius == 0 or quat.shape[1] < 2:
        return quat
    # q and -q are the same pose; align signs so a 180 degree joint does not cancel.
    signs = np.where(np.sum(quat[:, 1:] * quat[:, :-1], axis=-1, keepdims=True) < 0, -1.0, 1.0)
    aligned = quat.copy()
    aligned[:, 1:] *= np.cumprod(signs, axis=1)
    smoothed = gaussian_filter1d(aligned, sigma_frames, axis=1, mode="nearest", radius=radius)
    if keep is None:
        return smoothed
    # Weight 0 holds the joint exactly, 1 takes the smoothed pose, and the frames
    # between blend the two, so a protected boundary is a ramp and not a step.
    weight = np.clip(np.asarray(keep, dtype=np.float64), 0.0, 1.0)
    weight = weight.reshape(weight.shape + (1,) * (aligned.ndim - weight.ndim))
    return weight * smoothed + (1.0 - weight) * aligned


def _sigma_radius(sigma_frames, frames):
    return frames - 1 if sigma_frames >= (frames - 1) / 4 else int(sigma_frames * 4 + 0.5)


def smoothstep(count, fade):
    """count weights that ramp in and out over fade frames and sit at one between.

    A span shorter than the two ramps has no flat middle and never reaches one: it
    spends its whole length turning, which is the honest answer for a plant too
    short to hold a pose.
    """
    step = torch.arange(1, count + 1, dtype=torch.float64)
    phase = (torch.minimum(step, count + 1 - step) / (fade + 1)).clamp(max=1.0)
    return phase * phase * (3 - 2 * phase)


def smooth_motion(motion, sigma_frames, finger_sigma_frames=None, keep=None):
    """Gaussian smoothing on rotations (quaternion space) and world translation.

    The 30 finger joints take their own sigma so body smoothing does not blur
    fast taps: a negative finger sigma reuses the body value, and zero leaves
    the fingers untouched.

    `keep` is a (batch, frames, joints) weight: 1 smooths a joint normally, 0
    returns it exactly as it was, and anything between blends the two.  Holding
    the lower body of a planted foot - and the root with it, whose weight also
    drives the translation - is what stops a longer sigma from turning the
    plants into a slide; a weight that ramps in and out keeps the handover from
    being a step of its own.
    """
    body_sigma = float(sigma_frames)
    if not math.isfinite(body_sigma) or body_sigma < 0:
        raise ValueError("Motion smoothing must be a finite non-negative value")
    finger_sigma = body_sigma if finger_sigma_frames is None or finger_sigma_frames < 0 \
        else float(finger_sigma_frames)
    if not math.isfinite(finger_sigma) or finger_sigma < 0:
        raise ValueError("Finger smoothing must be a finite non-negative value")
    rotations = motion["rot6d"]
    batch, frames, joints, _ = rotations.shape
    if (body_sigma == 0 and finger_sigma == 0) or frames < 2:
        return motion
    body_radius = _sigma_radius(body_sigma, frames)
    finger_radius = _sigma_radius(finger_sigma, frames)
    if body_radius == 0 and finger_radius == 0:
        return motion
    if keep is not None:
        keep = keep.cpu().numpy().astype(np.float64)

    matrices = rot6d_to_rotation_matrix(rotations).detach().cpu().numpy().reshape(-1, 3, 3)
    quat = Rotation.from_matrix(matrices).as_quat().reshape(batch, frames, joints, 4)
    body_quat = _filter_quats(quat[:, :, :FINGER_START], body_sigma, body_radius,
                              None if keep is None else keep[:, :, :FINGER_START])
    finger_quat = _filter_quats(quat[:, :, FINGER_START:], finger_sigma, finger_radius,
                                None if keep is None else keep[:, :, FINGER_START:])
    averaged = np.concatenate([body_quat, finger_quat], axis=2)
    averaged = np.where(np.linalg.norm(averaged, axis=-1, keepdims=True) > 1e-8, averaged, quat)
    smoothed = Rotation.from_quat(averaged.reshape(-1, 4)).as_matrix()

    result = dict(motion)
    rot6d = torch.as_tensor(smoothed[:, :, :2].reshape(batch, frames, joints, 6),
                            dtype=rotations.dtype, device=rotations.device)
    result["rot6d"] = rot6d
    result["root_rot6d"] = rot6d[:, :, 0]
    result["body_rot6d"] = rot6d[:, :, 1:]

    translation = motion.get("trans")
    if translation is not None and translation.shape[1] > 1 and body_radius > 0:
        values = translation.detach().float().cpu().numpy()
        smoothed = gaussian_filter1d(values, body_sigma, axis=1, mode="nearest", radius=body_radius)
        if keep is not None:
            # The root's own weight drives the translation: a weight of 0 holds
            # the frame's translation exactly, which is what keeps the foot from
            # sliding under a body the filter moved on its own.
            root = np.clip(keep[:, :, 0], 0.0, 1.0)[:, :, None]
            smoothed = root * smoothed + (1.0 - root) * values
        result["trans"] = torch.as_tensor(smoothed, dtype=translation.dtype, device=translation.device)
    for key in DERIVED_KEYS:
        result.pop(key, None)
    return result


def floor_offset(joints):
    """Ground plane height from the lowest point track.

    Takes SMPL-H joints or skinned vertices; vertices are preferred because the
    foot joints sit a few centimetres above the sole.  Upstream samples this
    with random RANSAC; a deterministic inlier mode gives the same answer
    without depending on a global random state.
    """
    heights = joints[..., 1].amin(dim=-1).reshape(-1)
    low = heights.min()
    candidate = heights[heights <= low + 0.05]
    if candidate.numel() == 0:
        candidate = heights
    offset = torch.zeros(3, device=joints.device, dtype=joints.dtype)
    offset[1] = candidate.median()
    return offset


def align_floor(motion, joints, target_height=0.0, mode="median", ground=None):
    """Shift the motion vertically so the support plane sits at target_height.

    median   one constant, the median of the lowest 5 cm of samples: upstream's
             answer, and the one that leaves part of a clip hovering.
    min      one constant from the clip's lowest point, so nothing sinks.
    series   one shift per frame that puts the ground track at target_height.
             Reads the track alone, so joints may be None.

    The ground track moves with the body: series leaves it at target_height on
    every frame, and the constant modes carry it by their shift.  A foot planted
    on the track therefore lands on the target, while a frame in the air keeps
    the height it had above the track.
    """
    heights = None if joints is None else joints[..., 1]
    translation = motion.get("trans")
    if mode == "series":
        if ground is None:
            raise ValueError("mode='series' needs a ground track on the motion: run Foot Contact IK first")
        if ground.dim() == 1:
            ground = ground.unsqueeze(0)
        if joints is not None and heights.shape[1] != ground.shape[1]:
            raise ValueError(f"series align needs one sample per frame, got {heights.shape[1]} "
                             f"samples for {ground.shape[1]} ground values")
        device = translation.device if translation is not None else ground.device
        plane = ground.to(device=device, dtype=torch.float64)
        shift = float(target_height) - plane
        applied = float(shift.median())
    elif mode == "min":
        shift = float(target_height) - float(heights.min())
        applied = shift
    elif mode == "median":
        shift = float(target_height) - float(floor_offset(joints)[1].detach())
        applied = shift
    else:
        raise ValueError(f"Unknown floor mode {mode!r}; expected one of {FLOOR_MODES}")

    result = dict(motion)
    if translation is not None:
        if mode == "series":
            delta = torch.zeros((*shift.shape, 3), dtype=translation.dtype, device=translation.device)
            delta[..., 1] = shift.to(device=translation.device, dtype=translation.dtype)
        else:
            delta = torch.zeros_like(translation)
            delta[..., 1] = shift
        result["trans"] = translation + delta
    # The track is the floor the scene stands on, and it moves with the body:
    # series has just put it at target_height frame by frame, while a constant
    # shift slides it by the same amount.
    track = motion.get(GROUND_KEY)
    if track is not None:
        if mode == "series":
            result[GROUND_KEY] = torch.full_like(track, float(target_height))
        else:
            result[GROUND_KEY] = track + float(shift)
    info = {"mode": mode, "shift": applied, "target_height": float(target_height),
            "ground": track is not None}
    if mode == "series":
        info["shift_min"] = float(shift.min())
        info["shift_max"] = float(shift.max())
    else:
        info["shift_min"] = info["shift_max"] = applied
    return result, info


def _rest_surface(body):
    """The rest template and shape directions a height is measured on.

    The crown and the soles are vertices, not joints: the head joint sits ~20 cm
    under the crown and the ankle joints leave the foot below them out, so the
    joint skeleton reads about 1.50 m for a 1.717 m body.  A minimal body that
    only carries joints still has to answer, and it measures on those.
    """
    if getattr(body, "v_template", None) is not None and getattr(body, "shapedirs", None) is not None:
        return body.v_template, body.shapedirs
    return body.j_template, body.j_shapedirs


def scale_body(motion, body, factor=1.0, scale_translation=False):
    """Scale the body itself by growing or shrinking the shape vector.

    `scale` only moves the root path, so it cannot change how tall the body
    looks; this one can.  The shaped rest mesh is linear in betas, so the height
    gradient is a constant row and a Newton step along it lands on the wanted
    crown-to-sole height: the prediction keeps its proportions and only its size
    moves.  Two steps, because which vertex pair is the tallest changes as the
    body grows.

    `scale_translation` carries the resize into the root path and the ground the
    feet stand on, so stride and height stay proportional; it stays off because
    a caller fitting the body to a camera has the path where it wants it.
    """
    factor = float(factor)
    if factor <= 0:
        raise ValueError("scale_body must be positive")
    shapes = motion["shapes"]
    betas = shapes.reshape(shapes.shape[0], -1)
    if factor == 1.0:
        return dict(motion)
    template, shapedirs = _rest_surface(body)
    count = min(betas.shape[-1], shapedirs.shape[-1])
    # A motion read from a file arrives on the CPU while the body may already be
    # on the card: the solve runs where the shape directions live and the result
    # goes back to the motion's device.
    device = template.device
    kind = template.dtype
    # shapedirs is (vertices, xyz, betas); the height is the y row.
    directions = shapedirs[:, :, :count]
    slope_y = shapedirs[:, 1, :count]
    grown = betas[:, :count].to(device=device, dtype=kind).clone()
    wanted = None
    for _ in range(2):
        rest = template[None] + blend_shapes(grown.to(template.dtype), directions)
        heights = rest[..., 1]
        top = heights.argmax(dim=-1)
        bottom = heights.argmin(dim=-1)
        reach = (heights.gather(-1, top[..., None]) - heights.gather(-1, bottom[..., None])).squeeze(-1)
        if wanted is None:
            wanted = reach * factor
        slope = (slope_y[top] - slope_y[bottom]).to(betas.dtype)
        grown = grown + ((wanted - reach) / slope.pow(2).sum(dim=-1).clamp_min(1e-12)).unsqueeze(-1) * slope
    result = dict(motion)
    solved = torch.cat([grown, betas[:, count:].to(device=device, dtype=kind)], dim=-1)
    result["shapes"] = solved.reshape(shapes.shape[0], 1, -1).to(device=shapes.device, dtype=shapes.dtype)
    # The floor stays where it was: the feet moved, not the ground, so series
    # align has something to pull the new feet back onto.
    for key in DERIVED_KEYS:
        result.pop(key, None)
    if scale_translation:
        translation = result.get("trans")
        if translation is not None:
            result["trans"] = translation * factor
        track = result.get(GROUND_KEY)
        if track is not None:
            result[GROUND_KEY] = track * factor
    return result


def body_height(motion, body):
    """Crown-to-sole height of the motion's shaped rest mesh, in metres."""
    template, shapedirs = _rest_surface(body)
    betas = motion["shapes"].reshape(motion["shapes"].shape[0], -1)
    count = min(betas.shape[-1], shapedirs.shape[-1])
    rest = template[None] + blend_shapes(
        betas[:, :count].to(device=template.device, dtype=template.dtype),
        shapedirs[:, :, :count])
    heights = rest[..., 1]
    return round(float((heights.amax(dim=-1) - heights.amin(dim=-1)).mean()), 4)


def transform_motion(motion, scale=1.0, yaw_degrees=0.0, offset=(0.0, 0.0, 0.0)):
    """Uniform scale, heading yaw, and world offset applied to the whole motion.

    The yaw turns the body and the ground it walks on: rotating the root joint
    alone leaves a clip facing one way and travelling another, which is a skate
    with the whole clip in it.  Every world track the motion carries -- the root
    path and the pelvis track -- is turned about the origin with the heading, and
    the offset is added afterwards, so a scaled and turned clip lands where offset
    says and not on a rotated offset.
    """
    result = dict(motion)
    rot6d = motion["rot6d"]
    yaw = None
    if yaw_degrees:
        yaw = torch.as_tensor(Rotation.from_euler("y", yaw_degrees, degrees=True).as_matrix(),
                              dtype=torch.float32, device=rot6d.device)
        mats = rot6d_to_rotation_matrix(rot6d.reshape(-1, 6)).reshape(rot6d.shape[0], rot6d.shape[1], -1, 3, 3)
        # The yaw pre-multiplies the root only; child joints stay body relative.
        mats = torch.cat([(yaw @ mats[:, :, 0]).unsqueeze(2), mats[:, :, 1:]], dim=2)
        rot6d = rotation_matrix_to_rot6d(mats).to(rot6d.dtype)
        result["rot6d"] = rot6d
        result["root_rot6d"] = rot6d[:, :, 0]
        result["body_rot6d"] = rot6d[:, :, 1:]

    def place(value):
        """One world track: turned with the heading, scaled, then moved by the offset."""
        turned = value if yaw is None else torch.einsum("ij,...j->...i", yaw.to(value.dtype), value)
        return turned * scale + torch.as_tensor(offset, dtype=value.dtype, device=value.device)

    translation = motion.get("trans")
    if translation is not None:
        result["trans"] = place(translation)
    # The ground track is a height per frame, so a turn about the vertical axis
    # leaves it alone and only the scale and the vertical offset reach it.
    track = motion.get(GROUND_KEY)
    if track is not None:
        result[GROUND_KEY] = track * scale + float(offset[1])
    if "pelvis_world" in motion:
        result["pelvis_world"] = place(motion["pelvis_world"])
    return result


def resample_motion(motion, frames, fps=None):
    """Linear resample of the latent timeline (rotation uses shortest-path slerp).

    fps is the rate the new frames sit at and is written into the result: the
    frame count changed, so a clip that is retimed has to carry the rate those
    frames were retimed to, or its duration moves with nothing recording it.
    None keeps the rate the motion already carries, which is what every caller
    that only changes the count has always got.
    """
    rot6d = motion["rot6d"]
    source = rot6d.shape[1]
    frames = max(int(frames), 1)
    if frames == source:
        result = dict(motion)
        if fps is not None:
            result["fps"] = float(fps)
        return result

    index = torch.linspace(0, source - 1, frames, device=rot6d.device)
    low = index.floor().long().clamp(0, source - 1)
    high = index.ceil().long().clamp(0, source - 1)
    weight = (index - low.to(index.dtype)).view(1, -1, 1, 1)

    mats = rot6d_to_rotation_matrix(rot6d.reshape(-1, 6)).reshape(rot6d.shape[0], source, -1, 3, 3)
    quat = _matrix_to_quat(mats)
    new_mats = _quat_to_matrix(_slerp(quat[:, low], quat[:, high], weight))

    result = dict(motion)
    new_rot = rotation_matrix_to_rot6d(new_mats).to(rot6d.dtype)
    result["rot6d"] = new_rot
    result["root_rot6d"] = new_rot[:, :, 0]
    result["body_rot6d"] = new_rot[:, :, 1:]
    for key in ("trans", "pelvis_world", "local_joints_positions", "smooth_root_pos", "foot_contacts", GROUND_KEY):
        if key not in motion:
            continue
        value = motion[key]
        if value.shape[1] == 1:
            result[key] = value
            continue
        idx = torch.linspace(0, value.shape[1] - 1, frames, device=value.device)
        lo = idx.floor().long().clamp(0, value.shape[1] - 1)
        hi = idx.ceil().long().clamp(0, value.shape[1] - 1)
        w = (idx - lo.to(idx.dtype))
        while w.dim() < value.dim() - 1:
            w = w.unsqueeze(-1)
        result[key] = value[:, lo] * (1 - w) + value[:, hi] * w
    if fps is not None:
        result["fps"] = float(fps)
    return result


def blend_motion(first, second, alpha):
    """Blend two motions of equal length; alpha=0 keeps the first."""
    if first["rot6d"].shape != second["rot6d"].shape:
        raise ValueError("Blend inputs must have the same frame count and batch")
    result = dict(first)
    rot6d = blend_rot6d(first["rot6d"], second["rot6d"], alpha)
    result["rot6d"] = rot6d
    result["root_rot6d"] = rot6d[:, :, 0]
    result["body_rot6d"] = rot6d[:, :, 1:]
    for key in ("trans", "pelvis_world", "local_joints_positions", "smooth_root_pos", "foot_contacts", GROUND_KEY):
        if key in first and key in second:
            result[key] = first[key] * (1 - alpha) + second[key] * alpha
    if "shapes" in first and "shapes" in second:
        result["shapes"] = first["shapes"] * (1 - alpha) + second["shapes"] * alpha
    return result


def foot_lock(motion, joints, threshold=0.5, strength=0.6):
    """Damp vertical drift while a foot is planted on the ground.

    FlowHMR predicts foot contacts as 4 channels (left heel/toe, right heel/toe)
    with a mean around 0.76, so a low threshold counts almost every frame as
    contact and flattens vertical motion.  A frame only counts as planted when
    the contact channel is above the threshold and the lowest foot is within
    5 cm of the clip floor, which keeps jumps and steps intact.  The hold is a
    recursion along the frames, so it runs per item: a batch of takes does not
    share one mask.
    """
    contacts = motion.get("foot_contacts")
    translation = motion.get("trans")
    if contacts is None or translation is None or translation.shape[1] < 2:
        return motion
    foot_height = joints[:, :, (7, 8, 10, 11), 1].amin(dim=-1)
    floor = foot_height.amin(dim=1, keepdim=True)
    planted = ((contacts.amax(dim=-1) > threshold) & (foot_height <= floor + 0.05)).float()
    if planted.sum() == 0:
        return motion
    height = translation[..., 1].clone()
    for frame in range(1, height.shape[1]):
        # One mask per item: a batch item whose foot is in the air keeps its own
        # height instead of deciding the whole frame.
        held = (planted[:, frame] > 0) & (planted[:, frame - 1] > 0)
        height[:, frame] = torch.where(held, height[:, frame] * (1 - strength)
                                       + height[:, frame - 1] * strength, height[:, frame])
    result = dict(motion)
    delta = torch.zeros_like(translation)
    delta[..., 1] = height - translation[..., 1]
    result["trans"] = translation + delta
    return result


def clamp_finger_limits(motion, strength=1.0):
    """Cap every finger joint's total rotation at an anatomical maximum.

    HaMeR and FlowHMR can both emit a single-frame flip; this is a gross angle
    cap, not a full joint-limit model.  Strength blends back toward the input.
    """
    strength = float(strength)
    if strength <= 0:
        return motion
    rotations = motion["rot6d"]
    if rotations.shape[2] < FINGER_START + len(FINGER_LIMITS_DEG):
        return motion
    fingers = rotations[:, :, FINGER_START:]
    matrices = rot6d_to_rotation_matrix(fingers.reshape(-1, 6)).float().cpu().numpy()
    rotvec = Rotation.from_matrix(matrices).as_rotvec()
    limits = np.deg2rad(np.asarray(FINGER_LIMITS_DEG, dtype=np.float32))
    angles = np.linalg.norm(rotvec, axis=-1).reshape(-1, len(FINGER_LIMITS_DEG))
    over = angles > limits
    if not over.any():
        return motion
    scale = np.where(over, limits / np.maximum(angles, 1e-8), 1.0)
    clamped = Rotation.from_rotvec(
        (rotvec.reshape(-1, len(FINGER_LIMITS_DEG), 3) * scale[..., None]).reshape(-1, 3)
    ).as_matrix()
    clamped6 = rotation_matrix_to_rot6d(
        torch.from_numpy(clamped).to(device=rotations.device, dtype=torch.float32)
    ).reshape(fingers.shape).to(rotations.dtype)
    blended = blend_rot6d(fingers, clamped6, min(max(strength, 0.0), 1.0))
    result = dict(motion)
    result["rot6d"] = torch.cat([rotations[:, :, :FINGER_START], blended], dim=2)
    result["root_rot6d"] = result["rot6d"][:, :, 0]
    result["body_rot6d"] = result["rot6d"][:, :, 1:]
    for key in DERIVED_KEYS:
        result.pop(key, None)
    return result


def blend_rot6d(first, second, alpha):
    """Shortest-arc blend of two 6D rotations.

    FlowHMR's 6D layout is a row-major 3x2 (the two basis vectors are
    interleaved), so components cannot be mixed independently; round trip
    through matrices and quaternions instead.
    """
    first = first.float()
    second = second.float()
    shape = first.shape[:-1]
    quat_a = _matrix_to_quat(rot6d_to_rotation_matrix(first).reshape(*shape, 3, 3))
    quat_b = _matrix_to_quat(rot6d_to_rotation_matrix(second).reshape(*shape, 3, 3))
    quat_b = torch.where((quat_a * quat_b).sum(dim=-1, keepdim=True) < 0, -quat_b, quat_b)
    blended = quat_a * (1 - alpha) + quat_b * alpha
    blended = blended / blended.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return rotation_matrix_to_rot6d(_quat_to_matrix(blended)).to(first.dtype)


def _slerp(qa, qb, weight):
    """Shortest-arc interpolation between two quaternion stacks, at a constant rate.

    A normalised straight blend lands on the same rotations at the ends and reaches
    the middle at the same time (the arc is symmetric), but it turns fastest in the
    middle: a quarter of the way across a 170 degree step is 35.8 degrees instead of
    42.5, so a resampled clip speeds up and slows down inside every step.  The
    weights are the sine of the remaining angle, which is the constant-rate answer.

    A pair that is nearly the same rotation has a sine of nearly zero; there the
    straight blend is exact and the division is skipped rather than guarded by a
    denominator that would carry the whole result.
    """
    dot = (qa * qb).sum(dim=-1, keepdim=True)
    qb = torch.where(dot < 0, -qb, qb)
    angle = torch.acos(dot.clamp(-1.0, 1.0))
    sine = torch.sin(angle)
    arc = (torch.sin((1 - weight) * angle) * qa
           + torch.sin(weight * angle) * qb) / sine.clamp_min(1e-6)
    blended = torch.where(sine > 1e-6, arc, qa * (1 - weight) + qb * weight)
    return blended / blended.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _matrix_to_quat(mats):
    return rotation_matrix_to_quaternion(mats.float())


def _quat_to_matrix(quat):
    return quaternion_to_rotation_matrix(quat.float())


def summarize(motion, fps=30.0):
    frames = motion["rot6d"].shape[1]
    translation = motion.get("trans")
    travel = 0.0
    if translation is not None and translation.shape[1] > 1:
        step = translation[:, 1:, [0, 2]] - translation[:, :-1, [0, 2]]
        travel = float(step.norm(dim=-1).sum(dim=-1).mean())
    return {
        "frames": frames,
        "seconds": round(frames / fps, 3),
        "batch": motion["rot6d"].shape[0],
        "travel_m": round(travel, 3),
        "fps": fps,
    }