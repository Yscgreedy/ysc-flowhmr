"""Closed-form two-bone leg kinematics.

A world-space ankle target is reached by flexing the knee inside the plane its
rest pose already bends in, then swinging the hip with the minimal rotation that
lands the ankle on target.  Nothing iterates and no bone length is ever edited,
which is what stops a planted foot from sliding or a leg from stretching when a
contact target is out of reach.

`torso.py` keeps its own copy of `align`: it is verified, only ever touches the
22 body joints, and is not worth refactoring for these fifteen lines.
"""

import math

import torch

from .geometry import angle_axis_to_rotation_matrix, rotation_matrix_to_angle_axis

LEGS = ((1, 4, 7), (2, 5, 8))  # hip, knee, ankle for the left and right leg
KNEE_FLEX_LIMIT_DEG = 160.0
REACH_MARGIN = 0.9995


def normalize(value):
    return value / value.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def align(source, target):
    """Minimal rotation taking `source` onto `target`; the twist is preserved."""
    a, b = normalize(source), normalize(target)
    axis = torch.cross(a, b, dim=-1)
    sine = axis.norm(dim=-1)
    cosine = (a * b).sum(dim=-1).clamp(-1.0, 1.0)
    vector = axis / sine.clamp_min(1e-12).unsqueeze(-1) * torch.atan2(sine, cosine).unsqueeze(-1)
    opposite = (sine < 1e-9) & (cosine < 0)
    if bool(opposite.any()):
        # Antiparallel inputs need half a turn around any perpendicular axis.
        basis = torch.zeros_like(a)
        pick = a[opposite].abs().argmin(dim=-1)
        basis[opposite, pick] = 1.0
        perpendicular = normalize(torch.cross(a[opposite], basis[opposite], dim=-1))
        vector[opposite] = perpendicular * math.pi
    return angle_axis_to_rotation_matrix(vector)


def forward_kinematics(rest, roots, local, parents):
    """local (N,J,3,3) plus root positions (N,3) -> joint positions and world rotations."""
    count = local.shape[1]
    # The whole chain in one read: a parent index taken from a device tensor inside
    # this loop is a stream synchronisation, and a 52 joint pose takes 51 of them
    # per frame.
    chain = parents.tolist()
    positions = torch.zeros((local.shape[0], count, 3), dtype=local.dtype, device=local.device)
    world = torch.zeros((local.shape[0], count, 3, 3), dtype=local.dtype, device=local.device)
    positions[:, 0] = roots
    world[:, 0] = local[:, 0]
    for joint in range(1, count):
        parent = chain[joint]
        offset = rest[joint] - rest[parent]
        positions[:, joint] = positions[:, parent] + torch.einsum("nij,j->ni", world[:, parent], offset)
        world[:, joint] = world[:, parent] @ local[:, joint]
    return positions, world


def leg_lengths(rest):
    """(2,2) upper and lower bone length per leg, in metres."""
    lengths = [[float((rest[knee] - rest[hip]).norm()), float((rest[ankle] - rest[knee]).norm())]
               for hip, knee, ankle in LEGS]
    return torch.tensor(lengths, dtype=rest.dtype, device=rest.device)


def reach_drop(rest, hips, targets, limit=0.25):
    """How far the pelvis has to drop for both ankles to stay inside the leg sphere.

    `hips` and `targets` are (N,2,3).  Positive lowers the pelvis; zero means the
    target is already reachable without moving it.
    """
    radius = leg_lengths(rest).sum(dim=-1) * REACH_MARGIN
    horizontal = ((hips[..., [0, 2]] - targets[..., [0, 2]]) ** 2).sum(dim=-1)
    inner = (radius ** 2 - horizontal).clamp_min(0.0).sqrt()
    vertical = hips[..., 1] - targets[..., 1]
    return (vertical - inner).clamp_min(0.0).clamp(max=float(limit))


def solve_legs(rest, roots, local, parents, positions, world, targets, active,
               max_flex_deg=KNEE_FLEX_LIMIT_DEG):
    """Rotate each leg so its ankle reaches `targets`, never changing bone length.

    `local`, `positions` and `world` must describe one pose (run forward_kinematics
    with `roots` first).  `targets` is (N,2,3) and `active` is (N,2); only the
    active legs are touched.  Returns the updated local rotations and diagnostics.
    """
    result = local.clone()
    target_limit = math.radians(float(max_flex_deg))
    shift = roots - positions[:, 0]
    zero = torch.zeros((), dtype=local.dtype, device=local.device)
    off_axis, flex_seen, reach_error = zero.clone(), zero.clone(), zero.clone()
    for foot, (hip, knee, ankle) in enumerate(LEGS):
        ids = torch.nonzero(active[:, foot], as_tuple=False).flatten()
        if ids.numel() == 0:
            continue
        upper = rest[knee] - rest[hip]
        lower = rest[ankle] - rest[knee]
        # The knee bends around the axis its own rest curvature defines, so the
        # solver cannot introduce a sideways hinge the skeleton never had.
        twist = align(torch.tensor([0.0, -1.0, 0.0], dtype=rest.dtype, device=rest.device), upper)[:, 0]
        original = result[ids, knee]
        vector = torch.einsum("nij,j->ni", original, lower)
        along = (vector * twist).sum(dim=-1)
        radial = vector - along.unsqueeze(-1) * twist
        cosine_term = (radial * upper).sum(dim=-1)
        sine_term = (torch.cross(twist.expand_as(vector), vector, dim=-1) * upper).sum(dim=-1)
        offset_term = (upper * twist).sum() * along
        radius = torch.hypot(cosine_term, sine_term)
        origin = positions[ids, hip] + shift[ids]
        delta = targets[ids, foot] - origin
        distance = delta.norm(dim=-1)
        wanted = (distance ** 2 - upper.dot(upper) - lower.dot(lower)) * 0.5 - offset_term
        phase = torch.atan2(sine_term, cosine_term)
        flex = torch.acos((wanted / radius.clamp_min(1e-12)).clamp(-1.0, 1.0)).clamp(max=target_limit)
        bend = angle_axis_to_rotation_matrix((phase + flex).unsqueeze(-1) * twist)
        knee_local = bend @ original
        end_vector = upper + torch.einsum("nij,j->ni", knee_local, lower)
        hip_source = world[ids, hip]
        swing = align(torch.einsum("nij,nj->ni", hip_source, end_vector), delta)
        reachable = distance > 1e-6
        hip_world = torch.where(reachable[:, None, None], swing @ hip_source, hip_source)
        result[ids, hip] = world[ids, int(parents[hip])].transpose(-1, -2) @ hip_world
        result[ids, knee] = knee_local
        # The ankle keeps its world orientation; only its parent moved under it.
        result[ids, ankle] = (hip_world @ knee_local).transpose(-1, -2) @ world[ids, ankle]
        spin = rotation_matrix_to_angle_axis(bend)
        sideways = spin - (spin * twist).sum(dim=-1, keepdim=True) * twist
        off_axis = torch.maximum(off_axis, sideways.norm(dim=-1).amax())
        flex_seen = torch.maximum(flex_seen, flex.amax())
        reach_error = torch.maximum(reach_error, (end_vector.norm(dim=-1) - distance).abs().amax())
    report = {
        "max_knee_flex_deg": float(torch.rad2deg(flex_seen)),
        "max_off_axis_deg": float(torch.rad2deg(off_axis)),
        "max_reach_error_mm": float(reach_error) * 1000.0,
    }
    return result, report
