"""Compose the base-checkpoint torso with the standard motion.

Ported from upstream `flowhmr/utils/runtime_torso_optimization.py` without the
native correction dependency.  The base checkpoint reproduces hip and shoulder
swing better, but its leg angles cannot simply replace the standard ones:
copying leg locals under a different pelvis rotation moves the whole leg chain
and makes the character float.  So this keeps the base pelvis/spine/neck/head
*local* rotations and restores the standard result's world-space ankles with a
two-bone leg IK, dropping the pelvis only where a target is unreachable.

Shape and root translation stay from the standard result; bone lengths never
change.
"""

import torch

from .geometry import angle_axis_to_rotation_matrix, rotation_matrix_to_rot6d, rot6d_to_rotation_matrix

TORSO_JOINTS = (0, 3, 6, 9, 12, 15)
LEGS = ((1, 4, 7, 10), (2, 5, 8, 11))
CHAIN_JOINTS = 22  # the body skeleton FlowHMR poses; hands are untouched


def _normalize(value):
    return value / value.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _align(source, target):
    """Minimal world rotation taking source onto target, keeping the twist."""
    a, b = _normalize(source), _normalize(target)
    axis = torch.cross(a, b, dim=-1)
    sine = axis.norm(dim=-1)
    cosine = (a * b).sum(dim=-1).clamp(-1.0, 1.0)
    vector = axis / sine.clamp_min(1e-12).unsqueeze(-1) * torch.atan2(sine, cosine).unsqueeze(-1)
    opposite = (sine < 1e-9) & (cosine < 0)
    if bool(opposite.any()):
        # Antiparallel: rotate half a turn around any axis perpendicular to a.
        basis = torch.zeros_like(a)
        pick = a[opposite].abs().argmin(dim=-1)
        basis[opposite, pick] = 1.0
        perpendicular = _normalize(torch.cross(a[opposite], basis[opposite], dim=-1))
        vector[opposite] = perpendicular * torch.pi
    return angle_axis_to_rotation_matrix(vector)


def _fk(rest, roots, local, parents):
    """Forward kinematics: local rotations + root -> joint positions and world rotations."""
    frames = local.shape[0]
    positions = torch.zeros(frames, CHAIN_JOINTS, 3, dtype=local.dtype, device=local.device)
    world = torch.zeros(frames, CHAIN_JOINTS, 3, 3, dtype=local.dtype, device=local.device)
    positions[:, 0] = roots
    world[:, 0] = local[:, 0]
    for joint in range(1, CHAIN_JOINTS):
        parent = int(parents[joint])
        offset = rest[joint] - rest[parent]
        positions[:, joint] = positions[:, parent] + torch.einsum("tij,j->ti", world[:, parent], offset)
        world[:, joint] = world[:, parent] @ local[:, joint]
    return positions, world


def _shaped_rest(body, shapes):
    # The neutral reference carries 300 shape modes while FlowHMR predicts 16.
    count = min(shapes.reshape(shapes.shape[0], -1).shape[-1], body.j_shapedirs.shape[-1])
    betas = shapes.reshape(shapes.shape[0], -1)[:, :count].to(device=body.j_template.device, dtype=body.j_template.dtype)
    rest = body.j_template[None] + torch.einsum("bl,mkl->bmk", [betas, body.j_shapedirs[..., :count]])
    return rest[0][:CHAIN_JOINTS].to(device=shapes.device, dtype=torch.float64)


def _translation(motion):
    trans = motion.get("trans")
    if trans is None:
        pelvis = motion.get("pelvis_world")
        if pelvis is None:
            raise ValueError("torso compose needs the root track: the motion has neither "
                             "'trans' nor 'pelvis_world'")
        return pelvis.to(torch.float64)
    trans = trans.to(torch.float64)
    frames = motion["rot6d"].shape[1]
    return trans.expand(-1, frames, -1) if trans.shape[1] == 1 else trans


def compose_torso(base_motion, latest_motion, body, max_pelvis_drop=0.05):
    """Return (composed motion, metrics) with the base torso and standard feet."""
    frames = min(base_motion["rot6d"].shape[1], latest_motion["rot6d"].shape[1])
    rest = _shaped_rest(body, latest_motion["shapes"])
    parents = body.parents[:CHAIN_JOINTS].cpu()
    parents = parents.clone()
    parents[0] = 0

    latest = latest_motion["rot6d"][0, :frames].to(torch.float64)
    base = base_motion["rot6d"][0, :frames].to(torch.float64)
    latest_mats = rot6d_to_rotation_matrix(latest)
    base_mats = rot6d_to_rotation_matrix(base)

    local = latest_mats.clone()
    local[:, list(TORSO_JOINTS)] = base_mats[:, list(TORSO_JOINTS)]

    latest_trans = _translation(latest_motion)[0, :frames]
    base_trans = _translation(base_motion)[0, :frames]
    ref_roots = latest_trans + rest[0]
    ref_pos, ref_world = _fk(rest, ref_roots, latest_mats[:, :CHAIN_JOINTS], parents)

    hips_ids = [1, 2]
    ankles = [7, 8]
    hips = ref_roots[:, None, :] + torch.einsum("tij,kj->tki", local[:, 0], rest[hips_ids] - rest[0])
    targets = ref_pos[:, ankles]
    lengths = torch.tensor([[float((rest[k] - rest[h]).norm()), float((rest[a] - rest[k]).norm())]
                            for h, k, a, _ in LEGS], dtype=torch.float64, device=rest.device)
    radius = lengths.sum(dim=1) * 0.9998
    horizontal = ((hips[..., [0, 2]] - targets[..., [0, 2]]) ** 2).sum(dim=-1)
    vertical = hips[..., 1] - targets[..., 1]
    reachable = (horizontal < radius ** 2) & (vertical > 0)
    slack = torch.sqrt((radius ** 2 - horizontal).clamp_min(0))
    raw_drop = torch.where(reachable, (vertical - slack).clamp_min(0), torch.zeros_like(vertical))
    raw_drop = raw_drop.max(dim=1).values
    drop = _smooth_drop(raw_drop)
    if float(drop.max()) >= max_pelvis_drop:
        raise RuntimeError(f"Unexpected pelvis correction: {float(drop.max()):.3f} m")

    roots = ref_roots.clone()
    roots[:, 1] -= drop

    clamped = 0
    for foot, (hip, knee, ankle, _toe) in enumerate(LEGS):
        hip_pos = roots + torch.einsum("tij,j->ti", local[:, 0], rest[hip] - rest[0])
        target = ref_pos[:, ankle]
        axis = _normalize(target - hip_pos)
        distance = (target - hip_pos).norm(dim=-1)
        first, second = lengths[foot]
        low, high = float(abs(first - second)) + 1e-4, float(first + second) - 1e-4
        clamped += int(((distance < low) | (distance > high)).sum())
        distance = distance.clamp(low, high)
        along = (first * first - second * second + distance * distance) / (2 * distance)
        height = torch.sqrt((first * first - along * along).clamp_min(0))
        pole = ref_pos[:, knee] - hip_pos
        pole = pole - (pole * axis).sum(dim=-1, keepdim=True) * axis
        singular = pole.norm(dim=-1) < 1e-7
        if bool(singular.any()):
            fallback = ref_world[singular, hip, :, 2]
            fallback = fallback - (fallback * axis[singular]).sum(dim=-1, keepdim=True) * axis[singular]
            pole[singular] = fallback
        desired_knee = hip_pos + along.unsqueeze(-1) * axis + height.unsqueeze(-1) * _normalize(pole)
        w_hip = _align(ref_pos[:, knee] - ref_pos[:, hip], desired_knee - hip_pos) @ ref_world[:, hip]
        w_knee = _align(ref_pos[:, ankle] - ref_pos[:, knee], target - desired_knee) @ ref_world[:, knee]
        local[:, hip] = local[:, 0].transpose(-1, -2) @ w_hip
        local[:, knee] = w_hip.transpose(-1, -2) @ w_knee
        local[:, ankle] = w_knee.transpose(-1, -2) @ ref_world[:, ankle]

    trans = latest_trans.clone()
    trans[:, 1] -= drop
    return _compose_output(local, trans, latest_motion, frames, rest, parents, ref_pos, ref_world, clamped)


def _smooth_drop(raw):
    """Dilate then Gaussian-smooth so the pelvis never clicks."""
    width = 7
    pad = width // 2
    padded = torch.nn.functional.pad(raw[None, None], (pad, pad), mode="replicate")
    dilated = torch.nn.functional.max_pool1d(padded, kernel_size=width, stride=1)[0, 0]
    kernel = torch.exp(-0.5 * (torch.arange(-4, 5, dtype=raw.dtype, device=raw.device) / 1.5) ** 2)
    kernel = kernel / kernel.sum()
    smooth = torch.nn.functional.conv1d(dilated[None, None], kernel[None, None], padding=4)[0, 0]
    return torch.maximum(raw, smooth)


def _compose_output(local, trans, latest_motion, frames, rest, parents, ref_pos, ref_world, clamped):
    # local already covers all 52 joints: torso from base, legs from the IK, hands untouched.
    full = rotation_matrix_to_rot6d(local).to(latest_motion["rot6d"].dtype).unsqueeze(0)
    new_pos, new_world = _fk(rest, trans + rest[0], local[:, :CHAIN_JOINTS], parents)

    ankle_error = ((new_pos[:, [7, 8]] - ref_pos[:, [7, 8]]).norm(dim=-1) * 1000)
    foot_ref = ref_world[:, [7, 8, 10, 11]]
    foot_new = new_world[:, [7, 8, 10, 11]]
    relative = foot_ref.transpose(-1, -2) @ foot_new
    trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
    foot_angle = torch.acos(((trace - 1.0) / 2.0).clamp(-1.0, 1.0)) * 180.0 / torch.pi

    bone_error = 0.0
    for hip, knee, ankle, _toe in LEGS:
        for a, b in ((hip, knee), (knee, ankle)):
            length = float((rest[b] - rest[a]).norm())
            bone_error = max(bone_error, float(((new_pos[:, b] - new_pos[:, a]).norm(dim=-1) - length).abs().max()))

    motion = dict(latest_motion)
    motion["rot6d"] = full
    motion["root_rot6d"] = full[:, :, 0]
    motion["body_rot6d"] = full[:, :, 1:]
    # Per-frame translation: (1, T, 3) so every consumer broadcasts over frames.
    motion["trans"] = trans.unsqueeze(0).to(latest_motion["rot6d"].dtype)
    motion.pop("pelvis_world", None)
    motion.pop("local_joints_positions", None)
    motion.pop("smooth_root_pos", None)

    metrics = {
        "frames": frames,
        "ankle_error_mm_mean": round(float(ankle_error.mean()), 4),
        "ankle_error_mm_max": round(float(ankle_error.max()), 4),
        "foot_orientation_error_deg_max": round(float(foot_angle.max()), 6),
        "pelvis_drop_mm_max": round(float((trans - _translation(latest_motion)[0, :frames])[:, 1].abs().max() * 1000), 3),
        "bone_length_error_mm": round(bone_error * 1000, 5),
        "clamped_frames": clamped,
    }
    return motion, metrics


def report(metrics):
    return (
        f"frames {metrics['frames']} | ankle err {metrics['ankle_error_mm_mean']:.3f} mm mean / "
        f"{metrics['ankle_error_mm_max']:.3f} max | foot deg {metrics['foot_orientation_error_deg_max']:.4f} | "
        f"pelvis drop {metrics['pelvis_drop_mm_max']:.1f} mm | bone err {metrics['bone_length_error_mm']:.4f} mm"
    )