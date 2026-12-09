"""Issue #9 L2: 491-dim latent inpainting and test-time guided flow.

A truncated shot measures the half of the body that stayed in frame.  Stage A
reconstructs the other half with no training at all: the visible dimensions of
the 491-dim latent are held on the rectified-flow trajectory
``x_t = (1 - t) eps + t x_1``, while the off-screen dimensions are left to the
MMDiT prior.  Several seeds are sampled and the physically best one is kept.

Stage B steers the same integration with a differentiable penalty on the
decoded motion: ground penetration, foot slip, center-of-mass balance, an
intent prior on pelvis height, an optional 2D reprojection term, and the two
cross-shot anchors ``SubjectProfile`` carries (``floor_ref`` and
``lower_prior``, both opt-in so another scene's ground is never reused by
accident).

Nothing here trains or changes a weight.  The only latent-space layout this
module knows is the one ``FlowHMRModel.decode_latent`` already defines:

======================  =====================================
slice                   component
======================  =====================================
``0:2``                 ``smooth_root_vel_xz``
``2:3``                 ``smooth_root_pos_y``
``3:159``               ``local_joints_positions`` (52, 3)
``159:471``             ``local_rot_data`` (52, 6)
``471:487``             ``shapes`` (16,)
``487:491``             ``foot_contacts`` (4,)
======================  =====================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import LATENT_DIM, NUM_JOINTS
from .motionops import require_keys
from .truncation import PART_JOINTS, part_visibility, parts_to_joints_52

# What a caller is told to run when a decoded field is missing.
DECODE_HINT = "FlowHMR Decode Latent writes the joint track and root path"

# Explicit component slices, in the order `FlowHMRModel.decode_latent` reads them.
ROOT_VEL_XZ = slice(0, 2)
ROOT_POS_Y = slice(2, 3)
LOCAL_JOINTS = slice(3, 159)
LOCAL_ROT = slice(159, 471)
SHAPES = slice(471, 487)
FOOT_CONTACTS = slice(487, 491)

# Spine joints shared by the upper and lower halves: their mask is softened when
# the two halves disagree, so the inpainting seam is not a hard step.
SPINE_JOINTS = (0, 3, 6)
# The four foot joints and the contact columns they own:
# left ankle / left toe / right ankle / right toe (contact.py uses the same order).
FOOT_POINTS = (7, 10, 8, 11)
LOWER_BODY_JOINTS = PART_JOINTS["lower_body"]
COM_JOINTS = (0, 3, 6, 9, 12, 15)

INTENTS = ("auto", "standing", "sitting", "walking")

# Physical score weights.  A penetrating foot is measured in metres and a
# slipping one in metres per second, so the weights are what put the three
# terms on one scale: a 5 cm penetration and a 0.5 m/s slip score alike.
GROUND_WEIGHT = 10.0
SLIP_WEIGHT = 0.05
COM_WEIGHT = 1.0
COM_TOLERANCE = 0.15

# Intent heights, used when no SubjectProfile proportions are available.
DEFAULT_STANDING_HEIGHT = 0.92
DEFAULT_SITTING_HEIGHT = 0.47
ANKLE_HEIGHT = 0.10
WALKING_BAND = 0.06

# Guidance scales.  The physics terms are sums of squares, so their gradients
# already point downhill; the weights only decide which one speaks louder.
GUIDANCE_SLIP_WEIGHT = SLIP_WEIGHT
GUIDANCE_COM_WEIGHT = COM_WEIGHT
GUIDANCE_LOWER_WEIGHT = 0.1
GUIDANCE_PRIOR_WEIGHT = 0.5
GUIDANCE_ANCHOR_WEIGHT = 0.05
GUIDANCE_FLOOR_HARD_WEIGHT = 2.0

# One guided step moves at most this far in latent units; the sampler scales it
# by the trajectory time so late steps steer more than early ones.
DEFAULT_MAX_GRAD_NORM = 5.0
DEFAULT_GAMMA = 1.0


def _as_tensor(value, device=None, dtype=torch.float32):
    if torch.is_tensor(value):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)


def _match_latent(value, batch, frames, device, dtype, name):
    """(B, T, 491) from a (T, 491) or (1/B, T, 491) input, batch-broadcast."""
    tensor = _as_tensor(value, device=device, dtype=dtype)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 3 or tensor.shape[-1] != LATENT_DIM:
        raise ValueError(f"{name} must be (T, {LATENT_DIM}) or (B, T, {LATENT_DIM}), got {tuple(tensor.shape)}")
    if tensor.shape[1] != frames:
        raise ValueError(f"{name} has {tensor.shape[1]} frames, the sampler is running {frames}")
    if tensor.shape[0] == 1 and batch > 1:
        tensor = tensor.expand(batch, -1, -1)
    if tensor.shape[0] != batch:
        raise ValueError(f"{name} has batch {tensor.shape[0]}, the sampler is running {batch}")
    return tensor


def _joint_visibility(visibility, device=None, dtype=torch.float32):
    """(1, T, 52) per-joint scores from a visibility dict or a joint-track tensor."""
    if torch.is_tensor(visibility):
        array = visibility.detach().float().cpu().numpy()
        if array.ndim == 3:
            array = array[0]
    else:
        array = np.asarray(parts_to_joints_52(visibility), dtype=np.float32)
    if array.ndim != 2 or array.shape[-1] != NUM_JOINTS:
        raise ValueError(f"per-joint visibility must be (T, {NUM_JOINTS}), got {array.shape}")
    tensor = torch.as_tensor(np.clip(array, 0.0, 1.0), dtype=dtype, device=device)
    return tensor.unsqueeze(0)


def _joint_scores(latent_mask, visibility, batch, frames, device, dtype):
    """(B, T, 52) scores: the mask when there is one, else the visibility track."""
    if latent_mask is not None:
        mask = _match_latent(latent_mask, batch, frames, device, dtype, "latent_mask")
        return mask[..., LOCAL_JOINTS].reshape(batch, frames, NUM_JOINTS, 3).mean(dim=-1).clamp(0.0, 1.0)
    if visibility is None:
        return None
    joints = _joint_visibility(visibility, device=device, dtype=dtype)
    if joints.shape[1] == 1 and frames > 1:
        joints = joints.expand(-1, frames, -1)
    if joints.shape[1] != frames:
        raise ValueError(f"visibility has {joints.shape[1]} frames, the latent has {frames}")
    if joints.shape[0] == 1 and batch > 1:
        joints = joints.expand(batch, -1, -1)
    return joints


def _spine_boundary(visibility, joints, spine_soft_weight):
    """(1, T, 6) pelvis/spine scores with the upper/lower seam softened.

    Root (0) and the shared spine joints (3, 6) sit on the cut.  When the two
    halves disagree their weight is blended toward the less visible half, so a
    waist-up shot anchors the pelvis at ``spine_soft_weight`` instead of a hard
    one or a hard zero.  A precomputed joint track cannot say which half owns a
    joint, so it is passed through unchanged.
    """
    weight = float(np.clip(spine_soft_weight, 0.0, 1.0))
    if not isinstance(visibility, dict):
        return joints
    upper = part_visibility(visibility, "upper_body")
    lower = part_visibility(visibility, "lower_body")
    if upper is None or lower is None:
        return joints
    count = joints.shape[1]
    upper = upper[0].to(dtype=joints.dtype, device=joints.device)
    lower = lower[0].to(dtype=joints.dtype, device=joints.device)
    if upper.numel() == 1:
        upper = upper.expand(count)
    if lower.numel() == 1:
        lower = lower.expand(count)
    high = torch.maximum(upper, lower)
    low = torch.minimum(upper, lower)
    boundary = high * (1.0 - weight) + low * weight
    disagree = (upper - lower).abs() > 1e-6
    result = joints.clone()
    for index in SPINE_JOINTS:
        current = result[0, :, index]
        result[0, :, index] = torch.where(disagree, boundary, current)
    return result


def build_latent_mask_491(visibility, *, spine_soft_weight=0.5, lock_shapes=False,
                          device=None, dtype=torch.float32) -> torch.Tensor:
    """(1, T, 491) weights in [0, 1]: 1 anchors a dimension, 0 lets it be generated.

    Visible joints keep their measured local positions, rotations, root track
    and foot contacts.  Off-screen joints release those dimensions, and the four
    foot-contact columns follow the feet they describe.  Shapes are not a
    per-frame measurement: they are held only when ``lock_shapes`` asks for it
    (the caller locking a ``SubjectProfile.shapes``), so by default identity is
    left to the model or to ``sample(subject_profile=...)``.
    """
    joints = _joint_visibility(visibility, device=device, dtype=dtype)
    joints = _spine_boundary(visibility, joints, spine_soft_weight)
    count = joints.shape[1]

    mask = torch.zeros((1, count, LATENT_DIM), dtype=dtype, device=joints.device)
    for start, width, per_joint in ((LOCAL_JOINTS.start, NUM_JOINTS * 3, 3),
                                    (LOCAL_ROT.start, NUM_JOINTS * 6, 6)):
        block = joints[..., None].expand(1, count, NUM_JOINTS, per_joint)
        mask[..., start:start + width] = block.reshape(1, count, width)

    # The root track has no joint of its own beyond joint 0; it follows the
    # softened root weight, which is what a waist-up shot can still measure.
    mask[..., ROOT_VEL_XZ] = joints[..., 0:1]
    mask[..., ROOT_POS_Y] = joints[..., 0:1]

    # Contact order is left ankle / left toe / right ankle / right toe.  The two
    # joints of one foot share the same part score, so min() keeps both sides
    # honest when a caller supplied a per-joint track instead.
    left = torch.minimum(joints[..., 7], joints[..., 10])
    right = torch.minimum(joints[..., 8], joints[..., 11])
    mask[..., 487] = left
    mask[..., 488] = left
    mask[..., 489] = right
    mask[..., 490] = right

    mask[..., SHAPES] = 1.0 if lock_shapes else 0.0
    return mask.clamp(0.0, 1.0)


# ---------------------------------------------------------------- physics score


def _motion_tensor(motion, key):
    value = motion.get(key)
    if not torch.is_tensor(value):
        raise ValueError(f"motion has no {key!r} tensor: decode the latent before scoring it")
    return value.float()


def score_candidate_physics(motion, *, visibility=None, floor_height=0.0, fps=30.0) -> dict:
    """Physical penalties of one decoded candidate; a lower total is better.

    ``ground_penetration`` is the mean squared depth the off-screen feet spend
    below ``floor_height``, ``foot_slip`` the squared horizontal speed of an
    off-screen foot the contact head says is planted, and ``com_stability`` how
    far the center of mass sits horizontally outside the support base.  Visible
    feet carry weight zero: the visible measurement is not the thing being
    chosen between.
    """
    joints = _motion_tensor(motion, "local_joints_positions")
    if joints.dim() != 4 or joints.shape[-1] != 3:
        raise ValueError(f"local_joints_positions must be (B, T, 52, 3), got {tuple(joints.shape)}")
    batch, frames = joints.shape[:2]
    rate = float(fps) if float(fps) > 0.0 else 30.0
    floor = 0.0 if floor_height is None else float(floor_height)

    scores = _joint_scores(None, visibility, batch, frames, joints.device, joints.dtype)
    weights = torch.ones((batch, frames, NUM_JOINTS), dtype=joints.dtype, device=joints.device)
    if scores is not None:
        weights = (1.0 - scores).clamp(0.0, 1.0)
    foot_weights = weights[..., list(FOOT_POINTS)]

    feet = joints[..., list(FOOT_POINTS), :]
    depth = torch.clamp(floor - feet[..., 1], min=0.0)
    ground = (depth.square() * foot_weights).sum() / foot_weights.sum().clamp_min(1e-6)

    contacts = motion.get("foot_contacts")
    if torch.is_tensor(contacts) and contacts.dim() == 3 and contacts.shape[-1] == 4:
        probability = contacts.float().to(joints.device).clamp(0.0, 1.0)
    else:
        probability = torch.ones((batch, frames, 4), dtype=joints.dtype, device=joints.device)
    if frames > 1:
        step = feet[:, 1:] - feet[:, :-1]
        speed2 = step[..., [0, 2]].square().sum(dim=-1) * rate * rate
        planted = probability[:, 1:]
        slip_weight = foot_weights[:, 1:]
        slip = (speed2 * planted * slip_weight).sum() / (planted * slip_weight).sum().clamp_min(1e-6)
    else:
        slip = torch.zeros((), dtype=joints.dtype, device=joints.device)

    com = joints[..., list(COM_JOINTS), :].mean(dim=-2)
    support = feet.mean(dim=-2)
    distance = (com[..., [0, 2]] - support[..., [0, 2]]).norm(dim=-1)
    balance = torch.clamp(distance - COM_TOLERANCE, min=0.0).square().mean()

    ground_value = float(ground)
    slip_value = float(slip)
    balance_value = float(balance)
    total = GROUND_WEIGHT * ground_value + SLIP_WEIGHT * slip_value + COM_WEIGHT * balance_value
    return {
        "total": total,
        "ground_penetration": ground_value,
        "foot_slip": slip_value,
        "com_stability": balance_value,
        "frames": int(frames),
        "offscreen_frames": int((foot_weights.sum(dim=-1) > 0.0).sum()),
        "floor_height": floor,
    }


def select_best_candidate(latents, model, *, visibility=None, floor_height=0.0, fps=30.0,
                          step_seconds=None):
    """Decode every seed, score it, and keep the physically best one.

    -> (best latent (1, T, 491), index, [per-candidate score dicts]).
    Ties keep the lowest index, so a single seed is returned unchanged.
    """
    if isinstance(latents, (list, tuple)):
        prepared = []
        for item in latents:
            candidate = _as_tensor(item, dtype=torch.float32)
            if candidate.dim() == 2:
                candidate = candidate.unsqueeze(0)
            if candidate.dim() != 3 or candidate.shape[-1] != LATENT_DIM:
                raise ValueError(f"each latent must be (T, {LATENT_DIM}) or (1, T, {LATENT_DIM}), "
                                 f"got {tuple(candidate.shape)}")
            prepared.append(candidate)
        latents = torch.cat(prepared, dim=0)
    tensor = _as_tensor(latents, dtype=torch.float32)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 3 or tensor.shape[-1] != LATENT_DIM:
        raise ValueError(f"latents must be (B, T, {LATENT_DIM}), got {tuple(tensor.shape)}")
    motion = model.decode_latent(tensor, step_seconds)
    scores = []
    for index in range(tensor.shape[0]):
        candidate = {key: value[index:index + 1] if torch.is_tensor(value) and value.dim() > 0
                     and value.shape[0] == tensor.shape[0] else value
                     for key, value in motion.items()}
        scores.append(score_candidate_physics(candidate, visibility=visibility,
                                              floor_height=floor_height, fps=fps))
    best = min(range(len(scores)), key=lambda index: scores[index]["total"])
    return tensor[best:best + 1].detach().clone(), best, scores


# ---------------------------------------------------------------- guided flow


@dataclass
class GuidedFlowConfig:
    """What Stage B is allowed to steer, and how hard.

    ``floor_ref`` and ``lower_prior`` are read from ``subject_profile`` only
    when ``use_floor_ref`` / ``use_lower_prior`` are on: another shot's ground
    is not this shot's ground unless the caller says the two are continuous.
    """

    intent: str = "auto"
    guidance_scale: float = 1.0
    floor_height: float | None = None
    visibility: object = None
    subject_profile: dict | None = None
    use_floor_ref: bool = False
    use_lower_prior: bool = False
    target_keypoints_2d: torch.Tensor | None = None
    intrinsic: torch.Tensor | None = None
    rotation: torch.Tensor | None = None
    keypoint_weight: float = 1.0
    physics_weight: float = 1.0
    intent_weight: float = 1.0
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
    gamma: float = DEFAULT_GAMMA

    def __post_init__(self):
        if self.intent not in INTENTS:
            raise ValueError(f"Unknown intent {self.intent!r}; expected one of {INTENTS}")
        for name in ("guidance_scale", "keypoint_weight", "physics_weight", "intent_weight",
                     "max_grad_norm", "gamma"):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if self.floor_height is not None:
            self.floor_height = float(self.floor_height)


def guidance_callable(model, config, *, latent_mask=None, reference_latent=None,
                      subject_profile=None):
    """Bind a GuidedFlowConfig to the tensors the sampler already holds."""
    profile = config.subject_profile if config.subject_profile is not None else subject_profile

    def guidance(x1_hat, t):
        return compute_guidance_grad(
            x1_hat, t=t, model=model, latent_mask=latent_mask,
            reference_latent=reference_latent, visibility=config.visibility,
            intent=config.intent, guidance_scale=config.guidance_scale,
            floor_height=config.floor_height, subject_profile=profile,
            use_floor_ref=config.use_floor_ref, use_lower_prior=config.use_lower_prior,
            target_keypoints_2d=config.target_keypoints_2d, intrinsic=config.intrinsic,
            rotation=config.rotation, keypoint_weight=config.keypoint_weight,
            physics_weight=config.physics_weight, intent_weight=config.intent_weight)

    return guidance


def _floor_level(floor_height, subject_profile, use_floor_ref):
    floor = 0.0 if floor_height is None else float(floor_height)
    if use_floor_ref and isinstance(subject_profile, dict):
        reference = subject_profile.get("floor_ref")
        if reference is not None:
            floor = float(reference)
    return floor


def _intent_heights(floor, subject_profile):
    proportions = (subject_profile or {}).get("proportions") or {}
    leg = float(proportions.get("pelvis_to_ankle_m") or 0.0)
    standing = floor + (leg + ANKLE_HEIGHT if leg > 0.0 else DEFAULT_STANDING_HEIGHT)
    sitting = floor + (0.5 * leg + ANKLE_HEIGHT if leg > 0.0 else DEFAULT_SITTING_HEIGHT)
    return standing, sitting


def _resolve_intent(intent, pelvis_height, floor, subject_profile, use_floor_ref):
    """The intent the prior actually uses; auto only guesses with a floor reference."""
    if intent != "auto":
        return intent
    if not use_floor_ref:
        return None
    standing, _ = _intent_heights(floor, subject_profile)
    clearance = float(pelvis_height.detach().mean()) - floor
    if clearance >= 0.55 * max(standing - floor, 1e-3):
        return "standing"
    if clearance <= 0.45 * max(standing - floor, 1e-3):
        return "sitting"
    return "walking"


def _intent_loss(motion, intent, floor, subject_profile, use_floor_ref):
    require_keys(motion, ("smooth_root_pos", "local_joints_positions"), hint=DECODE_HINT)
    y = motion["smooth_root_pos"][..., 1]
    resolved = _resolve_intent(intent, y, floor, subject_profile, use_floor_ref)
    loss = None
    if resolved is not None:
        standing, sitting = _intent_heights(floor, subject_profile)
        if resolved == "standing":
            target, band = standing, 0.0
        elif resolved == "sitting":
            target, band = sitting, 0.0
        else:
            target, band = standing, max(WALKING_BAND * (standing - floor), WALKING_BAND)
        delta = (y - target).abs()
        loss = torch.clamp(delta - band, min=0.0).square().mean()
    lower = motion["local_joints_positions"][..., list(LOWER_BODY_JOINTS), :]
    if lower.shape[1] > 2:
        second = lower[:, 2:] - 2.0 * lower[:, 1:-1] + lower[:, :-2]
        smooth = second.square().mean()
        loss = smooth if loss is None else loss + GUIDANCE_LOWER_WEIGHT * smooth
    return loss


def _camera(value, batch, frames, device, dtype, name):
    if value is None:
        return torch.eye(3, dtype=dtype, device=device).expand(batch, frames, 3, 3)
    tensor = _as_tensor(value, device=device, dtype=dtype)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[-2:] != (3, 3):
        raise ValueError(f"{name} must end in (3, 3), got {tuple(tensor.shape)}")
    if tensor.shape[0] == 1 and batch > 1:
        tensor = tensor.expand(batch, -1, -1, -1)
    if tensor.shape[1] == 1 and frames > 1:
        tensor = tensor.expand(-1, frames, -1, -1)
    if tensor.shape[0] != batch or tensor.shape[1] != frames:
        raise ValueError(f"{name} covers {tuple(tensor.shape[:2])} of (batch, frames) {(batch, frames)}")
    return tensor


def _keypoints(value, batch, frames, device, dtype):
    tensor = _as_tensor(value, device=device, dtype=dtype)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 4 or tensor.shape[-1] != 2:
        raise ValueError(f"target_keypoints_2d must be (T, J, 2) or (B, T, J, 2), got {tuple(tensor.shape)}")
    if tensor.shape[0] == 1 and batch > 1:
        tensor = tensor.expand(batch, -1, -1, -1)
    if tensor.shape[1] == 1 and frames > 1:
        tensor = tensor.expand(-1, frames, -1, -1)
    if tensor.shape[0] != batch or tensor.shape[1] != frames:
        raise ValueError(f"target_keypoints_2d covers {tuple(tensor.shape[:2])} of {(batch, frames)}")
    return tensor


def _reprojection_loss(motion, joint_scores, target_keypoints_2d, intrinsic, rotation,
                       batch, frames, device, dtype):
    if target_keypoints_2d is None:
        return None
    require_keys(motion, ("smooth_root_pos", "local_joints_positions"), hint=DECODE_HINT)
    keypoints = _keypoints(target_keypoints_2d, batch, frames, device, dtype)
    joints = motion["local_joints_positions"]
    root = motion["smooth_root_pos"]
    world = torch.stack([joints[..., 0] + root[..., 0:1], joints[..., 1],
                         joints[..., 2] + root[..., 2:3]], dim=-1)
    camera_rotation = _camera(rotation, batch, frames, device, dtype, "rotation")
    camera_intrinsic = _camera(intrinsic, batch, frames, device, dtype, "intrinsic")
    camera = torch.einsum("btij,btkj->btki", camera_rotation, world)
    depth = camera[..., 2].clamp_min(1e-6)
    focal_x = camera_intrinsic[..., 0, 0].unsqueeze(-1)
    focal_y = camera_intrinsic[..., 1, 1].unsqueeze(-1)
    u = camera_intrinsic[..., 0, 2].unsqueeze(-1) - focal_x * camera[..., 0] / depth
    v = camera_intrinsic[..., 1, 2].unsqueeze(-1) - focal_y * camera[..., 1] / depth
    predicted = torch.stack([u, v], dim=-1)
    available = min(keypoints.shape[2], predicted.shape[2])
    predicted = predicted[..., :available, :]
    keypoints = keypoints[..., :available, :]
    valid = torch.isfinite(keypoints).all(dim=-1) & (keypoints.abs().sum(dim=-1) > 0.0)
    if joint_scores is None:
        weight = valid.to(dtype)
    else:
        weight = valid.to(dtype) * joint_scores[..., :available]
    error = torch.nn.functional.smooth_l1_loss(predicted, keypoints, reduction="none", beta=0.05)
    return (error.sum(dim=-1) * weight).sum() / weight.sum().clamp_min(1.0)


def _lower_prior_loss(motion, subject_profile, use_lower_prior):
    """First-frame / lower-body continuity from the previous shot's profile."""
    if not use_lower_prior or not isinstance(subject_profile, dict):
        return None
    prior = subject_profile.get("lower_prior")
    if not isinstance(prior, dict):
        return None
    ids = list(LOWER_BODY_JOINTS)
    rot = motion.get("rot6d")
    loss = None
    prior_rot = prior.get("rot6d")
    if torch.is_tensor(prior_rot) and torch.is_tensor(rot):
        prior_rot = prior_rot.to(device=rot.device, dtype=rot.dtype)
        while prior_rot.dim() > 4:
            prior_rot = prior_rot.squeeze(0)
        if prior_rot.dim() == 2:
            prior_rot = prior_rot.reshape(1, 1, NUM_JOINTS, 6)
        if prior_rot.dim() == 3:
            prior_rot = prior_rot.unsqueeze(0)
        if prior_rot.dim() == 4 and prior_rot.shape[-2:] == (NUM_JOINTS, 6):
            seed = prior_rot[:, -1:]
            boundary = (rot[:, :1, ids, :] - seed[:, :, ids, :]).square().mean()
            average = prior_rot.mean(dim=1, keepdim=True)
            regularizer = (rot[..., ids, :] - average[..., ids, :]).square().mean()
            loss = boundary + GUIDANCE_LOWER_WEIGHT * regularizer
    prior_contacts = prior.get("foot_contacts")
    contacts = motion.get("foot_contacts")
    if torch.is_tensor(prior_contacts) and torch.is_tensor(contacts):
        prior_contacts = prior_contacts.to(device=contacts.device, dtype=contacts.dtype)
        while prior_contacts.dim() > 3:
            prior_contacts = prior_contacts.squeeze(0)
        if prior_contacts.dim() == 2:
            prior_contacts = prior_contacts.reshape(1, -1, 4)
        if prior_contacts.dim() == 3 and prior_contacts.shape[-1] == 4:
            term = (contacts[:, :1] - prior_contacts[:, -1:]).square().mean()
            loss = term if loss is None else loss + GUIDANCE_LOWER_WEIGHT * term
    return loss


def compute_guidance_grad(x1_hat, *, t, model, latent_mask=None, reference_latent=None,
                          visibility=None, intent="auto", guidance_scale=1.0,
                          floor_height=None, subject_profile=None, use_floor_ref=False,
                          use_lower_prior=False, target_keypoints_2d=None,
                          intrinsic=None, rotation=None, keypoint_weight=1.0,
                          physics_weight=1.0, intent_weight=1.0):
    """Gradient of the Stage B penalty with respect to a predicted ``x_1``.

    The decoded motion is the differentiable surface: every term below is a
    function of ``model.decode_latent(x1_hat)``, so the MMDiT itself is never
    differentiated.  Only ``x1_hat`` needs grad; a caller that hands in a plain
    tensor gets an internal leaf and the same answer.

    ``t`` is the trajectory time the caller is steering at.  The schedule is the
    sampler's job (``_apply_guidance`` multiplies the step by ``t`` so late
    steps move further), so this function reports the direction at that time.
    """
    if intent not in INTENTS:
        raise ValueError(f"Unknown intent {intent!r}; expected one of {INTENTS}")
    if not torch.is_tensor(x1_hat):
        x1_hat = torch.as_tensor(x1_hat, dtype=torch.float32)
    if x1_hat.dim() == 2:
        x1_hat = x1_hat.unsqueeze(0)
    if x1_hat.dim() != 3 or x1_hat.shape[-1] != LATENT_DIM:
        raise ValueError(f"x1_hat must be (B, T, {LATENT_DIM}), got {tuple(x1_hat.shape)}")
    if not x1_hat.requires_grad:
        x1_hat = x1_hat.detach().clone().requires_grad_(True)
    batch, frames = x1_hat.shape[:2]
    device, dtype = x1_hat.device, x1_hat.dtype

    motion = model.decode_latent(x1_hat)
    require_keys(motion, ("smooth_root_pos", "local_joints_positions"), hint=DECODE_HINT)
    joint_scores = _joint_scores(latent_mask, visibility, batch, frames, device, dtype)
    weights = torch.ones((batch, frames, NUM_JOINTS), dtype=dtype, device=device)
    if joint_scores is not None:
        weights = (1.0 - joint_scores).clamp(0.0, 1.0)

    floor = _floor_level(floor_height, subject_profile, use_floor_ref)
    feet = motion["local_joints_positions"][..., list(FOOT_POINTS), :]
    foot_weights = weights[..., list(FOOT_POINTS)]
    depth = torch.clamp(floor - feet[..., 1], min=0.0)
    ground = (depth.square() * foot_weights).sum() / foot_weights.sum().clamp_min(1e-6)
    if use_floor_ref:
        # The profile's floor is a hard boundary for the same-scene case.
        ground = ground + GUIDANCE_FLOOR_HARD_WEIGHT * (depth * foot_weights).mean()

    contact_terms = None
    contacts = motion.get("foot_contacts")
    if torch.is_tensor(contacts) and contacts.dim() == 3 and frames > 1:
        planted = contacts.clamp(0.0, 1.0)[:, 1:]
        step = feet[:, 1:] - feet[:, :-1]
        speed2 = step[..., [0, 2]].square().sum(dim=-1) * float(model.fps) ** 2
        slip_weight = foot_weights[:, 1:]
        contact_terms = (speed2 * planted * slip_weight).sum() / (planted * slip_weight).sum().clamp_min(1e-6)
    if contact_terms is None:
        contact_terms = torch.zeros((), dtype=dtype, device=device)

    com = motion["local_joints_positions"][..., list(COM_JOINTS), :].mean(dim=-2)
    support = feet.mean(dim=-2)
    distance = (com[..., [0, 2]] - support[..., [0, 2]]).norm(dim=-1)
    balance = torch.clamp(distance - COM_TOLERANCE, min=0.0).square().mean()

    intent_terms = _intent_loss(motion, intent, floor, subject_profile, use_floor_ref)
    reprojection = _reprojection_loss(motion, joint_scores, target_keypoints_2d, intrinsic,
                                      rotation, batch, frames, device, dtype)
    lower_prior = _lower_prior_loss(motion, subject_profile, use_lower_prior)

    anchor = None
    if reference_latent is not None and latent_mask is not None:
        # The sampler already re-anchors the visible half after every step; this
        # term is the same fidelity statement written into the gradient, so a
        # caller that runs guidance on its own gets the identical behaviour.
        mask = _match_latent(latent_mask, batch, frames, device, dtype, "latent_mask")
        reference = _match_latent(reference_latent, batch, frames, device, dtype,
                                  "reference_latent")
        anchor = ((x1_hat - reference) * mask).square().mean()

    total = None
    for term, weight in ((ground, physics_weight),
                         (contact_terms, physics_weight * GUIDANCE_SLIP_WEIGHT),
                         (balance, physics_weight * GUIDANCE_COM_WEIGHT),
                         (intent_terms, intent_weight),
                         (reprojection, keypoint_weight),
                         (lower_prior, GUIDANCE_PRIOR_WEIGHT),
                         (anchor, GUIDANCE_ANCHOR_WEIGHT)):
        if term is None:
            continue
        scaled = term * float(weight)
        total = scaled if total is None else total + scaled
    if total is None:
        return torch.zeros_like(x1_hat)
    grad = torch.autograd.grad(total, x1_hat, allow_unused=True)[0]
    if grad is None:
        return torch.zeros_like(x1_hat)
    grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
    # Normalize the direction per sample before the scale is applied.  A loss
    # measured in metres (ground depth squared) and one measured in metres per
    # second (foot slip) then take the same number of sampler steps to converge,
    # and ``guidance_scale`` reads as latent units per step instead of as an
    # accident of the units in the penalty.  The sampler still clips the norm.
    norm = grad.flatten(1).norm(dim=1).clamp_min(1e-8).reshape(-1, 1, 1)
    return grad / norm * float(guidance_scale)
