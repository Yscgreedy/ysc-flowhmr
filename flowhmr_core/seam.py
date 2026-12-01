"""Where two segments meet: the overlap is rewritten, not decoded twice.

FlowHMR Motion Concat joins the segments of one shot.  Each was decoded on its
own, so the first frames of one and the last frames of the other are the same
moment seen twice - and the two decodes disagree: each put the root where it
thought the ground was, and neither saw the frames on the other side.
blend() returns one motion of length a + b - overlap: the following segment is
first turned onto the heading of the one before it, the shared stretch is
crossfaded, the root path gets one affine correction so it does not step at
either end of the seam, and rotations are interpolated on the quaternion sphere
instead of in the 6D components, which would shrink the bone mid-seam.

Only the time axis (dim 1) is touched and the batch axis is kept.  fps is
carried over unchanged: a seam removes duplicated frames, it does not retime.
"""

import torch

from . import motionops
from .geometry import rotation_matrix_to_rot6d, rot6d_to_rotation_matrix

POLICIES = ("off", "auto")
MODES = ("smooth", "crossfade")
ROTATION_KEYS = ("rot6d", "root_rot6d", "body_rot6d")


def blend(motion_a, motion_b, overlap_frames, mode="smooth"):
    """Join two motions that share their seam frames: one motion, overlap frames shorter.

    The following segment is turned onto the first one's heading before anything
    is joined (align_heading).  The channel rules are the node's: a channel is
    joined when it is a tensor with a time axis of its own, a one frame channel is
    carried over untouched, and the derived views are dropped because after a join
    they describe neither segment.  root_rot6d and body_rot6d are rebuilt from rot6d.
    """
    motion_b = align_heading(motion_a, motion_b, overlap_frames)
    result = {}
    for key, value in motion_a.items():
        other = motion_b.get(key)
        if not torch.is_tensor(value) or other is None or value.dim() < 2 or value.shape[1] == 1:
            result[key] = value
        elif key not in ROTATION_KEYS:
            result[key] = blend_channel(value, other, overlap_frames,
                                        "root" if key == "trans" else "value", mode)
    rotations = blend_channel(motion_a["rot6d"], motion_b["rot6d"], overlap_frames, "rotation", mode)
    result["rot6d"] = rotations
    result["root_rot6d"] = rotations[:, :, 0]
    result["body_rot6d"] = rotations[:, :, 1:]
    for key in motionops.DERIVED_KEYS:
        result.pop(key, None)
    return result


def align_heading(first, second, overlap_frames):
    """Turn the following segment onto the heading the one before it ended on.

    Two decodes of the same frames disagree about which way the body faces as well
    as where it stands: each drew its root frame from its own frames alone.  The
    difference is one constant yaw, measured on the middle frame of the shared
    stretch, where both segments are looking at the same instant.  Left in it, the
    join turns the body inside the fade and keeps the new heading for the rest of
    the take, and the root correction cannot take it out -- that moves the path,
    not the body.

    The turn is about the second segment's own first frame: this is a heading, not
    a placement, and pinning the two paths together is the root correction's job.
    The ground track goes with it by the constant its own plane is off by, because
    the same floor seen twice has the same defect in height.

    Returns the second motion unchanged -- the same dict -- when the two agree.
    """
    frames = int(overlap_frames)
    first_frames = int(first["rot6d"].shape[1])
    second_frames = int(second["rot6d"].shape[1])
    if not 0 < frames < min(first_frames, second_frames):
        return second
    # The same instant, read at the middle of what both segments cover.
    middle = (first_frames - frames + frames // 2, frames // 2)
    delta = (_heading(first["rot6d"][:, middle[0]:middle[0] + 1, 0])
             - _heading(second["rot6d"][:, middle[1]:middle[1] + 1, 0]))
    delta = torch.atan2(torch.sin(delta), torch.cos(delta))
    if not bool(delta.abs().max() > 1e-6):
        return second

    result = dict(second)
    dtype = second["rot6d"].dtype
    cosine, sine = torch.cos(delta[:, 0]).to(dtype), torch.sin(delta[:, 0]).to(dtype)
    zero, one = torch.zeros_like(cosine), torch.ones_like(cosine)
    # A turn about +Y, one matrix per batch item.
    yaw = torch.stack((cosine, zero, sine, zero, one, zero, -sine, zero, cosine),
                      dim=-1).reshape(-1, 3, 3)
    matrices = rot6d_to_rotation_matrix(second["rot6d"])
    turned = torch.cat([(yaw @ matrices[:, :, 0]).unsqueeze(2), matrices[:, :, 1:]], dim=2)
    rot6d = rotation_matrix_to_rot6d(turned).to(dtype)
    result["rot6d"] = rot6d
    result["root_rot6d"] = rot6d[:, :, 0]
    result["body_rot6d"] = rot6d[:, :, 1:]

    trans = second.get("trans")
    if trans is not None and trans.shape[1] > 1:
        result["trans"] = _turn_path(trans, delta[:, 0])
    track = second.get(motionops.GROUND_KEY)
    first_track = first.get(motionops.GROUND_KEY)
    if track is not None and first_track is not None and track.shape[1] == second_frames:
        plane = first_track[:, middle[0]] - track[:, middle[1]]
        result[motionops.GROUND_KEY] = track + plane[:, None].to(track.dtype)
    return result


def _heading(rotations):
    """World yaw of a stack of root rotations about +Y, in radians."""
    matrices = rot6d_to_rotation_matrix(rotations)
    return torch.atan2(matrices[..., 0, 2], matrices[..., 2, 2])


def _turn_path(path, angle):
    """A world track turned about the vertical axis through its own first frame."""
    pivot = path[:, :1, [0, 2]]
    offset = path[..., [0, 2]] - pivot
    cosine, sine = torch.cos(angle).unsqueeze(-1), torch.sin(angle).unsqueeze(-1)
    turned = path.clone()
    turned[..., 0] = cosine * offset[..., 0] + sine * offset[..., 1] + pivot[..., 0]
    turned[..., 2] = -sine * offset[..., 0] + cosine * offset[..., 1] + pivot[..., 1]
    return turned


def blend_channel(first, second, overlap_frames, kind="value", mode="smooth"):
    """One channel where two segments meet: the overlap becomes overlap_frames frames, not twice.

    kind is "rotation" for rot6d, "root" for the root translation - the one
    channel with a velocity to keep - and anything else for a per-frame track.
    mode only changes the root: "smooth" adds the affine correction,
    "crossfade" is the ramp alone, kept so the two can be measured against
    each other.
    """
    frames = int(overlap_frames)
    if first.dim() < 2 or second.dim() < 2:
        raise ValueError("a seam needs a time axis on both sides")
    if first.shape[0] != second.shape[0]:
        raise ValueError(f"the batch axis is not the time axis: {first.shape[0]} != {second.shape[0]}")
    if not 0 < frames < min(first.shape[1], second.shape[1]):
        raise ValueError(f"a {frames} frame overlap needs both segments longer than it, "
                         f"got {first.shape[1]} and {second.shape[1]}")
    weight = _ramp(frames, first)
    if kind == "rotation":
        return _slerp(first, second, frames, weight)
    if kind == "root":
        return _root(first, second, frames, weight, mode)
    return _track(first, second, frames, weight)


def _ramp(frames, like):
    """0..1 across the overlap, one step in from both ends: the edges stay real frames."""
    return torch.linspace(0, 1, frames + 2, device=like.device, dtype=like.dtype)[1:-1]


def _weight(weight, channel):
    """One weight per frame, broadcast over whatever a channel carries per frame."""
    return weight.view(1, weight.shape[0], *([1] * (channel.dim() - 2)))


def _track(first, second, frames, weight):
    """A per-frame track: one crossfade over the shared frames, nothing else to correct."""
    w = _weight(weight, first)
    ramp = first[:, -frames:] * (1 - w) + second[:, :frames] * w
    return torch.cat([first[:, :-frames], ramp, second[:, frames:]], dim=1)


def _root(first, second, frames, weight, mode):
    """The root translation: a linear blend plus one affine correction.

    A plain ramp reaches only 1/(frames+1) of the way from a's path to b's at
    the seam's first frame, and stops the same distance short of it at the
    last, so the step into the seam and the step out of it both carry the whole
    offset between the two decodes - that is the pop.  The correction pins the
    seam's two ends on a's own frames and holds the far end's offset for the
    rest of b, so the steps through the seam are a mix of the two segments' own
    steps and b keeps its own velocity after it.  One first-order fix, applied
    once: a constant velocity inside the seam and no velocity change after it.
    """
    if mode == "crossfade":
        return _track(first, second, frames, weight)
    w = _weight(weight, first)
    tail = first[:, -frames:]
    head = second[:, :frames]
    start = tail[:, :1] - head[:, :1]
    end = tail[:, -1:] - head[:, -1:]
    offset = start + (end - start) * torch.linspace(0, 1, frames, device=tail.device,
                                                    dtype=tail.dtype).view(1, frames, 1)
    ramp = tail * (1 - w) + (head + offset) * w
    return torch.cat([first[:, :-frames], ramp, second[:, frames:] + end], dim=1)


def _slerp(first, second, frames, weight):
    """Shortest-arc interpolation on the quaternion sphere for the shared frames.

    motionops.blend_rot6d is the conversion and the normalised blend; a slerp is
    that blend re-timed, so what it is given is sin(t a) / (sin(t a) +
    sin((1-t) a)) for the angle a between the two rotations - constant angular
    speed, which a plain normalised blend does not have and a component-wise
    blend of 6D rows cannot have at all.
    """
    tail = first[:, -frames:]
    head = second[:, :frames]
    # trace(Ra^T Rb) = 1 + 2 cos(rotation), and a quaternion sits at half of it.
    cos = ((rot6d_to_rotation_matrix(tail) * rot6d_to_rotation_matrix(head)).sum(dim=(-1, -2)) - 1.0) / 2.0
    angle = torch.acos(cos.clamp(-1.0, 1.0)).mul(0.5).unsqueeze(-1)
    t = weight.view(1, frames, 1, 1)
    warped = torch.sin(t * angle) / (torch.sin(t * angle)
                                     + torch.sin((1 - t) * angle)).clamp_min(1e-8)
    ramp = motionops.blend_rot6d(tail, head, torch.where(angle < 1e-4, t, warped))
    return torch.cat([first[:, :-frames], ramp, second[:, frames:]], dim=1)
