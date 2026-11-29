"""Timeline cleanup nodes."""

import torch

from ..flowhmr_core import kinematics, metrics, motionops, seam

CATEGORY = "YSC/FlowHMR/Postprocess"


def _contact_keep(motion, body, protect_contact, threshold):
    """Per joint, per frame: 1 smooths normally, 0 holds the pose exactly.

    A frame level mask cannot work on a walk: one foot is down on almost every
    frame, so protecting whole frames protects the whole clip.  What has to stay
    still is the lower body of the planted side - its leg chain and the root that
    carries it - while the upper body and the swing leg are free to smooth.

    The predicted contact channels saturate (this clip averages 0.76, peaks above
    1), so a body model decides with the same geometric gates Motion Metrics
    reads; without one, a frame is held when any channel is above the threshold.
    """
    if not protect_contact:
        return None, "protection off, every frame is smoothed"
    contacts = motion.get("foot_contacts")
    if contacts is None:
        return None, "no foot_contacts on the motion, every frame is smoothed"
    shape = motion["rot6d"].shape[:3]
    keep = torch.ones(shape, dtype=torch.float32)
    if body is not None:
        body = body.to(motion["rot6d"].device)
        with torch.inference_mode():
            joints = body.joints(motion["rot6d"], motion["shapes"], motion.get("trans"))
            planted = metrics.contact_mask(joints, contacts, float(threshold))
        stance = planted.reshape(shape[0], shape[1], 2, 2).any(dim=-1).float()
        for foot, chain in enumerate(kinematics.LEGS):
            keep[..., list(chain)] *= (1.0 - stance[..., foot])[..., None]
        keep[..., 0] = 1.0 - stance.any(dim=-1).float()
        source = "geometric contact mask"
    else:
        held = contacts.amax(dim=-1) > float(threshold)
        keep[:] = (~held)[..., None].float()
        source = "contact channel (saturated clips hold everything: wire body)"
    if bool(keep.all()):
        return None, f"nothing below contact {float(threshold):g}, every frame is smoothed"
    held = (keep < 0.5).float().sum(dim=-1)
    average = float(held.mean())
    touched = int((held > 0).any(dim=0).sum())
    return keep, (f"held {average:.0f}/{shape[2]} joints on average, "
                  f"{touched}/{shape[1]} frames touched ({source})")


class FlowHMRMotionFilter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "sigma_seconds": ("FLOAT", {"default": 0.012, "min": 0.0, "max": 2.0, "step": 0.001,
                                             "tooltip": "Gaussian sigma in seconds. Upstream's own default is 0.12 frames (about 0.004 s at 30 fps), i.e. almost none; 0.012 s keeps a light touch. With protect_contact on, a longer sigma only smooths the swing phase."}),
            },
            "optional": {
                "finger_sigma_seconds": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.01,
                                                   "tooltip": "Smooth the 30 finger joints separately. -1 follows the body value, 0 disables finger smoothing."}),
                "protect_contact": ("BOOLEAN", {"default": True,
                                                "tooltip": "Hold the lower body of a planted foot - its leg chain and the root that carries it - exactly as it was, and smooth the rest. A frame level mask would hold every frame of a walk, since one foot is almost always down. Without this a sigma long enough to clean the shake blurs the plants into a slide."}),
                "contact_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                                "tooltip": "Contact probability above which a frame is held, taken from the strongest of the four foot channels."}),
                "body": ("FLOWHMR_BODY", {"tooltip": "Body model: with it the held frames come from the geometric contact mask (height, swing speed, sole spread) instead of the saturated raw channels."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "STRING")
    RETURN_NAMES = ("motion", "report")
    FUNCTION = "filter"
    CATEGORY = CATEGORY

    def filter(self, motion, sigma_seconds, finger_sigma_seconds=-1.0, protect_contact=True,
               contact_threshold=0.5, body=None):
        fps = float(motion.get("fps", 30.0))
        keep, note = _contact_keep(motion, body, protect_contact, contact_threshold)
        result = motionops.smooth_motion(motion, sigma_seconds * fps, finger_sigma_seconds * fps, keep)
        sigma_frames = sigma_seconds * fps
        fingers = sigma_frames if finger_sigma_seconds < 0 else finger_sigma_seconds * fps
        report = (f"filter | sigma {sigma_seconds:g} s ({sigma_frames:.2f} frames), "
                  f"fingers {fingers:.2f} frames | {note}")
        return (result, report)


class FlowHMRFloorAlign:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "body": ("FLOWHMR_BODY",),
                "target_height": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "samples": ("INT", {"default": 24, "min": 0, "max": 720, "step": 1,
                                    "tooltip": "Frames used to find the lowest point. 0 measures every frame, which costs one skinned pass per frame but leaves no unsampled frame below the floor. min and series always measure every frame."}),
            },
            "optional": {
                "mode": (list(motionops.FLOOR_MODES), {"default": "median",
                        "tooltip": "median: one constant from the lowest 5 cm of samples (upstream). min: one constant from the clip minimum, so nothing sinks. series: one shift per frame from the ground track Foot Contact IK wrote, so every frame lands on its own ground. Use series (or min) instead of hand-tuning target_height."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "FLOAT", "STRING")
    RETURN_NAMES = ("motion", "shift", "report")
    FUNCTION = "align"
    CATEGORY = CATEGORY

    def align(self, motion, body, target_height, samples=24, mode="median"):
        body = body.to(motion["rot6d"].device)
        frames = motion["rot6d"].shape[1]
        ground = motion.get(motionops.GROUND_KEY)
        note = ""
        if mode == "series" and ground is None:
            mode = "median"
            note = " | no ground track on the motion, fell back to median"
        # A constant answer only needs a sample; a per-frame or clip-minimum
        # answer has to see every frame, or an unsampled one stays underground.
        count = frames if (mode != "median" or samples <= 0) else min(frames, int(samples))
        picks = torch.arange(frames) if count >= frames else torch.linspace(0, frames - 1, count).round().long().unique()
        with torch.inference_mode():
            # The foot joints sit a few centimetres above the sole, so align on
            # skinned vertices.
            translation = motion.get("trans")
            if translation is not None and translation.shape[1] == 1:
                translation = translation.expand(-1, frames, -1)
            points = body.vertices(motion["rot6d"][:, picks], motion["shapes"],
                                   None if translation is None else translation[:, picks])
            result, info = motionops.align_floor(motion, points, target_height, mode, ground)
        if mode == "series":
            applied = f"{info['shift_min']:+.4f}..{info['shift_max']:+.4f} m (median {info['shift']:+.4f})"
        else:
            applied = f"{info['shift']:+.4f} m"
        report = (f"floor align | {frames} frames on {len(picks)} samples | mode {mode} | "
                  f"shift {applied} | target {float(target_height):+.4f} m")
        if ground is not None:
            report += f" | ground median {float(ground.median()):+.4f} m, span {float(ground.max() - ground.min()) * 1000.0:.2f} mm"
        return (result, float(info["shift"]), report + note)


class FlowHMRFootLock:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "body": ("FLOWHMR_BODY",),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.01,
                                        "tooltip": "Contact probability above which a frame counts as planted; FlowHMR contacts average about 0.76."}),
                "strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "How hard planted frames hold the root height. 1.0 freezes it completely."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION",)
    RETURN_NAMES = ("motion",)
    FUNCTION = "lock"
    CATEGORY = CATEGORY

    def lock(self, motion, body, threshold, strength):
        body = body.to(motion["rot6d"].device)
        with torch.inference_mode():
            joints = body.joints(motion["rot6d"], motion["shapes"], motion.get("trans"))
        return (motionops.foot_lock(motion, joints, threshold, strength),)


class FlowHMRFingerLimits:
    """Cap finger joint rotations at anatomical maxima."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION",)
    RETURN_NAMES = ("motion",)
    FUNCTION = "limit"
    CATEGORY = CATEGORY

    def limit(self, motion, strength):
        return (motionops.clamp_finger_limits(motion, strength),)


class FlowHMRMotionTransform:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01,
                                    "tooltip": "Root path only: the translation, the ground track and the world joints scale, the body keeps its size. Use scale_body for the body."}),
                "yaw_degrees": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
                "offset_x": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                "offset_y": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                "offset_z": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 100.0, "step": 0.01}),
            },
            "optional": {
                "scale_body": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.01,
                                         "tooltip": "Resize the body itself by solving a shape vector for the wanted height, so 0.91 is a 9% shorter person, not a 9% shorter path. Needs body; run Floor Align again afterwards, the feet moved."}),
                "body": ("FLOWHMR_BODY", {"tooltip": "Body model, needed by scale_body: its shape directions say how much height one beta buys."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "STRING")
    RETURN_NAMES = ("motion", "report")
    FUNCTION = "transform"
    CATEGORY = CATEGORY

    def transform(self, motion, scale, yaw_degrees, offset_x, offset_y, offset_z,
                  scale_body=1.0, body=None):
        resized = abs(float(scale_body) - 1.0) > 1e-6
        if resized and body is None:
            raise ValueError("scale_body resizes the body and needs the body model: "
                             "wire SMPL-H Body Loader into body")
        result = motionops.transform_motion(motion, scale, yaw_degrees, (offset_x, offset_y, offset_z))
        report = f"root path scale {float(scale):g}, yaw {float(yaw_degrees):g} deg"
        if resized:
            before = motionops.body_height(result, body)
            result = motionops.scale_body(result, body, scale_body)
            after = motionops.body_height(result, body)
            report += (f" | body {before:.3f} -> {after:.3f} m at scale_body {float(scale_body):g} "
                       f"(feet moved: re-run Floor Align)")
        return (result, report)


class FlowHMRMotionResample:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "frames": ("INT", {"default": 90, "min": 2, "max": 720, "step": 1}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION",)
    RETURN_NAMES = ("motion",)
    FUNCTION = "resample"
    CATEGORY = CATEGORY

    def resample(self, motion, frames):
        return (motionops.resample_motion(motion, frames),)


class FlowHMRMotionBlend:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion_a": ("FLOWHMR_MOTION",),
                "motion_b": ("FLOWHMR_MOTION",),
                "alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION",)
    RETURN_NAMES = ("motion",)
    FUNCTION = "blend"
    CATEGORY = CATEGORY

    def blend(self, motion_a, motion_b, alpha):
        frames = min(motion_a["rot6d"].shape[1], motion_b["rot6d"].shape[1])
        if frames != motion_a["rot6d"].shape[1]:
            motion_a = motionops.resample_motion(motion_a, frames)
        if frames != motion_b["rot6d"].shape[1]:
            motion_b = motionops.resample_motion(motion_b, frames)
        return (motionops.blend_motion(motion_a, motion_b, alpha),)


class FlowHMRMotionTrim:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "start": ("INT", {"default": 0, "min": 0, "max": 720, "step": 1}),
                "length": ("INT", {"default": 0, "min": 0, "max": 720, "step": 1}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION",)
    RETURN_NAMES = ("motion",)
    FUNCTION = "trim"
    CATEGORY = CATEGORY

    def trim(self, motion, start, length):
        total = motion["rot6d"].shape[1]
        end = total if length <= 0 else min(total, start + length)
        if start >= end:
            raise ValueError(f"empty trim range {start}..{end} of {total} frames")
        result = dict(motion)
        for key, value in motion.items():
            if torch.is_tensor(value) and value.dim() >= 2 and value.shape[1] == total:
                result[key] = value[:, start:end]
        return (result,)


class FlowHMRMotionConcat:
    """Join two decoded segments where they share frames.

    off is the straight join: blend_frames of crossfade, or nothing at all.
    auto reads the two inputs as adjacent segments of one shot - what
    flowhmr_core/segment.py plans - and hands the frames they share to
    flowhmr_core/seam.py, which pins the root paths onto each other and keeps
    the rotations on the shortest arc instead of butting the two together.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion_a": ("FLOWHMR_MOTION",),
                "motion_b": ("FLOWHMR_MOTION",),
            },
            "optional": {
                "blend_frames": ("INT", {"default": 0, "min": 0, "max": 60, "step": 1}),
                "align_root": ("BOOLEAN", {"default": False,
                                           "tooltip": "Align motion_b starting XZ translation to motion_a end so segments do not jump back to the origin."}),
                "segment_policy": (list(seam.POLICIES), {"default": "off",
                                                         "tooltip": "auto: the two inputs are adjacent segments of one shot and their last/first seam_blend frames are the same moment, so the seam pass crossfades them and pins the two root paths together. off: blend_frames of crossfade, or a straight join."}),
                "seam_blend": ("INT", {"default": 12, "min": 0, "max": 60, "step": 1,
                                       "tooltip": "Frames the two segments share, read only by segment_policy auto. 12 is the overlap Long Shot Segment plans; below 8 the velocity correction has little room to work."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION",)
    RETURN_NAMES = ("motion",)
    FUNCTION = "concat"
    CATEGORY = CATEGORY

    def concat(self, motion_a, motion_b, blend_frames=0, align_root=False,
               segment_policy="off", seam_blend=12):
        if motion_a["rot6d"].shape[0] != motion_b["rot6d"].shape[0]:
            raise ValueError("Both motions must have the same batch size")
        frames_a = motion_a["rot6d"].shape[1]
        frames_b = motion_b["rot6d"].shape[1]
        mode = "smooth" if segment_policy == "auto" else "crossfade"
        overlap = int(seam_blend) if mode == "smooth" else int(blend_frames)
        do_blend = overlap > 0 and frames_a > overlap and frames_b > overlap
        if mode == "smooth" and overlap > 0 and not do_blend:
            print(f"Motion Concat: a {overlap} frame seam needs both segments longer than it, "
                  f"got {frames_a} and {frames_b}: joined end to end")

        if align_root and "trans" in motion_a and "trans" in motion_b:
            motion_b = dict(motion_b)
            trans_a = motion_a["trans"]
            trans_b = motion_b["trans"].clone()
            ref_idx = frames_a - overlap if do_blend else frames_a - 1
            offset_xz = trans_a[:, ref_idx:ref_idx + 1, [0, 2]] - trans_b[:, 0:1, [0, 2]]
            trans_b[..., [0, 2]] = trans_b[..., [0, 2]] + offset_xz.to(trans_b.dtype)
            motion_b["trans"] = trans_b

        result = {}
        for key, value in motion_a.items():
            other = motion_b.get(key)
            if not torch.is_tensor(value) or other is None or value.dim() < 2:
                result[key] = value
                continue
            if value.shape[1] == 1:
                result[key] = value
                continue
            if key in ("rot6d", "root_rot6d", "body_rot6d"):
                continue
            result[key] = _join(value, other, overlap if do_blend else 0, mode,
                                "root" if key == "trans" else "value")

        rot_a, rot_b = motion_a["rot6d"], motion_b["rot6d"]
        if do_blend and mode == "smooth":
            rot6d = seam.blend_channel(rot_a, rot_b, overlap, "rotation")
        elif do_blend:
            weight = torch.linspace(0, 1, overlap + 2, device=rot_a.device, dtype=torch.float32)[1:-1]
            weight = weight.view(1, overlap, 1, 1)
            ramp = motionops.blend_rot6d(rot_a[:, -overlap:], rot_b[:, :overlap], weight)
            rot6d = torch.cat([rot_a[:, :-overlap], ramp, rot_b[:, overlap:]], dim=1)
        else:
            rot6d = torch.cat([rot_a, rot_b], dim=1)
        result["rot6d"] = rot6d
        result["root_rot6d"] = rot6d[:, :, 0]
        result["body_rot6d"] = rot6d[:, :, 1:]
        for key in motionops.DERIVED_KEYS:
            result.pop(key, None)
        result["fps"] = motion_a.get("fps", 30.0)
        # The (B, T) ground track is walked only through motion_a's keys, so it
        # arrives at motion_a's length or not at all.  The dict looks the same
        # either way, and a later floor_mode 'motion' reads it, so say it out loud.
        track = result.get(motionops.GROUND_KEY)
        lost = None
        if track is None and motionops.GROUND_KEY in motion_b:
            lost = "motion_b's ground track was dropped"
        elif track is not None and track.shape[1] != rot6d.shape[1]:
            lost = "motion_a's ground track kept its own frame count"
        if lost:
            print(f"Motion Concat: {lost}: a later floor_mode 'motion' needs Motion Foot Contact IK "
                  "on the concatenated clip")
        if do_blend and mode == "smooth" and "trans" in motion_a and "trans" in motion_b:
            apart = (motion_a["trans"][:, -overlap:] - motion_b["trans"][:, :overlap]).norm(dim=-1)
            print(f"Motion Concat: seamed {overlap} frames, {frames_a} + {frames_b} -> {rot6d.shape[1]}, "
                  f"root paths {float(apart.max()) * 100.0:.1f} cm apart before the correction")
        return (result,)


def _join(first, second, blend_frames, mode="crossfade", kind="value"):
    """S1 seam: one channel where two segments meet.

    Concatenation and crossfade are what W0 froze and what segment_policy off
    still runs, statement for statement.  With segment_policy auto the overlap
    frames go to flowhmr_core/seam.py, which may rewrite them but may not add or
    remove a key: Motion Concat keeps owning which keys are joined and which are
    rebuilt from rot6d.  kind is only read by the seam ("root" for the
    translation, whose velocity has to survive the join).
    """
    if blend_frames <= 0:
        return torch.cat([first, second], dim=1)
    if mode == "smooth":
        return seam.blend_channel(first, second, blend_frames, kind)
    return _crossfade(first, second, blend_frames)


def _crossfade(first, second, frames):
    weight = torch.linspace(0, 1, frames + 2, device=first.device, dtype=first.dtype)[1:-1]
    weight = weight.view(1, frames, *([1] * (first.dim() - 2)))
    ramp = first[:, -frames:] * (1 - weight) + second[:, :frames] * weight
    return torch.cat([first[:, :-frames], ramp, second[:, frames:]], dim=1)