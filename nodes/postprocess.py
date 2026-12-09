"""Timeline cleanup nodes."""

import os

import torch

from comfy_api.latest import io

from ..flowhmr_core import contact, geocalib_adapter, kinematics, motionops, paths as core_paths, seam, sole, sources
from ..flowhmr_core.contact_adv import MODES, apply_contact_adv, format_report
from . import _cache, _support

CATEGORY = "YSC/FlowHMR/Postprocess"

Motion = io.Custom("FLOWHMR_MOTION")
Body = io.Custom("FLOWHMR_BODY")

# Motion Concat's sockets: a take chain is motion_a..motion_h, and the `segments`
# widget says how many of them one call joins.
TAKE_INPUTS = ("motion_a", "motion_b", "motion_c", "motion_d", "motion_e", "motion_f",
               "motion_g", "motion_h")

# What a cut clip carries about its own cuts.  A pass that keeps the frame axis
# (filter, floor align, transform, blend) lets them ride along; the ones that
# rewrite it - Resample and Trim - drop them, because a span map of the old axis
# describes frames that no longer exist.
SEGMENT_KEYS = ("take_id", "segment_index", "segment_bounds")


def _segment_bounds(motion):
    """The [start, stop) spans of a motion's segments, in the shot's frame axis.

    A motion nobody has cut is one segment.  A motion that came out of Motion
    Concat carries the spans it recorded, and those are the same (start, stop)
    integers flowhmr_core/segment.py plans slices with: plan hands out
    (0, 240), (228, 468), ... and, once the shared frames are counted once, they
    are still those numbers in the joined clip.  A take that has not been joined
    yet carries the one span it was cut from, which starts where it was cut, so
    what a motion covers is its first span's start to its last span's stop and
    that stretch is exactly as long as the frames it holds.
    """
    frames = int(motion["rot6d"].shape[1])
    recorded = motion.get("segment_bounds")
    if not recorded:
        return [[0, frames]]
    spans = [[int(start), int(stop)] for start, stop in recorded]
    if spans[0][0] < 0 or spans[-1][1] - spans[0][0] != frames \
            or any(stop <= start for start, stop in spans):
        raise ValueError(f"segment_bounds {spans[0][0]}..{spans[-1][1]} does not fit {frames} frames: "
                         "the clip was retimed or trimmed after it was cut")
    return spans


def _covered_span(motion):
    """The stretch of the shot a motion covers, (start, stop), or None when it says nothing."""
    if not motion.get("segment_bounds"):
        return None
    spans = _segment_bounds(motion)
    return spans[0][0], spans[-1][1]


def _feather_keep(held, fade_frames):
    """(B, T) protect weight: 0 on a held frame, ramping to 1 over the fade.

    `held` is True where the foot is down.  Switching the filter on in one frame
    is a jolt of its own, so the frames after a plant hand the joint over through
    a smoothstep instead: distance 1 is the first free frame, and the weight
    reaches 1 once the fade is spent.
    """
    held = held.bool()
    keep = torch.ones(held.shape, dtype=torch.float32, device=held.device)
    frames = held.shape[1]
    index = torch.arange(frames, device=held.device)
    for item in range(held.shape[0]):
        planted = torch.nonzero(held[item], as_tuple=False).flatten()
        if planted.numel() == 0:
            continue
        distance = (index[:, None] - planted[None, :]).abs().amin(dim=1)
        phase = (distance.to(torch.float32) / (int(fade_frames) + 1.0)).clamp(0.0, 1.0)
        keep[item] = phase * phase * (3.0 - 2.0 * phase)
    return keep.masked_fill(held, 0.0)


def _contact_keep(motion, body, protect_contact, threshold):
    """Per joint, per frame: 1 smooths normally, 0 holds the pose exactly.

    A frame level mask cannot work on a walk: one foot is down on almost every
    frame, so protecting whole frames protects the whole clip.  What has to stay
    still is the lower body of the planted side - its leg chain and the root that
    carries it - while the upper body and the swing leg are free to smooth.  Each
    plant is handed over through a feather rather than switched off in one frame,
    so the hold itself does not put a step into the clip.

    The predicted contact channels saturate (this clip averages 0.76, peaks above
    1), so a body model decides on the contact geometry and prunes the segments
    the channels cannot back up; without one, a frame is held when any channel is
    above the threshold.
    """
    if not protect_contact:
        return None, "protection off, every frame is smoothed"
    contacts = motion.get("foot_contacts")
    if contacts is None:
        return None, "no foot_contacts on the motion, every frame is smoothed"
    shape = motion["rot6d"].shape[:3]
    fps = float(motion.get("fps", 30.0))
    fade_frames = max(1, round(0.10 * fps))
    keep = torch.ones(shape, dtype=torch.float32, device=motion["rot6d"].device)
    if body is not None:
        body = body.to(motion["rot6d"].device)
        with torch.inference_mode():
            joints = body.joints(motion["rot6d"], motion["shapes"], motion.get("trans"))
            floor = contact.floor_series(joints, None, fps)
            prob, planted = contact.contact_probability(joints, contacts, fps, floor)
            planted = contact.prune_segments(planted, prob, float(threshold))
        stance = planted.reshape(shape[0], shape[1], 2, 2).any(dim=-1)
        for foot, chain in enumerate(kinematics.LEGS):
            keep[..., list(chain)] = _feather_keep(stance[..., foot], fade_frames)[..., None]
        keep[..., 0] = _feather_keep(stance.any(dim=-1), fade_frames)
        source = "feathered contact mask"
    else:
        held = contacts.to(motion["rot6d"].device).amax(dim=-1) > float(threshold)
        keep[:] = _feather_keep(held, fade_frames)[..., None]
        source = "contact channels (saturated clips hold everything: wire body)"
    if bool(keep.all()):
        return None, f"nothing below contact {float(threshold):g}, every frame is smoothed"
    held = (keep < 0.5).float().sum(dim=-1)
    average = float(held.mean())
    touched = int((held > 0).any(dim=0).sum())
    return keep, (f"held {average:.0f}/{shape[2]} joints on average, "
                  f"{touched}/{shape[1]} frames touched ({source})")


class FlowHMRPostprocess(io.ComfyNode):
    """The whole cleanup chain, in the order that makes it hold.

    Filter first, with nothing protected: the plants are solved again right after
    it, so holding them here would only carry the shake into the IK's targets.
    Foot Contact IK then writes the ground track that Sole Level levels against and
    Floor Align lands on y=0; fingers go anywhere before the floor, since they
    never touch the root.  Every stage is the call its own node makes, and those
    nodes stay for a clip that needs one pass on its own.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRPostprocess",
            display_name="Motion Postprocess Pipeline",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion", tooltip="Decoded motion from FlowHMR Decode Latent (or Load Motion NPZ); every pass in the chain reads its rot6d, shapes and trans."),
                Body.Input("body", tooltip="SMPL-H body of that motion: the IK, the sole probes and the floor all measure against it."),
                io.Float.Input("filter_sigma_seconds", default=0.12, min=0.0, max=2.0, step=0.01,
                               optional=True,
                               tooltip="Gaussian sigma in seconds for the clip, fingers included. 0 skips the filter pass."),
                io.Boolean.Input("contact_ik", default=True, optional=True,
                                 tooltip="Plan the plants, deskate the root, solve the legs. Off leaves the root track as decoded."),
                io.Combo.Input("contact_adv", options=list(MODES), default="off", optional=True,
                               tooltip="The second half of the IK pass, one level at a time. off is the pass on its own, bit for bit."),
                io.Boolean.Input("sole_level", default=True, optional=True,
                                 tooltip="Turn the planted soles onto the ground plane the IK wrote."),
                io.Boolean.Input("finger_limits", default=True, optional=True,
                                 tooltip="Cap finger joints at their anatomical maxima, for the single-frame flips the decoder emits."),
                io.Combo.Input("floor_mode", options=["series", "min", "median", "off"], default="series",
                               optional=True,
                               tooltip="series lands every frame on the IK's own ground track; min and median shift the clip by one constant; off skips the floor pass."),
                io.Float.Input("target_height", default=0.0, min=-10.0, max=10.0, step=0.01, optional=True,
                               tooltip="Where the floor should land, in metres."),
                io.Custom("FLOWHMR_CAMERA").Input("camera", optional=True,
                                                  tooltip="Optional camera carrying GeoCalib gravity_R: a tilted shot is levelled before the floor."),
                io.Custom("FLOWHMR_VISIBILITY").Input("visibility", optional=True,
                                                      tooltip="Part visibility. A foot below the in-frame gate is not planted; unwired, the motion's own visibility key is read."),
            ],
            outputs=[
                Motion.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, filter_sigma_seconds=0.12, contact_ik=True, contact_adv="off",
                sole_level=True, finger_limits=True, floor_mode="series", target_height=0.0,
                camera=None, visibility=None) -> io.NodeOutput:
        lines = []
        if filter_sigma_seconds > 0:
            motion, line = FlowHMRMotionFilter.execute(
                motion, filter_sigma_seconds, finger_sigma_seconds=-1.0, protect_contact=False,
                body=body).args
            lines.append(line)
        if contact_ik:
            motion, values = apply_contact_adv(motion, body, contact_adv, visibility=visibility)
            lines.append(format_report(values))
        if sole_level:
            motion, values = sole.level_soles(motion, body, visibility=visibility)
            lines.append("sole level | " + sole.report(values))
        if finger_limits:
            motion = motionops.clamp_finger_limits(motion, 1.0)
            lines.append("finger limits | strength 1")
        if floor_mode != "off":
            # The chain samples the floor the way its own node does by default.
            motion, _, line = FlowHMRFloorAlign.execute(
                motion, body, target_height, samples=24, mode=floor_mode, camera=camera).args
            lines.append(line)
        if not lines:
            lines.append("every pass is off, the motion is returned untouched")
        return io.NodeOutput(motion, "\n".join(lines))


class FlowHMRMotionFilter(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionFilter",
            display_name="Motion Filter",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                io.Float.Input("sigma_seconds", default=0.012, min=0.0, max=2.0, step=0.001,
                               tooltip="Gaussian sigma in seconds. Upstream's own default is 0.12 frames (about 0.004 s at 30 fps), i.e. almost none; 0.012 s keeps a light touch. With protect_contact on, a longer sigma only smooths the swing phase."),
                io.Float.Input("finger_sigma_seconds", default=-1.0, min=-1.0, max=2.0, step=0.01, optional=True,
                               tooltip="Smooth the 30 finger joints separately. -1 follows the body value, 0 disables finger smoothing."),
                io.Boolean.Input("protect_contact", default=True, optional=True,
                                 tooltip="Hold the lower body of a planted foot - its leg chain and the root that carries it - exactly as it was, and smooth the rest. A frame level mask would hold every frame of a walk, since one foot is almost always down. Without this a sigma long enough to clean the shake blurs the plants into a slide."),
                io.Float.Input("contact_threshold", default=0.5, min=0.0, max=1.0, step=0.01, optional=True,
                               tooltip="Contact probability above which a frame is held, taken from the strongest of the four foot channels."),
                Body.Input("body", optional=True,
                           tooltip="Body model: with it the held frames come from the geometric contact mask (height, swing speed, sole spread) instead of the saturated raw channels."),
            ],
            outputs=[
                Motion.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, sigma_seconds, finger_sigma_seconds=-1.0, protect_contact=True,
                contact_threshold=0.5, body=None) -> io.NodeOutput:
        fps = float(motion.get("fps", 30.0))
        keep, note = _contact_keep(motion, body, protect_contact, contact_threshold)
        result = motionops.smooth_motion(motion, sigma_seconds * fps, finger_sigma_seconds * fps, keep)
        sigma_frames = sigma_seconds * fps
        fingers = sigma_frames if finger_sigma_seconds < 0 else finger_sigma_seconds * fps
        report = (f"filter | sigma {sigma_seconds:g} s ({sigma_frames:.2f} frames), "
                  f"fingers {fingers:.2f} frames | {note}")
        return io.NodeOutput(result, report)


class FlowHMRFloorAlign(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRFloorAlign",
            display_name="Motion Floor Align",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                Body.Input("body"),
                io.Float.Input("target_height", default=0.0, min=-10.0, max=10.0, step=0.01),
                io.Int.Input("samples", default=24, min=0, max=720, step=1,
                             tooltip="Frames used to find the lowest point. 0 measures every frame, which costs one skinned pass per frame but leaves no unsampled frame below the floor. min and series always measure every frame."),
                io.Combo.Input("mode", options=list(motionops.FLOOR_MODES), default="median", optional=True,
                               tooltip="median: one constant from the lowest 5 cm of samples (upstream). min: one constant from the clip minimum, so nothing sinks. series: one shift per frame from the ground track Foot Contact IK wrote, so every frame lands on its own ground. Use series (or min) instead of hand-tuning target_height."),
                io.Custom("FLOWHMR_CAMERA").Input("camera", optional=True,
                                                  tooltip="Optional camera carrying GeoCalib gravity_R; levels tilted/pitched shots to Y-up before aligning the floor."),
            ],
            outputs=[
                Motion.Output("motion"),
                io.Float.Output("shift"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, body, target_height, samples=24, mode="median", camera=None) -> io.NodeOutput:
        body = body.to(motion["rot6d"].device)
        gravity_note = ""
        if camera is not None and camera.get("gravity_R") is not None:
            motion = geocalib_adapter.align_motion_gravity(motion, camera["gravity_R"])
            gravity_note = " | gravity leveled"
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
            if mode == "series":
                # The ground track already has one value per frame, and series
                # reads nothing else: skinning the mesh only to discard it is the
                # whole cost of this pass.
                result, info = motionops.align_floor(motion, None, target_height, mode, ground)
            else:
                # The foot joints sit a few centimetres above the sole, so align
                # on skinned vertices.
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
        return io.NodeOutput(result, float(info["shift"]), report + gravity_note + note)


class FlowHMRGravityAlign(io.ComfyNode):
    """Level a tilted or pitched FlowHMR motion to true gravity Y-up via GeoCalib."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRGravityAlign",
            display_name="Motion Gravity Align",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                io.Custom("FLOWHMR_CAMERA").Input("camera", optional=True,
                                                  tooltip="Camera carrying gravity_R from VGGT Camera Estimate (with gravity_align enabled)."),
                io.Image.Input("image", optional=True,
                               tooltip="Source frames used to estimate gravity with GeoCalib when camera has no gravity_R."),
                io.String.Input("geocalib_source", default="", multiline=False, optional=True,
                                tooltip="Directory containing the geocalib package; empty uses bundled third_party/geocalib_inference."),
                io.Combo.Input("checkpoint",
                               options=_support.model_choices(core_paths.FOLDER_PERCEPTION, core_paths.GEOCALIB_CKPT),
                               optional=True),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto", optional=True),
                io.Boolean.Input("offload_after", default=False, optional=True),
            ],
            outputs=[
                Motion.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, camera=None, image=None, geocalib_source="", checkpoint="",
                device="auto", offload_after=False) -> io.NodeOutput:
        if camera is not None and camera.get("gravity_R") is not None:
            aligned = geocalib_adapter.align_motion_gravity(motion, camera["gravity_R"])
            report = (f"gravity align | from camera | roll {float(camera.get('roll_deg', 0.0)):+.2f} deg, "
                      f"pitch {float(camera.get('pitch_deg', 0.0)):+.2f} deg")
            return io.NodeOutput(aligned, report)
        if image is None:
            raise ValueError("Motion Gravity Align requires either a camera with gravity_R or an image clip")
        geo_source, _ = sources.require("geocalib", geocalib_source)
        target = _support.torch_device(device)
        ckpt = _support.resolve_model_file(core_paths.FOLDER_PERCEPTION, checkpoint, core_paths.GEOCALIB_CKPT)
        ckpt = _support.require(ckpt, f"GeoCalib checkpoint not found under models/{core_paths.FOLDER_PERCEPTION}")
        key = ("geocalib", geo_source, os.path.abspath(ckpt), str(target))
        model = _cache.get(key) or _cache.put(
            key, geocalib_adapter.load_geocalib(geo_source, ckpt, device=target))
        model.activate(target)
        try:
            gravity = geocalib_adapter.estimate_gravity(model, _support.frames_view(image))
        finally:
            if offload_after:
                model.cpu()
                _support.free_memory()
        aligned = geocalib_adapter.align_motion_gravity(motion, gravity["R_align"])
        report = (f"gravity align | geocalib ({gravity['samples']} frames) | "
                  f"roll {gravity['roll_deg']:+.2f} deg, pitch {gravity['pitch_deg']:+.2f} deg")
        return io.NodeOutput(aligned, report)


class FlowHMRFingerLimits(io.ComfyNode):
    """Cap finger joint rotations at anatomical maxima."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRFingerLimits",
            display_name="Motion Finger Limits",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.05),
            ],
            outputs=[
                Motion.Output("motion"),
            ],
        )

    @classmethod
    def execute(cls, motion, strength) -> io.NodeOutput:
        return io.NodeOutput(motionops.clamp_finger_limits(motion, strength))


class FlowHMRMotionTransform(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionTransform",
            display_name="Motion Transform",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                io.Float.Input("scale", default=1.0, min=0.01, max=10.0, step=0.01,
                               tooltip="Root path only: the translation, the ground track and the world joints scale, the body keeps its size. Use scale_body for the body."),
                io.Float.Input("yaw_degrees", default=0.0, min=-360.0, max=360.0, step=1.0),
                io.Float.Input("offset_x", default=0.0, min=-100.0, max=100.0, step=0.01),
                io.Float.Input("offset_y", default=0.0, min=-100.0, max=100.0, step=0.01),
                io.Float.Input("offset_z", default=0.0, min=-100.0, max=100.0, step=0.01),
                io.Float.Input("scale_body", default=1.0, min=0.5, max=1.5, step=0.01, optional=True,
                               tooltip="Resize the body itself by solving a shape vector for the wanted height, so 0.91 is a 9% shorter person, not a 9% shorter path. Needs body; run Floor Align again afterwards, the feet moved."),
                Body.Input("body", optional=True,
                           tooltip="Body model, needed by scale_body: its shape directions say how much height one beta buys."),
                io.Boolean.Input("scale_translation", default=False, optional=True,
                                 tooltip="Also scale the root translation and ground track by scale_body so stride stays proportional to leg length."),
            ],
            outputs=[
                Motion.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, scale, yaw_degrees, offset_x, offset_y, offset_z,
                scale_body=1.0, body=None, scale_translation=False) -> io.NodeOutput:
        resized = abs(float(scale_body) - 1.0) > 1e-6
        if resized and body is None:
            raise ValueError("scale_body resizes the body and needs the body model: "
                             "wire SMPL-H Body Loader into body")
        result = motionops.transform_motion(motion, scale, yaw_degrees, (offset_x, offset_y, offset_z))
        report = f"root path scale {float(scale):g}, yaw {float(yaw_degrees):g} deg"
        if resized:
            before = motionops.body_height(result, body)
            result = motionops.scale_body(result, body, scale_body, scale_translation=bool(scale_translation))
            after = motionops.body_height(result, body)
            report += (f" | body {before:.3f} -> {after:.3f} m at scale_body {float(scale_body):g} "
                       f"(feet moved: re-run Floor Align)")
        return io.NodeOutput(result, report)


class FlowHMRMotionResample(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionResample",
            display_name="Motion Resample",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                io.Int.Input("frames", default=90, min=2, max=720, step=1),
                io.Float.Input("fps", default=0.0, min=0.0, max=240.0, step=0.01, optional=True,
                               tooltip="Rate the new frames sit at. 0 keeps the clip's duration: 90 frames at 30 fps resampled to 180 comes out at 60 fps and still lasts 3 s. Above 0 retimes it instead, which is what a deliberately slow or fast take wants."),
            ],
            outputs=[
                Motion.Output("motion"),
            ],
        )

    @classmethod
    def execute(cls, motion, frames, fps=0.0) -> io.NodeOutput:
        source = int(motion["rot6d"].shape[1])
        target = max(int(frames), 1)
        rate = float(fps)
        if rate <= 0.0:
            # The count moved, so the rate that keeps the duration has to move
            # with it; keeping the old rate on a longer clip silently stretches
            # it, which is the one thing a resample must not do quietly.
            rate = float(motion.get("fps", 30.0)) * target / source
        result = motionops.resample_motion(motion, target, rate)
        if target != source:
            for key in SEGMENT_KEYS:
                result.pop(key, None)
        return io.NodeOutput(result)


class FlowHMRMotionBlend(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionBlend",
            display_name="Motion Blend",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion_a"),
                Motion.Input("motion_b"),
                io.Float.Input("alpha", default=0.5, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[
                Motion.Output("motion"),
            ],
        )

    @classmethod
    def execute(cls, motion_a, motion_b, alpha) -> io.NodeOutput:
        frames = min(motion_a["rot6d"].shape[1], motion_b["rot6d"].shape[1])
        if frames != motion_a["rot6d"].shape[1]:
            motion_a = motionops.resample_motion(motion_a, frames)
        if frames != motion_b["rot6d"].shape[1]:
            motion_b = motionops.resample_motion(motion_b, frames)
        return io.NodeOutput(motionops.blend_motion(motion_a, motion_b, alpha))


class FlowHMRMotionTrim(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionTrim",
            display_name="Motion Trim",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                io.Int.Input("start", default=0, min=0, max=720, step=1),
                io.Int.Input("length", default=0, min=0, max=720, step=1),
            ],
            outputs=[
                Motion.Output("motion"),
            ],
        )

    @classmethod
    def execute(cls, motion, start, length) -> io.NodeOutput:
        total = motion["rot6d"].shape[1]
        end = total if length <= 0 else min(total, start + length)
        if start >= end:
            raise ValueError(f"empty trim range {start}..{end} of {total} frames")
        result = dict(motion)
        for key, value in motion.items():
            if torch.is_tensor(value) and value.dim() >= 2 and value.shape[1] == total:
                result[key] = value[:, start:end]
        if start or end != total:
            # A window that cuts the clip moves every span of it; the map is of
            # the old axis, so saying nothing is the only honest answer left.
            for key in SEGMENT_KEYS:
                result.pop(key, None)
            # Which stretch of the shot this piece is.  Motion Concat reads it to
            # know how many frames two takes really share, and a trim of a trim
            # adds its window to the one the input already carried.
            origin = int(motion.get("source_span", (0, total))[0])
            result["source_span"] = (origin + int(start), origin + int(end))
        return io.NodeOutput(result)


class FlowHMRMotionConcat(io.ComfyNode):
    """Join two or more takes where they share frames.

    off is the straight join: blend_frames of crossfade, or nothing at all.
    auto reads the inputs as adjacent segments of one shot - what
    flowhmr_core/segment.py plans - and hands the frames they share to
    flowhmr_core/seam.py, which pins the root paths onto each other and keeps
    the rotations on the shortest arc instead of butting the two together.

    A take chain is one dimension here, not a two-at-a-time special case:
    `segments` joins motion_a..motion_h in one call, and the result records the
    span of every take it joined in segment_bounds.  An input that already
    carries spans - the output of an earlier Concat - is appended after them, so
    two chained calls and one three input call land on the same timeline.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        # Takes 3..8, joined only when `segments` reaches them; derived from
        # TAKE_INPUTS so the socket list and the chain stay one statement.
        takes = [Motion.Input(name, optional=True,
                              tooltip=f"Take {index}, joined only when segments reaches it.")
                 for index, name in enumerate(TAKE_INPUTS[2:], start=3)]
        return io.Schema(
            node_id="FlowHMRMotionConcat",
            display_name="Motion Concat",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion_a"),
                Motion.Input("motion_b"),
                io.Int.Input("blend_frames", default=0, min=0, max=60, step=1, optional=True),
                io.Boolean.Input("align_root", default=False, optional=True,
                                 tooltip="Align motion_b starting XZ translation to motion_a end so segments do not jump back to the origin."),
                io.Combo.Input("segment_policy", options=list(seam.POLICIES), default="off", optional=True,
                               tooltip="auto: the two inputs are adjacent segments of one shot and their last/first seam_blend frames are the same moment, so the seam pass crossfades them and pins the two root paths together. off: blend_frames of crossfade, or a straight join."),
                io.Int.Input("seam_blend", default=12, min=0, max=60, step=1, optional=True,
                             tooltip="Frames the two segments share, read only by segment_policy auto. 12 is the overlap Long Shot Segment plans; below 8 the velocity correction has little room to work."),
                io.Int.Input("segments", default=2, min=2, max=len(TAKE_INPUTS), step=1, optional=True,
                             tooltip="How many takes this call joins: motion_c..motion_h are read only up to this count. Three takes in one call and two chained calls record the same spans."),
                io.Int.Input("take_id", default=-1, min=-1, max=63, step=1, optional=True,
                             tooltip="Take number stamped on the result, the N of an export named __takeN__. -1 keeps the number the first input carries, which is 0 for a freshly decoded take."),
            ] + takes,
            outputs=[
                Motion.Output("motion"),
            ],
        )

    @classmethod
    def execute(cls, motion_a, motion_b, blend_frames=0, align_root=False,
                segment_policy="off", seam_blend=12, segments=2, take_id=-1,
                motion_c=None, motion_d=None, motion_e=None, motion_f=None,
                motion_g=None, motion_h=None) -> io.NodeOutput:
        chain = [motion_a, motion_b, motion_c, motion_d, motion_e, motion_f, motion_g, motion_h]
        count = min(max(int(segments), 2), len(TAKE_INPUTS))
        missing = [name for name, motion in zip(TAKE_INPUTS[:count], chain) if motion is None]
        if missing:
            raise ValueError(f"segments={count} joins {', '.join(TAKE_INPUTS[:count])}, "
                             f"but {', '.join(missing)} is not wired")
        # The first take is the timeline everything else is placed against, so
        # its own spans are already absolute.
        result = chain[0]
        spans = _segment_bounds(result)
        origin = spans[0][0]
        for index in range(1, count):
            following = chain[index]
            before = int(result["rot6d"].shape[1])
            result, shared = _join_pair(result, following, blend_frames, align_root,
                                        segment_policy, seam_blend, TAKE_INPUTS[index])
            # The seam holds the frames both takes already share, so the next
            # take starts that many frames before the one it follows ended.  A
            # span map built this way is segment.plan's own intervals, and a take
            # that already carries its own span only needs the two axes put one
            # on the other.
            following_spans = _segment_bounds(following)
            shift = origin + before - shared - following_spans[0][0]
            spans += [[shift + start, shift + stop] for start, stop in following_spans]
        result["segment_bounds"] = spans
        result["segment_index"] = len(spans) - 1
        result["take_id"] = int(take_id) if int(take_id) >= 0 else int(motion_a.get("take_id", 0))
        return io.NodeOutput(result)


def _join_pair(motion_a, motion_b, blend_frames, align_root, segment_policy, seam_blend, second_name):
    """One seam of Motion Concat: the W0 statements, plus how many frames it shared.

    Split out of concat() so a three take chain runs the same join twice instead
    of a second, parallel implementation; `second_name` only labels the console
    lines, which still say motion_b when motion_b is what was joined.
    """
    if motion_a["rot6d"].shape[0] != motion_b["rot6d"].shape[0]:
        raise ValueError("Both motions must have the same batch size")
    frames_a = motion_a["rot6d"].shape[1]
    frames_b = motion_b["rot6d"].shape[1]
    mode = "smooth" if segment_policy == "auto" else "crossfade"
    overlap = int(seam_blend) if mode == "smooth" else int(blend_frames)
    if mode == "smooth" and overlap > 0:
        shared = _shared_frames(motion_a, motion_b, overlap)
        if shared is not None and shared < overlap:
            # Two slices of one shot say where they were cut, so how much they have
            # in common is a number to read rather than a widget to trust.  A seam
            # longer than that crossfades frames that are not the same moment: the
            # clip comes out short by the difference, and only the jolt says so.
            print(f"Motion Concat: the two takes share {shared} frames, not {overlap}: "
                  + ("joining them end to end" if not shared else f"seaming {shared}"))
            overlap = shared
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

    if do_blend and mode == "smooth":
        motion_b = seam.align_heading(motion_a, motion_b, overlap)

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
    # The spans were written by whichever Concat ran last; concat() stamps the
    # ones that describe this join, so a stale copy must not survive the fold.
    for key in SEGMENT_KEYS:
        result.pop(key, None)
    used = overlap if do_blend else 0
    span_a, span_b = _declared_span(motion_a), _declared_span(motion_b)
    if span_a is not None and span_b is not None and span_a[1] - span_b[0] == used:
        # Keep the joined stretch so a third take or chained Concat reads the
        # accumulated end frame instead of motion_a's stale source_span.
        result["source_span"] = (span_a[0], span_b[1])
    else:
        result.pop("source_span", None)
    result["fps"] = motion_a.get("fps", 30.0)
    # The (B, T) ground track is walked only through motion_a's keys, so it
    # arrives at motion_a's length or not at all.  The dict looks the same
    # either way, and a later floor_mode 'motion' reads it, so say it out loud.
    track = result.get(motionops.GROUND_KEY)
    lost = None
    if track is None and motionops.GROUND_KEY in motion_b:
        lost = f"{second_name}'s ground track was dropped"
    elif track is not None and track.shape[1] != rot6d.shape[1]:
        lost = "motion_a's ground track kept its own frame count"
    if lost:
        print(f"Motion Concat: {lost}: a later floor_mode 'motion' needs Motion Foot Contact IK "
              "on the concatenated clip")
    if do_blend and mode == "smooth" and "trans" in motion_a and "trans" in motion_b:
        apart = (motion_a["trans"][:, -overlap:] - motion_b["trans"][:, :overlap]).norm(dim=-1)
        print(f"Motion Concat: seamed {overlap} frames, {frames_a} + {frames_b} -> {rot6d.shape[1]}, "
              f"root paths {float(apart.max()) * 100.0:.1f} cm apart before the correction")
    return result, overlap if do_blend else 0


def _shared_frames(first, second, requested):
    """The frames two takes really share, from where they were cut, or None.

    A take Motion Trim cut, and a clip Motion Concat already joined, carry the
    stretch of the shot they cover.  Two of them say how much they have in common:
    the first one's stop against the second one's start.

    The answer is only taken inside the band the caller asked for, 0 to
    'requested' frames.  Beyond it the two windows describe unrelated stretches --
    trims of two different takes, or of a shot that was never one -- and what they
    say about each other means nothing, so the number asked for stands.
    """
    spans = _declared_span(first), _declared_span(second)
    if None in spans:
        return None
    shared = spans[0][1] - spans[1][0]
    if not 0 <= shared <= requested:
        return None
    return int(shared)


def _declared_span(motion):
    """Where a motion sits in the shot: the trim that cut it, or its own span map."""
    stamp = motion.get("source_span")
    if stamp is not None:
        return int(stamp[0]), int(stamp[1])
    return _covered_span(motion)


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
