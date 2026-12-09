"""Motion nodes: conditioning in, SMPL-H motion out."""

import torch

from comfy_api.latest import io

from ..flowhmr_core import motionops, paths as core_paths, sources, torso, truncation, vram
from ..flowhmr_core.worker import enabled as worker_enabled, offload as worker_offload
from ..flowhmr_core.motion_pipeline import FPS_MODES, SOLVERS, frame_budget
from ..flowhmr_core.hamer_adapter import load_hamer, merge_fingers, refine_hands
from ..flowhmr_core.smpl import JOINT_NAMES
from . import _cache, _support

CATEGORY = "YSC/FlowHMR/Motion"

MODEL = io.Custom("FLOWHMR_MODEL")
FEATURE = io.Custom("FLOWHMR_FEATURE")
LATENT = io.Custom("FLOWHMR_LATENT")
BODY = io.Custom("FLOWHMR_BODY")
MOTION = io.Custom("FLOWHMR_MOTION")
TENSOR = io.Custom("TENSOR")
VISIBILITY = io.Custom("FLOWHMR_VISIBILITY")
SUBJECT_PROFILE = io.Custom("FLOWHMR_SUBJECT_PROFILE")


class FlowHMRMotionSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionSampler",
            display_name="FlowHMR Motion Sampler",
            category=CATEGORY,
            inputs=[
                MODEL.Input("model"),
                FEATURE.Input("feature"),
                io.Int.Input("steps", default=20, min=1, max=100, step=1),
                io.Combo.Input("solver", options=list(SOLVERS), default="euler",
                               tooltip="euler is what the checkpoint was validated with. heun/midpoint cost two model calls per step, rk4 four; cut steps in half to keep the runtime."),
                io.Float.Input("cfg_scale", default=1.0, min=1.0, max=5.0, step=0.05),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.String.Input("batch_seeds", default="", multiline=False, optional=True,
                                tooltip="Comma separated seeds to sample together, e.g. 1,2,3. Overrides seed."),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto", optional=True),
                io.Boolean.Input("offload_after", default=False, optional=True,
                                 tooltip="Send the weights back to system memory after sampling."),
                io.Float.Input("source_fps", default=0.0, min=0.0, max=240.0, step=0.01, optional=True,
                               tooltip="Frame rate the clip was shot at, wired from the video loader. Over 30 the frames are subsampled onto the trained grid; 24-30 they go in as shot and the result carries the real rate. 0 assumes 30 and the report says so."),
                io.Combo.Input("fps_mode", options=list(FPS_MODES), default="auto", optional=True,
                               tooltip="auto subsamples above 30 and keeps everything below; off stamps the trained rate whatever the source was, which is what every graph did before this input existed; strict would also refit clips below 30, and that half is not implemented yet."),
            ],
            outputs=[
                LATENT.Output("latent"),
                io.Int.Output("frames"),
                io.Float.Output("effective_fps"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, model, feature, steps, solver, cfg_scale, seed, batch_seeds="", device="auto",
                offload_after=False, source_fps=0.0, fps_mode="auto") -> io.NodeOutput:
        seeds = [int(part) for part in batch_seeds.replace(" ", "").split(",") if part] or None
        feature, info = model.timebase(feature, source_fps=source_fps, mode=fps_mode)
        frames = int(feature["feature"].shape[-2])
        budget = frame_budget(frames, info["effective_fps"], model.max_frame, model.fps)
        if budget["over"]:
            over_by = ("the frame count is over the cap" if budget["by_frames"] else
                       f"the frame count fits but {info['effective_fps']:g} fps makes it too long")
            raise ValueError(
                f"clip is {frames} frames at {info['effective_fps']:g} fps = {budget['seconds']:.3f} s, "
                f"over the {budget['limit_seconds']:g} s the checkpoint was trained on "
                f"({model.max_frame} frames at {model.fps:g} fps): {over_by}. "
                f"Cap the source with a frame_load_cap, or split the shot")
        target = _support.torch_device(device)
        if target.type == "cuda":
            if worker_enabled():
                worker_offload("perception")
            if model.device.type != "cuda":
                # The weights are the floor; what a seed batch adds on top is what the
                # ladder below trades away.
                vram.require(_weights_bytes(model.parameters()), "the FlowHMR MMDiT weights", target)
        model.activate(target)
        pbar = _support.Progress(steps)
        notes = []
        if not seeds or len(seeds) == 1:
            latent = model.sample(feature, steps=steps, cfg_scale=cfg_scale, seed=seed,
                                  batch_seeds=seeds, solver=solver, progress_callback=pbar.update)
        else:
            # One more seed is one more residual stream through the 460 M net: drop
            # the batch, not the run, when the card cannot hold all of them.
            _, latent, notes = vram.climb(
                "mmdit seed batch", _halving(len(seeds)),
                lambda count: model.sample(feature, steps=steps, cfg_scale=cfg_scale, seed=seed,
                                           batch_seeds=seeds[:count], solver=solver,
                                           progress_callback=pbar.update))
        if offload_after:
            model.activate(torch.device("cpu"))
            _support.free_memory()
        report = _timebase_report(info, budget)
        if notes:
            report += f"  |  seeds {latent.shape[0]} of {len(seeds)}: " + "; ".join(notes)
        return io.NodeOutput(latent, latent.shape[1], info["effective_fps"], report)


class FlowHMRMotionDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionDecode",
            display_name="FlowHMR Decode Latent",
            category=CATEGORY,
            inputs=[
                MODEL.Input("model"),
                LATENT.Input("latent"),
                BODY.Input("body"),
                io.Float.Input("fps", default=0.0, min=0.0, max=240.0, step=0.01, optional=True,
                               tooltip="Effective frame rate, wired from Motion Sampler's effective_fps. 0 keeps the checkpoint rate. The root track is integrated at this rate, so a clip the sampler left at 24 fps has to be decoded at 24."),
                SUBJECT_PROFILE.Input("subject_profile", optional=True,
                                      tooltip="Lock the decoded betas to a cross-shot subject before the rest pelvis and trans are computed."),
            ],
            outputs=[
                MOTION.Output("motion"),
                io.String.Output("summary"),
            ],
        )

    @classmethod
    def execute(cls, model, latent, body, fps=0.0, subject_profile=None) -> io.NodeOutput:
        rate = float(fps)
        # The trained rate keeps the divide-by-fps path: a graph that declares 30
        # has to come out with the bits of the one that declares nothing.
        step = 1.0 / rate if rate > 0.0 and rate != model.fps else None
        motion = model.decode_latent(latent, step)
        if subject_profile:
            motion = truncation.apply_subject_profile_shapes(motion, subject_profile)
        motion = model.to_smplh(motion, body)
        motion["fps"] = model.fps if step is None else rate
        return io.NodeOutput(motion, _summary(motion))


class FlowHMRLatentInfo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRLatentInfo",
            display_name="FlowHMR Latent Info",
            category=CATEGORY,
            inputs=[
                LATENT.Input("latent"),
            ],
            outputs=[
                io.Int.Output("batch"),
                io.Int.Output("frames"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, latent) -> io.NodeOutput:
        report = (f"latent {tuple(latent.shape)}  dim {latent.shape[-1]}  "
                  f"min {latent.min():.4f}  max {latent.max():.4f}  mean {latent.mean():.4f}")
        return io.NodeOutput(latent.shape[0], latent.shape[1], report)


class FlowHMRLatentResample(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRLatentResample",
            display_name="FlowHMR Latent Resample",
            category=CATEGORY,
            inputs=[
                LATENT.Input("latent"),
                io.Int.Input("frames", default=90, min=2, max=360, step=1),
            ],
            outputs=[
                LATENT.Output("latent"),
            ],
        )

    @classmethod
    def execute(cls, latent, frames) -> io.NodeOutput:
        source = latent.shape[1]
        index = torch.linspace(0, source - 1, frames, device=latent.device)
        low = index.floor().long().clamp(0, source - 1)
        high = index.ceil().long().clamp(0, source - 1)
        weight = (index - low.to(index.dtype))[None, :, None]
        return io.NodeOutput(latent[:, low] * (1 - weight) + latent[:, high] * weight)


class FlowHMRLatentBlend(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRLatentBlend",
            display_name="FlowHMR Latent Blend",
            category=CATEGORY,
            inputs=[
                LATENT.Input("latent_a"),
                LATENT.Input("latent_b"),
                io.Float.Input("alpha", default=0.5, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[
                LATENT.Output("latent"),
            ],
        )

    @classmethod
    def execute(cls, latent_a, latent_b, alpha) -> io.NodeOutput:
        frames = min(latent_a.shape[1], latent_b.shape[1])
        a, b = latent_a[:, :frames], latent_b[:, :frames]
        if a.shape[0] != b.shape[0]:
            count = min(a.shape[0], b.shape[0])
            a, b = a[:count], b[:count]
        return io.NodeOutput(a * (1 - alpha) + b * alpha)


class FlowHMRLatentPick(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRLatentPick",
            display_name="FlowHMR Latent Pick",
            category=CATEGORY,
            inputs=[
                LATENT.Input("latent"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
            ],
            outputs=[
                LATENT.Output("latent"),
            ],
        )

    @classmethod
    def execute(cls, latent, index) -> io.NodeOutput:
        if index >= latent.shape[0]:
            raise IndexError(f"latent batch is {latent.shape[0]}, cannot pick {index}")
        return io.NodeOutput(latent[index:index + 1])


class FlowHMRTorsoOptimize(io.ComfyNode):
    """Keep the base checkpoint torso, restore the standard feet with leg IK."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRTorsoOptimize",
            display_name="FlowHMR Torso Optimize",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion"),
                MOTION.Input("base_motion"),
                BODY.Input("body"),
            ],
            outputs=[
                MOTION.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, base_motion, body) -> io.NodeOutput:
        body = body.to(torch.device("cpu"))
        composed, metrics = torso.compose_torso(base_motion, motion, body)
        return io.NodeOutput(composed, torso.report(metrics))

class FlowHMRHandRefine(io.ComfyNode):
    """Overlay HaMeR finger poses on a decoded motion."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRHandRefine",
            display_name="FlowHMR Hand Refine (HaMeR)",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion"),
                io.Image.Input("image"),
                TENSOR.Input("hand_boxes"),
                io.String.Input("hamer_source", default="", multiline=False,
                                tooltip="Directory containing the hamer package. Empty uses the bundled third_party/hamer_inference, then the old FlowHMR checkout."),
                io.Combo.Input("checkpoint",
                               options=_support.model_choices(core_paths.FOLDER_HAMER, core_paths.HAMER_CKPT)),
                io.Combo.Input("stride", options=[1, 2, 3, 4], default=1,
                               tooltip="Run HaMeR every N frames and slerp the rest."),
                io.Int.Input("batch_size", default=8, min=1, max=32, step=1),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto"),
                io.Boolean.Input("offload_after", default=False, optional=True,
                                 tooltip="Move HaMeR weights back to CPU after refinement."),
                VISIBILITY.Input("visibility", optional=True,
                                 tooltip="Part visibility; a hand below the in-frame gate fades back to FlowHMR's own fingers instead of being refined from a partial crop."),
            ],
            outputs=[
                MOTION.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, motion, image, hand_boxes, hamer_source, checkpoint, stride, batch_size, device,
                offload_after=False, visibility=None) -> io.NodeOutput:
        if visibility is None:
            visibility = motion.get("visibility")
        hand_visibility = truncation.hand_visibility(
            visibility, motion["rot6d"].shape[0], motion["rot6d"].shape[1],
            motion["rot6d"].device, motion["rot6d"].dtype)
        source, _ = sources.require("hamer", hamer_source)
        target = _support.torch_device(device)
        layout = core_paths.resolve_hamer()
        ckpt = _support.resolve_model_file(core_paths.FOLDER_HAMER, checkpoint, core_paths.HAMER_CKPT) or layout["checkpoint"]
        key = ("hamer", source, ckpt, str(target))
        model = _cache.get(key) or _cache.put(key, load_hamer(
            source, ckpt, layout["config"], layout["mean"], layout["mano"],
            device=target))
        if target.type == "cuda" and model.device.type != "cuda":
            vram.require(_weights_bytes([model.backbone, model.head]), "the HaMeR weights", target)
        model.activate(target)
        frames = _support.frames_view(image)
        pbar = _support.Progress(max(1, len(frames) // max(int(stride), 1)))
        requested = max(int(batch_size), 1)
        try:
            # A crop batch is batch_size hands of 224 px: half it rather than fail.
            batch, (rotations, valid, crops), notes = vram.climb(
                "hamer hand batch", _halving(requested),
                lambda count: refine_hands(model, frames, hand_boxes, stride=int(stride),
                                           batch_size=count, progress_callback=pbar.update,
                                           fps=float(motion.get("fps", 30.0)),
                                           hand_visibility=hand_visibility))
        finally:
            if offload_after:
                model.cpu()
                _support.free_memory()
        refined, written = merge_fingers(motion, rotations, valid, hand_visibility=hand_visibility)
        report = (f"crops {crops} | frames {motion['rot6d'].shape[1]} | "
                  f"valid L {int(valid[:,0].sum())} R {int(valid[:,1].sum())} | joints written {written}")
        if hand_visibility is not None:
            report += (f" | visibility gate L {float(hand_visibility[:, :, 0].mean()):.2f} "
                       f"R {float(hand_visibility[:, :, 1].mean()):.2f}")
        if notes:
            report += f" | hands batch {batch} of {requested}: " + "; ".join(notes)
        return io.NodeOutput(refined, report)


class FlowHMRMotionInfo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionInfo",
            display_name="FlowHMR Motion Info",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion"),
            ],
            outputs=[
                io.Int.Output("frames"),
                io.Float.Output("seconds"),
                io.String.Output("summary"),
            ],
        )

    @classmethod
    def execute(cls, motion) -> io.NodeOutput:
        stats = motionops.summarize(motion, float(motion.get("fps", 30.0)))
        return io.NodeOutput(stats["frames"], stats["seconds"], _summary(motion))


class FlowHMRJointNames(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRJointNames",
            display_name="FlowHMR Joint Name",
            category=CATEGORY,
            inputs=[
                io.Int.Input("index", default=0, min=0, max=51, step=1),
            ],
            outputs=[
                io.String.Output("name"),
            ],
        )

    @classmethod
    def execute(cls, index) -> io.NodeOutput:
        return io.NodeOutput(JOINT_NAMES[index])


def _halving(level):
    """One rung per halving, down to a single item: the shape every stage here trades."""
    ladder = [max(int(level), 1)]
    while ladder[-1] > 1:
        ladder.append(max(ladder[-1] // 2, 1))
    return ladder


def _weights_bytes(modules):
    """What these modules take on the device, as a floor and not a prediction."""
    return sum(parameter.numel() * parameter.element_size()
               for module in modules for parameter in module.parameters())


def _timebase_report(info, budget):
    report = (f"source_fps {info['source_fps']:g}  effective_fps {info['effective_fps']:g}  "
              f"fps_basis {info['fps_basis']}  |  frames {info['kept']} of {info['frames']}  |  "
              f"seconds {budget['seconds']:.3f} of {budget['limit_seconds']:g} usable at "
              f"{info['effective_fps']:g} fps")
    if info["note"]:
        report += f"  |  {info['note']}"
    return report


def _summary(motion):
    stats = motionops.summarize(motion, float(motion.get("fps", 30.0)))
    return (f"frames {stats['frames']}  seconds {stats['seconds']}  batch {stats['batch']}  "
            f"travel {stats['travel_m']} m  fps {stats['fps']}")
