"""Motion nodes: conditioning in, SMPL-H motion out."""

import torch

from ..flowhmr_core import motionops, paths as core_paths, sources, torso, vram
from ..flowhmr_core.motion_pipeline import FPS_MODES, SOLVERS, frame_budget
from ..flowhmr_core.hamer_adapter import load_hamer, merge_fingers, refine_hands
from ..flowhmr_core.smpl import JOINT_NAMES
from . import _cache, _support

CATEGORY = "YSC/FlowHMR/Motion"


class FlowHMRMotionSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("FLOWHMR_MODEL",),
                "feature": ("FLOWHMR_FEATURE",),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100, "step": 1}),
                "solver": (list(SOLVERS), {"default": "euler",
                                           "tooltip": "euler is what the checkpoint was validated with. heun/midpoint cost two model calls per step, rk4 four; cut steps in half to keep the runtime."}),
                "cfg_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 5.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "batch_seeds": ("STRING", {"default": "", "multiline": False,
                                           "tooltip": "Comma separated seeds to sample together, e.g. 1,2,3. Overrides seed."}),
                "device": (list(_support.DEVICES), {"default": "auto"}),
                "offload_after": ("BOOLEAN", {"default": False,
                                              "tooltip": "Send the weights back to system memory after sampling."}),
                "source_fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 240.0, "step": 0.01,
                                         "tooltip": "Frame rate the clip was shot at, wired from the video loader. Over 30 the frames are subsampled onto the trained grid; 24-30 they go in as shot and the result carries the real rate. 0 assumes 30 and the report says so."}),
                "fps_mode": (list(FPS_MODES), {"default": "auto",
                                               "tooltip": "auto subsamples above 30 and keeps everything below; off stamps the trained rate whatever the source was, which is what every graph did before this input existed; strict would also refit clips below 30, and that half is not implemented yet."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_LATENT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("latent", "frames", "effective_fps", "report")
    FUNCTION = "sample"
    CATEGORY = CATEGORY

    def sample(self, model, feature, steps, solver, cfg_scale, seed, batch_seeds="", device="auto",
               offload_after=False, source_fps=0.0, fps_mode="auto"):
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
        if target.type == "cuda" and model.device.type != "cuda":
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
        return (latent, latent.shape[1], info["effective_fps"], report)


class FlowHMRMotionDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("FLOWHMR_MODEL",),
                "latent": ("FLOWHMR_LATENT",),
                "body": ("FLOWHMR_BODY",),
            },
            "optional": {
                "fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 240.0, "step": 0.01,
                                  "tooltip": "Effective frame rate, wired from Motion Sampler's effective_fps. 0 keeps the checkpoint rate. The root track is integrated at this rate, so a clip the sampler left at 24 fps has to be decoded at 24."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "STRING")
    RETURN_NAMES = ("motion", "summary")
    FUNCTION = "decode"
    CATEGORY = CATEGORY

    def decode(self, model, latent, body, fps=0.0):
        rate = float(fps)
        # The trained rate keeps the divide-by-fps path: a graph that declares 30
        # has to come out with the bits of the one that declares nothing.
        step = 1.0 / rate if rate > 0.0 and rate != model.fps else None
        motion = model.decode_latent(latent, step)
        motion = model.to_smplh(motion, body)
        motion["fps"] = model.fps if step is None else rate
        return (motion, _summary(motion))


class FlowHMRLatentInfo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("FLOWHMR_LATENT",)}}

    RETURN_TYPES = ("INT", "INT", "STRING")
    RETURN_NAMES = ("batch", "frames", "report")
    FUNCTION = "info"
    CATEGORY = CATEGORY

    def info(self, latent):
        report = (f"latent {tuple(latent.shape)}  dim {latent.shape[-1]}  "
                  f"min {latent.min():.4f}  max {latent.max():.4f}  mean {latent.mean():.4f}")
        return (latent.shape[0], latent.shape[1], report)


class FlowHMRLatentResample:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("FLOWHMR_LATENT",),
                "frames": ("INT", {"default": 90, "min": 2, "max": 360, "step": 1}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "resample"
    CATEGORY = CATEGORY

    def resample(self, latent, frames):
        source = latent.shape[1]
        index = torch.linspace(0, source - 1, frames, device=latent.device)
        low = index.floor().long().clamp(0, source - 1)
        high = index.ceil().long().clamp(0, source - 1)
        weight = (index - low.to(index.dtype))[None, :, None]
        return (latent[:, low] * (1 - weight) + latent[:, high] * weight,)


class FlowHMRLatentBlend:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_a": ("FLOWHMR_LATENT",),
                "latent_b": ("FLOWHMR_LATENT",),
                "alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "blend"
    CATEGORY = CATEGORY

    def blend(self, latent_a, latent_b, alpha):
        frames = min(latent_a.shape[1], latent_b.shape[1])
        a, b = latent_a[:, :frames], latent_b[:, :frames]
        if a.shape[0] != b.shape[0]:
            count = min(a.shape[0], b.shape[0])
            a, b = a[:count], b[:count]
        return (a * (1 - alpha) + b * alpha,)


class FlowHMRLatentPick:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("FLOWHMR_LATENT",),
                "index": ("INT", {"default": 0, "min": 0, "max": 63, "step": 1}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "pick"
    CATEGORY = CATEGORY

    def pick(self, latent, index):
        if index >= latent.shape[0]:
            raise IndexError(f"latent batch is {latent.shape[0]}, cannot pick {index}")
        return (latent[index:index + 1],)


class FlowHMRTorsoOptimize:
    """Keep the base checkpoint torso, restore the standard feet with leg IK."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "base_motion": ("FLOWHMR_MOTION",),
                "body": ("FLOWHMR_BODY",),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "STRING")
    RETURN_NAMES = ("motion", "report")
    FUNCTION = "optimize"
    CATEGORY = CATEGORY

    def optimize(self, motion, base_motion, body):
        body = body.to(torch.device("cpu"))
        composed, metrics = torso.compose_torso(base_motion, motion, body)
        return (composed, torso.report(metrics))

class FlowHMRHandRefine:
    """Overlay HaMeR finger poses on a decoded motion."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("FLOWHMR_MOTION",),
                "image": ("IMAGE",),
                "hand_boxes": ("TENSOR",),
                "hamer_source": ("STRING", {"default": "", "multiline": False,
                                            "tooltip": "Directory containing the hamer package. Empty uses the bundled third_party/hamer_inference, then the old FlowHMR checkout."}),
                "checkpoint": (_support.model_choices(core_paths.FOLDER_HAMER, core_paths.HAMER_CKPT),),
                "stride": ([1, 2, 3, 4], {"default": 1,
                                          "tooltip": "Run HaMeR every N frames and slerp the rest."}),
                "batch_size": ("INT", {"default": 8, "min": 1, "max": 32, "step": 1}),
                "device": (list(_support.DEVICES), {"default": "auto"}),
            },
            "optional": {
                "offload_after": ("BOOLEAN", {"default": False,
                                              "tooltip": "Move HaMeR weights back to CPU after refinement."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "STRING")
    RETURN_NAMES = ("motion", "report")
    FUNCTION = "refine"
    CATEGORY = CATEGORY

    def refine(self, motion, image, hand_boxes, hamer_source, checkpoint, stride, batch_size, device,
               offload_after=False):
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
        frames = image.permute(0, 3, 1, 2).float()
        pbar = _support.Progress(max(1, frames.shape[0] // max(int(stride), 1)))
        requested = max(int(batch_size), 1)
        try:
            # A crop batch is batch_size hands of 224 px: half it rather than fail.
            batch, (rotations, valid, crops), notes = vram.climb(
                "hamer hand batch", _halving(requested),
                lambda count: refine_hands(model, frames, hand_boxes, stride=int(stride),
                                           batch_size=count, progress_callback=pbar.update))
        finally:
            if offload_after:
                model.cpu()
                _support.free_memory()
        refined, written = merge_fingers(motion, rotations, valid)
        report = (f"crops {crops} | frames {motion['rot6d'].shape[1]} | "
                  f"valid L {int(valid[:,0].sum())} R {int(valid[:,1].sum())} | joints written {written}")
        if notes:
            report += f" | hands batch {batch} of {requested}: " + "; ".join(notes)
        return (refined, report)


class FlowHMRMotionInfo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"motion": ("FLOWHMR_MOTION",)}}

    RETURN_TYPES = ("INT", "FLOAT", "STRING")
    RETURN_NAMES = ("frames", "seconds", "summary")
    FUNCTION = "info"
    CATEGORY = CATEGORY

    def info(self, motion):
        stats = motionops.summarize(motion, float(motion.get("fps", 30.0)))
        return (stats["frames"], stats["seconds"], _summary(motion))


class FlowHMRJointNames:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"index": ("INT", {"default": 0, "min": 0, "max": 51, "step": 1})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("name",)
    FUNCTION = "name"
    CATEGORY = CATEGORY

    def name(self, index):
        return (JOINT_NAMES[index],)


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