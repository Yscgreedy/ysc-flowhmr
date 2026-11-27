"""Motion nodes: conditioning in, SMPL-H motion out."""

import torch

from ..flowhmr_core import motionops, paths as core_paths, sources, torso
from ..flowhmr_core.motion_pipeline import SOLVERS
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
            },
        }

    RETURN_TYPES = ("FLOWHMR_LATENT", "INT")
    RETURN_NAMES = ("latent", "frames")
    FUNCTION = "sample"
    CATEGORY = CATEGORY

    def sample(self, model, feature, steps, solver, cfg_scale, seed, batch_seeds="", device="auto",
               offload_after=False):
        seeds = [int(part) for part in batch_seeds.replace(" ", "").split(",") if part] or None
        frames = int(feature["feature"].shape[-2])
        if frames > model.max_frame:
            raise ValueError(f"clip is {frames} frames but the checkpoint was trained on "
                             f"{model.max_frame}: cap the source with a frame_load_cap, or split the shot")
        model.activate(_support.torch_device(device))
        pbar = _support.Progress(steps)
        latent = model.sample(feature, steps=steps, cfg_scale=cfg_scale, seed=seed, batch_seeds=seeds,
                              solver=solver, progress_callback=pbar.update)
        if offload_after:
            model.activate(torch.device("cpu"))
            _support.free_memory()
        return (latent, latent.shape[1])


class FlowHMRMotionDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("FLOWHMR_MODEL",),
                "latent": ("FLOWHMR_LATENT",),
                "body": ("FLOWHMR_BODY",),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MOTION", "STRING")
    RETURN_NAMES = ("motion", "summary")
    FUNCTION = "decode"
    CATEGORY = CATEGORY

    def decode(self, model, latent, body):
        motion = model.decode_latent(latent)
        motion = model.to_smplh(motion, body)
        motion["fps"] = model.fps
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
        model.activate(target)
        frames = image.permute(0, 3, 1, 2).float()
        pbar = _support.Progress(max(1, frames.shape[0] // max(int(stride), 1)))
        try:
            rotations, valid, crops = refine_hands(model, frames, hand_boxes, stride=int(stride),
                                                   batch_size=int(batch_size), progress_callback=pbar.update)
        finally:
            if offload_after:
                model.cpu()
                _support.free_memory()
        refined, written = merge_fingers(motion, rotations, valid)
        report = (f"crops {crops} | frames {motion['rot6d'].shape[1]} | "
                  f"valid L {int(valid[:,0].sum())} R {int(valid[:,1].sum())} | joints written {written}")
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


def _summary(motion):
    stats = motionops.summarize(motion, float(motion.get("fps", 30.0)))
    return (f"frames {stats['frames']}  seconds {stats['seconds']}  batch {stats['batch']}  "
            f"travel {stats['travel_m']} m  fps {stats['fps']}")