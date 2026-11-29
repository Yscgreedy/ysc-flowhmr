"""Checkpoint and body-model loaders."""

import os

from ..flowhmr_core import paths as core_paths, vram
from ..flowhmr_core.motion_pipeline import load_model
from ..flowhmr_core.smpl import load_body
from . import _cache, _support

CATEGORY = "YSC/FlowHMR/Loaders"
PRECISIONS = ("float32", "bfloat16")
BODY_VARIANTS = ("auto", "neutral", "male", "female")


class FlowHMRModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (_support.model_choices(core_paths.FOLDER_FLOWHMR, core_paths.FLOWHMR_CKPT),),
                "precision": (list(PRECISIONS), {"default": "bfloat16"}),
                "device": (list(_support.DEVICES), {"default": "auto"}),
            },
            "optional": {
                "use_sibling_config": ("BOOLEAN", {"default": True,
                                                   "tooltip": "Read config.yml next to the checkpoint when present."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, checkpoint, precision, device, use_sibling_config=True):
        path = _support.resolve_model_file(core_paths.FOLDER_FLOWHMR, checkpoint, core_paths.FLOWHMR_CKPT)
        path = _support.require(path, f"FlowHMR checkpoint not found under models/{core_paths.FOLDER_FLOWHMR}")
        dtype = _support.torch_dtype(precision)
        target = _support.torch_device(device)
        config_path = None
        if use_sibling_config:
            sibling = os.path.join(os.path.dirname(path), core_paths.FLOWHMR_CONFIG)
            if os.path.isfile(sibling):
                config_path = sibling
        key = ("flowhmr", os.path.abspath(path), precision, str(target))
        cached = _cache.get(key)
        if cached is not None:
            return cached, _report(cached)
        _admit(path, precision, target)
        model = load_model(path, config_path=config_path, device=target, dtype=dtype)
        _cache.put(key, model)
        return model, _report(model)


class FlowHMRBaseModelLoader:
    """The optional torso-optimization checkpoint (flowhmr_base)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (_support.model_choices(core_paths.FOLDER_FLOWHMR, core_paths.FLOWHMR_BASE_CKPT),),
                "precision": (list(PRECISIONS), {"default": "bfloat16"}),
                "device": (list(_support.DEVICES), {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_MODEL",)
    RETURN_NAMES = ("base_model",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, checkpoint, precision, device):
        path = _support.resolve_model_file(core_paths.FOLDER_FLOWHMR, checkpoint, core_paths.FLOWHMR_BASE_CKPT)
        path = _support.require(path, f"flowhmr_base checkpoint not found under models/{core_paths.FOLDER_FLOWHMR}")
        dtype = _support.torch_dtype(precision)
        target = _support.torch_device(device)
        key = ("flowhmr_base", os.path.abspath(path), precision, str(target))
        cached = _cache.get(key)
        if cached is not None:
            return (cached,)
        sibling = os.path.join(os.path.dirname(path), core_paths.FLOWHMR_CONFIG)
        _admit(path, precision, target)
        model = load_model(path, config_path=sibling if os.path.isfile(sibling) else None,
                           device=target, dtype=dtype)
        _cache.put(key, model)
        return (model,)


class SMPLHBodyLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "variant": (list(BODY_VARIANTS), {"default": "auto"}),
                "device": (["auto", "cpu"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_BODY", "STRING")
    RETURN_NAMES = ("body", "path")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, variant, device):
        path, resolved = core_paths.resolve_body_variant(variant)
        target = "cpu" if device == "cpu" else _support.torch_device("auto")
        key = ("body", str(path), str(target), resolved)
        cached = _cache.get(key)
        if cached is not None:
            return cached, str(path)
        body = load_body(path, device=target, variant=resolved)
        _cache.put(key, body)
        return body, str(path)


class FlowHMRModelReport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("FLOWHMR_MODEL",)}}

    RETURN_TYPES = ("STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("report", "latent_dim", "max_frames", "parameter_millions")
    FUNCTION = "report"
    CATEGORY = CATEGORY

    def report(self, model):
        params = sum(p.numel() for p in model.network.parameters())
        return (_report(model), model.latent_dim, model.max_frame, round(params / 1e6, 2))


class FlowHMRModelUnload:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scope": (["all", "flowhmr", "flowhmr_base", "body", "sam3d", "sam2", "vggt", "yolox", "hamer"],
                          {"default": "all"}),
            },
            "optional": {
                "trigger": ("*", {"tooltip": "Wire any upstream output here to ensure unload runs after it."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("released",)
    FUNCTION = "unload"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def unload(self, scope, trigger=None):
        removed = _cache.drop(None if scope == "all" else scope)
        _support.free_memory()
        return (f"released {len(removed)} entries: " + ", ".join(
            "|".join(str(part) for part in key) for key in removed),)


def _admit(path, precision, device):
    """Ask the budget before the weights are mapped onto the card.

    The size on disk is a floor, not a prediction: the shipped checkpoints are
    float32, so a bfloat16 load is smaller than the file.  A half precision file
    loaded as float32 is the case this floor misses, and that one ends in the
    allocation it was always going to end in.
    """
    if device.type != "cuda":
        return
    need = os.path.getsize(path)
    if precision == "bfloat16":
        need //= 2
    vram.require(need, f"{os.path.basename(path)} at {precision}", device)


def _report(model):
    lines = [
        f"checkpoint: {model.checkpoint_path}",
        f"device: {model.device}  dtype: {model.dtype}",
        f"latent_dim: {model.latent_dim}  fps: {model.fps}  max_frame: {model.max_frame}",
        f"steps: {model.validation_steps}  pred_type: {model.pred_type}  motion_style: {model.motion_style}",
    ]
    return "\n".join(lines)