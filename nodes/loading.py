"""Checkpoint and body-model loaders."""

import os

from comfy_api.latest import io

from ..flowhmr_core import paths as core_paths, vram
from ..flowhmr_core.motion_pipeline import load_model
from ..flowhmr_core.smpl import load_body
from ..flowhmr_core.worker import runner as worker_runner
from ..flowhmr_core.worker import shutdown as worker_shutdown
from . import _cache, _support

CATEGORY = "YSC/FlowHMR/Loaders"
PRECISIONS = ("float32", "bfloat16")
BODY_VARIANTS = ("auto", "neutral", "male", "female")

# The scopes whose weights can sit in a resident worker child, and the stage that
# holds them (worker/stages.py).  The names come from runner, where the parent's
# job builders read them too, so a renamed stage cannot leave a scope behind.
WORKER_STAGES = {"sam3d": worker_runner.SAM3D_TOKENS, "vggt": worker_runner.VGGT_CAMERA}

MODEL = io.Custom("FLOWHMR_MODEL")
BODY = io.Custom("FLOWHMR_BODY")


class FlowHMRModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRModelLoader",
            display_name="FlowHMR Model Loader",
            category=CATEGORY,
            inputs=[
                io.Combo.Input("checkpoint",
                               options=_support.model_choices(core_paths.FOLDER_FLOWHMR, core_paths.FLOWHMR_CKPT)),
                io.Combo.Input("precision", options=list(PRECISIONS), default="bfloat16"),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto"),
                io.Boolean.Input("use_sibling_config", default=True, optional=True,
                                 tooltip="Read config.yml next to the checkpoint when present."),
                io.Boolean.Input("compile", default=False, optional=True,
                                 tooltip="Compile the MMDiT network with torch.compile (reduce-overhead, dynamic) for faster sampling."),
            ],
            outputs=[
                MODEL.Output("model"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, checkpoint, precision, device, use_sibling_config=True, compile=False) -> io.NodeOutput:
        path = _support.resolve_model_file(core_paths.FOLDER_FLOWHMR, checkpoint, core_paths.FLOWHMR_CKPT)
        path = _support.require(path, f"FlowHMR checkpoint not found under models/{core_paths.FOLDER_FLOWHMR}")
        dtype = _support.torch_dtype(precision)
        target = _support.torch_device(device)
        config_path = None
        if use_sibling_config:
            sibling = os.path.join(os.path.dirname(path), core_paths.FLOWHMR_CONFIG)
            if os.path.isfile(sibling):
                config_path = sibling
        use_compile = bool(compile)
        key = ("flowhmr", os.path.abspath(path), precision, str(target), use_compile)
        cached = _cache.get(key)
        if cached is not None:
            return io.NodeOutput(cached, _report(cached))
        _admit(path, precision, target)
        model = load_model(path, config_path=config_path, device=target, dtype=dtype, compile_model=use_compile)
        _cache.put(key, model)
        return io.NodeOutput(model, _report(model))


class FlowHMRBaseModelLoader(io.ComfyNode):
    """The optional torso-optimization checkpoint (flowhmr_base)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRBaseModelLoader",
            display_name="FlowHMR Base Model Loader (Torso)",
            category=CATEGORY,
            inputs=[
                io.Combo.Input("checkpoint",
                               options=_support.model_choices(core_paths.FOLDER_FLOWHMR, core_paths.FLOWHMR_BASE_CKPT)),
                io.Combo.Input("precision", options=list(PRECISIONS), default="bfloat16"),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto"),
            ],
            outputs=[
                MODEL.Output("base_model"),
            ],
        )

    @classmethod
    def execute(cls, checkpoint, precision, device) -> io.NodeOutput:
        path = _support.resolve_model_file(core_paths.FOLDER_FLOWHMR, checkpoint, core_paths.FLOWHMR_BASE_CKPT)
        path = _support.require(path, f"flowhmr_base checkpoint not found under models/{core_paths.FOLDER_FLOWHMR}")
        dtype = _support.torch_dtype(precision)
        target = _support.torch_device(device)
        key = ("flowhmr_base", os.path.abspath(path), precision, str(target))
        cached = _cache.get(key)
        if cached is not None:
            return io.NodeOutput(cached)
        sibling = os.path.join(os.path.dirname(path), core_paths.FLOWHMR_CONFIG)
        _admit(path, precision, target)
        model = load_model(path, config_path=sibling if os.path.isfile(sibling) else None,
                           device=target, dtype=dtype)
        _cache.put(key, model)
        return io.NodeOutput(model)


class SMPLHBodyLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SMPLHBodyLoader",
            display_name="SMPL-H Body Loader",
            category=CATEGORY,
            inputs=[
                io.Combo.Input("variant", options=list(BODY_VARIANTS), default="auto"),
                io.Combo.Input("device", options=["auto", "cpu"], default="auto"),
            ],
            outputs=[
                BODY.Output("body"),
                io.String.Output("path"),
            ],
        )

    @classmethod
    def execute(cls, variant, device) -> io.NodeOutput:
        path, resolved = core_paths.resolve_body_variant(variant)
        target = "cpu" if device == "cpu" else _support.torch_device("auto")
        key = ("body", str(path), str(target), resolved)
        cached = _cache.get(key)
        if cached is not None:
            return io.NodeOutput(cached, str(path))
        body = load_body(path, device=target, variant=resolved)
        _cache.put(key, body)
        return io.NodeOutput(body, str(path))


class FlowHMRModelReport(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRModelReport",
            display_name="FlowHMR Model Report",
            category=CATEGORY,
            inputs=[
                MODEL.Input("model"),
            ],
            outputs=[
                io.String.Output("report"),
                io.Int.Output("latent_dim"),
                io.Int.Output("max_frames"),
                io.Int.Output("parameter_millions"),
            ],
        )

    @classmethod
    def execute(cls, model) -> io.NodeOutput:
        params = sum(p.numel() for p in model.network.parameters())
        return io.NodeOutput(_report(model), model.latent_dim, model.max_frame, round(params / 1e6, 2))


class FlowHMRModelUnload(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRModelUnload",
            display_name="FlowHMR Unload Models",
            category=CATEGORY,
            inputs=[
                io.Combo.Input("scope", options=["all", "flowhmr", "flowhmr_base", "body", "sam3d", "sam2",
                                                 "vggt", "yolox", "hamer"], default="all"),
                io.AnyType.Input("trigger", optional=True,
                                 tooltip="Wire any upstream output here to ensure unload runs after it."),
            ],
            outputs=[
                io.String.Output("released"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, scope, trigger=None) -> io.NodeOutput:
        removed = _cache.drop(None if scope == "all" else scope)
        stopped = _stop_workers(scope)
        _support.free_memory()
        return io.NodeOutput(_released(removed, stopped))


def _stop_workers(scope):
    """Close the resident child that holds this scope's weights; returns its stages.

    A child keeps SAM 3D Body or VGGT loaded between prompts and only lets go once
    it has been idle for IDLE_SECONDS, so dropping this process's cache alone leaves
    3.5 to 7.8 GB on the card for five more minutes.  shutdown() is also the way out
    of a latched ready failure: the next prompt tries a child again.
    """
    if scope == "all":
        worker_shutdown()
        return sorted(WORKER_STAGES.values())
    stage = WORKER_STAGES.get(scope)
    if stage is None:
        return []
    worker_shutdown(stage)
    return [stage]


def _released(removed, stopped):
    """The unload node's line: the cache entries it dropped, then the children."""
    entries = ", ".join("|".join(str(part) for part in key) for key in removed)
    text = f"released {len(removed)} entries: {entries}" if removed else "released no cached models"
    if stopped:
        text += "; closed worker stages: " + ", ".join(stopped)
    return text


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
        f"device: {model.device}  dtype: {model.dtype}  compiled: {getattr(model, 'compiled', False)}",
        f"latent_dim: {model.latent_dim}  fps: {model.fps}  max_frame: {model.max_frame}",
        f"steps: {model.validation_steps}  pred_type: {model.pred_type}  motion_style: {model.motion_style}",
    ]
    return "\n".join(lines)
