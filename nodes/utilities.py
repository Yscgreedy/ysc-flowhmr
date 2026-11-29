"""Inspection and small helpers."""

import os

import torch

from comfy_api.latest import io

from ..flowhmr_core import paths as core_paths, rig_names, sources
from ..flowhmr_core.smpl import JOINT_NAMES
from ..version import __version__

CATEGORY = "YSC/FlowHMR/Utils"


class FlowHMRModelPaths(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRModelPaths",
            display_name="FlowHMR Model Paths",
            category=CATEGORY,
            inputs=[
                io.Boolean.Input("show_found", default=True),
            ],
            outputs=[
                io.String.Output("report"),
                io.String.Output("missing"),
            ],
        )

    @classmethod
    def execute(cls, show_found) -> io.NodeOutput:
        rows = core_paths.optional_report()
        lines, missing = [], []
        for row in rows:
            mark = "ok  " if row["found"] else ("MISS" if row["required"] else "opt ")
            lines.append(f"[{mark}] {row['name']:<24} models/{row['relative']}")
            if show_found and row["found"]:
                lines[-1] += f"  -> {row['path']}"
            if not row["found"]:
                missing.append(row["name"])
        sources_lines = ["source trees (empty input resolves to):"]
        for row in sources.rows():
            mark = "ok  " if row["path"] else "MISS"
            legacy = "legacy present" if row["legacy_found"] else "no legacy tree"
            sources_lines.append(f"[{mark}] {row['name']:<6} {row['origin']:<7} {row['path'] or '(none)'}"
                                 f"  [{legacy}]")
            if not row["bundled_found"]:
                sources_lines.append(f"          copy the {row['package']} tree to {row['bundled']}")
            if not row["path"]:
                missing.append(row["name"] + " source")
        header = (f"ysc-flowhmr {__version__} | torch {torch.__version__}\n"
                  f"model root: {core_paths.search_roots()}\n"
                  f"bodies: {core_paths.available_bodies() or 'none'}")
        return io.NodeOutput("\n".join([header, *sources_lines, *lines]),
                             "\n".join(missing) or "(none)")


class FlowHMRFrameCount(io.ComfyNode):
    """Batch size and size, plus the frame-rate guard the pipeline needs."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRFrameCount",
            display_name="Image Batch Info",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("source_fps", default=0.0, min=0.0, max=240.0, step=0.01,
                               optional=True,
                               tooltip="Frame rate the clip was shot at, wired from the video loader. Everything downstream assumes 30; anything else plays at the wrong speed, so the mismatch is reported instead of silently ignored. 0 skips the check."),
            ],
            outputs=[
                io.Int.Output("frames"),
                io.Int.Output("height"),
                io.Int.Output("width"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, image, source_fps=0.0) -> io.NodeOutput:
        frames, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        report = f"{frames} frames at {width}x{height}"
        rate = float(source_fps)
        if rate > 0:
            report += f", source {rate:g} fps"
            if abs(rate - 30.0) > 0.01:
                report += (f": NOT 30 fps, the encode assumes 30 - retime the export or the clip will "
                           f"play {30.0 / rate:.2f}x off speed")
        return io.NodeOutput(frames, height, width, report)


class FlowHMRSeed(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRSeed",
            display_name="Seed",
            category=CATEGORY,
            inputs=[
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
            ],
            outputs=[
                io.Int.Output("seed"),
            ],
        )

    @classmethod
    def execute(cls, seed) -> io.NodeOutput:
        return io.NodeOutput(seed)


class FlowHMRPathJoin(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRPathJoin",
            display_name="Path Join",
            category=CATEGORY,
            inputs=[
                io.String.Input("base", default=""),
                io.String.Input("name", default="motion"),
            ],
            outputs=[
                io.String.Output("path"),
            ],
        )

    @classmethod
    def execute(cls, base, name) -> io.NodeOutput:
        return io.NodeOutput(os.path.join(base, name) if base.strip() else name)


class FlowHMRRigBoneMap(io.ComfyNode):
    """Print the smplh -> target bone name table for manual retargeting."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRRigBoneMap",
            display_name="FlowHMR Rig Bone Map",
            category=CATEGORY,
            inputs=[
                io.Combo.Input("rig", options=list(rig_names.PROFILES), default="mixamo"),
                io.Boolean.Input("only_renamed", default=True),
            ],
            outputs=[
                io.String.Output("mapping"),
            ],
        )

    @classmethod
    def execute(cls, rig, only_renamed) -> io.NodeOutput:
        target = rig_names.bone_names(rig, JOINT_NAMES)
        lines = [f"{rig}: {len(target)} bones"]
        for source, name in zip(JOINT_NAMES, target):
            if only_renamed and source == name:
                continue
            lines.append(f"{source:18s} -> {name}")
        return io.NodeOutput("\n".join(lines))
