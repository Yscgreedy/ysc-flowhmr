"""Inspection and small helpers."""

import os

import torch

from ..flowhmr_core import paths as core_paths, rig_names, sources
from ..flowhmr_core.smpl import JOINT_NAMES
from ..version import __version__

CATEGORY = "YSC/FlowHMR/Utils"


class FlowHMRModelPaths:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"show_found": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report", "missing")
    FUNCTION = "report"
    CATEGORY = CATEGORY

    def report(self, show_found):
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
        return ("\n".join([header, *sources_lines, *lines]), "\n".join(missing) or "(none)")


class FlowHMRFrameCount:
    """Batch size and size, plus the frame-rate guard the pipeline needs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {
                "source_fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 240.0, "step": 0.01,
                                         "tooltip": "Frame rate the clip was shot at, wired from the video loader. Everything downstream assumes 30; anything else plays at the wrong speed, so the mismatch is reported instead of silently ignored. 0 skips the check."}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("frames", "height", "width", "report")
    FUNCTION = "count"
    CATEGORY = CATEGORY

    def count(self, image, source_fps=0.0):
        frames, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        report = f"{frames} frames at {width}x{height}"
        rate = float(source_fps)
        if rate > 0:
            report += f", source {rate:g} fps"
            if abs(rate - 30.0) > 0.01:
                report += (f": NOT 30 fps, the encode assumes 30 - retime the export or the clip will "
                           f"play {30.0 / rate:.2f}x off speed")
        return (frames, height, width, report)


class FlowHMRSeed:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF})}}

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("seed",)
    FUNCTION = "pass_seed"
    CATEGORY = CATEGORY

    def pass_seed(self, seed):
        return (seed,)


class FlowHMRPathJoin:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base": ("STRING", {"default": ""}),
                "name": ("STRING", {"default": "motion"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "join"
    CATEGORY = CATEGORY

    def join(self, base, name):
        return (os.path.join(base, name) if base.strip() else name,)

class FlowHMRRigBoneMap:
    """Print the smplh -> target bone name table for manual retargeting."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rig": (list(rig_names.PROFILES), {"default": "mixamo"}),
                "only_renamed": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("mapping",)
    FUNCTION = "map_names"
    CATEGORY = CATEGORY

    def map_names(self, rig, only_renamed):
        target = rig_names.bone_names(rig, JOINT_NAMES)
        lines = [f"{rig}: {len(target)} bones"]
        for source, name in zip(JOINT_NAMES, target):
            if only_renamed and source == name:
                continue
            lines.append(f"{source:18s} -> {name}")
        return ("\n".join(lines),)