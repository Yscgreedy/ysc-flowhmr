"""One benchmark run, written to tests/perf/latest.json for the perf group.

    python tests/perf_run.py                   # 16 frames, bfloat16, 20 steps
    python tests/perf_run.py --frames 89 --steps 20

The chain is the FlowHMR network itself: load the checkpoint, sample the frames,
decode to SMPL-H.  YOLOX, the SAM 3D tokens and SAM 2.1 are left out - each needs
its own checkpoint and together they push one run past the five minute budget -
so the number answers "did the network get slower", which is what the perf group
compares run over run.  "excluded" in the file says what was not measured.

A run that cannot start (no CUDA device, no checkpoint, no body model, not
enough VRAM, the GPU lock held for ten minutes) writes the reason into the
"error" field and exits 0: the gate then skips instead of comparing numbers
nobody measured.  A bug in this script still exits non-zero.

The GPU is shared with every other job on the machine, so the run takes a lock
directory for its duration - FLOWHMR_GPU_LOCK names it, the default sits in the
system temp dir - and waits up to ten minutes for it.
"""

import argparse
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch

try:
    import psutil
except ImportError:  # peak_rss_gb becomes null and the gate skips that row
    psutil = None

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
LATEST = TESTS / "perf" / "latest.json"
LOCK_WAIT = 600.0


class Cannot(Exception):
    """This machine cannot run the benchmark; the reason goes in the file."""


def _plugin(*names):
    """Import plugin modules without running the node registry."""
    if "ysc_flowhmr" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)
    return tuple(importlib.import_module("ysc_flowhmr." + name) for name in names)


def _git_rev():
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                                capture_output=True, text=True)
    except OSError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _comfy_root():
    """The ComfyUI folder this plugin sits in, when it is one."""
    parents = ROOT.parents
    return parents[1] if len(parents) > 1 else ROOT


def _models_root(argument):
    """--models-root, else FLOWHMR_MODELS_ROOT, else the ComfyUI folder next door."""
    if argument:
        return Path(argument)
    from_env = os.environ.get("FLOWHMR_MODELS_ROOT")
    if from_env:
        return Path(from_env)
    candidate = _comfy_root() / "models"
    return candidate if candidate.is_dir() else None


def _lock_path():
    override = os.environ.get("FLOWHMR_GPU_LOCK")
    return Path(override) if override else Path(tempfile.gettempdir()) / "flowhmr_gpu.lock"


def _take_lock(path):
    """mkdir the lock, waiting for whoever holds it."""
    deadline = time.monotonic() + LOCK_WAIT
    while True:
        try:
            path.mkdir()
            return
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise Cannot(f"{path} was held for {LOCK_WAIT / 60:.0f} minutes")
            time.sleep(2.0)
        except FileNotFoundError:
            path.parent.mkdir(parents=True, exist_ok=True)


def _release_lock(path):
    try:
        path.rmdir()
    except OSError:
        pass


def _peak_rss_gb():
    if psutil is None:
        return None
    info = psutil.Process().memory_info()
    return (getattr(info, "peak_wset", None) or info.rss) / 1024 ** 3


def _feature(model, frames):
    """Zero tokens and an identity camera: the shapes the network is timed on.

    The camera is (B, T, 9), which is what the VGGT chain flattens the rotation
    into and what the network's camera encoder is built for.
    """
    dims = model.config["network_module_args"]["ctxt_input_dim"]
    return {"feature": torch.zeros(1, frames, int(dims["feature"])),
            "camera_R": torch.eye(3).reshape(1, 9).repeat(frames, 1).unsqueeze(0)}


def _measure(frames, steps, precision, clip, models_root):
    if not torch.cuda.is_available() or not torch.cuda.device_count():
        raise Cannot("no CUDA device")
    if models_root is None:
        raise Cannot("no models folder: pass --models-root, set FLOWHMR_MODELS_ROOT,"
                     " or install the plugin under ComfyUI")
    os.environ["FLOWHMR_MODELS_ROOT"] = str(models_root)
    pipeline, paths, smpl = _plugin("flowhmr_core.motion_pipeline", "flowhmr_core.paths",
                                    "flowhmr_core.smpl")
    checkpoint = paths.find_file(paths.FLOWHMR_CKPT, (paths.FOLDER_FLOWHMR,))
    if checkpoint is None:
        raise Cannot(f"no {paths.FLOWHMR_CKPT} under models/{paths.FOLDER_FLOWHMR}")
    try:
        body_path, variant = paths.resolve_body_variant("auto")
    except FileNotFoundError as error:
        raise Cannot(str(error))
    config = checkpoint.parent / paths.FLOWHMR_CONFIG
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[precision]
    started = time.perf_counter()
    model = pipeline.load_model(checkpoint, config_path=config if config.is_file() else None,
                                device="cuda", dtype=dtype)
    body = smpl.load_body(body_path, device="cuda", variant=variant)
    load_s = time.perf_counter() - started
    feature = _feature(model, frames)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    latent = model.sample(feature, steps=steps, seed=0)
    model.to_smplh(model.decode_latent(latent), body)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return {"frames": frames, "steps": steps, "precision": precision, "clip": clip,
            "seconds": round(seconds, 3), "s_per_frame": round(seconds / frames, 4),
            "load_s": round(load_s, 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
            "peak_rss_gb": None if _peak_rss_gb() is None else round(_peak_rss_gb(), 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="One benchmark run for tests/perf/latest.json.")
    parser.add_argument("--frames", type=int, default=16, help="frames to sample (default 16)")
    parser.add_argument("--steps", type=int, default=20, help="sampling steps (default 20)")
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--clip", default="synthetic/zeros", help="a name the comparison keys on")
    parser.add_argument("--models-root", metavar="PATH",
                        help="ComfyUI models folder (or FLOWHMR_MODELS_ROOT)")
    args = parser.parse_args(argv)
    comfy_stub.install(ROOT)
    payload = {"at": datetime.now().isoformat(timespec="seconds"), "rev": _git_rev(),
               "chain": "flowhmr sample+decode",
               "excluded": ["yolox", "sam3d tokens", "sam2"]}
    lock = _lock_path()
    try:
        _take_lock(lock)
    except Cannot as reason:
        payload["error"] = str(reason)
    else:
        try:
            payload.update(_measure(args.frames, args.steps, args.precision, args.clip,
                                    _models_root(args.models_root)))
        except Cannot as reason:
            payload["error"] = str(reason)
        except torch.cuda.OutOfMemoryError as out_of_memory:
            payload["error"] = "out of memory: " + " ".join(str(out_of_memory).split())
        finally:
            _release_lock(lock)
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    LATEST.write_text(json.dumps(payload, indent=2, sort_keys=True) + chr(10), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
