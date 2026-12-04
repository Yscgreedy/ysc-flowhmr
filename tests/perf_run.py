"""One benchmark run, written to tests/perf/latest.json for the perf group.

    python tests/perf_run.py                   # 16 frames, bfloat16, 20 steps
    python tests/perf_run.py --frames 89 --steps 20 --warmup 1
    python tests/perf_run.py --frames-list 16,90,240,360 --warmup 1

The chain measures FlowHMR sampling and decode (compatible with gate.py's
top-level `seconds` and `s_per_frame` history), plus per-stage timings for
contact IK, sole leveling, GLB export and worker SharedMemory IPC.  YOLOX,
SAM 3D tokens and SAM 2.1 remain excluded from the default gate run unless
separately wired, because each requires its own checkpoint.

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

import numpy as np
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
DEFAULT_TIERS = (16, 90, 240, 360)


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


def _parse_frames_list(raw):
    values = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        count = int(token)
        if count <= 0:
            raise ValueError(f"frame count must be positive, got {count}")
        values.append(count)
    if not values:
        raise ValueError("--frames-list cannot be empty")
    return values


def _bench_worker_ipc(worker_payload, frames):
    """Measure SharedMemory input staging round-trip on synthetic uint8 frames."""
    sample = {"frames": np.zeros((frames, 256, 256, 3), dtype=np.uint8)}
    started = time.perf_counter()
    shm, descriptor, shapes = worker_payload.write_shm(sample)
    try:
        worker_payload.read_shm(descriptor, shapes)
    finally:
        worker_payload.close_shm(shm)
    return round(time.perf_counter() - started, 4)


def _measure_one(model, body, modules, frames, steps, precision, clip, warmup, load_s):
    contact, sole, export, worker_payload = modules
    feature = _feature(model, frames)
    for _ in range(max(0, int(warmup))):
        latent = model.sample(feature, steps=steps, seed=0)
        model.to_smplh(model.decode_latent(latent), body)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    latent = model.sample(feature, steps=steps, seed=0)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    motion = model.to_smplh(model.decode_latent(latent), body)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    seconds = t2 - t0

    motion_ik, _ = contact.apply_contact_ik(motion, body)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    motion_sole, _ = sole.level_soles(motion_ik, body)
    torch.cuda.synchronize()
    t4 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="flowhmr-perf-glb-") as tmp:
        export.save_glb(motion_sole, body, Path(tmp) / "bench.glb", fps=30.0)
    t5 = time.perf_counter()
    ipc_s = _bench_worker_ipc(worker_payload, frames)

    return {
        "frames": frames,
        "steps": steps,
        "precision": precision,
        "clip": clip,
        "warmup": int(warmup),
        "seconds": round(seconds, 3),
        "s_per_frame": round(seconds / frames, 4),
        "load_s": round(load_s, 3),
        "stages": {
            "sample_s": round(t1 - t0, 4),
            "decode_s": round(t2 - t1, 4),
            "contact_s": round(t3 - t2, 4),
            "sole_s": round(t4 - t3, 4),
            "glb_s": round(t5 - t4, 4),
            "worker_ipc_shm_s": ipc_s,
        },
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
        "peak_rss_gb": None if _peak_rss_gb() is None else round(_peak_rss_gb(), 3),
    }


def _measure_perception(paths, frames=16):
    """Time perception stages individually under 8 GB VRAM mutual exclusion."""
    import gc
    import numpy as np

    sources, yolo, vggt_adapter, sam3d_adapter, sam2_adapter = _plugin(
        "flowhmr_core.sources",
        "flowhmr_core.yolo",
        "flowhmr_core.vggt_adapter",
        "flowhmr_core.sam3d_adapter",
        "flowhmr_core.sam2_adapter",
    )
    rng = np.random.default_rng(7)
    clip = rng.integers(30, 70, (frames, 540, 960, 3), dtype=np.uint8)
    for idx in range(frames):
        x = 200 + (idx * 4) % 200
        clip[idx, 80:460, x:x + 120] = (210, 80, 60)
    views = [clip[idx] for idx in range(frames)]
    boxes = np.tile(np.array([[200.0, 80.0, 320.0, 460.0]], dtype=np.float32), (frames, 1))
    cams = np.repeat(np.array([[[600.0, 0.0, 480.0], [0.0, 600.0, 270.0], [0.0, 0.0, 1.0]]],
                              dtype=np.float32), frames, axis=0)
    timings = {}

    def _clear():
        gc.collect()
        torch.cuda.empty_cache()

    # 1. YOLOX
    yolo_ckpt = paths.find_file(paths.YOLOX_CKPT, (paths.FOLDER_PERCEPTION,))
    if yolo_ckpt is not None:
        t0 = time.perf_counter()
        y_model = yolo.load_yolox_l(str(yolo_ckpt), device="cuda")
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        yolo_in = torch.from_numpy(clip).permute(0, 3, 1, 2).to(device="cuda", dtype=torch.float32) / 255.0
        yolo.detect(y_model, yolo_in)
        torch.cuda.synchronize()
        timings["yolox_s"] = round(time.perf_counter() - t1, 4)
        timings["yolox_load_s"] = round(t_load, 3)
        del y_model, yolo_in
        _clear()

    # 2. VGGT
    vggt_ckpt = paths.find_file(paths.VGGT_CKPT, (paths.FOLDER_PERCEPTION,))
    vggt_src, _ = sources.resolve("vggt", "")
    if vggt_ckpt is not None and vggt_src is not None:
        t0 = time.perf_counter()
        v_model = vggt_adapter.load_vggt(vggt_src, str(vggt_ckpt), device="cuda", compact=True)
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        vggt_in = torch.from_numpy(clip).permute(0, 3, 1, 2)
        vggt_adapter.estimate_camera(v_model, vggt_in, interval=1, image_resolution=512)
        torch.cuda.synchronize()
        timings["vggt_s"] = round(time.perf_counter() - t1, 4)
        timings["vggt_load_s"] = round(t_load, 3)
        del v_model, vggt_in
        _clear()

    # 3. SAM 3D Body
    sam3d_ckpt = paths.find_file(f"{paths.SAM3D_ROOT}/{paths.SAM3D_CKPT}", (paths.FOLDER_PERCEPTION,))
    sam3d_src, _ = sources.resolve("sam3d", "")
    if sam3d_ckpt is not None and sam3d_src is not None:
        mhr = sam3d_ckpt.parent / "assets" / "mhr_model.pt"
        if mhr.is_file():
            t0 = time.perf_counter()
            s_model = sam3d_adapter.load_sam3d(sam3d_src, str(sam3d_ckpt), str(mhr), device="cuda")
            t_load = time.perf_counter() - t0
            t1 = time.perf_counter()
            sam3d_adapter.extract_tokens(s_model, views, boxes, cams, hand_stride=1)
            torch.cuda.synchronize()
            timings["sam3d_s"] = round(time.perf_counter() - t1, 4)
            timings["sam3d_load_s"] = round(t_load, 3)
            del s_model
            _clear()

    # 4. SAM 2.1
    sam2_ckpt = paths.find_file(paths.SAM2_CKPT, (paths.FOLDER_PERCEPTION,))
    if sam2_ckpt is not None:
        t0 = time.perf_counter()
        p_model = sam2_adapter.load_predictor(str(sam2_ckpt), device="cuda")
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        sam2_adapter.segment(p_model, views, 0, boxes[:1], precision="bfloat16")
        torch.cuda.synchronize()
        timings["sam2_s"] = round(time.perf_counter() - t1, 4)
        timings["sam2_load_s"] = round(t_load, 3)
        del p_model
        _clear()

    timings["frames"] = frames
    return timings


def _measure(frame_counts, steps, precision, clip, models_root, warmup=1, with_perception=False):
    if not torch.cuda.is_available() or not torch.cuda.device_count():
        raise Cannot("no CUDA device")
    if models_root is None:
        raise Cannot("no models folder: pass --models-root, set FLOWHMR_MODELS_ROOT,"
                     " or install the plugin under ComfyUI")
    os.environ["FLOWHMR_MODELS_ROOT"] = str(models_root)
    pipeline, paths, smpl, contact, sole, export, worker_payload = _plugin(
        "flowhmr_core.motion_pipeline",
        "flowhmr_core.paths",
        "flowhmr_core.smpl",
        "flowhmr_core.contact",
        "flowhmr_core.sole",
        "flowhmr_core.export",
        "flowhmr_core.worker.payload",
    )
    perception_stats = _measure_perception(paths, frames=min(max(frame_counts), 16)) if with_perception else None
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

    modules = (contact, sole, export, worker_payload)
    runs = [_measure_one(model, body, modules, count, steps, precision, clip, warmup, load_s)
            for count in frame_counts]
    result = dict(runs[0])
    if len(runs) > 1:
        result["suite"] = runs
    if perception_stats is not None:
        result["perception"] = perception_stats
        result["excluded"] = []
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="One benchmark run for tests/perf/latest.json.")
    parser.add_argument("--frames", type=int, default=16, help="frames to sample (default 16)")
    parser.add_argument("--frames-list", default="",
                        help="comma-separated frame tiers, e.g. 16,90,240,360 (overrides --frames)")
    parser.add_argument("--steps", type=int, default=20, help="sampling steps (default 20)")
    parser.add_argument("--warmup", type=int, default=1, help="unmeasured warmup runs (default 1)")
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--clip", default="synthetic/zeros", help="a name the comparison keys on")
    parser.add_argument("--models-root", metavar="PATH",
                        help="ComfyUI models folder (or FLOWHMR_MODELS_ROOT)")
    parser.add_argument("--with-perception", action="store_true",
                        help="also benchmark YOLOX / VGGT / SAM 3D / SAM 2.1 when weights exist")
    args = parser.parse_args(argv)
    frame_counts = _parse_frames_list(args.frames_list) if args.frames_list else [args.frames]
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
            payload.update(_measure(frame_counts, args.steps, args.precision, args.clip,
                                    _models_root(args.models_root), warmup=args.warmup,
                                    with_perception=args.with_perception))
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
