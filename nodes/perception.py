"""Perception nodes: person boxes, SAM 3D tokens, and source camera."""

import json
import os

import folder_paths
import numpy as np
import torch

from ..flowhmr_core import paths as core_paths
from ..flowhmr_core import sources
from ..flowhmr_core import static_check
from ..flowhmr_core import tokens as token_files
from ..flowhmr_core import tracker as person_tracker
from ..flowhmr_core import vggt_adapter, yolo
from ..flowhmr_core.sam3d_adapter import extract_tokens, load_sam3d
from ..flowhmr_core.worker import WorkerUnavailable, enabled as worker_enabled
from ..flowhmr_core.worker import interrupted as worker_interrupted
from ..flowhmr_core.worker import jobs as worker_jobs
from ..flowhmr_core.worker import run as worker_run
from . import _cache, _support

CATEGORY = "YSC/FlowHMR/Perception"
SELECTION = ("largest", "highest_score", "first")


class YOLOXLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (_support.model_choices(core_paths.FOLDER_PERCEPTION, core_paths.YOLOX_CKPT),),
                "device": (list(_support.DEVICES), {"default": "auto"}),
                "bn_mode": (["running", "batch"], {"default": "running",
                                                   "tooltip": "running: the checkpoint's own BatchNorm statistics (correct and faster). batch: normalize per batch, only for mismatched checkpoints."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_YOLOX",)
    RETURN_NAMES = ("detector",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, checkpoint, device, bn_mode):
        path = _support.resolve_model_file(core_paths.FOLDER_PERCEPTION, checkpoint, core_paths.YOLOX_CKPT)
        path = _support.require(path, f"yolox_l.pth not found under models/{core_paths.FOLDER_PERCEPTION}")
        target = _support.torch_device(device)
        key = ("yolox", os.path.abspath(path), str(target), bn_mode)
        cached = _cache.get(key)
        if cached is not None:
            return (cached,)
        return (_cache.put(key, yolo.load_yolox_l(path, device=target, bn_mode=bn_mode)),)


def _detect_all(detector, image, score_threshold, iou_threshold, input_size):
    device = next(detector.parameters()).device
    # The whole clip as a float tensor is 6.8 GB at 274 frames of 1080p, which is
    # both a host and a device allocation the detector cannot use at once.
    step = yolo.frames_per_slice(image.shape[1], image.shape[2])
    results = []
    for start in range(0, image.shape[0], step):
        frames = image[start:start + step].permute(0, 3, 1, 2).float().to(device)
        results.extend(yolo.detect(detector, frames, input_size=input_size,
                                   score_threshold=score_threshold, iou_threshold=iou_threshold))
        del frames
    return results


class FlowHMRPersonDetections:
    """Every person box per frame, for the tracker rather than a single pick."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "detector": ("FLOWHMR_YOLOX",),
                "image": ("IMAGE",),
                "score_threshold": ("FLOAT", {"default": 0.35, "min": 0.01, "max": 1.0, "step": 0.01}),
                "iou_threshold": ("FLOAT", {"default": 0.45, "min": 0.01, "max": 1.0, "step": 0.01}),
                "input_size": ("INT", {"default": 640, "min": 320, "max": 1280, "step": 32}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_DETECTIONS", "STRING")
    RETURN_NAMES = ("detections", "counts")
    FUNCTION = "detect"
    CATEGORY = CATEGORY

    def detect(self, detector, image, score_threshold, iou_threshold, input_size):
        results = _detect_all(detector, image, score_threshold, iou_threshold, input_size)
        counts = [int(result["boxes"].shape[0]) for result in results]
        return (results, " ".join(str(count) for count in counts))


class PersonDetector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "detector": ("FLOWHMR_YOLOX",),
                "image": ("IMAGE",),
                "score_threshold": ("FLOAT", {"default": 0.35, "min": 0.01, "max": 1.0, "step": 0.01}),
                "iou_threshold": ("FLOAT", {"default": 0.45, "min": 0.01, "max": 1.0, "step": 0.01}),
                "select": (list(SELECTION), {"default": "largest"}),
                "input_size": ("INT", {"default": 640, "min": 320, "max": 1280, "step": 32}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_BOXES", "STRING", "INT")
    RETURN_NAMES = ("boxes", "detections_json", "frame_count")
    FUNCTION = "detect"
    CATEGORY = CATEGORY

    def detect(self, detector, image, score_threshold, iou_threshold, select, input_size):
        results = _detect_all(detector, image, score_threshold, iou_threshold, input_size)
        height, width = image.shape[1], image.shape[2]
        selected, summary = [], []
        for index, result in enumerate(results):
            boxes, scores = result["boxes"], result["scores"]
            summary.append({"frame": index, "count": int(boxes.shape[0]),
                            "scores": [round(float(value), 3) for value in scores[:8]]})
            if boxes.shape[0] == 0:
                selected.append([0.0, 0.0, float(width), float(height)])
                continue
            if select == "largest":
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                pick = int(areas.argmax())
            elif select == "highest_score":
                pick = int(scores.argmax())
            else:
                pick = 0
            selected.append(boxes[pick].tolist())
        return (torch.tensor(selected, dtype=torch.float32), json.dumps(summary), len(selected))


class FlowHMRManualBoxes:
    """Hand-specified person box, for clips where the detector is not wanted."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frame_count": ("INT", {"default": 1, "min": 1, "max": 4096, "step": 1}),
                "x1": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "y1": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "x2": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
                "y2": ("FLOAT", {"default": 0.98, "min": 0.0, "max": 1.0, "step": 0.01}),
                "width": ("INT", {"default": 640, "min": 16, "max": 8192, "step": 1}),
                "height": ("INT", {"default": 640, "min": 16, "max": 8192, "step": 1}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_BOXES",)
    RETURN_NAMES = ("boxes",)
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, frame_count, x1, y1, x2, y2, width, height):
        box = [x1 * width, y1 * height, x2 * width, y2 * height]
        return (torch.tensor([box] * max(int(frame_count), 1), dtype=torch.float32),)


class FlowHMRPersonTracker:
    """ByteTrack-style association so one person keeps the same box across frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "detections": ("FLOWHMR_DETECTIONS",),
                "high_threshold": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.01}),
                "low_threshold": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 0.9, "step": 0.01}),
                "iou_threshold": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 0.95, "step": 0.01}),
                "max_age": ("INT", {"default": 30, "min": 1, "max": 300, "step": 1}),
                "select": (["longest", "highest_score", "index"], {"default": "longest"}),
                "index": ("INT", {"default": 0, "min": 0, "max": 63, "step": 1}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_BOXES", "INT", "STRING")
    RETURN_NAMES = ("boxes", "track_id", "report")
    FUNCTION = "track"
    CATEGORY = CATEGORY

    def track(self, detections, high_threshold, low_threshold, iou_threshold, max_age, select, index):
        tracks = person_tracker.associate(
            detections, high_threshold=high_threshold, low_threshold=low_threshold,
            iou_threshold=iou_threshold, max_age=int(max_age))
        boxes, track_id, report = person_tracker.pick(tracks, len(detections), select, int(index))
        return (boxes, track_id, json.dumps(report))


class SAM3DLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sam3d_source": ("STRING", {"default": "", "multiline": False,
                                            "tooltip": "Directory containing the sam_3d_body package. Empty uses the bundled third_party/sam-3d-body, then the old FlowHMR checkout."}),
                "checkpoint": (_support.model_choices(
                    core_paths.FOLDER_PERCEPTION, f"{core_paths.SAM3D_ROOT}/{core_paths.SAM3D_CKPT}"),),
                "device": (list(_support.DEVICES), {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_SAM3D",)
    RETURN_NAMES = ("sam3d",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, sam3d_source, checkpoint, device):
        source, _ = sources.require("sam3d", sam3d_source)
        root = core_paths.find_dir(core_paths.SAM3D_ROOT, (core_paths.FOLDER_PERCEPTION,))
        canonical = f"{core_paths.SAM3D_ROOT}/{core_paths.SAM3D_CKPT}"
        ckpt = _support.resolve_model_file(core_paths.FOLDER_PERCEPTION, checkpoint, canonical)
        ckpt = _support.require(ckpt, "SAM 3D Body checkpoint not found")
        mhr = os.path.join(os.path.dirname(ckpt), "assets", "mhr_model.pt")
        if not os.path.isfile(mhr) and root is not None:
            mhr = os.path.join(str(root), "assets", "mhr_model.pt")
        mhr = _support.require(mhr if os.path.isfile(mhr) else None,
                              "assets/mhr_model.pt next to the SAM 3D Body checkpoint is required")
        target = _support.torch_device(device)
        key = ("sam3d", source, os.path.abspath(ckpt), str(target))
        cached = _cache.get(key)
        if cached is not None:
            return (cached,)
        return (_cache.put(key, load_sam3d(source, ckpt, mhr, device=target)),)


def _camera_array(image, intrinsics, frames):
    """Per-frame 3x3 intrinsics; the image-derived default when nothing is wired."""
    if intrinsics is None:
        default = vggt_adapter.intrinsic_from_image(image[0].permute(2, 0, 1)).numpy()
        return np.repeat(default[None], frames, axis=0)
    camera = intrinsics if isinstance(intrinsics, np.ndarray) else intrinsics.numpy()
    if camera.ndim == 2:
        camera = np.repeat(camera[None], frames, axis=0)
    return camera


_WORKER_PROBLEMS = set()


def _worker_problem(stage, error):
    """Say once per stage why the child could not run, and where the work went."""
    if stage in _WORKER_PROBLEMS:
        return
    _WORKER_PROBLEMS.add(stage)
    print(f"  [worker] {stage}: running in this process instead: {error}")


def _extract_tokens(sam3d, frames, boxes, camera, hand_stride, on_progress, offload_after=False):
    """S3 seam: the token pass runs in the worker child, or here when it cannot.

    flowhmr_core/worker (docs/contracts/worker.md) owns the process: progress
    arrives as protocol events, the tokens and hand boxes cross back as one npz,
    and the resident child keeps the 3.5 GB of weights loaded for the next prompt.
    This process still holds its own copy - the loader ran - so it is evicted
    first: two of them do not fit on an 8 GB card.  With no child to be had, the
    same call runs here on the device it was on, and the reason is printed once.
    """
    device = sam3d.device
    if worker_enabled():
        sam3d.cpu()
        try:
            with worker_jobs.sam3d(sam3d, frames, boxes, camera, hand_stride,
                                   offload=offload_after) as job:
                event = worker_run(job, worker_jobs.progress(on_progress),
                                   cancel=worker_interrupted)
            return worker_jobs.sam3d_result(event, sam3d.checkpoint)
        except WorkerUnavailable as error:
            _worker_problem("sam3d tokens", error)
    sam3d.activate(device)
    return extract_tokens(sam3d, frames, boxes, camera, hand_stride=hand_stride,
                          progress_callback=on_progress)


class SAM3DFeatureExtract:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sam3d": ("FLOWHMR_SAM3D",),
                "image": ("IMAGE",),
                "boxes": ("FLOWHMR_BOXES",),
                "hand_stride": ([1, 2, 4], {"default": 1,
                                            "tooltip": "Run the two hand decoders every N frames and interpolate the rest. 2-4 roughly halves to quarters the token cost on long clips."}),
            },
            "optional": {
                "intrinsics": ("FLOWHMR_INTRINSICS",),
                "offload_after": ("BOOLEAN", {"default": False,
                                              "tooltip": "Move SAM 3D Body weights back to CPU after extracting tokens."}),
            },
        }

    RETURN_TYPES = ("TENSOR", "TENSOR")
    RETURN_NAMES = ("tokens", "hand_boxes")
    FUNCTION = "extract"
    CATEGORY = CATEGORY

    def extract(self, sam3d, image, boxes, hand_stride, intrinsics=None, offload_after=False):
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        boxes = _support.boxes_to_xyxy(boxes, width, height).numpy()
        camera = _camera_array(image, intrinsics, len(frames))
        target = sam3d.device if sam3d.device.type != "cpu" else _support.torch_device("auto")
        sam3d.activate(target)
        pbar = _support.Progress(len(frames))
        try:
            result = _extract_tokens(sam3d, frames, boxes, camera, hand_stride, pbar.update,
                                     offload_after)
        finally:
            if offload_after:
                sam3d.cpu()
                _support.free_memory()
        return (result["tokens"], torch.from_numpy(result["hand_boxes"]))


class FlowHMRTokenCache:
    """SAM 3D tokens reused from disk when nothing that shapes them changed.

    A second run of the same shot should not spend 18 s and 3.5 GB of weights
    on numbers it already has.  The key covers the frames, the boxes, the
    intrinsics, the checkpoint, the hand stride and the build itself, so a hit
    means the stored tokens are the ones this build would have computed.  On a
    miss the model runs exactly as SAM 3D Body Tokens does and the result is
    written for the next prompt, with the report saying why the key was not
    there: nobody had run the clip, another build had, or its file is broken.

    Leave 'sam3d' unwired to read-only the cache: the loader is then not
    executed at all, which is what keeps a hit inside a gigabyte.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "boxes": ("FLOWHMR_BOXES",),
                "hand_stride": ([1, 2, 4], {"default": 1,
                                            "tooltip": "Run the two hand decoders every N frames and interpolate the rest. Part of the key: 1 and 2 give different tokens."}),
                "cache_key": ("STRING", {"default": "", "multiline": False,
                                         "tooltip": "Extra salt for the cache. Set it when two different graphs would otherwise share a shot."}),
            },
            "optional": {
                "sam3d": ("FLOWHMR_SAM3D", {"tooltip": "Wire it to compute on a miss. Unwired, a miss fails instead of loading the model."}),
                "intrinsics": ("FLOWHMR_INTRINSICS",),
                "offload_after": ("BOOLEAN", {"default": False,
                                              "tooltip": "Move SAM 3D Body weights back to CPU after computing tokens."}),
            },
        }

    RETURN_TYPES = ("TENSOR", "TENSOR", "STRING")
    RETURN_NAMES = ("tokens", "hand_boxes", "report")
    FUNCTION = "extract"
    CATEGORY = CATEGORY

    def extract(self, image, boxes, hand_stride, cache_key, sam3d=None, intrinsics=None, offload_after=False):
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        box_array = _support.boxes_to_xyxy(boxes, width, height).numpy()
        camera = _camera_array(image, intrinsics, len(frames))
        names = token_files.keys(frames, box_array, camera, _checkpoint(sam3d), hand_stride, cache_key)
        path = os.path.join(folder_paths.get_output_directory(), token_files.CACHE_DIR, f"{names['key']}.npz")
        # The second line of every report: which build asked, for which key, and what
        # came of it.  Without the build in the line a hit and a stale hit read alike.
        stamp = f"identity {names['identity'][:12]} | key {names['key'][:12]}"
        if os.path.isfile(path):
            payload, info = token_files.read(path)
            if info["frames"] != len(frames):
                raise ValueError(f"{stamp} | hit:no | reason:shape-mismatch | {path} holds "
                                 f"{info['frames']} frames, this clip has {len(frames)}: delete it, "
                                 "the next run computes it again")
            return (payload["tokens"], payload["hand_boxes"],
                    f"cache hit | {info['file']} ({info['size_kb']} KB) | {info['frames']} frames x "
                    f"{payload['tokens'].shape[-1]} | hand_stride {hand_stride} | created {info['created']} | "
                    f"{'sam3d wired but not run' if sam3d is not None else 'no model loaded'}\n"
                    f"{stamp} | hit:yes | reason:-")
        reason = token_files.why_miss(os.path.dirname(path), names)
        if sam3d is None:
            raise FileNotFoundError(
                f"{stamp} | hit:no | reason:{reason} | wire FlowHMR SAM 3D Body to compute it "
                f"(looked for {path})")
        target = sam3d.device if sam3d.device.type != "cpu" else _support.torch_device("auto")
        sam3d.activate(target)
        pbar = _support.Progress(len(frames))
        try:
            result = _extract_tokens(sam3d, frames, box_array, camera, hand_stride, pbar.update,
                                     offload_after)
        finally:
            if offload_after:
                sam3d.cpu()
        hand_pairs = torch.from_numpy(result["hand_boxes"])
        token_files.save(path, result["tokens"], hand_pairs, names=names)
        pruned = token_files.trim(os.path.dirname(path))
        _support.free_memory()
        return (result["tokens"], hand_pairs,
                f"cache miss | computed {len(frames)} frames | wrote {path} | "
                f"hand_stride {hand_stride}"
                + (f" | pruned {pruned} old file(s)" if pruned else "")
                + f"\n{stamp} | hit:no | reason:{reason}")


def _checkpoint(sam3d):
    """The weights the key is built on; the canonical file when nothing is wired."""
    if sam3d is not None:
        return sam3d.checkpoint
    found = core_paths.find_file(f"{core_paths.SAM3D_ROOT}/{core_paths.SAM3D_CKPT}",
                                 (core_paths.FOLDER_PERCEPTION,))
    return str(found) if found else ""


class FlowHMRBoxFromMask:
    """Derive a per-frame person box from a mask or coverage channel."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "padding": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_BOXES",)
    RETURN_NAMES = ("boxes",)
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, mask, threshold, padding):
        binary = (mask > threshold)
        height, width = binary.shape[-2], binary.shape[-1]
        boxes = []
        for index in range(binary.shape[0]):
            rows = torch.nonzero(binary[index].any(dim=1), as_tuple=False)
            columns = torch.nonzero(binary[index].any(dim=0), as_tuple=False)
            if rows.numel() == 0 or columns.numel() == 0:
                boxes.append([0.0, 0.0, float(width), float(height)])
                continue
            top, bottom = int(rows.min()), int(rows.max())
            left, right = int(columns.min()), int(columns.max())
            pad_w = (right - left) * padding
            pad_h = (bottom - top) * padding
            boxes.append([max(0.0, left - pad_w), max(0.0, top - pad_h),
                          min(float(width), right + pad_w), min(float(height), bottom + pad_h)])
        return (torch.tensor(boxes, dtype=torch.float32),)


class FlowHMRStaticCamera:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"frame_count": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 1})}}

    RETURN_TYPES = ("FLOWHMR_CAMERA",)
    RETURN_NAMES = ("camera",)
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, frame_count):
        return (vggt_adapter.static_camera(max(int(frame_count), 0)),)


class FlowHMRStaticCameraCheck:
    """Warn when a shot declared fixed actually drifts; upstream re-fits instead."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "threshold_pct": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 20.0, "step": 0.1,
                                            "tooltip": "Background drift allowed, as a percentage of the shorter frame side."}),
                "box": ("FLOWHMR_BOXES", {"tooltip": "Person box; corners inside it are ignored. Without it the outer 10% border is sampled."}),
            },
        }

    RETURN_TYPES = ("BOOLEAN", "FLOAT", "STRING")
    RETURN_NAMES = ("is_static", "shift_p95_px", "report")
    FUNCTION = "check"
    CATEGORY = CATEGORY

    def check(self, image, threshold_pct=1.5, box=None):
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        if box is not None:
            box = _support.boxes_to_xyxy(box, width, height).numpy()
        shift = static_check.background_shift(frames, threshold_pct=threshold_pct, box=box)
        if shift["status"] == "insufficient":
            report = "insufficient background corners: widen the shot or feed the person box"
        else:
            report = (f"background shift median {shift['median_px']:.2f}px, p95 {shift['p95_px']:.2f}px "
                      f"(limit {threshold_pct:.1f}% of {min(height, width)}px), "
                      f"{shift['fraction_moving'] * 100:.0f}% of frames moving: "
                      f"{'static' if shift['is_static'] else 'moving'}")
        return (shift["is_static"], float(shift["p95_px"]), report)


class FlowHMRVGGTCamera:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "vggt_source": ("STRING", {"default": "", "multiline": False,
                                           "tooltip": "Directory containing the vggt_omega package. Empty uses the bundled third_party/vggt-omega, then the old FlowHMR checkout."}),
                "checkpoint": (_support.model_choices(core_paths.FOLDER_PERCEPTION, core_paths.VGGT_CKPT),),
                "interval": ("INT", {"default": 1, "min": 1, "max": 32, "step": 1,
                                     "tooltip": "Run VGGT every N frames. Long clips are sampled more coarsely to stay inside the camera memory budget."}),
                "resolution": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 16}),
                "compact": ("BOOLEAN", {"default": True,
                                        "tooltip": "Keep linear/conv layers in bfloat16 and stage the camera head; needed under ~10 GB."}),
                "device": (list(_support.DEVICES), {"default": "auto"}),
            },
            "optional": {
                "offload_after": ("BOOLEAN", {"default": False,
                                              "tooltip": "Move VGGT-Omega weights back to CPU after estimation."}),
            },
        }

    RETURN_TYPES = ("FLOWHMR_CAMERA", "STRING")
    RETURN_NAMES = ("camera", "report")
    FUNCTION = "estimate"
    CATEGORY = CATEGORY

    def estimate(self, image, vggt_source, checkpoint, interval, resolution, compact, device, offload_after=False):
        source, _ = sources.require("vggt", vggt_source)
        target = _support.torch_device(device)
        path = _support.resolve_model_file(core_paths.FOLDER_PERCEPTION, checkpoint, core_paths.VGGT_CKPT)
        path = _support.require(path, "VGGT-Omega checkpoint not found")
        key = ("vggt", source, os.path.abspath(path), str(target), compact)
        if worker_enabled():
            held = _cache.get(key)
            if held is not None:
                held.cpu()          # the child loads its own copy of 4.3 GB
            try:
                with worker_jobs.vggt(_support.frames_view(image), source, path, str(target),
                                      compact=compact, interval=interval, resolution=resolution,
                                      offload=offload_after) as job:
                    event = worker_run(job, cancel=worker_interrupted)
                camera = worker_jobs.vggt_result(event)
                return (camera, vggt_adapter.camera_report(camera))
            except WorkerUnavailable as error:
                _worker_problem("vggt camera", error)
        model = _cache.get(key) or _cache.put(
            key, vggt_adapter.load_vggt(source, path, device=target, compact=compact))
        model.activate(target)
        frames = image.permute(0, 3, 1, 2).float()
        try:
            camera = vggt_adapter.estimate_camera(model, frames, interval=interval, image_resolution=resolution)
        finally:
            if offload_after:
                model.cpu()
                _support.free_memory()
        return (camera, vggt_adapter.camera_report(camera))


class FlowHMRCameraFeature:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"camera": ("FLOWHMR_CAMERA",)}}

    RETURN_TYPES = ("TENSOR", "STRING")
    RETURN_NAMES = ("camera_R", "report")
    FUNCTION = "encode"
    CATEGORY = CATEGORY

    def encode(self, camera):
        feature, report = vggt_adapter.camera_conditioning(camera)
        return (feature[None], report)


class FlowHMRFeatureAssemble:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tokens": ("TENSOR",),
                "camera_R": ("TENSOR",),
            },
        }

    RETURN_TYPES = ("FLOWHMR_FEATURE",)
    RETURN_NAMES = ("feature",)
    FUNCTION = "assemble"
    CATEGORY = CATEGORY

    def assemble(self, tokens, camera_R):
        tokens = tokens.float()
        if tokens.dim() == 3:
            tokens = tokens[0]
        frames = tokens.shape[0]
        camera = camera_R.float()
        if camera.dim() == 2:
            camera = camera.unsqueeze(0)
        if camera.shape[1] != frames:
            raise ValueError(f"camera_R has {camera.shape[1]} frames but tokens have {frames}")
        return ({"feature": tokens.unsqueeze(0), "camera_R": camera},)


class FlowHMRPersonCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "boxes": ("FLOWHMR_BOXES",),
                "size": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 32}),
                "expand": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 3.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOWHMR_BOXES")
    RETURN_NAMES = ("crops", "crop_boxes")
    FUNCTION = "crop"
    CATEGORY = CATEGORY

    def crop(self, image, boxes, size, expand):
        height, width = image.shape[1], image.shape[2]
        boxes = _support.boxes_to_xyxy(boxes, width, height)
        crops, used = [], []
        for index in range(image.shape[0]):
            box = _support.expand_box(boxes[min(index, boxes.shape[0] - 1)], expand, width, height)
            left, top = int(box[0]), int(box[1])
            right, bottom = max(int(box[2]), left + 1), max(int(box[3]), top + 1)
            patch = image[index, top:bottom, left:right].permute(2, 0, 1)[None]
            patch = torch.nn.functional.interpolate(patch, size=(size, size), mode="bilinear", align_corners=False)
            crops.append(patch[0])
            used.append(box)
        return (torch.stack(crops, dim=0).permute(0, 2, 3, 1), torch.tensor(used, dtype=torch.float32))


class FlowHMRIntrinsics:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (["auto_focal", "fov_degrees"], {"default": "auto_focal"}),
                "horizontal_fov": ("FLOAT", {"default": 60.0, "min": 5.0, "max": 170.0, "step": 0.5}),
            },
            "optional": {
                "camera": ("FLOWHMR_CAMERA",),
            },
        }

    RETURN_TYPES = ("FLOWHMR_INTRINSICS",)
    RETURN_NAMES = ("intrinsics",)
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, image, mode, horizontal_fov, camera=None):
        frames = int(image.shape[0])
        # A measured intrinsic is what the model conditions on; the image-based
        # fallbacks below only cover clips without a camera estimate.
        if camera is not None and camera.get("intrinsic") is not None:
            intrinsic = torch.as_tensor(camera["intrinsic"], dtype=torch.float32).reshape(3, 3)
            return (intrinsic.repeat(frames, 1, 1),)
        height, width = image.shape[1], image.shape[2]
        if mode == "auto_focal":
            return (vggt_adapter.intrinsic_from_image(image[0].permute(2, 0, 1)),)
        focal = (width * 0.5) / float(np.tan(np.radians(horizontal_fov) * 0.5))
        matrix = torch.tensor([[focal, 0.0, width / 2.0],
                               [0.0, focal, height / 2.0],
                               [0.0, 0.0, 1.0]], dtype=torch.float32)
        return (matrix,)