"""Perception nodes: person boxes, SAM 3D tokens, and source camera."""

import json
import os

import folder_paths
import numpy as np
import torch

from comfy_api.latest import io

from ..flowhmr_core import geocalib_adapter
from ..flowhmr_core import paths as core_paths
from ..flowhmr_core import sources
from ..flowhmr_core import static_check
from ..flowhmr_core import tokens as token_files
from ..flowhmr_core import tracker as person_tracker
from ..flowhmr_core import vram, vggt_adapter, yolo
from ..flowhmr_core.sam3d_adapter import LazySam3DBody, extract_tokens, load_sam3d
from ..flowhmr_core.worker import WorkerUnavailable, enabled as worker_enabled
from ..flowhmr_core.worker import interrupted as worker_interrupted
from ..flowhmr_core.worker import jobs as worker_jobs
from ..flowhmr_core.worker import run as worker_run
from . import _cache, _support

CATEGORY = "YSC/FlowHMR/Perception"
SELECTION = ("largest", "highest_score", "first")

YOLOX = io.Custom("FLOWHMR_YOLOX")
DETECTIONS = io.Custom("FLOWHMR_DETECTIONS")
BOXES = io.Custom("FLOWHMR_BOXES")
SAM3D = io.Custom("FLOWHMR_SAM3D")
INTRINSICS = io.Custom("FLOWHMR_INTRINSICS")
CAMERA = io.Custom("FLOWHMR_CAMERA")
FEATURE = io.Custom("FLOWHMR_FEATURE")
TENSOR = io.Custom("TENSOR")


class YOLOXLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="YOLOXLoader",
            display_name="YOLOX-L Loader",
            category=CATEGORY,
            inputs=[
                io.Combo.Input("checkpoint",
                               options=_support.model_choices(core_paths.FOLDER_PERCEPTION, core_paths.YOLOX_CKPT)),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto"),
                io.Combo.Input("bn_mode", options=["running", "batch"], default="running",
                               tooltip="running: the checkpoint's own BatchNorm statistics (correct and faster). batch: normalize per batch, only for mismatched checkpoints."),
            ],
            outputs=[
                YOLOX.Output("detector"),
            ],
        )

    @classmethod
    def execute(cls, checkpoint, device, bn_mode) -> io.NodeOutput:
        path = _support.resolve_model_file(core_paths.FOLDER_PERCEPTION, checkpoint, core_paths.YOLOX_CKPT)
        path = _support.require(path, f"yolox_l.pth not found under models/{core_paths.FOLDER_PERCEPTION}")
        target = _support.torch_device(device)
        key = ("yolox", os.path.abspath(path), str(target), bn_mode)
        cached = _cache.get(key)
        if cached is not None:
            return io.NodeOutput(cached)
        return io.NodeOutput(_cache.put(key, yolo.load_yolox_l(path, device=target, bn_mode=bn_mode)))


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


class FlowHMRPersonDetections(io.ComfyNode):
    """Every person box per frame, for the tracker rather than a single pick."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRPersonDetections",
            display_name="Person Detections (All)",
            category=CATEGORY,
            inputs=[
                YOLOX.Input("detector"),
                io.Image.Input("image"),
                io.Float.Input("score_threshold", default=0.35, min=0.01, max=1.0, step=0.01),
                io.Float.Input("iou_threshold", default=0.45, min=0.01, max=1.0, step=0.01),
                io.Int.Input("input_size", default=640, min=320, max=1280, step=32),
            ],
            outputs=[
                DETECTIONS.Output("detections"),
                io.String.Output("counts"),
            ],
        )

    @classmethod
    def execute(cls, detector, image, score_threshold, iou_threshold, input_size) -> io.NodeOutput:
        results = _detect_all(detector, image, score_threshold, iou_threshold, input_size)
        counts = [int(result["boxes"].shape[0]) for result in results]
        return io.NodeOutput(results, " ".join(str(count) for count in counts))


class PersonDetector(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PersonDetector",
            display_name="Person Detector (YOLOX-L)",
            category=CATEGORY,
            inputs=[
                YOLOX.Input("detector"),
                io.Image.Input("image"),
                io.Float.Input("score_threshold", default=0.35, min=0.01, max=1.0, step=0.01),
                io.Float.Input("iou_threshold", default=0.45, min=0.01, max=1.0, step=0.01),
                io.Combo.Input("select", options=list(SELECTION), default="largest"),
                io.Int.Input("input_size", default=640, min=320, max=1280, step=32),
            ],
            outputs=[
                BOXES.Output("boxes"),
                io.String.Output("detections_json"),
                io.Int.Output("frame_count"),
            ],
        )

    @classmethod
    def execute(cls, detector, image, score_threshold, iou_threshold, select, input_size) -> io.NodeOutput:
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
        return io.NodeOutput(torch.tensor(selected, dtype=torch.float32), json.dumps(summary), len(selected))


class FlowHMRManualBoxes(io.ComfyNode):
    """Hand-specified person box, for clips where the detector is not wanted."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRManualBoxes",
            display_name="Manual Person Box",
            category=CATEGORY,
            inputs=[
                io.Int.Input("frame_count", default=1, min=1, max=4096, step=1),
                io.Float.Input("x1", default=0.25, min=0.0, max=1.0, step=0.01),
                io.Float.Input("y1", default=0.05, min=0.0, max=1.0, step=0.01),
                io.Float.Input("x2", default=0.75, min=0.0, max=1.0, step=0.01),
                io.Float.Input("y2", default=0.98, min=0.0, max=1.0, step=0.01),
                io.Int.Input("width", default=640, min=16, max=8192, step=1),
                io.Int.Input("height", default=640, min=16, max=8192, step=1),
            ],
            outputs=[
                BOXES.Output("boxes"),
            ],
        )

    @classmethod
    def execute(cls, frame_count, x1, y1, x2, y2, width, height) -> io.NodeOutput:
        box = [x1 * width, y1 * height, x2 * width, y2 * height]
        return io.NodeOutput(torch.tensor([box] * max(int(frame_count), 1), dtype=torch.float32))


class FlowHMRPersonTracker(io.ComfyNode):
    """ByteTrack-style association so one person keeps the same box across frames."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRPersonTracker",
            display_name="Person Tracker (ByteTrack)",
            category=CATEGORY,
            inputs=[
                DETECTIONS.Input("detections"),
                io.Float.Input("high_threshold", default=0.5, min=0.05, max=1.0, step=0.01),
                io.Float.Input("low_threshold", default=0.1, min=0.01, max=0.9, step=0.01),
                io.Float.Input("iou_threshold", default=0.3, min=0.05, max=0.95, step=0.01),
                io.Int.Input("max_age", default=30, min=1, max=300, step=1),
                io.Combo.Input("select", options=["longest", "highest_score", "center_tallest", "index"], default="longest"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
                io.Int.Input("smooth_kernel", default=0, min=0, max=15, step=1, optional=True,
                             tooltip="Temporal median+smoothing window on tracked boxes to suppress single-frame jumps. 0 disables smoothing."),
            ],
            outputs=[
                BOXES.Output("boxes"),
                io.Int.Output("track_id"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, detections, high_threshold, low_threshold, iou_threshold, max_age, select, index,
                smooth_kernel=0) -> io.NodeOutput:
        tracks = person_tracker.associate(
            detections, high_threshold=high_threshold, low_threshold=low_threshold,
            iou_threshold=iou_threshold, max_age=int(max_age))
        boxes, track_id, report = person_tracker.pick(
            tracks, len(detections), select, int(index), smooth_kernel=int(smooth_kernel))
        return io.NodeOutput(boxes, track_id, json.dumps(report))


class SAM3DLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SAM3DLoader",
            display_name="SAM 3D Body Loader",
            category=CATEGORY,
            inputs=[
                io.String.Input("sam3d_source", default="", multiline=False,
                                tooltip="Directory containing the sam_3d_body package. Empty uses the bundled third_party/sam-3d-body, then the old FlowHMR checkout."),
                io.Combo.Input("checkpoint",
                               options=_support.model_choices(
                                   core_paths.FOLDER_PERCEPTION, f"{core_paths.SAM3D_ROOT}/{core_paths.SAM3D_CKPT}")),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto"),
            ],
            outputs=[
                SAM3D.Output("sam3d"),
            ],
        )

    @classmethod
    def execute(cls, sam3d_source, checkpoint, device) -> io.NodeOutput:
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
            return io.NodeOutput(cached)
        if worker_enabled():
            handle = LazySam3DBody(source, ckpt, mhr, device=target)
            return io.NodeOutput(_cache.put(key, handle))
        return io.NodeOutput(_cache.put(key, load_sam3d(source, ckpt, mhr, device=target)))


def _clip_pixels(views):
    """A clip as BCHW uint8: the pixels VGGT's preprocessing starts from."""
    return torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2)


def _camera_in_child(frames, source, path, device, compact, interval, resolution, offload):
    """The camera pass in the child, one budget down each time its samples do not fit.

    The sampling belongs to this side: a pass that does not fit is handed a coarser
    set of frames taken from the whole clip, so the fallback reads the same frames
    the pass would have picked by itself.  A child that thinned the frames it was
    given would sample a different set, and the numbers would move with the memory.
    """
    budgets = vggt_adapter.camera_budgets(device)
    for budget in budgets:
        with worker_jobs.vggt(frames, source, path, str(device), compact=compact,
                              interval=interval, budget=budget, resolution=resolution,
                              offload=offload) as job:
            event = worker_run(job, cancel=worker_interrupted)
            if event["fits"]:
                # The job's directory goes away when this block ends: read it here.
                return worker_jobs.vggt_result(event)
    raise vram.Budget(f"vggt camera pass: none of the sample budgets {budgets} fits")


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


def _boxes_for_sam3d(boxes, width, height):
    """Convert boxes, leaving virtual full-body crops outside the frame intact.

    Normalised and in-bounds pixel boxes keep the historical clamped conversion
    bit for bit.  A box that already leaves the frame is a virtual crop from
    `body_boxes.extrapolate_virtual_boxes` (for example ``y2 > height`` for legs
    below a waist-up shot), and clamping it would undo the extrapolation.
    """
    raw = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    if raw.numel() == 0:
        return _support.boxes_to_xyxy(raw, width, height)
    converted = _support.boxes_to_xyxy(raw, width, height, clamp=False)
    if float(raw.max()) <= 1.5:
        outside = bool(((raw < -0.01) | (raw > 1.01)).any())
    else:
        outside = bool(((converted[:, 0] < 0.0) | (converted[:, 1] < 0.0)
                        | (converted[:, 2] > width) | (converted[:, 3] > height)).any())
    return _support.boxes_to_xyxy(raw, width, height, clamp=not outside)


def _extract_tokens(sam3d, frames, boxes, camera, hand_stride, on_progress, offload_after=False, masks=None):
    """S3 seam: the token pass runs in the worker child, or here when it cannot.

    flowhmr_core/worker (docs/contracts/worker.md) owns the process: progress
    arrives as protocol events, the tokens and hand boxes cross back as one npz,
    and the resident child keeps the 3.5 GB of weights loaded for the next prompt.
    The loader may have left its own copy on the card, so it goes back to the CPU
    before the child starts: two of them do not fit on an 8 GB card, and staging
    them there on the way past only costs two 3.5 GB moves.  With no child to be
    had, the same call runs here on the device it was on, and the reason is
    printed once.
    """
    device = sam3d.device if sam3d.device.type != "cpu" else _support.torch_device("auto")
    if worker_enabled() and masks is None:
        sam3d.cpu()
        try:
            with worker_jobs.sam3d(sam3d, frames, boxes, camera, hand_stride,
                                   offload=offload_after, device=device) as job:
                event = worker_run(job, worker_jobs.progress(on_progress),
                                   cancel=worker_interrupted)
                # The job's directory goes away when this block ends: read it here.
                return worker_jobs.sam3d_result(event, sam3d.checkpoint)
        except WorkerUnavailable as error:
            _worker_problem("sam3d tokens", error)
    sam3d.activate(device)
    if masks is None:
        return extract_tokens(sam3d, frames, boxes, camera, hand_stride=hand_stride,
                              progress_callback=on_progress)
    return extract_tokens(sam3d, frames, boxes, camera, hand_stride=hand_stride,
                          progress_callback=on_progress, masks=masks)


class SAM3DFeatureExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SAM3DFeatureExtract",
            display_name="SAM 3D Body Tokens",
            category=CATEGORY,
            inputs=[
                SAM3D.Input("sam3d"),
                io.Image.Input("image"),
                BOXES.Input("boxes"),
                io.Combo.Input("hand_stride", options=[1, 2, 4], default=1,
                               tooltip="Run the two hand decoders every N frames and interpolate the rest. 2-4 roughly halves to quarters the token cost on long clips."),
                INTRINSICS.Input("intrinsics", optional=True),
                io.Boolean.Input("offload_after", default=False, optional=True,
                                 tooltip="Move SAM 3D Body weights back to CPU after extracting tokens."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Optional per-frame person silhouette mask (e.g. from SAM 2.1) passed to SAM 3D Body to isolate the subject from nearby dancers."),
            ],
            outputs=[
                TENSOR.Output("tokens"),
                TENSOR.Output("hand_boxes"),
            ],
        )

    @classmethod
    def execute(cls, sam3d, image, boxes, hand_stride, intrinsics=None, offload_after=False, mask=None) -> io.NodeOutput:
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        boxes = _boxes_for_sam3d(boxes, width, height).numpy()
        camera = _camera_array(image, intrinsics, len(frames))
        person_masks = None
        if mask is not None:
            person_masks = mask.unsqueeze(0) if mask.dim() == 2 else mask
            if person_masks.shape[0] == 1 and len(frames) > 1:
                person_masks = person_masks.expand(len(frames), -1, -1)
        pbar = _support.Progress(len(frames))
        try:
            result = _extract_tokens(sam3d, frames, boxes, camera, hand_stride, pbar.update,
                                     offload_after, masks=person_masks)
        finally:
            if offload_after:
                sam3d.cpu()
                _support.free_memory()
        return io.NodeOutput(result["tokens"], torch.from_numpy(result["hand_boxes"]))


class FlowHMRTokenCache(io.ComfyNode):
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
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRTokenCache",
            display_name="FlowHMR Token Cache",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                BOXES.Input("boxes"),
                io.Combo.Input("hand_stride", options=[1, 2, 4], default=1,
                               tooltip="Run the two hand decoders every N frames and interpolate the rest. Part of the key: 1 and 2 give different tokens."),
                io.String.Input("cache_key", default="", multiline=False,
                                tooltip="Extra salt for the cache. Set it when two different graphs would otherwise share a shot."),
                SAM3D.Input("sam3d", optional=True,
                            tooltip="Wire it to compute on a miss. Unwired, a miss fails instead of loading the model."),
                INTRINSICS.Input("intrinsics", optional=True),
                io.Boolean.Input("offload_after", default=False, optional=True,
                                 tooltip="Move SAM 3D Body weights back to CPU after computing tokens."),
            ],
            outputs=[
                TENSOR.Output("tokens"),
                TENSOR.Output("hand_boxes"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, image, boxes, hand_stride, cache_key, sam3d=None, intrinsics=None, offload_after=False) -> io.NodeOutput:
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        box_array = _boxes_for_sam3d(boxes, width, height).numpy()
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
            return io.NodeOutput(payload["tokens"], payload["hand_boxes"],
                                 f"cache hit | {info['file']} ({info['size_kb']} KB) | {info['frames']} frames x "
                                 f"{payload['tokens'].shape[-1]} | hand_stride {hand_stride} | created {info['created']} | "
                                 f"{'sam3d wired but not run' if sam3d is not None else 'no model loaded'}\n"
                                 f"{stamp} | hit:yes | reason:-")
        reason = token_files.why_miss(os.path.dirname(path), names)
        if sam3d is None:
            raise FileNotFoundError(
                f"{stamp} | hit:no | reason:{reason} | wire FlowHMR SAM 3D Body to compute it "
                f"(looked for {path})")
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
        return io.NodeOutput(result["tokens"], hand_pairs,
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


class FlowHMRBoxFromMask(io.ComfyNode):
    """Derive a per-frame person box from a mask or coverage channel."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRBoxFromMask",
            display_name="Person Box From Mask",
            category=CATEGORY,
            inputs=[
                io.Mask.Input("mask"),
                io.Float.Input("threshold", default=0.5, min=0.0, max=1.0, step=0.01),
                io.Float.Input("padding", default=0.1, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[
                BOXES.Output("boxes"),
            ],
        )

    @classmethod
    def execute(cls, mask, threshold, padding) -> io.NodeOutput:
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
        return io.NodeOutput(torch.tensor(boxes, dtype=torch.float32))


class FlowHMRStaticCamera(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRStaticCamera",
            display_name="Static Camera",
            category=CATEGORY,
            inputs=[
                io.Int.Input("frame_count", default=0, min=0, max=4096, step=1),
            ],
            outputs=[
                CAMERA.Output("camera"),
            ],
        )

    @classmethod
    def execute(cls, frame_count) -> io.NodeOutput:
        return io.NodeOutput(vggt_adapter.static_camera(max(int(frame_count), 0)))


class FlowHMRStaticCameraCheck(io.ComfyNode):
    """Warn when a shot declared fixed actually drifts; upstream re-fits instead."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRStaticCameraCheck",
            display_name="Static Camera Check (background motion)",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("threshold_pct", default=1.5, min=0.1, max=20.0, step=0.1, optional=True,
                               tooltip="Background drift allowed, as a percentage of the shorter frame side."),
                BOXES.Input("box", optional=True,
                            tooltip="Person box; corners inside it are ignored. Without it the outer 10% border is sampled."),
                DETECTIONS.Input("detections", optional=True,
                                 tooltip="All per-frame person detections; every detected person is masked out so side dancers do not read as camera motion."),
            ],
            outputs=[
                io.Boolean.Output("is_static"),
                io.Float.Output("shift_p95_px"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, image, threshold_pct=1.5, box=None, detections=None) -> io.NodeOutput:
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        if box is not None:
            box = _support.boxes_to_xyxy(box, width, height).numpy()
        shift = static_check.background_shift(frames, threshold_pct=threshold_pct, box=box, detections=detections)
        if shift["status"] == "insufficient":
            report = "insufficient background corners: widen the shot or feed the person box"
        else:
            report = (f"background shift median {shift['median_px']:.2f}px, p95 {shift['p95_px']:.2f}px "
                      f"(limit {threshold_pct:.1f}% of {min(height, width)}px), "
                      f"{shift['fraction_moving'] * 100:.0f}% of frames moving: "
                      f"{'static' if shift['is_static'] else 'moving'}")
        if shift["has_cut"]:
            report += f" | scene cut at frames {shift['cut_frames']}"
        return io.NodeOutput(shift["is_static"], float(shift["p95_px"]), report)


class FlowHMRVGGTCamera(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRVGGTCamera",
            display_name="VGGT Camera Estimate",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.String.Input("vggt_source", default="", multiline=False,
                                tooltip="Directory containing the vggt_omega package. Empty uses the bundled third_party/vggt-omega, then the old FlowHMR checkout."),
                io.Combo.Input("checkpoint",
                               options=_support.model_choices(core_paths.FOLDER_PERCEPTION, core_paths.VGGT_CKPT)),
                io.Int.Input("interval", default=1, min=1, max=32, step=1,
                             tooltip="Run VGGT every N frames. Long clips are sampled more coarsely to stay inside the camera memory budget."),
                io.Int.Input("resolution", default=512, min=256, max=1024, step=16),
                io.Boolean.Input("compact", default=True,
                                 tooltip="Keep linear/conv layers in bfloat16 and stage the camera head; needed under ~10 GB."),
                io.Combo.Input("device", options=list(_support.DEVICES), default="auto"),
                io.Boolean.Input("offload_after", default=False, optional=True,
                                 tooltip="Move VGGT-Omega weights back to CPU after estimation."),
                io.Boolean.Input("gravity_align", default=False, optional=True,
                                 tooltip="Estimate camera roll/pitch via bundled GeoCalib and attach gravity_R to CAMERA for downstream floor/gravity alignment."),
            ],
            outputs=[
                CAMERA.Output("camera"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, image, vggt_source, checkpoint, interval, resolution, compact, device,
                offload_after=False, gravity_align=False) -> io.NodeOutput:
        source, _ = sources.require("vggt", vggt_source)
        target = _support.torch_device(device)
        path = _support.resolve_model_file(core_paths.FOLDER_PERCEPTION, checkpoint, core_paths.VGGT_CKPT)
        path = _support.require(path, "VGGT-Omega checkpoint not found")
        key = ("vggt", source, os.path.abspath(path), str(target), compact)
        views = _support.frames_view(image)
        if worker_enabled():
            held = _cache.get(key)
            if held is not None:
                held.cpu()          # the child loads its own copy of 4.3 GB
            try:
                camera = _camera_in_child(views, source, path, target,
                                          compact, interval, resolution, offload_after)
                if gravity_align:
                    _attach_gravity(camera, views, target, offload_after)
                return io.NodeOutput(camera, vggt_adapter.camera_report(camera))
            except WorkerUnavailable as error:
                _worker_problem("vggt camera", error)
        model = _cache.get(key) or _cache.put(
            key, vggt_adapter.load_vggt(source, path, device=target, compact=compact))
        model.activate(target)
        # The same pixels frames_view hands every other node, and the pass picks
        # its own samples here: with the clip in hand there is nothing to thin.
        frames = _clip_pixels(views)
        try:
            camera = vggt_adapter.estimate_camera(model, frames, interval=interval,
                                                  image_resolution=resolution)
        finally:
            if offload_after:
                model.cpu()
                _support.free_memory()
        if gravity_align:
            _attach_gravity(camera, views, target, offload_after)
        return io.NodeOutput(camera, vggt_adapter.camera_report(camera))


def _attach_gravity(camera, views, target, offload_after=False):
    geo_source, _ = sources.require("geocalib", "")
    geo_ckpt = _support.resolve_model_file(core_paths.FOLDER_PERCEPTION, None, core_paths.GEOCALIB_CKPT)
    geo_ckpt = _support.require(geo_ckpt, f"GeoCalib checkpoint not found under models/{core_paths.FOLDER_PERCEPTION}")
    geo_key = ("geocalib", geo_source, os.path.abspath(geo_ckpt), str(target))
    geo_model = _cache.get(geo_key) or _cache.put(
        geo_key, geocalib_adapter.load_geocalib(geo_source, geo_ckpt, device=target))
    geo_model.activate(target)
    try:
        gravity = geocalib_adapter.estimate_gravity(geo_model, views)
    finally:
        if offload_after:
            geo_model.cpu()
            _support.free_memory()
    camera["gravity_R"] = gravity["R_align"]
    camera["roll_deg"] = gravity["roll_deg"]
    camera["pitch_deg"] = gravity["pitch_deg"]


class FlowHMRCameraFeature(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRCameraFeature",
            display_name="Camera To Feature",
            category=CATEGORY,
            inputs=[
                CAMERA.Input("camera"),
            ],
            outputs=[
                TENSOR.Output("camera_R"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, camera) -> io.NodeOutput:
        feature, report = vggt_adapter.camera_conditioning(camera)
        return io.NodeOutput(feature[None], report)


class FlowHMRFeatureAssemble(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRFeatureAssemble",
            display_name="Assemble FlowHMR Feature",
            category=CATEGORY,
            inputs=[
                TENSOR.Input("tokens"),
                TENSOR.Input("camera_R"),
            ],
            outputs=[
                FEATURE.Output("feature"),
            ],
        )

    @classmethod
    def execute(cls, tokens, camera_R) -> io.NodeOutput:
        tokens = tokens.float()
        if tokens.dim() == 3:
            tokens = tokens[0]
        frames = tokens.shape[0]
        camera = camera_R.float()
        if camera.dim() == 2:
            camera = camera.unsqueeze(0)
        if camera.shape[1] != frames:
            raise ValueError(f"camera_R has {camera.shape[1]} frames but tokens have {frames}")
        return io.NodeOutput({"feature": tokens.unsqueeze(0), "camera_R": camera})


class FlowHMRPersonCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRPersonCrop",
            display_name="Person Crop",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                BOXES.Input("boxes"),
                io.Int.Input("size", default=512, min=64, max=2048, step=32),
                io.Float.Input("expand", default=1.2, min=1.0, max=3.0, step=0.05),
            ],
            outputs=[
                io.Image.Output("crops"),
                BOXES.Output("crop_boxes"),
            ],
        )

    @classmethod
    def execute(cls, image, boxes, size, expand) -> io.NodeOutput:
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
        return io.NodeOutput(torch.stack(crops, dim=0).permute(0, 2, 3, 1), torch.tensor(used, dtype=torch.float32))


class FlowHMRIntrinsics(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRIntrinsics",
            display_name="Camera Intrinsics",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("mode", options=["auto_focal", "fov_degrees"], default="auto_focal"),
                io.Float.Input("horizontal_fov", default=60.0, min=5.0, max=170.0, step=0.5),
                CAMERA.Input("camera", optional=True),
            ],
            outputs=[
                INTRINSICS.Output("intrinsics"),
            ],
        )

    @classmethod
    def execute(cls, image, mode, horizontal_fov, camera=None) -> io.NodeOutput:
        frames = int(image.shape[0])
        # A measured intrinsic is what the model conditions on; the image-based
        # fallbacks below only cover clips without a camera estimate.
        if camera is not None and camera.get("intrinsic") is not None:
            raw = torch.as_tensor(camera["intrinsic"], dtype=torch.float32)
            if raw.ndim == 3:
                if raw.shape[0] >= frames:
                    return io.NodeOutput(raw[:frames])
                pad = raw[-1:].repeat(frames - raw.shape[0], 1, 1)
                return io.NodeOutput(torch.cat([raw, pad], dim=0))
            return io.NodeOutput(raw.reshape(3, 3).repeat(frames, 1, 1))
        height, width = image.shape[1], image.shape[2]
        if mode == "auto_focal":
            return io.NodeOutput(vggt_adapter.intrinsic_from_image(image[0].permute(2, 0, 1)))
        focal = (width * 0.5) / float(np.tan(np.radians(horizontal_fov) * 0.5))
        matrix = torch.tensor([[focal, 0.0, width / 2.0],
                               [0.0, focal, height / 2.0],
                               [0.0, 0.0, 1.0]], dtype=torch.float32)
        return io.NodeOutput(matrix)
