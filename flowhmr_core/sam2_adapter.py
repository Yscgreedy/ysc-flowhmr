"""SAM 2.1 video segmentation: one identity per person through a crossing.

Ported from the desktop runtime module sam2_crossing_inputs (Apache-2.0).  What
survives here: one anchor frame carrying one box per person, a forward and a
backward propagation pass, and bit-packed masks so a long clip stays small.
What was dropped: the on-disk provenance manifest, the ByteTrack fragment merge
and the worker subprocess - ComfyUI already holds the frames and the graph
carries the result to the next node.
"""

import contextlib
import os
import shutil
import tempfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import vram

# sam2.1_hiera_small is the checkpoint the desktop runtime ships for this job.
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
MAX_PEOPLE = 6
# A mask smaller than this carries no body evidence.
MIN_MASK_PIXELS = 64


def load_predictor(checkpoint, device):
    target = torch.device(device)
    if target.type == "cuda":
        vram.require(Path(checkpoint).stat().st_size, f"SAM 2.1 {Path(checkpoint).name}", target)
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(SAM2_CONFIG, str(checkpoint), device=str(target))
    return predictor.eval()


def _write_frames(frames, directory, frame_format="png"):
    """Write the clip where SAM 2.1 looks for it; return the bytes it occupies.

    SAM 2.1 only picks up a folder of `*.jpg` and leaves the decoding to OpenCV,
    which sniffs the format from the file contents.  Storing the lossless PNG
    under that suffix is what makes the lossless path reachable at all - the
    masks then come out of the frames themselves instead of a re-encode of them,
    which matters because the mask boxes drive the estimator's crops downstream.
    """
    jpeg = frame_format == "jpeg95"
    encoder = ".jpg" if jpeg else ".png"
    encoding = [cv2.IMWRITE_JPEG_QUALITY, 95] if jpeg else [cv2.IMWRITE_PNG_COMPRESSION, 1]

    def _encode_one(item):
        index, frame = item
        encoded, data = cv2.imencode(encoder, frame[:, :, ::-1], encoding)
        if not encoded:
            raise RuntimeError(f"SAM 2.1 could not take frame {index} as {frame_format}")
        (directory / f"{index:05d}.jpg").write_bytes(data)   # the suffix SAM 2.1 globs
        return data.nbytes

    items = list(enumerate(frames))
    if len(items) <= 1:
        return sum(_encode_one(item) for item in items)
    workers = min(8, os.cpu_count() or 4, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(_encode_one, items))


@contextlib.contextmanager
def _no_progress():
    """SAM 2.1 draws tqdm bars on stderr; a ComfyUI server log wants none of that."""
    import tqdm.std
    original = tqdm.std.tqdm.__init__

    def quiet(self, *args, **kwargs):
        kwargs["disable"] = True
        original(self, *args, **kwargs)

    tqdm.std.tqdm.__init__ = quiet
    try:
        yield
    finally:
        tqdm.std.tqdm.__init__ = original


def _autocast(predictor, precision):
    if precision == "bfloat16" and str(predictor.device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@contextlib.contextmanager
def _frame_files(frames, frame_dir, frame_format):
    """The folder SAM 2.1 reads the clip from, and whether this call owns it.

    A caller that already keeps the frames on disk hands its folder over and
    nothing is written here.  Otherwise the clip goes out once - as lossless PNG
    unless asked for otherwise - and the temporary folder is gone when the block
    ends.  The label travels with the folder so the report can say which frames
    the masks were computed on.
    """
    if frame_dir is not None:
        yield Path(frame_dir), "frame_dir", 0
        return
    root = Path(tempfile.mkdtemp(prefix="flowhmr-sam2-"))
    try:
        yield root, frame_format, _write_frames(frames, root, frame_format)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _supports_memory_state(predictor):
    return hasattr(predictor, "image_size") and callable(getattr(predictor, "_get_image_feature", None))


def _prepare_memory_images(frames, image_size, compute_device, offload_video_to_cpu):
    """Resize and normalize RGB uint8 frames directly in memory without PNG disk I/O."""
    total = len(frames)
    device = torch.device(compute_device)
    target_device = torch.device("cpu") if offload_video_to_cpu else device
    images = torch.empty((total, 3, image_size, image_size), dtype=torch.float32, device=target_device)
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32, device=device).view(1, 3, 1, 1)
    chunk_size = 8
    with torch.inference_mode():
        for start in range(0, total, chunk_size):
            stop = min(start + chunk_size, total)
            chunk = torch.from_numpy(np.stack(frames[start:stop])).to(device=device, dtype=torch.float32)
            chunk = chunk.permute(0, 3, 1, 2).div_(255.0)
            resized = F.interpolate(chunk, size=(image_size, image_size), mode="bilinear",
                                    align_corners=False, antialias=True)
            resized.sub_(mean).div_(std)
            images[start:stop] = resized.cpu() if offload_video_to_cpu else resized
    return images


def _init_state_from_memory(predictor, images, height, width, offload_video_to_cpu, offload_state_to_cpu):
    """Build SAM 2.1 inference_state from pre-resized in-memory video tensors."""
    compute_device = torch.device(getattr(predictor, "device", "cpu"))
    inference_state = {
        "images": images,
        "num_frames": len(images),
        "offload_video_to_cpu": offload_video_to_cpu,
        "offload_state_to_cpu": offload_state_to_cpu,
        "video_height": int(height),
        "video_width": int(width),
        "device": compute_device,
        "storage_device": torch.device("cpu") if offload_state_to_cpu else compute_device,
        "point_inputs_per_obj": {},
        "mask_inputs_per_obj": {},
        "cached_features": {},
        "constants": {},
        "obj_id_to_idx": OrderedDict(),
        "obj_idx_to_id": OrderedDict(),
        "obj_ids": [],
        "output_dict_per_obj": {},
        "temp_output_dict_per_obj": {},
        "frames_tracked_per_obj": {},
    }
    predictor._get_image_feature(inference_state, frame_idx=0, batch_size=1)
    return inference_state


def segment(predictor, frames, anchor, boxes, precision="bfloat16", frame_dir=None,
            frame_format="memory"):
    """Propagate one box per person from the anchor frame in both directions.

    Returns packed masks (people, frames, bits), per-frame mask boxes and areas,
    plus the frame source the masks came out of.
    """
    if frame_dir is None and frame_format == "memory" and _supports_memory_state(predictor):
        offload_video = _offload_video_to_cpu(predictor, len(frames))
        compute_device = getattr(predictor, "device", "cpu")
        images = _prepare_memory_images(frames, int(predictor.image_size), compute_device, offload_video)
        return _propagate(predictor, frames, (images, "memory", 0, offload_video), anchor, boxes, precision)
    disk_format = "png" if frame_format == "memory" else frame_format
    with _frame_files(frames, frame_dir, disk_format) as files:
        root, frame_source, frame_bytes = files
        return _propagate(predictor, frames, (root, frame_source, frame_bytes, None), anchor, boxes, precision)


def segment_with_fallback(predictor, frames, anchor, boxes, precision="bfloat16",
                          frame_format="memory"):
    """bf16 is an optimisation, not a requirement: retry once in fp32 without re-encoding frames."""
    if frame_format == "memory" and _supports_memory_state(predictor):
        offload_video = _offload_video_to_cpu(predictor, len(frames))
        compute_device = getattr(predictor, "device", "cpu")
        images = _prepare_memory_images(frames, int(predictor.image_size), compute_device, offload_video)
        source = (images, "memory", 0, offload_video)
        try:
            return _propagate(predictor, frames, source, anchor, boxes, precision)
        except RuntimeError:
            if precision != "bfloat16":
                raise
        return _propagate(predictor, frames, source, anchor, boxes, "float32")
    disk_format = "png" if frame_format == "memory" else frame_format
    with _frame_files(frames, None, disk_format) as files:
        root, frame_source, frame_bytes = files
        source = (root, frame_source, frame_bytes, None)
        try:
            return _propagate(predictor, frames, source, anchor, boxes, precision)
        except RuntimeError:
            if precision != "bfloat16":
                raise
        return _propagate(predictor, frames, source, anchor, boxes, "float32")


def _offload_video_to_cpu(predictor, total_frames):
    """Keep video tensors on CUDA when free VRAM fits resized frames plus headroom."""
    device = getattr(predictor, "device", "cpu")
    if str(device).startswith("cpu"):
        return False
    # SAM 2.1 stores resized float32 (3, 1024, 1024) frames (~12 MB/frame); keep 1.5 GB headroom.
    need = int(total_frames) * 3 * 1024 * 1024 * 4 + (1536 << 20)
    try:
        return not vram.reserve(need, device)
    except RuntimeError:
        return True


def _propagate(predictor, frames, source, anchor, boxes, precision):
    source_data, frame_source, frame_bytes, preset_offload = source
    total = len(frames)
    height, width = frames[0].shape[:2]
    count = len(boxes)
    packed = np.zeros((count, total, (width * height + 7) // 8), dtype=np.uint8)
    mask_boxes = np.full((count, total, 4), np.nan, dtype=np.float32)
    areas = np.zeros((count, total), dtype=np.int64)
    seen = np.zeros(total, dtype=bool)
    offload_video = _offload_video_to_cpu(predictor, total) if preset_offload is None else preset_offload
    directions = (False,) if int(anchor) <= 0 else (False, True)
    state = None
    try:
        with torch.inference_mode(), _autocast(predictor, precision), _no_progress():
            if frame_source == "memory":
                state = _init_state_from_memory(predictor, source_data, height, width,
                                                offload_video_to_cpu=offload_video,
                                                offload_state_to_cpu=True)
            else:
                state = predictor.init_state(video_path=str(source_data), offload_video_to_cpu=offload_video,
                                             offload_state_to_cpu=True)
            for object_id, box in enumerate(boxes, 1):
                predictor.add_new_points_or_box(state, frame_idx=int(anchor), obj_id=object_id,
                                                box=np.asarray(box, dtype=np.float32))
            for reverse in directions:
                for frame, object_ids, logits in predictor.propagate_in_video(
                        state, start_frame_idx=int(anchor), reverse=reverse):
                    for object_id, logit in zip(object_ids, logits):
                        mask = (logit > 0).cpu().numpy().reshape(height, width)
                        index = int(object_id) - 1
                        packed[index, frame] = np.packbits(mask.reshape(-1))
                        rows, columns = np.nonzero(mask)
                        if rows.size:
                            mask_boxes[index, frame] = [columns.min(), rows.min(),
                                                        columns.max() + 1, rows.max() + 1]
                            areas[index, frame] = rows.size
                    seen[frame] = True
        missing = int(np.count_nonzero(~seen))
        if missing:
            raise RuntimeError(f"SAM 2.1 left {missing} of {total} frames untracked")
        return {"packed": packed, "mask_boxes": mask_boxes, "areas": areas, "width": int(width),
                "height": int(height), "anchor": int(anchor), "frames": int(total),
                "precision": precision, "frame_source": frame_source,
                "frame_bytes": int(frame_bytes)}
    finally:
        if state is not None:
            predictor.reset_state(state)


def unpack(packed_row, width, height):
    return np.unpackbits(packed_row, count=width * height).reshape(height, width).astype(bool)


def frame_mask(segments, person, frame):
    """One person's mask for one frame, at video resolution."""
    return unpack(segments["packed"][person, frame], segments["width"], segments["height"])


def foreign_fraction(segments):
    """Per person, per frame: how much of its box somebody else's mask covers."""
    count, total = segments["areas"].shape
    result = np.zeros((count, total), dtype=np.float32)
    for frame in range(total):
        masks = [frame_mask(segments, index, frame) for index in range(count)]
        for index in range(count):
            box = segments["mask_boxes"][index, frame]
            if not np.isfinite(box).all():
                continue
            left, top, right, bottom = [int(round(value)) for value in box]
            own = masks[index][top:bottom, left:right]
            alien = np.zeros_like(own)
            for other in range(count):
                if other != index:
                    alien |= masks[other][top:bottom, left:right]
            covered = np.count_nonzero(own | alien)
            if covered:
                result[index, frame] = np.count_nonzero(alien & ~own) / covered
    return result


def guard_collisions(segments, min_iou=0.7, min_cover=0.85, consecutive=3):
    """Refuse masks where two objects claim the same body on the same frames.

    Mask IoU cannot settle every crossing, but two objects covering one person
    means the identities are already mixed, and every frame after that point
    belongs to the wrong person.  Upstream fails the whole run at that point
    instead of exporting a plausible-looking clip of somebody else.
    """
    count, total = segments["areas"].shape
    if count < 2:
        return {"frames": 0, "worst_iou": 0.0, "worst_cover": 0.0}
    worst_iou = worst_cover = 0.0
    run = 0
    for frame in range(total):
        hit = False
        masks_at = {}
        for first in range(count):
            box = segments["mask_boxes"][first, frame]
            if not np.isfinite(box).all():
                continue
            for second in range(first + 1, count):
                other = segments["mask_boxes"][second, frame]
                if not np.isfinite(other).all():
                    continue
                if (box[2] <= other[0] or other[2] <= box[0]
                        or box[3] <= other[1] or other[3] <= box[1]):
                    continue
                first_mask = masks_at.get(first)
                if first_mask is None:
                    first_mask = masks_at[first] = frame_mask(segments, first, frame)
                second_mask = masks_at.get(second)
                if second_mask is None:
                    second_mask = masks_at[second] = frame_mask(segments, second, frame)
                shared = int(np.count_nonzero(first_mask & second_mask))
                if not shared:
                    continue
                first_area, second_area = int(segments["areas"][first, frame]), int(segments["areas"][second, frame])
                iou = shared / max(first_area + second_area - shared, 1)
                cover = shared / max(min(first_area, second_area), 1)
                worst_iou, worst_cover = max(worst_iou, iou), max(worst_cover, cover)
                hit = hit or (iou > min_iou and cover > min_cover)
        run = run + 1 if hit else 0
        if run >= consecutive:
            raise RuntimeError(
                f"SAM 2.1 gave two people the same body for {consecutive} frames ending at {frame} "
                f"(IoU {worst_iou:.2f}, overlap {worst_cover:.2f}); pick a cleaner anchor frame")
    return {"frames": total, "worst_iou": worst_iou, "worst_cover": worst_cover}


def reliability(segments, foreign, max_foreign=0.30):
    """Full-body visibility per person and frame.

    A frame is reliable when the mask is a body-shaped silhouette (fill ratio,
    arm-span aspect), somebody else is not covering it, and it is not a short
    fragment compared with this person's median full-body height.
    """
    boxes, areas = segments["mask_boxes"], segments["areas"]
    count, total = areas.shape
    flags = np.zeros((count, total), dtype=bool)
    for index in range(count):
        box = boxes[index]
        size = box[:, 2:] - box[:, :2]
        height, width = size[:, 1], size[:, 0]
        valid = np.isfinite(box).all(axis=1) & (height > 0) & (width > 0)
        aspect = width / np.maximum(height, 1e-6)
        fill = areas[index] / np.maximum(width * height, 1.0)
        candidate = (valid & (areas[index] >= MIN_MASK_PIXELS) & (fill > 0.25)
                     & (aspect > 0.22) & (aspect < 1.10))
        if not candidate.any():
            continue
        reference = float(np.median(height[candidate]))
        flags[index] = candidate & (foreign[index] < max_foreign) & (height > 0.80 * reference)
    return flags


def choose_anchor(segment_boxes, frame_count):
    """The most separated frame in the opening stretch, so identities start apart."""
    count = segment_boxes.shape[0]
    if count < 2:
        return 0
    limit = min(frame_count, 24)
    best, best_score = 0, -1.0
    for frame in range(limit):
        boxes = segment_boxes[:, frame, :]
        if not np.isfinite(boxes).all():
            continue
        score = min(separation(boxes[i], boxes[j])
                    for i in range(count) for j in range(i + 1, count))
        if score > best_score:
            best, best_score = frame, score
    return int(best)


def separation(first, second):
    intersection = float(np.prod(np.maximum(
        0, np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2]))))
    area_a = float(np.prod(first[2:] - first[:2]))
    area_b = float(np.prod(second[2:] - second[:2]))
    iou = intersection / max(area_a + area_b - intersection, 1.0)
    distance = float(np.linalg.norm((first[:2] + first[2:] - second[:2] - second[2:]) / 2))
    height = max((first[3] - first[1] + second[3] - second[1]) / 2, 1.0)
    return distance / height - 0.5 * iou
