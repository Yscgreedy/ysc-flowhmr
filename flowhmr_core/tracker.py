"""ByteTrack-style association for per-frame person detections.

FlowHMR's desktop build uses `supervision`'s ByteTrack.  That would add a
dependency for about a hundred lines of greedy IoU matching, so this is a
compact equivalent: high-confidence detections claim tracks first, low
confidence ones then recover tracks that lost their match, and a track survives
`max_age` missing frames before it is retired.
"""

from dataclasses import dataclass, field

import torch


@dataclass
class Track:
    track_id: int
    box: torch.Tensor
    score: float
    hits: int = 1
    missing: int = 0
    boxes: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    velocity: torch.Tensor = field(default_factory=lambda: torch.zeros(4))

    @property
    def seen(self):
        return sum(1 for entry in self.boxes if entry is not None)

    def predicted_box(self):
        if self.missing <= 0:
            return self.box
        # Damped constant-velocity shift of the box across missed frames so
        # brief occlusions of a walking person still match on reappearance.
        damp = 0.85 ** self.missing
        shift = self.velocity * (min(self.missing + 1, 5) * damp)
        shifted = self.box + shift
        width = (self.box[2] - self.box[0]).clamp_min(1.0)
        height = (self.box[3] - self.box[1]).clamp_min(1.0)
        cx = (shifted[0] + shifted[2]) * 0.5
        cy = (shifted[1] + shifted[3]) * 0.5
        return torch.stack([cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5])


def iou_matrix(boxes_a, boxes_b):
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros((int(boxes_a.shape[0]), int(boxes_b.shape[0])))
    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    left = torch.maximum(a[..., 0], b[..., 0])
    top = torch.maximum(a[..., 1], b[..., 1])
    right = torch.minimum(a[..., 2], b[..., 2])
    bottom = torch.minimum(a[..., 3], b[..., 3])
    intersection = (right - left).clamp_min(0) * (bottom - top).clamp_min(0)
    area_a = (a[..., 2] - a[..., 0]).clamp_min(0) * (a[..., 3] - a[..., 1]).clamp_min(0)
    area_b = (b[..., 2] - b[..., 0]).clamp_min(0) * (b[..., 3] - b[..., 1]).clamp_min(0)
    return intersection / (area_a + area_b - intersection).clamp_min(1e-6)


def _match(track_list, boxes, threshold):
    """Optimal IoU assignment via Hungarian algorithm; returns (pairs of positions, unclaimed detections)."""
    from scipy.optimize import linear_sum_assignment

    count = int(boxes.shape[0])
    if not track_list or count == 0:
        return [], list(range(count))
    overlap = iou_matrix(torch.stack([track.predicted_box() for track in track_list]), boxes)
    row_ind, col_ind = linear_sum_assignment((-overlap).cpu().numpy())
    pairs, used_dets = [], set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if float(overlap[r, c]) >= threshold:
            pairs.append((r, c))
            used_dets.add(c)
    return pairs, [index for index in range(count) if index not in used_dets]


def associate(frames, high_threshold=0.5, low_threshold=0.1, iou_threshold=0.3, max_age=30):
    """frames: list of {"boxes": (N,4), "scores": (N,)} -> list of Track."""
    tracks = []
    retired = []
    next_id = 0
    for frame_idx, detections in enumerate(frames):
        boxes = torch.as_tensor(detections["boxes"], dtype=torch.float32).reshape(-1, 4)
        scores = torch.as_tensor(detections["scores"], dtype=torch.float32).reshape(-1)
        strong = scores >= high_threshold
        weak = (scores >= low_threshold) & ~strong
        high_boxes, high_scores = boxes[strong], scores[strong]
        low_boxes = boxes[weak]

        pairs, free_high = _match(tracks, high_boxes, iou_threshold)
        claimed = set()
        for track_index, det_index in pairs:
            track = tracks[track_index]
            new_box = high_boxes[det_index]
            dt = max(1, track.missing + 1)
            step_vel = (new_box - track.box) / dt
            track.velocity = step_vel if track.hits == 1 else (0.6 * step_vel + 0.4 * track.velocity)
            track.box = new_box
            track.score = float(high_scores[det_index])
            track.hits += 1
            track.missing = 0
            claimed.add(track_index)

        # Second pass: weak detections only recover tracks that lost their match.
        remaining = [track for index, track in enumerate(tracks) if index not in claimed]
        pairs, _ = _match(remaining, low_boxes, iou_threshold * 0.5)
        for position, det_index in pairs:
            track = remaining[position]
            new_box = low_boxes[det_index]
            dt = max(1, track.missing + 1)
            step_vel = (new_box - track.box) / dt
            track.velocity = 0.6 * step_vel + 0.4 * track.velocity
            track.box = new_box
            track.missing = 0
            claimed.add(tracks.index(track))

        for index, track in enumerate(tracks):
            if index not in claimed:
                track.missing += 1

        for det_index in free_high:
            tracks.append(Track(
                next_id,
                high_boxes[det_index],
                float(high_scores[det_index]),
                boxes=[None] * frame_idx,
                scores=[0.0] * frame_idx,
            ))
            next_id += 1

        for track in tracks:
            track.boxes.append(None if track.missing else track.box.clone())
            track.scores.append(0.0 if track.missing else track.score)

        active = []
        for track in tracks:
            if track.missing <= max_age:
                active.append(track)
            else:
                retired.append(track)
        tracks = active
    return retired + tracks


def active_span(track, frames):
    """(start, stop) half-open interval where the track was actually detected."""
    seen = [index for index, entry in enumerate(track.boxes[:frames]) if entry is not None]
    if not seen:
        return 0, 0
    return seen[0], seen[-1] + 1


def paths(tracks, frames):
    """Densify each track over the clip; interior gaps interpolate linearly."""
    result = []
    for track in tracks:
        padded = list(track.boxes[:frames])
        if len(padded) < frames:
            padded.extend([None] * (frames - len(padded)))
        observed = [index for index, entry in enumerate(padded) if entry is not None]
        if not observed:
            result.append(torch.zeros((frames, 4), dtype=torch.float32))
            continue
        path = [None] * frames
        first = observed[0]
        for index in range(first + 1):
            path[index] = padded[first]
        for prev_idx, next_idx in zip(observed, observed[1:]):
            prev_box, next_box = padded[prev_idx], padded[next_idx]
            span = next_idx - prev_idx
            for index in range(prev_idx, next_idx + 1):
                alpha = (index - prev_idx) / span
                path[index] = prev_box * (1.0 - alpha) + next_box * alpha
        last = observed[-1]
        for index in range(last, frames):
            path[index] = padded[last]
        result.append(torch.stack(path))
    return result


def pick(tracks, frames, mode="longest", index=0):
    """Choose one track and return (boxes (T,4), track_id, report)."""
    if not tracks:
        raise ValueError("No track survives association; lower the score threshold or max_age")
    ordered = sorted(tracks, key=lambda track: track.track_id)
    if mode == "longest":
        chosen = max(tracks, key=lambda track: (track.seen, -track.track_id))
    elif mode == "highest_score":
        chosen = max(tracks, key=lambda track: sum(track.scores) / max(len(track.scores), 1))
    else:
        if index >= len(ordered):
            raise IndexError(f"only {len(ordered)} tracks, cannot pick {index}")
        chosen = ordered[index]
    all_paths = paths(tracks, frames)
    boxes = all_paths[tracks.index(chosen)]
    report = {
        "track_id": chosen.track_id,
        "seen": chosen.seen,
        "frames": frames,
        "active_span": list(active_span(chosen, frames)),
        "tracks": len(tracks),
        "all": [(track.track_id, track.seen) for track in ordered],
    }
    return boxes, chosen.track_id, report