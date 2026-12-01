"""Where a long shot is cut, and what the pieces share.

A FlowHMR checkpoint decodes at most max_frame frames at once (360 by
default), so a longer shot has to be cut.  The cut is not free: every segment
is decoded on its own, each decode decides where the root is, and neither saw
the frames on the other's side.  Neighbours therefore share a stretch of frames
for the seam pass (flowhmr_core/seam.py) to fade one into the other instead of
butting them together.

plan() is integers only: the sampler asks it how to slice, the report prints
explain(), and nothing here reads a model or a tensor, so a plan can be checked
against the frames a shot actually has before anything is decoded.
"""

DEFAULT_OVERLAP = 12
MIN_OVERLAP = 8


def plan(frames, max_frame, overlap=DEFAULT_OVERLAP):
    """The (start, stop) slices of a long shot: max_frame each, neighbours sharing overlap frames.

    Segment i starts max_frame - overlap frames after segment i-1, so the
    starts are equally spaced and nothing is decoded twice except the seam.
    A last slice no longer than the shared stretch adds no frame the slice
    before it does not already cover - the one before it already runs to the
    end - so it is merged back into it instead of decoded again.  One that adds
    a few frames but not a seam's worth is a stub too: it decodes the end of the
    clip with a dozen frames of context, and the slice before it takes that
    stretch and moves back to a whole window instead.
    """
    frames = int(frames)
    max_frame = int(max_frame)
    if frames < 1:
        raise ValueError(f"cannot cut a {frames} frame shot: a segment needs at least one frame")
    if max_frame < 1:
        raise ValueError(f"a segment of {max_frame} frames holds nothing to decode")
    shared = _shared(max_frame, overlap)
    if frames <= max_frame:
        return [(0, frames)]
    stride = max_frame - shared
    cuts = [(start, min(start + max_frame, frames)) for start in range(0, frames, stride)]
    while len(cuts) > 1 and cuts[-1][1] - cuts[-1][0] <= shared:
        cuts.pop()
    # The stub's stretch goes to the slice before it, which moves its own start
    # back to the last window its length allows.  It may only do that while it
    # still clears the slice before it by MIN_OVERLAP: a seam too short to fade
    # across costs more than a short last slice does.
    while len(cuts) > 2 and frames - cuts[-2][1] < shared:
        start, stop = cuts[-1]
        pulled = max(cuts[-2][0], stop - max_frame)
        if pulled >= start or cuts[-3][1] - pulled < MIN_OVERLAP:
            break
        cuts.pop()
        cuts[-1] = (pulled, stop)
    return cuts


def explain(plan):
    """One report line for a plan: how many slices, how much they share, what each adds."""
    if not plan:
        raise ValueError("cannot explain an empty segment plan")
    shared = plan[0][1] - plan[1][0] if len(plan) > 1 else 0
    added = [plan[0][1] - plan[0][0]]
    added += [stop - plan[index - 1][1] for index, (_, stop) in enumerate(plan[1:], start=1)]
    cuts = " ".join(f"[{start},{stop})" for start, stop in plan)
    return (f"{len(plan)} segment(s) | {plan[-1][1]} frames | overlap {shared} | new "
            + "/".join(str(count) for count in added) + f" | {cuts}")


def _shared(max_frame, overlap):
    """The overlap that is actually available: at least MIN_OVERLAP, one frame short of a segment.

    A segment has to add at least one frame of its own or there is nothing to
    decode, so an overlap can never reach max_frame; the floor of MIN_OVERLAP
    only gives way when a segment could not hold it.
    """
    return min(max(int(overlap), MIN_OVERLAP), max_frame - 1)
