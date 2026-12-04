"""The only place in this pack that asks whether there is room.

ComfyUI already tracks VRAM across every loaded model.  A budget counted by hand
next to it disagrees with the truth and frees the wrong things, so every number
here comes from comfy.model_management when it is importable and from torch
otherwise.  Nodes ask this module and act on the answer; none of them keep their
own counter.

    import flowhmr_core.vram as vram
    vram.info()["free"]             # bytes ComfyUI says are available
    vram.reserve(3_600_000_000)     # True when that fits, after one cache drop
    for level, admitted in vram.plan(LADDER, measure):
        ...                         # first admitted level is the one to run

    vram.require(1.9e9, "the FlowHMR checkpoint")   # loader: ask or refuse in words
    level, result, notes = vram.climb("hamer hands", LADDER, run)  # ladder + OOM retry

Contract: docs/contracts/vram.md.
"""

import torch

# Imported lazily: importing comfy.model_management at module scope initialises
# the device and registers atexit hooks, which a unit test must not trigger.
def _mm():
    """comfy.model_management, or None when this runs outside ComfyUI."""
    try:
        import comfy.model_management as mm
    except ImportError:
        return None
    return mm


def info(device=None):
    """Free and total bytes for one device, plus where the numbers came from.

    'free' is what ComfyUI can hand out, which counts the torch allocator's
    reserved-but-unused blocks.  torch.cuda.mem_get_info alone reports less and
    makes a run take the degraded path when it did not have to.
    """
    mm = _mm()
    if mm is not None:
        dev = mm.get_torch_device() if device is None else torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = mm.get_torch_device()
        free, torch_free = mm.get_free_memory(dev, torch_free_too=True)
        return {"free": int(free), "total": int(mm.get_total_memory(dev)),
                "torch_free": int(torch_free), "torch": torch.__version__,
                "source": "comfy", "device": str(dev)}
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device and comfy.model_management is not importable: "
                           "there is no budget to read")
    dev = torch.device(device or "cuda")
    free, total = torch.cuda.mem_get_info(dev)
    return {"free": int(free), "total": int(total), "torch_free": None,
            "torch": torch.__version__, "source": "torch", "device": str(dev)}


def soft_empty_cache():
    """Give the allocator's cached blocks back, the way ComfyUI does it."""
    mm = _mm()
    if mm is not None:
        mm.soft_empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def reserve(nbytes, device=None):
    """Whether nbytes fits now, after one cache drop when it did not.

    Nothing is allocated: a True answer is only worth as much as the next line of
    code being the allocation it was asked about.  Unloading models is not part
    of this decision - a stage that needs room to evict says so by calling
    comfy.model_management.free_memory itself.
    """
    need = int(nbytes)
    if need <= 0:
        return True
    if info(device)["free"] >= need:
        return True
    soft_empty_cache()
    return info(device)["free"] >= need


def plan(ladder, measure, device=None):
    """Yield (level, admitted) walking a ladder from roomy to small.

    'ladder' is ordered most-to-least demanding, and 'measure(level)' returns the
    bytes that level needs, or None when the level has no estimate (which is not
    an admission).  Every level tried is yielded so the caller can report the
    ladder it walked; the first admitted level ends the walk.  The level is not
    reserved here - the caller reserves it, because a reservation held across the
    generator would be stale by the time it is used.

    Concrete ladders belong to the stages that own the knobs; this is the shape
    they share.
    """
    for level in ladder:
        need = measure(level)
        admitted = need is not None and reserve(need, device)
        yield level, admitted
        if admitted:
            return


GIB = float(2 ** 30)


class Budget(Exception):
    """No rung fits and there is nothing left to trade.

    Deliberately not a RuntimeError: the stages here catch RuntimeError to retry
    a pass another way (SAM 2.1 falls back to float32 that way), and a budget
    answer is not that retry - it has to reach the user with its numbers.
    """


def _gib(nbytes):
    return f"{int(nbytes) / GIB:.2f} GiB"


def require(nbytes, what, device=None):
    """reserve(), or a Budget that names the number and the two ways out.

    For the stages with one number to hit and no smaller form: a checkpoint that
    either fits on this device or does not, a `.to(device)` with nowhere to go.
    A stage that can drop frames or a precision walks climb() instead.
    """
    if reserve(nbytes, device):
        return True
    # reserve() already dropped the cache when its first look was short, so this
    # read is the number the message quotes; a drop here would empty it twice.
    room = info(device)
    raise Budget(f"{what} needs {_gib(nbytes)} on {room['device']} and {_gib(room['free'])} "
                 f"is free after a cache drop: unload a model (FlowHMR Model Unload) "
                 f"or pick a smaller precision")


def climb(what, levels, run, measure=None, device=None):
    """Run 'run' at the roomiest rung of 'levels' that fits, stepping down on failure.

    Every stage here was doing the same three things by hand: ask how much room a
    rung needs, drop the cache when the answer is no, and step one rung down when
    the allocation still raises OutOfMemoryError - an estimate is not a
    measurement.  'levels' is ordered most-to-least demanding and holds the
    stage's own knob.  'measure' returns the bytes a rung needs, or None when the
    stage has no estimate for it: an unmeasured rung is tried, and only the OOM
    moves it down.

    Every rung that was skipped or that failed is printed here and returned in
    'notes', so the stage can repeat it in its report instead of leaving the user
    to grep the server log.  Returns (level, result, notes); raises Budget when no
    rung survived.
    """
    notes = []
    for index, level in enumerate(levels):
        need = None if measure is None else measure(level)
        if need is not None and not reserve(need, device):
            notes.append(f"at {level}: {_gib(need)} does not fit, {_gib(info(device)['free'])} free")
        else:
            try:
                result = run(level)
            except torch.cuda.OutOfMemoryError:
                soft_empty_cache()
                notes.append(f"at {level}: out of memory")
            else:
                if notes:
                    print(f"  [{what}] ran at {level} of {levels[0]}: " + "; ".join(notes))
                return level, result, notes
        print(f"  [{what}] {notes[-1]}")
    raise Budget(f"{what}: no rung of {tuple(levels)} fits (" + "; ".join(notes) + ")")
