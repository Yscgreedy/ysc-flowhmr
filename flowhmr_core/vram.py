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
