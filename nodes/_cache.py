"""Keyed cache for loaded FlowHMR models.

Loading the 1.8 GB checkpoint on every prompt would dominate runtime, so weights
stay resident per (scope, path, dtype, device) key.  One entry per scope: moving
a loader to another precision or device replaces the weights it was using rather
than keeping both.  The unload node drops them, and low-VRAM setups keep the
entry on CPU instead of dropping it entirely.
"""

import gc
from collections import OrderedDict

import torch

# A graph can hold eight scopes at once (model, base, body, sam3d, sam2, vggt,
# yolox, hamer).  The cap is a backstop for a run that walks through more
# parameter combinations than a workflow can hold.
MAX_CACHED_MODELS = 8

_CACHE: "OrderedDict[tuple, object]" = OrderedDict()


def get(key):
    value = _CACHE.get(key)
    if value is not None:
        _CACHE.move_to_end(key)
    return value


def put(key, value):
    _CACHE[key] = value
    _CACHE.move_to_end(key)
    _evict()
    return value


def _evict():
    """Keep the newest entry per scope, then hold the total under the cap.

    Nothing is moved to CPU here.  An entry another node still holds keeps
    working; one nobody holds is collected like any other object.  Moving it
    would turn a cache miss into a silent device mismatch in the middle of a
    graph.
    """
    newest = set()
    dropped = 0
    for key in list(_CACHE)[::-1]:
        if key[0] in newest:
            del _CACHE[key]
            dropped += 1
        else:
            newest.add(key[0])
    while len(_CACHE) > MAX_CACHED_MODELS:
        _CACHE.popitem(last=False)
        dropped += 1
    if dropped:
        gc.collect()


def drop(prefix=None):
    removed = []
    for key in list(_CACHE):
        if prefix is None or key[0] == prefix:
            value = _CACHE.pop(key)
            if hasattr(value, "cpu"):
                value.cpu()
            elif hasattr(value, "network"):
                value.network.cpu()
            elif hasattr(value, "model"):
                value.model.cpu()
            removed.append(key)
    gc.collect()
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except ImportError:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return removed


def entries():
    return sorted(_CACHE)
