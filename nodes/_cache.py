"""Keyed cache for loaded FlowHMR models.

Loading the 1.8 GB checkpoint on every prompt would dominate runtime, so
weights stay resident per (path, dtype, device) key.  The unload node drops
them, and low-VRAM setups keep the entry on CPU instead of moving it.
"""

import gc
import torch

_CACHE = {}


def get(key):
    return _CACHE.get(key)


def put(key, value):
    _CACHE[key] = value
    return value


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
