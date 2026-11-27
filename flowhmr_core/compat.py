"""Small shims that let the vendored FlowHMR network code run standalone.

The upstream package resolves classes through dotted "flowhmr/..." module
strings stored inside its checkpoint config.  Here every such string is
rewritten onto the vendored `flowhmr_core` package so the weights load
without the original training tree being installed.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

import torch
from torch import nn

# Upstream constant (flowhmr/utils/runtime_capabilities.py).  Used by the MMDiT
# mask builder to pick the long-motion window policy.
LONG_MOTION_EXPERIMENTAL_THRESHOLD = 5000

# This module lives inside the core package, so its dotted name is exactly the
# prefix the upstream "flowhmr/..." strings have to be rewritten onto.  That
# works whether the package is imported as "flowhmr_core" or as
# "custom_nodes.ysc-flowhmr.flowhmr_core".
_ROOT = __package__ or "flowhmr_core"


def _to_module_path(module_name: str) -> str:
    """Turn an upstream "pkg/path.Class" string into an importable module path."""
    stem = ".".join(module_name.split(".")[:-1]).replace("/", ".")
    if stem == "flowhmr":
        return _ROOT
    if stem.startswith("flowhmr."):
        return f"{_ROOT}.{stem[len('flowhmr.'):]}"
    return stem


def load_object(module_name: str, module_args: Optional[dict] = None, **extra_args):
    """Upstream-compatible factory: "a/b/c.Class" + kwargs -> instance."""
    module_args = dict(module_args or {})
    module = importlib.import_module(_to_module_path(module_name))
    cls = getattr(module, module_name.split(".")[-1])
    module_args.update(extra_args)
    return cls(**module_args)


def load_module(module_name: str):
    module = importlib.import_module(_to_module_path(module_name))
    return getattr(module, module_name.split(".")[-1])


def get_module_device(module: nn.Module) -> torch.device:
    try:
        next(module.parameters())
    except StopIteration:
        raise ValueError("The input module should contain parameters.")
    if next(module.parameters()).is_cuda:
        return torch.device(next(module.parameters()).get_device())
    return torch.device("cpu")


def cast_to_module_dtype(x: Any, module: nn.Module, device: Optional[torch.device] = None) -> Any:
    if not torch.is_tensor(x):
        return x
    ref = None
    for param in module.parameters(recurse=True):
        ref = param
        break
    if ref is None:
        for buffer in module.buffers(recurse=True):
            ref = buffer
            break
    if ref is None:
        return x.to(device=device) if device is not None else x
    target_device = device if device is not None else ref.device
    target_dtype = ref.dtype if x.is_floating_point() else x.dtype
    return x.to(device=target_device, dtype=target_dtype)


def to_2tuple(x):
    if isinstance(x, (tuple, list)):
        return tuple(x)
    return (x, x)