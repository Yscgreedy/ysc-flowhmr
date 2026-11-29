# vram.md - the only place that answers "is there room?"

Status: W0 skeleton, frozen 2026-11-29.  Owner of the file: lane L-B.  Other lanes
call it and never keep a second counter.

## Why one owner

ComfyUI already tracks VRAM across every loaded model (`comfy.model_management`).  A
budget counted by hand next to it disagrees with the truth and frees the wrong
things, which is the failure mode that turns a 8 GB card into an OOM half way
through a clip.  So the numbers come from ComfyUI when it is importable, from torch
otherwise, and nothing in the pack adds them up on its own.

## API

| call | contract |
|---|---|
| `info(device=None)` | `{free, total, torch_free, torch, source, device}`.  `free` is what ComfyUI can hand out - it counts the allocator's reserved-but-unused blocks, which `torch.cuda.mem_get_info` alone does not.  `source` is `"comfy"` or `"torch"`.  Raises `RuntimeError` when neither source exists (no CUDA and no ComfyUI). |
| `soft_empty_cache()` | `comfy.model_management.soft_empty_cache()`, or `torch.cuda.empty_cache()` outside ComfyUI.  Returns nothing. |
| `reserve(nbytes, device=None)` | `True` when that many bytes fit now.  If not, one `soft_empty_cache()` and one more look.  `nbytes <= 0` is `True`.  Nothing is allocated; a `True` is only worth as much as the next line being the allocation it was asked about. |
| `plan(ladder, measure, device=None)` | generator of `(level, admitted)`.  `measure(level)` returns the bytes that level needs, or `None` (no estimate is not an admission).  Every level tried is yielded; the first admitted level ends the walk. |

`device` accepts anything `torch.device()` takes, or None for ComfyUI's current
device.  The module never picks a device on its own beyond that default.

## What reserve() does not do

- It does not unload models.  A stage that needs room to evict calls
  `comfy.model_management.free_memory(bytes, device)` itself, because only it knows
  what it may drop; `reserve()` answering False is the stage's cue to do that and ask
  again, or to walk one level down the ladder.
- It does not hold the reservation.  `plan()` deliberately does not reserve the level
  it admits: a reservation kept across a generator is stale by the time it is used.
  The caller reserves, immediately before allocating.
- It does not read system RAM.  ComfyUI's `get_free_memory` already falls back to
  system memory for CPU and MPS devices.

## plan() and the ladders

    for level, admitted in vram.plan(LADDER, measure):
        print(f"{level}: {'fits' if admitted else 'no'}")
        if admitted:
            run(level)

The ladder itself belongs to the stage that owns the knobs - frame chunk size for
SAM 3D, hand stride, MMDiT batch, HaMeR on/off.  W0 ships the shape only; B1/B2 fill
the concrete ladders and the OOM injection tests.  A level is a plain value the stage
understands, not a dict this module interprets.

## Outside ComfyUI

`import comfy.model_management` happens inside the call, not at module import:
importing it at module scope initialises the device and registers exit hooks, which a
unit test must not trigger.  When the import fails, `info()` reports
`source="torch"` and `torch_free=None`; `reserve()` still works.

## Not in scope

- Pinned host memory and RAM budgets beyond what ComfyUI already knows.
- Predicting the peak of a stage.  A stage that can measure its own peak after the
  first chunk should feed that number into the next `plan()` call; nothing here
  learns it for them.
