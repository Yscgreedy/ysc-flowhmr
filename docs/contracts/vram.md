# vram.md - why ComfyUI is the single VRAM owner

`flowhmr_core/vram.py` is the only module that answers "is there room?". Other lanes call it and never keep a second counter.

## Why one owner

ComfyUI already tracks VRAM across every loaded model (`comfy.model_management`). A second hand-rolled counter disagrees with the allocator's reserved-but-unused blocks and evicts the wrong weights on 8 GB cards. Numbers come from ComfyUI when importable, and fall back to `torch` outside ComfyUI.

## Design invariants (not enforced by types)

- **`reserve()` does not evict or hold**: a stage that needs room must call `comfy.model_management.free_memory(bytes, device)` itself, because only the stage knows what it may drop. `plan()` does not hold a reservation across `yield` because a reservation held across a generator is stale by the time it is used; callers must reserve immediately before allocating.
- **Lazy ComfyUI import**: `import comfy.model_management` must stay inside functions, never at module import time, because importing it at module scope initializes the device and registers exit hooks that break unit tests.
- **Stage-owned ladders**: `plan()` yields `(level, admitted)` without interpreting `level`; each stage owns its own fallback ladder and peak measurement.
