# identity.md - build identity design rationale

Implementation lives in `flowhmr_core/identity.py` and is pinned by `tests/test_identity_cache.py`. This note records only the design choices that code and tests alone do not explain.

## Why build identity hashes code

A version string alone cannot distinguish two checkouts of the same release with a patched decode. Every input that can move a number, a time, or the cache format joins `identity()` (`tokens.keys()` hashes it into every token key), so a cache miss is decided by the build as well as by the clip.

## Inclusion and exclusion rules

- **`CODE_FILES` vs `CODE_DIRS` vs `CODE_PENDING`**: `CODE_FILES` lists arithmetic and adapter modules one by one so unrelated files do not invalidate caches; `CODE_DIRS` (`flowhmr_core/worker`) includes every `*.py` automatically so new seam modules cannot be forgotten; `CODE_PENDING` pre-registers planned modules (`timebase.py`) so their landing commit invalidates prior caches.
- **Left out on purpose**:
  - `identity.py` itself: must not read its own bytes at import time, so comment edits here do not invalidate every clip (rewriting the join encoding moves the digest anyway).
  - `paths.py` (weight lookup, not arithmetic) and `export.py` (rebuilt view carrying no extra information).
  - `nodes/*` (wiring only; arithmetic lives in `flowhmr_core`).
  - `third_party/`, `docs/`, `tests/`, `examples/`.

## Operational trade-off

Editing any covered file invalidates every token entry on the machine (`hit:no | reason:identity-changed`). That is intentional: returning numbers computed under an older rule is worse than recomputing. Stable digests only apply at release tags, never across parallel development branches.
