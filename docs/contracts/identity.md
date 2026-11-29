# identity.md - the cache key's fields

Status: W0 skeleton, revised by RFC-001 (2026-11-29).  Owner of the file: lane L-A.
Nobody else edits flowhmr_core/identity.py; another lane adds its field through
register().  The implementation is the source of truth for the lists below - this
page explains the rule, it does not carry a second copy of the tuple.

## What it answers

A cache key has to answer one question: would this run produce the same numbers?
A version constant alone cannot - two checkouts of the same release with a patched
decode write the same key and different tensors.  So every input that can move a
number, a time or the cache itself is a registered field, and `identity()` is the
only place the fields are joined.  `tokens.keys()` hashes the result into every
token key (`KEY_VERSION = b"flowhmr-tokens-3"`), so a miss is decided by the build
as well as by the clip.

    import flowhmr_core.identity as i
    i.digest()      # 64 hex chars, identical in every process for the same tree
    i.describe()    # the same information, readable, for a report line

Stdlib only: no torch, no ComfyUI, no folder_paths.  A `python -c` check has to
work on a machine where the pack cannot be imported as a ComfyUI node.

## API

| call | contract |
|---|---|
| `register(name, contributor)` | `contributor()` returns bytes or str.  Registering a name twice keeps the last one, so a reloaded module can re-register itself.  A name that starts with `=` is refused: it is the field separator. |
| `unregister(name)` | drop a field; for tests and for a lane that is not loaded. |
| `fields(extra=None)` | `{name: payload_bytes}`, sorted by name.  `extra` adds per-call fields as str or bytes - a number has to arrive as its decimal string; a name that is already registered raises `ValueError` (shadowing the code hash is how two builds end up sharing a key). |
| `identity(extra=None)` | the bytes a key hashes: `name \0 payload \n` per field, in name order. |
| `digest(extra=None)` | `sha256(identity(extra))` as hex. |
| `describe(extra=None)` | `{digest, fields: {name: {bytes, sha256[:12], text}}, files: {path: size or None}}`.  `files` is one row per `code_files()` entry, so a pending module shows up the moment it lands.  `text` is None for binary fields or anything over 96 bytes. |
| `code_files()` | the list the code hash walks: `CODE_FILES + present(CODE_PENDING) + sorted(CODE_DIRS/*.py)`, in that order, relative POSIX paths. |

Determinism is the whole point: no clock, no environment variable, no hostname, no
walk of the checkout.  The same tree gives the same bytes on any machine.

## Built-in fields

| field | source |
|---|---|
| `version` | `ysc_flowhmr.version.__version__`, then the parent package's `version` module, then `<repo>/version.py` read by path, then `0.0.0+unknown`.  Resolved once per process. |
| `code` | `sha256` over `code_files()` in that order, each entry hashed as `path \0 contents \0`; a missing declared file hashes the literal `!missing` instead of failing.  Nothing is read at import time: the files are read on each `digest()` call, which costs about 4 ms for the current tree. |

## What the code hash covers

Two kinds of declaration, and the difference is who decides when a file joins:

- **Declared files** (`CODE_FILES`): named one by one, so the identity does not move
  because a lane added a file that writes no numbers.
- **Declared folders** (`CODE_DIRS`): every `*.py` in the folder joins, sorted by
  relative POSIX path, so the lane that owns the folder adds modules without editing
  this tuple.  A new file changes the digest - that is the point, not an accident.
- **Pending files** (`CODE_PENDING`): a tree a lane has not landed yet.  Whatever of
  it is on disk joins; a name that is not there is skipped rather than hashed as a
  placeholder, so a lane that has not landed moves nothing and the commit that lands
  it is a miss like any other edit.

| group | entries | why it is implementation identity |
|---|---|---|
| arithmetic | motion_pipeline, motionops, matrix, geometry, smpl, lbs_function, torso, kinematics, contact, sole, rig_names, config, sources, tracker, yolo, body_boxes | they compute the numbers a cache entry holds |
| model adapters | sam3d_adapter, vggt_adapter, sam2_adapter, hamer_adapter | a changed pre/post-process in any of them changes the tokens |
| `tokens.py` | one file | it decides the key: a patched cache is a different cache even for a clip nobody re-ran, and a change to what `save()` writes must not be masked by a hit written by the old layout |
| `vram.py` | one file | it decides the degrade path; a different admission rule runs a different ladder and can hand back lower-resolution tokens for the same clip |
| `metrics.py` | one file | it does not change a pose, but it changes the criterion a report is judged by; a hit that keeps yesterday's verdict for today's rule is the failure this key exists to prevent |
| `segment.py` | one file | it decides where a long clip is sliced and how the seam is blended, which changes the tokens of every frame near a cut |
| `CODE_DIRS` = `flowhmr_core/worker` | every `*.py` in it | the seam protocol and the runner: a changed event, stage or cancellation rule changes what a child computes and what the parent accepts |
| `CODE_PENDING` = seam.py, timebase.py | joins when it lands | the seam pass and the time base both rewrite values; they are listed before they exist so the landing commit is a miss, not a silent hit |

Today `code_files()` returns 28 paths: 24 declared, `seam.py` present out of the two
pending, and three under `flowhmr_core/worker`.  The count is not a constant - it is
whatever the tree holds.

## What is left out, and why

- `identity.py` itself.  If it rewrites the join rule, the digest moves anyway,
  because the field encoding changed; what it must not do is read its own bytes at
  import time, which is why a comment edit here does not invalidate every clip.
- `paths.py` - weight lookup, not arithmetic.
- `export.py` - it reads a motion and writes a view; the view is rebuilt from the
  parameters and carries no information the parameters do not have.
- `nodes/*` - wiring.  The two seam call points added in W0 (`_extract_tokens`,
  `_join`) are deliberately behaviour-free; the arithmetic behind them lives in
  `flowhmr_core`, which is covered.
- `third_party/` - vendored upstream trees, pinned by their own commits.
- `docs/`, `tests/`, `examples/` - they describe or check the build, they are not the
  build.

## Consequences

- **A change to any covered file invalidates every token entry on the machine**, not
  just the clips whose inputs changed.  Editing `vram.py`, `metrics.py` or a
  `worker/*.py` therefore shows up to the user as "nothing changed but it missed".
  That is the intended trade: a hit that returns numbers from the previous rule is
  worse than a recompute, and the report says `hit:no | reason:identity-changed`
  instead of pretending the clip is new.
- A version bump (`version.py`) is such a change.  So is the commit that lands
  `seam.py` or `timebase.py`, and so is adding a file under `flowhmr_core/worker`.
- While several lanes land in parallel the digest floats: two branches of the same
  release can disagree, and a golden or a cache written on one is a miss on the
  other.  That is expected during development; a stable digest is only meaningful at
  a tag, and that is where a released number should be quoted from.
- Old entries are not deleted: `tokens.trim()` keeps the folder bounded, and a file
  written by the previous release still reads (`read()` reports an empty `identity`
  for it), it just is not a hit any more.
- Cost: about 4 ms per `digest()` for 28 files, paid once per node execution, not per
  frame.  Nothing is read at import time.

## Contract test

`tests/test_identity_cache.py` is the executable half of this page.  Fixtures and
temporary folders only: no weights, no model, no GPU, and the node runs with `sam3d`
unwired so a miss asks for the model instead of loading it.

| class | what it pins |
|---|---|
| `Register` | `digest()` is stable within a tree and 64 hex chars; registering a probe field moves it and `unregister` puts it back; a changed byte under `CODE_FILES` changes the `code` hash, a deleted one does not hash the same, and `describe()["files"]` reports it as None |
| `Key` | `tokens.keys()` is stable for one clip; the key differs from the inputs-only name (the build is in it); an edited build keeps `inputs` but changes `identity` and `key`; boxes, `hand_stride` and salt still move it |
| `Files` | `save()`/`read()` round-trips bit for bit and records `key`/`identity`/`inputs`; a file of the previous release (six members, no provenance) still reads with an empty `identity`; `why_miss()` answers `identity-changed` for that file and for another build's file, `absent` for nothing on disk, a `.part` file and an unreadable neighbour |
| `NodeReport` | the three-state miss is reported in the exception text: `reason:absent`, `reason:identity-changed`, `reason:shape-mismatch`, each with the identity prefix and the key prefix; a hit reports `hit:yes \| reason:-` |
| `Coverage` | `tokens.py`, `vram.py`, `metrics.py`, `segment.py` and `worker/{runner,protocol}.py` are covered; a pending name joins the list once the file lands; one covered byte moves the digest and putting it back restores it exactly |
| `ReleaseFile` | the previous release's cache files on this machine, when there are any, still read back bit for bit with an empty `identity` |

Run it with the rest of the suite, or alone:

    python -m unittest discover -s tests -p "test_identity_cache.py"

## Checking it by hand

    cd <repo>
    python -c "import sys;sys.path.insert(0,'.');import flowhmr_core.identity as i;print(i.digest());print(i.describe())"

Two runs print the same digest for one tree.  The value itself is not recorded here:
it is 64 hex characters shaped like `<64 hex>`, it changes with any covered file and
with the version, and it is expected to float while lanes land.  Ask the code for the
current one with `identity.describe()`; take the released one from the release tag.
