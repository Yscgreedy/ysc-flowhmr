# identity.md - the cache key's fields

Status: W0 skeleton, frozen 2026-11-29.  Owner of the file: lane L-A.  Nobody else
edits flowhmr_core/identity.py; another lane adds its field through register().

## What it answers

A cache key has to answer one question: would this run produce the same numbers?
A version constant alone cannot - two checkouts of the same release with a patched
decode write the same key and different tensors.  So every input that can move a
number is a registered field, and `identity()` is the only place the fields are
joined.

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
| `describe(extra=None)` | `{digest, fields: {name: {bytes, sha256[:12], text}}, files: {path: size or None}}`.  `text` is None for binary fields or anything over 96 bytes. |

Determinism is the whole point: no clock, no environment variable, no hostname, no
walk of the checkout.  The same tree gives the same bytes on any machine.

## Built-in fields

| field | source |
|---|---|
| `version` | `ysc_flowhmr.version.__version__`, then the parent package's `version` module, then `<repo>/version.py` read by path, then `0.0.0+unknown`.  Resolved once per process. |
| `code` | `sha256` over `CODE_FILES` in the declared order, each entry hashed as `path \0 contents \0`; a missing file hashes the literal `!missing` instead of failing. |

`CODE_FILES` is declared, not globbed.  A new module is added to it on purpose, so
the identity does not move because a lane added a file that writes no numbers.

Included: the modules that decide numbers - motion pipeline and ops, the four model
adapters, SMPL/LBS/geometry/matrix, contact/sole/kinematics, tracker and detector.

Excluded, with reasons:

- `tokens.py`, `identity.py`, `vram.py`, `worker/*` - the cache, the register and the
  seams themselves; hashing them would make a comment edit invalidate every clip.
- `paths.py` - weight lookup, not arithmetic.
- `metrics.py`, `export.py` - they read a motion and write a report or a view; they
  cannot change a cached token or a decoded pose.
- `nodes/*` - wiring.  The one exception that matters is `postprocess.py`, whose
  arithmetic is inside `flowhmr_core` functions it calls; the seam call points added
  in W0 are deliberately behaviour-free.
- `third_party/` - vendored upstream trees, pinned by their own commits.

## What this module does not do

- It does not hash anything by itself.  `tokens.KEY_VERSION` and `tokens.digest()`
  stay lane L-A's; A1 folds `identity()` into the key and bumps `KEY_VERSION` to 3.
  Bumping the constant is what makes old files miss - the fields alone do not.
- It does not decide the key's length or algorithm beyond `sha256` of the joined
  bytes.  A caller that needs 128 bits takes a prefix.

## Checking it

    cd <repo>
    python -c "import sys;sys.path.insert(0,'.');import flowhmr_core.identity as i;print(i.digest());print(i.describe())"

Two runs print the same digest.  At this commit, with `version.py` at 0.4.0 and the
W0 tree, it is

    93cfe47f68d9f6bdd3ec6ff464968ce2a52be5cfdfa04d150e395b6929bbed1b

with `version = 0.4.0` and `code = 140a0afe894b1b...`.  Any edit to a `CODE_FILES`
entry or a version bump moves it - that is the signal, not a bug.
