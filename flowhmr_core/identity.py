"""The one register of what a cached number depends on.

A cache key has to answer "would this run produce the same numbers?".  A version
constant alone cannot: two checkouts of the same release with a patched decode
write the same key and different tensors.  So every field that can change a
number is registered here by name, and identity() is the only place the fields
are joined.

Fields are joined in name order, so the bytes are identical in every process and
on every machine for the same inputs.  Nothing reads the clock, the environment,
or a hash of the whole checkout: the code hash covers a declared file list, so
editing docs or tests does not invalidate a cache.

    import flowhmr_core.identity as identity
    identity.digest()        # 64 hex chars, same on every run
    identity.describe()      # the same information, readable

Stdlib only, on purpose: cache keys and `python -c` checks use this without torch
or ComfyUI importable.
"""

import hashlib
import importlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

UNKNOWN_VERSION = "0.0.0+unknown"

# Declared, not globbed.  A new module has to be added here on purpose, so the
# identity does not move because a lane added a file that writes no numbers.
# Everything that writes a number, a time or the cache itself is in here; the node
# layer, paths, export, docs and third_party are left out - see
# docs/contracts/identity.md for the rule.  tokens.py is inside on purpose: a
# patched cache is a different cache, even for a clip nobody re-ran.
CODE_FILES = (
    "flowhmr_core/body_boxes.py",
    "flowhmr_core/config.py",
    "flowhmr_core/contact.py",
    "flowhmr_core/geometry.py",
    "flowhmr_core/hamer_adapter.py",
    "flowhmr_core/kinematics.py",
    "flowhmr_core/lbs_function.py",
    "flowhmr_core/matrix.py",
    "flowhmr_core/metrics.py",
    "flowhmr_core/motion_pipeline.py",
    "flowhmr_core/motionops.py",
    "flowhmr_core/rig_names.py",
    "flowhmr_core/sam2_adapter.py",
    "flowhmr_core/sam3d_adapter.py",
    "flowhmr_core/segment.py",
    "flowhmr_core/smpl.py",
    "flowhmr_core/sole.py",
    "flowhmr_core/sources.py",
    "flowhmr_core/tokens.py",
    "flowhmr_core/torso.py",
    "flowhmr_core/tracker.py",
    "flowhmr_core/vggt_adapter.py",
    "flowhmr_core/vram.py",
    "flowhmr_core/yolo.py",
)

# A tree a lane has not landed yet.  Whatever of it exists joins the identity, so
# the commit that lands it is a miss like any other edit; a name that is not there
# yet is skipped rather than hashed as a placeholder, so a lane that has not landed
# moves nothing.
CODE_PENDING = (
    "flowhmr_core/seam.py",
    "flowhmr_core/timebase.py",
)
# A folder whose module count belongs to the lane that owns it, not to this tuple.
CODE_DIRS = ("flowhmr_core/worker",)

_CONTRIBUTORS = {}
_VERSION = None


def register(name, contributor):
    """Name one field of the identity.

    The contributor is called with no arguments and returns bytes or str.  It is
    called on every identity()/digest() call, so it must be cheap and must not
    raise: a field that cannot be resolved returns its own "unknown" marker
    instead.  Registering the same name twice keeps the last contributor - a
    reloaded module re-registers itself and must not fail.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"identity field name must be a non-empty str, got {name!r}")
    if name.startswith("="):
        raise ValueError("identity field names may not start with '=': it separates the field")
    if not callable(contributor):
        raise TypeError(f"identity field {name!r} needs a callable, got {type(contributor).__name__}")
    _CONTRIBUTORS[name] = contributor
    return contributor


def unregister(name):
    """Drop a field.  For tests and for a lane that owns a field and is not loaded."""
    return _CONTRIBUTORS.pop(name, None)


def fields(extra=None):
    """name -> encoded payload, sorted by name.

    'extra' adds per-call fields (a salt, a stride as its decimal string); a name
    that is already registered is an error, because a caller that silently shadows
    the code hash makes two different builds share a key.
    """
    values = {name: _payload(name, contributor()) for name, contributor in _CONTRIBUTORS.items()}
    for name, value in (extra or {}).items():
        if name in _CONTRIBUTORS:
            raise ValueError(f"identity field {name!r} is registered; pass a different name")
        values[name] = _payload(name, value)
    return {name: values[name] for name in sorted(values)}


def identity(extra=None):
    """The bytes a cache key hashes: '<name>\0<payload>\n' per field, in name order."""
    return _join(fields(extra))


def digest(extra=None):
    """256 bit hex digest of identity(extra): sha256 over the joined fields."""
    return hashlib.sha256(identity(extra)).hexdigest()


def describe(extra=None):
    """The same information for a report line: every field, its text and its hash."""
    encoded = fields(extra)
    out = {"digest": hashlib.sha256(_join(encoded)).hexdigest(), "fields": {}, "files": {}}
    for name, payload in encoded.items():
        out["fields"][name] = {"bytes": len(payload),
                               "sha256": hashlib.sha256(payload).hexdigest()[:12],
                               "text": _text(payload)}
    for name in code_files():
        path = ROOT / name
        out["files"][name] = path.stat().st_size if path.is_file() else None
    return out


def code_files():
    """CODE_FILES plus whatever of a landing tree is on disk, in hash order.

    A declared entry that is missing still hashes (see _code_hash); a pending one
    is skipped until it exists, so what lands is an edit and not just a name.
    """
    present = tuple(name for name in CODE_PENDING if (ROOT / name).is_file())
    landing = []
    for folder in CODE_DIRS:
        landing.extend(sorted(path.relative_to(ROOT).as_posix()
                              for path in (ROOT / folder).glob("*.py")))
    return CODE_FILES + present + tuple(landing)


def _join(encoded):
    return b"".join(name.encode("utf-8") + b"\0" + payload + b"\n"
                    for name, payload in encoded.items())


def _payload(name, value):
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise TypeError(f"identity field {name!r} returned {type(value).__name__}; return bytes or str")


def _text(payload):
    """Readable when it is short printable UTF-8, None for binary fields."""
    if len(payload) > 96:
        return None
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text if text.isprintable() else None


def _plugin_version():
    """The pack's __version__, or UNKNOWN_VERSION when no version module exists yet."""
    global _VERSION
    if _VERSION is None:
        _VERSION = _resolve_version()
    return _VERSION


def _resolve_version():
    for name in _version_modules():
        module = _import_quietly(name)
        value = getattr(module, "__version__", None)
        if isinstance(value, str) and value:
            return value
    path = ROOT / "version.py"
    if path.is_file():
        module = _import_quietly("_flowhmr_version", path)
        value = getattr(module, "__version__", None)
        if isinstance(value, str) and value:
            return value
    return UNKNOWN_VERSION


def _version_modules():
    """Package-relative first, then the name the pack is installed under."""
    names = []
    if "." in __name__:
        names.append(__name__.rsplit(".", 1)[0] + ".version")
    names.append("ysc_flowhmr.version")
    return names


def _import_quietly(name, path=None):
    """Import a version module, or return None: identity must survive a broken one."""
    try:
        if path is None:
            return importlib.import_module(name)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except Exception:
        return None


def _code_hash():
    """sha256 over code_files() in that order; a missing declared file still hashes."""
    hasher = hashlib.sha256()
    for name in code_files():
        hasher.update(name.encode("utf-8") + b"\0")
        try:
            hasher.update((ROOT / name).read_bytes())
        except OSError:
            hasher.update(b"!missing")
        hasher.update(b"\0")
    return hasher.hexdigest()


register("code", _code_hash)
register("version", _plugin_version)
