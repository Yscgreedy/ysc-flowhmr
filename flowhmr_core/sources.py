"""The third-party source trees the adapters import.

SAM 3D Body, HaMeR and VGGT are imported from source rather than vendored into
the adapter, so each has a directory an input has to point at.  The plugin now
carries its own copies under third_party/, which is why those inputs can stay
empty; the FlowHMR checkout they used to point at is read as a fallback so an
older graph keeps running whether that checkout is still there or not.
"""

import os
from pathlib import Path

BUNDLED = Path(__file__).resolve().parents[1] / "third_party"

# An older FlowHMR checkout is only consulted when FLOWHMR_LEGACY_ROOT names it; the
# plugin carries its own copies under third_party/.
_LEGACY_ROOT = os.environ.get("FLOWHMR_LEGACY_ROOT", "").strip()
LEGACY = Path(_LEGACY_ROOT) / "third_party" if _LEGACY_ROOT else None

# adapter -> (folder name, package the adapter imports)
SOURCES = {
    "sam3d": ("sam-3d-body", "sam_3d_body"),
    "hamer": ("hamer_inference", "hamer"),
    "vggt": ("vggt-omega", "vggt_omega"),
    "geocalib": ("geocalib_inference", "geocalib"),
}

def resolve(name, value):
    """(path, origin) for a source input: 'plugin', 'legacy', 'given' or (None, '')."""
    folder, package = SOURCES[name]
    candidates = []
    if value and value.strip():
        candidates.append(Path(value.strip().strip('"')).expanduser())
    candidates.append(BUNDLED / folder)
    if LEGACY is not None:
        candidates.append(LEGACY / folder)
    for path in candidates:
        if (path / package).is_dir():
            return str(path), _origin(path, folder)
    return None, ""


def require(name, value):
    """resolve(), or a message that names the path the plugin already has."""
    path, origin = resolve(name, value)
    if path is None:
        folder, package = SOURCES[name]
        elsewhere = f" or the legacy {LEGACY / folder}" if LEGACY is not None else ""
        raise FileNotFoundError(
            f"no {package} package at {value!r}, nor in the bundled {BUNDLED / folder}{elsewhere}: "
            f"copy the tree to {BUNDLED / folder}, "
            f"or point the input at a directory that contains {package}/")
    return path, origin


def rows():
    """One row per source: where an empty input lands, plus both trees' presence."""
    out = []
    for name, (folder, package) in SOURCES.items():
        path, origin = resolve(name, "")
        out.append({
            "name": name,
            "package": package,
            "path": path or "",
            "origin": origin or "missing",
            "bundled": str(BUNDLED / folder),
            "bundled_found": (BUNDLED / folder / package).is_dir(),
            "legacy": str(LEGACY / folder) if LEGACY is not None else "",
            "legacy_found": LEGACY is not None and (LEGACY / folder / package).is_dir(),
        })
    return out


def _origin(path, folder):
    if _same(path, BUNDLED / folder):
        return "plugin"
    if LEGACY is not None and _same(path, LEGACY / folder):
        return "legacy"
    return "given"


def _same(left, right):
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))
