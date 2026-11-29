"""Arrays crossing the process boundary: one npz per direction, written atomically.

The protocol carries a path, not tensors (docs/contracts/worker.md), so a job's
inputs and its result are each one npz in a directory the job owns.  A writer
goes through a '.part.npz' name and os.replace, so a child killed mid-write
leaves a file nobody reads instead of a half npz the next prompt would trust.
sweep() is what the parent calls on the names that were left behind.

Every file is declared with its shapes in the event or the job that names it, and
the reader checks what it found against that declaration: a truncated or stale
result is caught where it is read, not where it is used.
"""

import os

import numpy as np

PART = ".part.npz"


def write(directory, name, arrays):
    """Write one npz into 'directory' atomically; returns (path, {name: shape})."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name + ".npz")
    part = os.path.join(directory, name + PART)
    with open(part, "wb") as handle:
        np.savez(handle, **arrays)
    os.replace(part, path)
    return path, {key: list(array.shape) for key, array in arrays.items()}


def read(path, shapes=None):
    """The arrays in one npz, checked against the shapes its writer declared."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if shapes is not None:
        check(arrays, shapes, path)
    return arrays


def check(arrays, shapes, where=""):
    """Refuse a set of arrays that is not the declared one, naming both shapes."""
    where = where or "the result"
    for name, shape in shapes.items():
        found = arrays.get(name)
        if found is None:
            raise ValueError(f"{where} has no {name!r}, declared {tuple(shape)}")
        if tuple(found.shape) != tuple(shape):
            raise ValueError(f"{where}: {name} is {tuple(found.shape)}, declared {tuple(shape)}")
    extra = sorted(set(arrays) - set(shapes))
    if extra:
        raise ValueError(f"{where} holds undeclared arrays {extra}")
    return arrays


def sweep(directory):
    """Remove the half-written files a killed writer left; returns their names."""
    removed = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return removed
    for name in names:
        if PART not in name:
            continue
        try:
            os.unlink(os.path.join(directory, name))
        except OSError:
            continue
        removed.append(name)
    return removed
