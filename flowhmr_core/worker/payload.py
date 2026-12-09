"""Arrays crossing the process boundary: SharedMemory with atomic npz fallback.

The protocol carries a lightweight descriptor, never raw tensors
(docs/contracts/worker.md).  Inputs prefer multiprocessing.shared_memory so
long clips avoid GB-scale disk I/O, falling back to an atomic '.part.npz' +
os.replace write when shared memory is disabled or unavailable.  Results still
write atomically to the job's directory, and sweep() removes any '.part' files
left behind by a killed child.

Every transfer is declared with its shapes in the job or result event, and the
reader checks what it found against that declaration: a truncated or stale
payload is caught where it is read, not where it is used.
"""

import os
from multiprocessing import shared_memory

import numpy as np

PART = ".part.npz"


def shm_enabled():
    """Whether worker inputs should try SharedMemory before falling back to npz."""
    value = os.environ.get("FLOWHMR_WORKER_IPC", "").strip().lower()
    return value not in ("npz", "file", "disk", "0", "off")


def write(directory, name, arrays):
    """Write one npz into 'directory' atomically; returns (path, {name: shape})."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name + ".npz")
    part = os.path.join(directory, name + PART)
    with open(part, "wb") as handle:
        np.savez(handle, **arrays)
    os.replace(part, path)
    return path, {key: list(array.shape) for key, array in arrays.items()}


def write_shm(arrays):
    """Pack arrays into one SharedMemory block; returns (shm, descriptor, shapes).

    The caller owns the returned SharedMemory handle and must close + unlink it
    once the child has finished reading (close_shm).
    """
    contiguous = {key: np.ascontiguousarray(array) for key, array in arrays.items()}
    layout = {}
    offset = 0
    for key, array in contiguous.items():
        offset = (offset + 7) & ~7
        layout[key] = {
            "offset": offset,
            "nbytes": int(array.nbytes),
            "dtype": array.dtype.str,
            "shape": list(array.shape),
        }
        offset += int(array.nbytes)
    shm = shared_memory.SharedMemory(create=True, size=max(1, offset))
    buf = None
    try:
        buf = shm.buf
        for key, array in contiguous.items():
            meta = layout[key]
            nbytes = meta["nbytes"]
            if nbytes:
                src = memoryview(array).cast("B")
                try:
                    buf[meta["offset"]:meta["offset"] + nbytes] = src
                finally:
                    src.release()
    except BaseException:
        # Drop the exported buffer before closing: an mmap with live exports
        # cannot be closed, and the half-written segment would leak instead.
        buf = None
        close_shm(shm)
        raise
    shapes = {key: list(array.shape) for key, array in contiguous.items()}
    descriptor = {"name": shm.name, "size": max(1, offset), "layout": layout}
    return shm, descriptor, shapes


def read_shm(descriptor, shapes=None):
    """Read arrays out of a SharedMemory descriptor into owned NumPy copies.

    Only closes this process's handle; the parent owns unlinking the segment.
    On POSIX, attaching registers the segment with the resource tracker, and a
    resident child that attaches a segment per job would report every one of
    them as leaked on exit; the receiver unregisters its own attachment here.
    """
    shm = shared_memory.SharedMemory(name=descriptor["name"], create=False)
    _unregister(shm)
    arrays = {}
    buf = None
    try:
        buf = shm.buf
        # A receiver's mapping is page-rounded on Windows; the declared size is
        # the exact one the writer laid the arrays out in, so bound both.
        total = int(shm.size)
        declared = descriptor.get("size")
        if declared is not None:
            total = min(total, int(declared))
        for key, meta in descriptor["layout"].items():
            dtype = np.dtype(meta["dtype"])
            shape = tuple(meta["shape"])
            nbytes = int(meta["nbytes"])
            offset = int(meta["offset"])
            if offset < 0 or nbytes < 0 or offset + nbytes > total:
                raise ValueError(f"shm:{descriptor['name']}: {key} at {offset}+{nbytes} "
                                 f"is outside the {total} byte segment")
            if nbytes:
                chunk = buf[offset:offset + nbytes]
                try:
                    # The frombuffer view exports chunk; drop it before release so
                    # the release (and therefore shm.close) cannot raise BufferError.
                    view = np.frombuffer(chunk, dtype=dtype)
                    try:
                        arrays[key] = view.reshape(shape).copy()
                    finally:
                        del view
                finally:
                    chunk.release()
            else:
                arrays[key] = np.empty(shape, dtype=dtype)
    finally:
        buf = None
        shm.close()
    if shapes is not None:
        check(arrays, shapes, f"shm:{descriptor['name']}")
    return arrays


def _unregister(shm):
    """POSIX: this process's attachment is not a segment it leaked.

    Guarded broadly on purpose: the resource tracker's private call and its
    signature have moved between Python versions, and a segment this tracker
    never saw must not turn a read into a failure.
    """
    if os.name != "posix":
        return
    name = getattr(shm, "_name", None)
    if not name:
        return
    try:
        from multiprocessing import resource_tracker
        resource_tracker.unregister(name, "shared_memory")
    except Exception:
        pass


def close_shm(shm):
    """Close and unlink a parent-owned SharedMemory block, ignoring missing segments."""
    if shm is None:
        return
    try:
        shm.close()
    except (OSError, BufferError):
        pass
    try:
        shm.unlink()
    except (OSError, FileNotFoundError):
        pass


def read_inputs(inputs):
    """Read job inputs from SharedMemory when present, otherwise from an npz path."""
    shapes = inputs.get("arrays")
    if "shm" in inputs:
        return read_shm(inputs["shm"], shapes)
    return read(inputs["path"], shapes)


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
