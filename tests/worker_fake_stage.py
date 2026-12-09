"""A stage that stands in for the heavy ones: no model, no GPU, one process.

Written into a temporary directory by tests/test_worker_runner.py and named to
the child with --stages, so the runner is exercised end to end without loading
SAM 3D Body.  'mode' picks the behaviour the test is asking about.
"""

import os
import time

import numpy as np

from flowhmr_core.worker import payload, protocol, runner

_MODELS = {}
_OFFLOADED = []


def offload(scope=None):
    """The hook worker_boot calls for an offload command; scope picks the answer."""
    if scope == "boom":
        raise RuntimeError("offload broke on purpose")
    if scope == "slow":
        time.sleep(1.0)
    _OFFLOADED.append(scope)


@runner.stage("probe")
def probe(job, emit, cancel):
    mode = job.get("mode", "count")
    out = (job.get("output") or {}).get("dir", "")
    if mode == "count":
        key = job.get("model", "m")
        _MODELS.setdefault(key, len(_MODELS) + 1)
        emit(protocol.PROGRESS, step=1, total=2, message=job.get("message", ""))
        return {"pid": os.getpid(), "model": _MODELS[key], "echo": job.get("echo")}
    if mode == "write":
        path, shapes = payload.write(out, "result", {"tokens": np.zeros((1, 2), np.float32)})
        shapes["tokens"] = [3, 2]
        return {"path": path, "arrays": shapes}
    if mode in ("part", "sleep"):
        with open(os.path.join(out, "result.part.npz"), "wb") as handle:
            handle.write(b"half")
        if mode == "sleep":
            time.sleep(30)
            return {}
        while True:
            cancel.check()
            time.sleep(0.02)
    if mode == "progress":
        # A healthy long pass: talks the whole time and stops between steps, so
        # both the first-job budget and the cancel contract can be observed.
        steps = int(job.get("steps", 8))
        delay = float(job.get("delay", 0.1))
        for step in range(1, steps + 1):
            cancel.check()
            emit(protocol.PROGRESS, step=step, total=steps, message=job.get("message", ""))
            time.sleep(delay)
        return {"pid": os.getpid(), "steps": steps, "echo": job.get("echo")}
    if mode == "chatty":
        # A stage that emits faster than the parent's poll and ignores the flag:
        # only the parent's hard-kill deadline can end it.
        with open(os.path.join(out, "result.part.npz"), "wb") as handle:
            handle.write(b"half")
        step = 0
        while True:
            step += 1
            emit(protocol.PROGRESS, step=step, total=0, message="chatty")
            time.sleep(0.005)
    if mode == "boom":
        raise RuntimeError("the stage broke on purpose")
    raise ValueError(mode)