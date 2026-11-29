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
    if mode == "boom":
        raise RuntimeError("the stage broke on purpose")
    raise ValueError(mode)