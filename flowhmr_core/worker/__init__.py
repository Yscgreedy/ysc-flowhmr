"""The stages that run in a child process (contract: docs/contracts/worker.md).

    from flowhmr_core.worker import jobs as worker_jobs, run as worker_run
    with worker_jobs.sam3d(handle, frames, boxes, camera) as job:
        result = worker_run(job, worker_jobs.progress(on_progress))
    tokens = worker_jobs.sam3d_result(result)["tokens"]

run() finds or starts the resident child for the job's stage (child.py); the
stages themselves are in stages.py and are only imported by the child, so this
package stays importable without torch for the boot path.
"""

from .child import (Child, WorkerFailed, WorkerNotReady, WorkerUnavailable, enabled,
                    interrupted, offload, ready_timeout, run, shutdown)
from .protocol import Event, ProtocolError, StreamDecoder, decode, encode
from .runner import CancelFlag, Cancelled

__all__ = ["CancelFlag", "Cancelled", "Child", "Event", "ProtocolError", "StreamDecoder",
           "WorkerFailed", "WorkerNotReady", "WorkerUnavailable", "decode", "enabled", "encode",
           "interrupted", "offload", "ready_timeout", "run", "shutdown"]