"""Entry point for one job in its own process.

    python -I -X utf8 worker_boot.py <job.json>

-I keeps the interpreter isolated and does NOT put this script's directory on
sys.path, so the pack is added back here: the child imports these files and
nothing else from the ComfyUI install.  The job is a JSON file, or '-' to read
stdin.  Events go to stdout as protocol lines (docs/contracts/worker.md) and
tracebacks go to stderr, where the parent keeps them for the report.

Exit codes: 0 done, 1 failed, 2 cancelled on request.
"""

import json
import signal
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowhmr_core.worker import protocol, runner


def _read_job(argv):
    if not argv:
        raise ValueError("usage: python -I -X utf8 worker_boot.py <job.json|->")
    source = argv[0]
    text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    job = json.loads(text)
    if not isinstance(job, dict):
        raise ValueError(f"{source} holds {type(job).__name__}, expected a JSON object")
    return job


def _emit(stream):
    def emit(event):
        stream.write(protocol.encode(event))
        stream.flush()

    return emit


def main(argv=None):
    emit = _emit(sys.stdout.buffer)
    flag = runner.CancelFlag()
    for signum in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if signum is not None:
            signal.signal(signum, lambda *_: flag.set())
    try:
        job = _read_job(list(sys.argv[1:] if argv is None else argv))
    except (OSError, ValueError) as error:
        emit(protocol.Event(protocol.FAILED, {"reason": "bad job", "error": str(error)}))
        return runner.EXIT_FAILED
    try:
        result = runner.run(job, emit, flag)
    except runner.Cancelled:
        emit(protocol.Event(protocol.FAILED, {"reason": "cancelled"}))
        return runner.EXIT_CANCELLED
    except Exception as error:
        emit(protocol.Event(protocol.FAILED, {"reason": "stage failed", "error": repr(error),
                                             "traceback": traceback.format_exc()}))
        return runner.EXIT_FAILED
    emit(protocol.Event(protocol.RESULT, result))
    return runner.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
