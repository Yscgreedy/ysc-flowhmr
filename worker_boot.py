"""Entry point for one job - or a resident worker serving many - in its own process.

    python -I -X utf8 worker_boot.py <job.json|->          # one job, then exit
    python -I -X utf8 worker_boot.py --serve [--idle 300]   # jobs until idle

-I keeps the interpreter isolated and does NOT put this script's directory on
sys.path, so the pack is added back here: the child imports these files and
nothing else from the ComfyUI install.  The job is a JSON file, or '-' to read
stdin.

In --serve mode stdin carries one JSON line per command:

    {"op": "job", "id": 7, "job": {...}}   run it; progress/ready/result/failed come back
    {"op": "cancel", "id": 7}              set the flag the running stage polls
    {"op": "offload", "id": 8, "scope": ...}  move resident models off the device
    {"op": "stop"}                         exit between jobs

Every event written for a request carries that request's id in the top-level
"id" field, so a result or an offload answer can never be mistaken for another
request's.  A cancel names the job it is for: one that arrives before its job
started cancels that job, one that names a job already over is dropped instead
of stopping the job after it.

ready goes out once the stage modules are imported, and is what the parent's
budget waits for.  The cancel line is answered by the reader thread while the
stage is running, which is the only way to reach a flag inside a pass that owns
the CPU; that thread looks at the pipe instead of blocking on it (see _Commands),
because a read parked on stdin makes the next DLL load in this process crawl.
The process exits after --idle seconds without a job, and that timeout is what
bounds how long a resident model outlives the prompt that loaded it.

--stages adds a stage module (a dotted name or a .py path) beside the ones this
build ships; a lane that keeps its stages outside stages.py names it here.

Events go to stdout as protocol lines (docs/contracts/worker.md) and tracebacks
go to stderr, where the parent keeps them for the report.

Exit codes: 0 done or idle, 1 failed, 2 cancelled on request.  A serving child
keeps going after a cancelled or failed job; the code is the last job's only in
one-shot mode.
"""

import ctypes
import importlib
import importlib.util
import json
import os
import queue
import select
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

if os.name == "nt":
    import msvcrt

    _PEEK = ctypes.windll.kernel32.PeekNamedPipe
    _PEEK.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                      ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p)
    _PEEK.restype = ctypes.c_int
else:
    _PEEK = None

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowhmr_core.worker import protocol, runner

IDLE_SECONDS = 300.0
STAGES_MODULE = "flowhmr_core.worker.stages"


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


def _import(name):
    """One stage module: a dotted name, or a path to a .py file."""
    if not name.endswith(".py"):
        return importlib.import_module(name)
    path = Path(name).resolve()
    spec = importlib.util.spec_from_file_location(f"_flowhmr_stage_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_stages(emit, extra=()):
    """Register the stages this build ships, plus any module the parent named.

    Called after the job is known to be one: a bad JSON file or an unknown stage
    must not pay for torch, and that is the whole reason it is not an import at
    the top of this file.  The ready event goes out when it returns, because until
    then the process cannot run anything - and an import that never returns is
    exactly what the parent's ready budget is there to stop waiting for.
    """
    modules = [_import(name) for name in (STAGES_MODULE,) + tuple(extra)]
    emit(protocol.Event(protocol.READY, {"pid": os.getpid()}))
    return modules


def _trace_after():
    """Dump every thread's stack every N seconds when FLOWHMR_WORKER_TRACE asks.

    A child that stops answering holds a model and a card; the only way to see
    what it is doing from outside is to make it say so itself.
    """
    seconds = os.environ.get("FLOWHMR_WORKER_TRACE", "").strip()
    if seconds:
        import faulthandler
        faulthandler.dump_traceback_later(float(seconds), repeat=True)


def _tagged(emit, request_id):
    """The same emit with this request's id on every event it writes.

    None (one-shot mode, or a parent that sends no id) leaves the stream exactly
    as it was before ids existed.
    """
    if request_id is None:
        return emit

    def tagged(event):
        emit(protocol.Event(event.kind, event.payload, request_id))

    return tagged


def _run_job(job, emit, flag, request_id=None):
    """One job in this process; returns the exit code it stands for."""
    emit = _tagged(emit, request_id)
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


class _Commands:
    """stdin as commands, read without parking a thread inside a read.

    A thread blocked in a read on stdin makes the next DLL load in this process
    crawl: measured here, `import torchmetrics` takes 9.8 s on its own and more
    than 150 s with such a thread in the process.  The stages import their
    third-party trees while serving, so this thread looks at the pipe instead of
    waiting on it - PeekNamedPipe on Windows, select on POSIX - and only calls
    os.read when there is something to read.
    """

    INTERVAL = 0.05

    def __init__(self, stream, flag):
        self.queue = queue.Queue()
        self.flag = flag
        # The lock, and the three fields under it, are what scope a cancel to the
        # job it names.  Without them a cancel that crossed its own result on the
        # wire reached the next job's flag - the wrong task's job dying.
        self._lock = threading.Lock()
        self.active_id = None
        self.last_started_id = None          # high-water mark of started job ids
        self.cancelled = set()               # cancels that arrived before their job
        self.fd = stream.fileno()
        threading.Thread(target=self._read, daemon=True).start()

    def get(self, timeout):
        return self.queue.get(timeout=timeout)

    def begin(self, job_id):
        """Make 'job_id' the one a cancel may reach; answer a cancel that came early."""
        with self._lock:
            self.active_id = job_id
            if _is_id(job_id) and (self.last_started_id is None or job_id > self.last_started_id):
                self.last_started_id = job_id
            self.flag.clear()
            if job_id in self.cancelled:
                self.cancelled.discard(job_id)
                self.flag.set()

    def end(self, job_id):
        """The job is over: from here a cancel that names it is stale, not pending."""
        with self._lock:
            if self.active_id == job_id:
                self.active_id = None
            self.cancelled.discard(job_id)

    def cancel(self, job_id):
        """Set the flag only when the id names the running job or one still to come."""
        with self._lock:
            if self.active_id is not None and job_id == self.active_id:
                self.flag.set()
            elif _is_id(job_id) and (self.last_started_id is None
                                     or job_id > self.last_started_id):
                self.cancelled.add(job_id)
            # Otherwise the job it names has already finished: dropping it here
            # is the whole point - it must not reach the next job's flag.

    def _read(self):
        buffer = b""
        try:
            while True:
                waiting = self._waiting()
                if waiting < 0:
                    break
                if not waiting:
                    time.sleep(self.INTERVAL)
                    continue
                chunk = os.read(self.fd, 65536)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    self._take(line)
        except OSError:
            pass
        finally:
            if buffer.strip():
                self._take(buffer)
            self.queue.put(None)

    def _waiting(self):
        """Bytes waiting on stdin: >0 something, 0 nothing yet, <0 the pipe is gone."""
        if _PEEK is not None:
            count = ctypes.c_ulong(0)
            handle = msvcrt.get_osfhandle(self.fd)
            if not _PEEK(ctypes.c_void_p(handle), None, 0, None, ctypes.byref(count), None):
                return -1
            return int(count.value)
        ready, _, _ = select.select([self.fd], [], [], 0)
        return 1 if ready else 0

    def _take(self, raw):
        text = raw.decode("utf-8", "replace").strip()
        if not text:
            return
        try:
            message = json.loads(text)
        except ValueError:
            return              # a stray line from the parent is not a reason to stop
        if isinstance(message, dict) and message.get("op") == "cancel":
            # Answered here rather than by the job loop: the stage that has to see
            # this is running, and the loop is not looking.
            self.cancel(message.get("id"))
        else:
            self.queue.put(message)


def _is_id(value):
    """Whether a command's id is a job number (a bool is not one)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _serve(emit, flag, idle, stages=()):
    """Jobs until the parent stops us or nothing has come for 'idle' seconds."""
    modules = _load_stages(emit, stages)
    commands = _Commands(sys.stdin.buffer, flag)
    while True:
        try:
            message = commands.get(timeout=idle)
        except queue.Empty:
            return runner.EXIT_OK
        if not isinstance(message, dict):
            return runner.EXIT_OK          # the parent closed the pipe
        operation = message.get("op")
        if operation == "stop":
            return runner.EXIT_OK
        if operation == "offload":
            # An offload that raises is an answer, not a reason to end a resident
            # worker that is holding the weights the next prompt wants.
            scope = message.get("scope")
            request_id = message.get("id")
            try:
                for module in modules:
                    fn = getattr(module, "offload", None)
                    if fn is not None:
                        fn(scope)
            except Exception as error:
                emit(protocol.Event(protocol.FAILED,
                                    {"reason": "offload failed", "error": repr(error),
                                     "traceback": traceback.format_exc()}, request_id))
                continue
            emit(protocol.Event(protocol.READY, {"pid": os.getpid(), "offload": scope},
                                request_id))
            continue
        if operation != "job":
            emit(protocol.Event(protocol.FAILED, {"reason": "bad command", "error": str(operation)}))
            continue
        job = message.get("job")
        if not isinstance(job, dict):
            emit(protocol.Event(protocol.FAILED, {"reason": "bad job",
                                                 "error": f"{type(job).__name__}, expected an object"}))
            continue
        # The flag belongs to the job about to run; a cancel that arrived before
        # the job did (the parent gave up while this process was starting) is
        # answered by that job never finishing, and one that names an older job
        # is dropped rather than stopping this one.
        request_id = message.get("id")
        commands.begin(request_id)
        try:
            _run_job(job, emit, flag, request_id)
        finally:
            commands.end(request_id)


def _options(argv):
    """(serve, idle, stages, rest) out of the command line."""
    serve, idle, stages, rest = False, IDLE_SECONDS, [], []
    argv = list(argv)
    while argv:
        token = argv.pop(0)
        if token == "--serve":
            serve = True
        elif token == "--idle" and argv:
            idle = float(argv.pop(0))
        elif token == "--stages" and argv:
            stages.append(argv.pop(0))
        else:
            rest.append(token)
    return serve, idle, stages, rest


def main(argv=None):
    emit = _emit(sys.stdout.buffer)
    flag = runner.CancelFlag()
    for signum in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if signum is not None:
            signal.signal(signum, lambda *_: flag.set())
    serve, idle, stages, rest = _options(sys.argv[1:] if argv is None else argv)
    _trace_after()
    try:
        if serve:
            return _serve(emit, flag, idle, stages)
        job = _read_job(rest)
    except (OSError, ValueError, ImportError) as error:
        emit(protocol.Event(protocol.FAILED, {"reason": "bad job", "error": str(error)}))
        return runner.EXIT_FAILED
    try:
        _load_stages(emit, stages)
    except (OSError, ValueError, ImportError) as error:
        emit(protocol.Event(protocol.FAILED, {"reason": "bad stage module", "error": str(error)}))
        return runner.EXIT_FAILED
    return _run_job(job, emit, flag)


if __name__ == "__main__":
    raise SystemExit(main())