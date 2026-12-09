"""The parent's side of the worker: one resident child per stage.

A stage that loads 3.5 GB of weights must not load them for every prompt, so the
child is a process that outlives one job: it reads job and cancel lines from
stdin and writes protocol events to stdout until it has been idle for IDLE_SECONDS.
Spawning, feeding and stopping that child is all here; the stages it runs are in
stages.py.

A fourth thing is the machine's to break: a fresh interpreter can sit for minutes
inside one third-party DLL load, so a child that is not ready inside READY_TIMEOUT
is killed and its lane answers from this process for the rest of the session.

Four things are this module's to guarantee, and each is one path below:

- a result arrives whole or not at all - the child writes an npz through
  os.replace and payload.read checks the shapes the event declared;
- an interrupt stops the job - a cancel line first, a killed process tree after
  CANCEL_GRACE, and no '.part' file left in the job's directory.  A caller's
  on_event that raises is an interrupt too: the job is converged before the
  caller's stack unwinds into the context manager that removes its directory;
- a child that died takes nothing with it - its exit code and the last lines of
  stderr become the error, and the next call spawns a new child.  A child that
  never managed to emit an event is Unavailable instead, which is the answer the
  node layer falls back to the in-process call on;
- a child that is not ready in time is a lane that stops trying, not a prompt that
  waits (WorkerNotReady, latched per stage until shutdown()).

Contract: docs/contracts/worker.md.
"""

import atexit
import collections
import io
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time

from pathlib import Path

from . import payload, protocol
from .runner import Cancelled

BOOT = Path(__file__).resolve().parents[2] / "worker_boot.py"

# How long the child waits for another job before it exits and takes its weights
# with it.  Long enough to serve the next prompt of a session, short enough that
# a forgotten worker is not holding 3.5 GB an hour later.
IDLE_SECONDS = 300.0
# The cancel line first; the kill only after this much silence.  The whole stop
# has to fit in two seconds, so the grace is what is left of that budget once
# taskkill and reaping have taken their part.
CANCEL_GRACE = 1.5
# How long an offload request may take before the child is taken down.  An
# offload answers once its models are off the device, which can take longer than
# a cancel; a request that never answers must not leave a stale ready behind it.
OFFLOAD_TIMEOUT = max(CANCEL_GRACE, 5.0)
POLL = 0.1
STDERR_LINES = 40
# How long a fresh child has to say it is ready.  A first import inside a new
# interpreter is normally seconds; on a machine where a DLL load stalls it can be
# minutes, and a prompt must not wait that long.  FLOWHMR_WORKER_READY_TIMEOUT
# overrides it; 0 waits forever, which is the pre-timeout behaviour.
READY_TIMEOUT = 120.0


class WorkerFailed(RuntimeError):
    """The child ran the stage and it did not produce a result."""


class WorkerUnavailable(RuntimeError):
    """No child could be started: the caller may run the stage in this process."""


class WorkerNotReady(WorkerUnavailable):
    """The child never became ready inside its budget.

    Kept apart from the other Unavailable answers because it is the one that
    latches: a machine that cannot start a child in two minutes will not start one
    for the next prompt either, and every prompt must not pay the budget again.
    """


class Child:
    """One resident worker process and the one job at a time it runs."""

    def __init__(self, name, stages=(), idle=IDLE_SECONDS, exe=None):
        self.name = name
        self.stages = tuple(stages)
        self.idle = float(idle)
        self.exe = exe or sys.executable
        self.process = None
        self.events = None
        self.decoder = None
        self.stderr = collections.deque(maxlen=STDERR_LINES)
        self.seen = 0
        # One monotonic counter numbers every request - jobs and offloads alike -
        # so an answer can be matched to the request that asked for it.
        self.request = 0
        self.job_id = 0
        self.ready_limit = ready_timeout()
        self.fresh = True
        self._in_flight = False
        self._lock = threading.Lock()

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        command = [str(self.exe), "-I", "-X", "utf8", str(BOOT), "--serve",
                   "--idle", f"{self.idle:g}"]
        for module in self.stages:
            command += ["--stages", module]
        # POSIX: its own group, so the kill reaches anything the stage started.
        options = {"start_new_session": True} if os.name == "posix" else {}
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, **options)
        except OSError as error:
            raise WorkerUnavailable(f"cannot start {self.exe}: {error}") from error
        self.events = queue.Queue()
        self.decoder = protocol.StreamDecoder()
        self.seen = 0
        threading.Thread(target=self._read_stdout,
                         args=(self.process.stdout, self.decoder, self.events),
                         name=f"{self.name}-stdout", daemon=True).start()
        threading.Thread(target=self._read_stderr,
                         args=(io.BufferedReader(self.process.stderr),),
                         name=f"{self.name}-stderr", daemon=True).start()
        self.fresh = True
        return self._await_ready()

    def _await_ready(self):
        """Wait for the child's ready event, or take the tree down and say why.

        Ready means the interpreter came up and the stage module imported.  Past
        the budget the child is no use to this prompt and may never be any use to
        the next: the tree is killed and the caller runs the stage here.
        """
        started = time.monotonic()
        while True:
            left = None
            if self.ready_limit > 0:
                left = self.ready_limit - (time.monotonic() - started)
                if left <= 0:
                    self.kill()
                    raise WorkerNotReady(
                        f"{self.name}: not ready in {self.ready_limit:g} s, "
                        f"killed the process tree{self._tail()}")
            try:
                event = self.events.get(timeout=POLL if left is None else min(left, POLL))
            except queue.Empty:
                continue
            if event is None:
                raise self._died()
            if event.kind == protocol.READY:
                return self
            if event.kind == protocol.FAILED:
                self.seen += 1
                detail = (f"{self.name}: the child could not start: "
                          + self._failure(event.payload) + self._tail())
                # It said it cannot start; take down whatever is left of it
                # rather than holding a process that will never answer.
                self.kill()
                raise WorkerUnavailable(detail)
            # An event that is not READY or FAILED before one of them cannot be
            # trusted as readiness: drop it and keep waiting.

    def run(self, job, on_event=None, cancel=None):
        """Run one job in the child and return its result dict.

        on_event sees every progress/compute_plan event as it arrives; if it
        raises, the job is stopped (cancel, then CANCEL_GRACE, then the tree)
        before the caller's exception reaches it.
        """
        with self._lock:
            try:
                return self._run(job, on_event, cancel)
            except BaseException:
                # Whatever ended the wait - the caller's on_event, a kill, an
                # interrupt in this process - the child must not still be inside
                # the job while the caller's context managers remove its files.
                try:
                    self._converge()
                finally:
                    self._discard(job)
                raise

    def offload(self, scope=None):
        """Move resident models in a running child off CUDA without killing the child.

        Numbered like a job, and the answer must carry that number: a ready left
        over from an earlier request is discarded instead of being read as this
        one's.  A request that does not answer in OFFLOAD_TIMEOUT takes the child
        down, because a late answer would be exactly such a leftover.
        """
        with self._lock:
            if not self.alive():
                return False
            try:
                self.request += 1
                request_id = self.request
                self._send({"op": "offload", "id": request_id, "scope": scope})
                deadline = time.monotonic() + OFFLOAD_TIMEOUT
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        self.kill()
                        return False
                    try:
                        event = self.events.get(timeout=min(POLL, left))
                    except queue.Empty:
                        continue
                    if event is None:
                        self.kill()
                        return False
                    if event.id is not None and event.id != request_id:
                        continue
                    if event.kind == protocol.FAILED:
                        return False
                    if event.kind == protocol.READY:
                        return True
            except WorkerUnavailable:
                return False

    def close(self):
        """Ask the child to stop, then take the tree down if it did not."""
        with self._lock:
            self._in_flight = False
            if self.alive():
                try:
                    self._send({"op": "stop"})
                    self.process.wait(timeout=CANCEL_GRACE)
                except (WorkerUnavailable, subprocess.TimeoutExpired):
                    self.kill()
            self._drop()

    def kill(self):
        """killpg / taskkill /T over the child, then reap and close it; True when it was up."""
        self._in_flight = False
        process, self.process = self.process, None
        if process is None:
            return False
        running = process.poll() is None
        if running:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            else:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except OSError:
                    process.kill()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        self._close(process)
        return running

    def _run(self, job, on_event, cancel):
        self._ensure()
        self.seen = 0
        # Every request is numbered: a cancel names one, so a cancel that crosses
        # its own result on the wire cannot stop the job after it, and an offload
        # answer cannot be read as a job's.
        self.request += 1
        self.job_id = self.request
        sent = time.monotonic()
        self._in_flight = True
        self._send({"op": "job", "id": self.job_id, "job": job})
        deadline = None
        while True:
            # Cancel and the kill deadline are checked every time round, not only
            # when the queue is empty: a stage that emits faster than POLL must
            # not be able to starve either of them.
            now = time.monotonic()
            if deadline is not None:
                if now >= deadline:
                    self.kill()
                    raise Cancelled(f"{self.name}: no answer to cancel in {CANCEL_GRACE:g} s,"
                                    " killed the process tree")
            else:
                # A child that never got ready can still swallow the first job
                # whole - the import that stalls happens inside the stage - so the
                # same budget covers the first answer it owes.  It is a budget on
                # silence: once any event has been seen the child is alive and the
                # pass is allowed to be long.
                if (self.fresh and self.seen == 0 and self.ready_limit > 0
                        and now - sent > self.ready_limit):
                    self.kill()
                    raise WorkerNotReady(
                        f"{self.name}: no event in {self.ready_limit:g} s on its first job, "
                        f"killed the process tree{self._tail()}")
                if cancel is not None and cancel():
                    deadline = self._ask_to_cancel()
            left = POLL if deadline is None else min(POLL, max(deadline - time.monotonic(), 0.0))
            try:
                event = self.events.get(timeout=left)
            except queue.Empty:
                continue
            if event is None:
                raise self._died()
            if not self._mine(event):
                continue                    # another request's event: never this job's
            self.seen += 1
            # It has spoken: from here the first-job budget no longer applies.
            self.fresh = False
            if event.kind == protocol.RESULT:
                self._in_flight = False
                return event.payload
            if event.kind == protocol.FAILED:
                self._in_flight = False
                if event.payload.get("reason") == "cancelled":
                    raise Cancelled(f"{self.name}: cancelled")
                raise WorkerFailed(self._failure(event.payload))
            if on_event is not None:
                try:
                    on_event(event)
                except BaseException:
                    # The caller gave up mid-job; the child is still inside it.
                    # Converge synchronously, then let the caller's exception
                    # through: run() converges again (a no-op once this is done).
                    self._converge()
                    raise

    def _converge(self):
        """Make an abandoned job stop before the caller's stack unwinds.

        A cancel line, then up to CANCEL_GRACE for this job's terminal event, then
        the process tree.  Only this job's events count: another request's event
        is discarded, and once the job is over the queue is drained, so the next
        job or offload can never read a stale answer from it.  That also means
        the job directory the caller is about to remove has no writer left.
        """
        if not self._in_flight:
            self._drain()
            return
        self._in_flight = False
        deadline = self._ask_to_cancel()
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.kill()
                self._drain()
                return
            try:
                event = self.events.get(timeout=min(POLL, left))
            except queue.Empty:
                continue
            if event is None:
                self._drop()
                self._drain()
                return
            if not self._mine(event):
                continue
            if event.kind in (protocol.RESULT, protocol.FAILED):
                self._drain()
                return

    def _mine(self, event):
        """Whether an event answers the request in flight; a legacy child sends no id."""
        return event.id is None or event.id == self.job_id

    def _drain(self):
        """Discard whatever is already queued from a request that is over."""
        if self.events is None:
            return
        dead = False
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if event is None:
                dead = True
        if dead:
            self._drop()

    def _ensure(self):
        if not self.alive():
            self._drop()
            self.start()
        return self

    def _ask_to_cancel(self):
        """Send the cancel line; returns when the kill is due if nothing answers."""
        try:
            self._send({"op": "cancel", "id": self.job_id})
        except WorkerUnavailable:
            return time.monotonic()
        return time.monotonic() + CANCEL_GRACE

    def _send(self, message):
        if self.process is None:
            raise WorkerUnavailable(f"{self.name}: no child is running")
        data = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        try:
            written = 0
            while written < len(data):
                written += self.process.stdin.write(data[written:])
            self.process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as error:
            self.kill()
            raise WorkerUnavailable(f"{self.name}: the child stopped taking jobs: {error}") from error

    def _died(self):
        code = None
        if self.process is not None:
            try:
                code = self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.kill()
                code = None
        tail = self._tail()
        name, seen = self.name, self.seen
        self._drop()
        detail = f"the child exited with code {code}" + tail
        if seen:
            return WorkerFailed(f"{name}: {detail}")
        # Nothing ever arrived: the interpreter, the boot script or an import is
        # broken, and the stage itself never ran - the caller may run it here.
        return WorkerUnavailable(f"{name}: no event before exit, {detail}")

    def _tail(self, lines=4):
        """The last stderr lines, as a suffix for an error message."""
        return "".join(f" | {line}" for line in list(self.stderr)[-lines:])

    @staticmethod
    def _failure(payload_):
        reason = payload_.get("reason") or "failed"
        error = payload_.get("error")
        return f"{reason}: {error}" if error else reason

    def _discard(self, job):
        """Nothing a killed job wrote may survive it."""
        directory = (job.get("output") or {}).get("dir") if isinstance(job, dict) else None
        if directory:
            payload.sweep(directory)

    def _drop(self):
        self._in_flight = False
        process, self.process = self.process, None
        if process is not None:
            self._close(process)

    @staticmethod
    def _close(process):
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass

    @staticmethod
    def _read_stdout(stream, decoder, events):
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                for event in decoder.feed(chunk):
                    events.put(event)
        except (OSError, ValueError):
            pass
        finally:
            for event in decoder.close():
                events.put(event)
            events.put(None)

    def _read_stderr(self, stream):
        try:
            for line in stream:
                self.stderr.append(line.decode("utf-8", "replace").rstrip())
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except (OSError, ValueError):
                pass


_CHILDREN = {}
# Stages whose child never became ready: every later prompt would pay the same
# budget for the same answer, so the lane answers from memory instead.
_BROKEN = {}

# Share one resident perception process across heavy CUDA stages so SAM 3D Body
# and VGGT run under mutual exclusion rather than holding two CUDA contexts.
PERCEPTION = "perception"
STAGE_GROUPS = {
    "sam3d_tokens": PERCEPTION,
    "vggt_camera": PERCEPTION,
}


def _child_key(stage):
    return STAGE_GROUPS.get(stage, stage)


def ready_timeout():
    """Seconds a fresh child has to say it is ready; 0 waits forever."""
    value = os.environ.get("FLOWHMR_WORKER_READY_TIMEOUT", "").strip()
    if not value:
        return READY_TIMEOUT
    try:
        return max(float(value), 0.0)
    except ValueError:
        return READY_TIMEOUT


def enabled():
    """Whether the node layer should hand its heavy stages to a child at all."""
    return os.environ.get("FLOWHMR_WORKER", "").strip().lower() not in ("0", "off", "inproc", "process")


def interrupted():
    """ComfyUI's interrupt button, or False when this is not ComfyUI.

    Imported lazily: a child must never initialise ComfyUI's model manager, and
    only the parent calls this.
    """
    try:
        import comfy.model_management as mm
    except ImportError:
        return False
    return bool(mm.processing_interrupted())


def run(job, on_event=None, cancel=None, stages=()):
    """Run one job in the resident child for its stage; returns the result dict.

    The child is found (or started) by stage name, so two prompts in a row reuse
    one process and its loaded weights.  'stages' adds registration modules to a
    child that has to be started, which is how a lane keeps a stage outside
    stages.py.
    """
    if not enabled():
        raise WorkerUnavailable("FLOWHMR_WORKER is off")
    stage = job.get("stage") if isinstance(job, dict) else None
    if not isinstance(stage, str) or not stage:
        raise ValueError(f"a job needs a stage name, got {job!r:.120}")
    key = _child_key(stage)
    broken = _BROKEN.get(key)
    if broken is not None:
        raise WorkerNotReady(f"{broken} (not retrying)")
    child = _CHILDREN.get(key)
    if child is None or not child.alive():
        child = _CHILDREN[key] = Child(key, stages=stages)
    try:
        return child.run(job, on_event, cancel)
    except WorkerUnavailable as error:
        _CHILDREN.pop(key, None)
        if isinstance(error, WorkerNotReady):
            _BROKEN[key] = str(error)
        raise


def offload(stage=None, scope=None):
    """Move cached weights in alive resident child(ren) off CUDA without killing them."""
    keys = [_child_key(stage)] if stage else list(_CHILDREN)
    moved = False
    for key in dict.fromkeys(keys):
        child = _CHILDREN.get(key)
        if child is not None and child.offload(scope=scope):
            moved = True
    return moved


def shutdown(stage=None):
    """Stop one resident child, or all of them, and forget what would not start.

    Forgetting the latched failures is what makes this the way out of a bad
    machine state: the next prompt tries a child again.
    """
    keys = [_child_key(stage)] if stage else list(_CHILDREN)
    for name in dict.fromkeys(keys):
        child = _CHILDREN.pop(name, None)
        if child is not None:
            child.close()
    broken_keys = [_child_key(stage)] if stage else list(_BROKEN)
    for name in dict.fromkeys(broken_keys):
        _BROKEN.pop(name, None)


atexit.register(shutdown)