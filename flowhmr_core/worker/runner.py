"""The shape of a worker job and how it stops.

A job is a plain dict, because it is the argument of a process: it names one
stage from STAGES and carries that stage's parameters.  The stage is called with
(job, emit, cancel) and returns the dict that becomes the result event.

Stopping is a flag, not a kill: the parent sets it, every stage calls
cancel.check() between steps, and the raised Cancelled travels out to the exit
code table below.  A stage that is inside one long kernel is not interruptible -
that is why the stages that own one poll between chunks rather than mid-call.

Contract: docs/contracts/worker.md.
"""

from . import protocol

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CANCELLED = 2

# The stages this build runs in a child (stages.py).  The names live here because
# both sides need them: the child registers them, the parent's job builders name
# them, and a typo has to be one typo in one place.
SAM3D_TOKENS = "sam3d_tokens"
VGGT_CAMERA = "vggt_camera"

STAGES = {}


class Cancelled(Exception):
    """The parent asked to stop; the stage leaves its work where it is."""


class CancelFlag:
    """One bit the parent sets and the stage reads between steps."""

    def __init__(self):
        self._set = False

    def set(self):
        self._set = True

    def is_set(self):
        return self._set

    def clear(self):
        """Forget a cancel, so a resident child can take the job after it."""
        self._set = False

    def check(self):
        """Raise Cancelled when the parent asked to stop; otherwise return None."""
        if self._set:
            raise Cancelled("cancelled by the parent")
        return None


def stage(name):
    """Register one job stage: fn(job, emit, cancel) -> dict."""

    def keep(function):
        STAGES[name] = function
        return function

    return keep


def run(job, on_event, cancel=None):
    """Run one job and return its result dict.

    The stages move here from the parent process one at a time; with none
    registered, a job is rejected rather than silently doing nothing.
    """
    if not isinstance(job, dict):
        raise TypeError(f"job must be a dict, got {type(job).__name__}")
    name = job.get("stage")
    function = STAGES.get(name)
    if function is None:
        raise ValueError(f"unknown job stage {name!r}: this build runs {sorted(STAGES)}")
    flag = cancel if cancel is not None else CancelFlag()

    def emit(kind, **payload):
        on_event(protocol.Event(kind, payload))

    emit(protocol.PROGRESS, step=0, total=1, message=f"stage: {name}")
    flag.check()
    result = function(job, emit, flag)
    if not isinstance(result, dict):
        raise TypeError(f"stage {name!r} returned {type(result).__name__}, expected a dict")
    return result