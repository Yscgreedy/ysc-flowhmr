# worker.md - the child process and its line protocol

Status: landed 2026-11-29 (W1-C); owner of flowhmr_core/worker/ and worker_boot.py:
lane L-C.  The node layer only calls the seams in the last section.

## Why a process

Four things the in-process path cannot do: stream progress out of a stage that has
no hooks, stop a stage between chunks, survive a hard OOM without taking the
ComfyUI prompt down with it, and keep 3.5 GB of weights loaded between prompts
instead of reloading them for every one.  A child process gives all four; its exit
code and its stdout are the only contract.

## Invocation

    python -I -X utf8 worker_boot.py <job.json|->        # one job, then exit
    python -I -X utf8 worker_boot.py --serve [--idle 300] [--stages MOD]

- `-I` keeps the child away from the user's site-packages and does NOT put the
  script's directory on `sys.path`; `worker_boot.py` inserts the pack root itself,
  so the child imports the same files the parent does and nothing from the install.
- `-X utf8` makes stdout UTF-8 regardless of the console codepage.
- The job is a JSON file, or `-` for stdin.  In `--serve` mode jobs come as
  commands over stdin (below) and the process outlives them.
- `--stages MOD` registers an extra stage module beside `flowhmr_core.worker.stages`:
  a dotted name, or a path to a `.py` file.  The tests use it; a lane that keeps a
  stage outside `stages.py` names it here.

## The job

A plain JSON object, because it is the argument of a process:

    {"stage": "sam3d_tokens", "model": {...}, "inputs": {"path": ..., "arrays": {...}}, ...}

`runner.run()` looks the stage up in `runner.STAGES` and calls it as
`fn(job, emit, cancel) -> dict`; the returned dict is the payload of the result
event.  Two stages are registered, by name from `runner`:

| stage | what it does | job fields | result payload |
|---|---|---|---|
| `sam3d_tokens` | the SAM 3D Body body+hand pass for one clip | `model{source,checkpoint,mhr,device}`, `hand_stride`, `offload` | `path`, `arrays`, `frames`, `ladder`, `checkpoint`, `source`, `load{loaded,seconds}` |
| `vggt_camera` | one VGGT-Omega camera estimate | `model{source,checkpoint,device,compact}`, `interval`, `resolution`, `offload` | `path`, `arrays{rotation,intrinsic,frame_index,sampled,valid}`, `camera{quality,frames,budget,resolution}`, `load` |

Every job also carries `inputs{path, arrays}` and `output{dir}`.  Arrays never
travel on a protocol line: the parent writes one inputs npz, the stage writes one
result npz, and both are declared with their shapes in the JSON that names them
(`arrays` is `{name: shape}`).  A writer goes through `<name>.part.npz` and
`os.replace`, so a child killed mid-write leaves a file nobody reads; the parent
sweeps those names when a job does not end on its own terms and checks what it
read against the declared shapes before any of it is used.  The job's own
directory is a temporary one the builder made and removes.

## The protocol

One JSON object per line on the child's stdout, each behind the prefix
`@@FLOWHMR@@`:

    @@FLOWHMR@@{"kind":"progress","payload":{"step":3,"total":16}}

The body is `{"kind": ..., "payload": {...}}` with sorted keys and no spaces, so
the same event is the same bytes on every run.  Kinds:

| kind | payload | written by |
|---|---|---|
| `progress` | `step`, `total`, `message` (and whatever the stage adds) | stage, between chunks |
| `compute_plan` | the ladder walk: `levels`, `admitted`, `source` | stage, when it changes level |
| `ready` | `pid` | `worker_boot`, once the stage modules are imported |
| `result` | the stage's result dict | `runner.run()` on success |
| `failed` | `reason`, and `error` / `traceback` when a stage raised | `worker_boot.main()` |

`encode(event)` refuses a kind outside that list, so a typo cannot reach the
parent.  `decode(line)` refuses a line without the prefix, a body that is not an
object, an unknown kind and a non-object payload, and raises `ProtocolError`
(a `ValueError`).

An event may also carry `"id"`: the job or offload request it answers, as an
integer in the top-level object.  `Event.id` is a field of its own, never a key
inside the payload - a handler comparing payloads sees exactly what the stage
wrote - and `encode()` omits it when it is `None`, so a one-shot job and a child
that predates ids write the same bytes they always did:

    @@FLOWHMR@@{"id":7,"kind":"progress","payload":{"step":3,"total":16}}

`decode()` accepts a missing or `null` id as `None` and refuses an id that is not
an integer.  In serve mode every event written for a request carries that
request's id; that is what lets the parent match an answer to the request that
asked for it and discard one that belongs to another.

## The reader

`StreamDecoder.feed(chunk)` takes raw bytes and returns the events completed by
that chunk; `close()` flushes the incremental decoder and takes a last line that
never got its newline.  Three rules, each one a way the parent could otherwise
lose an event:

- UTF-8 is decoded incrementally.  A multi-byte character split across two reads is
  still one character; a per-chunk `decode()` would produce a replacement character
  and fail the JSON parse.
- A line that runs past `MAX_LINE` (64 KiB) without a newline is truncated to its
  tail and dropped when it finally ends: it cannot be JSON any more.  The drop is
  counted in `dropped` instead of surfacing as a parse error nobody can act on.
- A line without the prefix is kept in `stray` (the last 32, each capped at 8 KiB)
  and never becomes an event.  A library print is information, not a failure.

stderr is not protocol: the parent drains it into the last 40 lines and quotes
them in an error when the child dies.

## Serve mode: the commands on stdin

One JSON object per line, no prefix, one job at a time:

    {"op": "job", "id": 7, "job": {...}}     run it; progress/ready/result/failed come back
    {"op": "cancel", "id": 7}                set the flag the running stage polls
    {"op": "offload", "id": 8, "scope": ...}  move resident models off the device
    {"op": "stop"}                           exit between jobs

A separate thread reads them, so a `cancel` reaches a running stage's flag while
the main thread is inside the stage.  That thread looks at the pipe instead of
blocking on it (`PeekNamedPipe` on Windows, `select` on POSIX, `os.read` only
when bytes are waiting, 50 ms between looks).  This is not a style choice: a
thread parked in a read on stdin takes the next DLL load in the same process with
it - measured here, `import torchmetrics` is 9.8 s on its own and did not finish
inside 150 s with such a thread present - and the stages import their third-party
trees *while serving*, so the first job used to sit there for minutes.  The same
measurement says the parent is not exposed: its reader threads block on the
child's pipes and the parent's own imports stay fast.

Every request is numbered, and `cancel` is scoped to the job its id names:

- the id of the job in flight sets the flag;
- an id beyond the last started job is remembered, and answered when that job
  starts - `begin(id)` clears the flag first and sets it again if the id was
  pre-cancelled;
- an id of a job that is already over is dropped: it does not set the flag and is
  not remembered, so a cancel that crossed its own result on the wire cannot stop
  the job after it, and cannot leak into a later one.

`begin(id)` / `end(id)` bracket each job and hold the active id, the high-water
mark of started ids and the pre-cancelled set under one lock, because the cancel
line is answered by the reader thread while the job runs on the main one.

`offload` runs the stage module's `offload(scope)` hook when it has one, then
answers `ready` with the request's id.  If the hook raises, the answer is
`failed` with `reason: offload failed`, the `repr` and the traceback, and the
process keeps serving: an offload error must not take a resident worker that
holds the weights with it.  The parent waits `max(CANCEL_GRACE, 5 s)` for the
numbered answer; a request that does not answer in that budget is taken down, so
a late `ready` cannot linger and be read as the next request's answer.

A job line whose `op` or `job` is malformed answers `failed` with `bad command` /
`bad job` and the process keeps serving.  With no command for `--idle` seconds
(default 300) the process exits 0 and its weights go with it; that timeout is the
bound on how long a resident model outlives the prompt that loaded it.

## Ready, and the budget for it

`worker_boot` emits `ready` once the stage modules are imported, i.e. as soon as
the process can run anything.  The parent waits for it before sending a job, with
`READY_TIMEOUT` (default 120 s, `FLOWHMR_WORKER_READY_TIMEOUT` overrides, `0`
waits forever).  Past the budget the parent kills the process tree and raises
`WorkerNotReady` (a `WorkerUnavailable`), which is the answer the node layer runs
the stage in-process on.

Two reasons it is a budget and not an assumption:

- a first import inside a fresh interpreter is normally seconds, but a DLL load
  can stall for minutes on a loaded machine, and a prompt must not wait for one.
  (The one that motivated this - a blocked stdin read freezing the next DLL load,
  `scipy.linalg.blas` reached through the SAM 3D tree - is fixed at its source in
  `_Commands`; the budget stays as the backstop for the cases not yet named.)
- such a stall happens inside the stage, not before it, so the same budget also
  covers the first answer a fresh child owes its first job.  It is a budget on
  *silence*: as soon as any event for that job arrives - one `progress` line is
  enough - the child has proved it is alive and the budget stops applying, so a
  healthy first pass that streams progress for longer than `READY_TIMEOUT` is
  not killed.  A child that emits nothing at all in the budget is taken down and
  latches the lane, as above.  A child that has answered a job before is not
  held to the budget at all: a long pass is allowed to be long.

A ready failure latches the lane: `worker.run()` remembers the reason per stage and
answers instantly from then on ("not retrying") instead of paying the budget for
every prompt.  `worker.shutdown()` - or a restart - forgets the latch and the child
is tried again.  `FLOWHMR_WORKER=off` skips the child path entirely, which is the
switch to hand a user who has to get a shot out.

## Cancel and exit codes

Stopping is a flag, not a kill.  The parent sets `CancelFlag` (or sends the
`cancel` line, which sets it from the reader thread); every stage calls
`cancel.check()` between steps, which raises `runner.Cancelled`.  A stage inside
one long kernel is not interruptible - that is why a stage polls between chunks
(the token pass polls once per frame) rather than mid-call.

The parent's stop is: send `cancel`, wait `CANCEL_GRACE` (1.5 s) for the child to
answer, then take the process tree down (`taskkill /F /T` on Windows,
`killpg(SIGKILL)` on POSIX) and sweep the half-written `.part` files out of the
job's directory.  The whole stop fits in two seconds.  The parent's cancel
callback and that deadline are checked on every pass of the wait loop, not only
when the child is quiet: a stage that emits `progress` faster than the 0.1 s poll
cannot starve either the cancel line or the hard kill.

When the caller's `on_event` raises - ComfyUI's `InterruptProcessingException`
is the one this exists for - the job does not outlive the call.  The parent sends
`cancel`, waits up to `CANCEL_GRACE` for that job's `result` / `failed` (or for
the child to exit), kills the tree if neither arrives, discards any event that is
not that job's, and only then re-raises the caller's exception.  The job's
temporary directory and its shared-memory segment are therefore removed after
the writer is gone, and the next job or `offload()` cannot read a stale answer
from the abandoned one.

| code | meaning |
|---|---|
| 0 | done or idle; a `result` event was written for every job that ran |
| 1 | failed; a `failed` event says why, stderr has the traceback |
| 2 | cancelled on request; no result, and nothing the parent may keep |

`worker_boot` turns SIGINT/SIGTERM into the same flag, so a parent that has to kill
sends the signal first and reads the exit code as the acknowledgement.  A serving
child keeps going after a cancelled or failed job; the code is the last job's only
in one-shot mode.

## FLOWHMR_WORKER_TRACE

Set it to a number of seconds and the child dumps every thread's stack to its own
stderr that often (`faulthandler.dump_traceback_later`).  A child that stops
answering holds a model and a card, and this is how to see what it is doing from
outside; the parent keeps the last 40 stderr lines and quotes them in an error.

## Seams in the node layer

Two call points, both with the in-process call as the fallback:

- `nodes/perception.py: _extract_tokens(...)` - builds a `worker_jobs.sam3d` job,
  runs it through `worker.run`, reads the result back with `worker_jobs.sam3d_result`
  (which also checks the child loaded the same checkpoint).  Both token nodes
  (`SAM3DFeatureExtract`, `FlowHMRTokenCache`) go through it.
- `nodes/perception.py: FlowHMRVGGTCamera.estimate(...)` - same shape with
  `worker_jobs.vggt` / `vggt_result`.

`WorkerUnavailable` (and therefore `WorkerNotReady`) prints one line, once per
stage - `[worker] <stage>: running in this process instead: <reason>` - and the
stage runs here.  `WorkerFailed` does not fall back: the stage ran and failed, and
running it twice only doubles the cost.

## Memory: two copies of the weights, on purpose

The loader node has already loaded SAM 3D Body (2.1 GB checkpoint, ~3.5 GB of
weights) or VGGT (4.3 GB checkpoint) in the parent before the seam is called, and
the child loads its own copy because it is a different process.  What the parent
does with the bytes it already holds:

- **VRAM**: the parent evicts its copy (`sam3d.cpu()`, or `_cache` entry
  `.cpu()` for VGGT) before the job starts, because one 8 GB card cannot hold two.
  The child's copy stays on the device between jobs and is dropped by
  `offload=True` on the job (the node's `offload_after`), or when the child exits
  after `--idle`.
- **RAM**: the parent's copy stays resident - it is the node's return value - so
  the expected ceiling is twice the weights' host footprint (SAM 3D Body ~7 GB,
  VGGT ~9 GB) while a child is alive.  A machine that cannot afford that should run
  with `FLOWHMR_WORKER=off` and keep the single in-process copy.

## Shared memory

When `payload.shm_enabled()` is true (the default; `FLOWHMR_WORKER_IPC=npz`
turns it off) a job's input arrays cross in one `SharedMemory` segment and the
parent owns its lifetime: the child attaches, copies out, validates every
`offset`/`nbytes` against the declared size, and closes its handle; the parent
closes and unlinks once the job is over.  On POSIX attaching registers the
segment with the resource tracker, so the receiver unregisters its own
attachment: a resident child that attaches a segment per job would otherwise
report every one of them as leaked when it exits.  If shared memory is
unavailable the arrays fall back to one atomic npz, which is 284 MB written and
read for a 48 frame 1080p clip (~0.3 s each way on this box).

## What this does not ship

- No watchdog on later jobs: a child that answered a job once and then wedges in a
  pass is only reachable by cancel.  Progress events are per frame, so a live pass
  keeps talking.
- No restart policy beyond "the next call spawns a new child".
- No ready handshake on the parent's side of the *model*: the child reports that
  its modules imported, not that a checkpoint is on the device.  A slow load is
  progress events, not silence.