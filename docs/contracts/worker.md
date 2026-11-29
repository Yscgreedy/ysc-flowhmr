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

    {"op": "job", "id": 7, "job": {...}}   run it; progress/ready/result/failed come back
    {"op": "cancel", "id": 7}              set the flag the running stage polls
    {"op": "stop"}                         exit between jobs

A separate thread reads them, so a `cancel` reaches a running stage's flag while
the main thread is inside the stage.  That thread looks at the pipe instead of
blocking on it (`PeekNamedPipe` on Windows, `select` on POSIX, `os.read` only
when bytes are waiting, 50 ms between looks).  This is not a style choice: a
thread parked in a read on stdin takes the next DLL load in the same process with
it - measured here, `import torchmetrics` is 9.8 s on its own and did not finish
inside 150 s with such a thread present - and the stages import their third-party
trees *while serving*, so the first job used to sit there for minutes.  The same
measurement says the parent is not exposed: its reader threads block on the
child's pipes and the parent's own imports stay fast.  Every job is numbered: a cancel names the job
it means, so a cancel that crosses its own result on the wire cannot stop the job
after it, and one that arrives before its job started cancels that job.  A job
line whose `op` or `job` is malformed answers `failed` with `bad command` /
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
  covers the first answer a fresh child owes its first job.  A child that has
  answered a job before is not held to it: a long pass is allowed to be long.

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
job's directory.  The whole stop fits in two seconds.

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

## What this does not ship

- No shared-memory hand-off: a job's arrays cross as a file, which is 284 MB
  written and read for a 48 frame 1080p clip (~0.3 s each way on this box).
- No watchdog on later jobs: a child that answered a job once and then wedges in a
  pass is only reachable by cancel.  Progress events are per frame, so a live pass
  keeps talking.
- No restart policy beyond "the next call spawns a new child".
- No ready handshake on the parent's side of the *model*: the child reports that
  its modules imported, not that a checkpoint is on the device.  A slow load is
  progress events, not silence.