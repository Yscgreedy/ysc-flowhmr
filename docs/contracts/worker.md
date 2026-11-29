# worker.md - the child process and its line protocol

Status: W0 skeleton, frozen 2026-11-29.  Owner of flowhmr_core/worker/ and
worker_boot.py: lane L-C.  The node layer only calls the seam documented below.

## Why a process

Three things the in-process path cannot do: stream progress out of a stage that has
no hooks (VGGT today), stop a stage between chunks, and survive a hard OOM without
taking the ComfyUI prompt down with it.  A child process gives all three for free -
its exit code and its stdout are the only contract.

## Invocation

    python -I -X utf8 worker_boot.py <job.json>      # or: worker_boot.py -

- `-I` keeps the child away from the user's site-packages and does NOT put the
  script's directory on `sys.path`; `worker_boot.py` inserts the pack root itself, so
  the child imports the same files the parent does and nothing from the install.
- `-X utf8` makes stdout UTF-8 regardless of the console codepage; the protocol is
  UTF-8 either way, the flag only stops a stray print from raising.
- The job is a JSON file, or `-` for stdin.

## The job

A plain JSON object, because it is the argument of a process:

    {"stage": "name", ...that stage's parameters...}

`runner.run()` looks the stage up in `runner.STAGES` and calls it as
`fn(job, emit, cancel) -> dict`; the returned dict is the payload of the result
event.  A stage registers itself with `@runner.stage("name")`.  Today no stage is
registered: a job is refused with `ValueError("unknown job stage ...")` rather than
silently doing nothing.  L-C moves stages in one at a time, starting with the token
pass behind `nodes/perception.py`.

## The protocol

One JSON object per line on the child's stdout, each behind the prefix
`@@FLOWHMR@@`:

    @@FLOWHMR@@{"kind":"progress","payload":{"step":3,"total":16}}

The body is `{"kind": ..., "payload": {...}}` with sorted keys and no spaces, so the
same event is the same bytes on every run.  Kinds:

| kind | payload | written by |
|---|---|---|
| `progress` | `step`, `total`, `message` (and whatever the stage adds) | stage, between chunks |
| `compute_plan` | the ladder walk: `levels`, `admitted`, `source` | stage, when it changes level |
| `result` | the stage's result dict | `runner.run()` on success |
| `failed` | `reason`, and `error` / `traceback` when a stage raised | `worker_boot.main()` |

`encode(event)` refuses a kind outside that list, so a typo cannot reach the parent.
`decode(line)` refuses a line without the prefix, a body that is not an object, an
unknown kind and a non-object payload, and raises `ProtocolError` (a `ValueError`).

## The reader

`StreamDecoder.feed(chunk)` takes raw bytes and returns the events completed by that
chunk; `close()` flushes the incremental decoder and takes a last line that never got
its newline.  Three rules, each one a way the parent could otherwise lose an event:

- UTF-8 is decoded incrementally.  A multi-byte character split across two reads is
  still one character; a per-chunk `decode()` would produce a replacement character
  and fail the JSON parse.
- A line that runs past `MAX_LINE` (64 KiB) without a newline is truncated to its
  tail and dropped when it finally ends: it cannot be JSON any more.  The drop is
  counted in `dropped` instead of surfacing as a parse error nobody can act on.
- A line without the prefix is kept in `stray` (the last 32, each capped at 8 KiB) and
  never becomes an event.  A library print is information, not a failure.

## Cancel and exit codes

Stopping is a flag, not a kill.  The parent sets `CancelFlag`; every stage calls
`cancel.check()` between steps, which raises `runner.Cancelled`; `worker_boot` turns
that into an exit code.  A stage inside one long kernel is not interruptible - that is
why a stage polls between chunks rather than mid-call.

| code | meaning |
|---|---|
| 0 | done; a `result` event was written |
| 1 | failed; a `failed` event says why, stderr has the traceback |
| 2 | cancelled on request; no result, and nothing the parent may keep |

`worker_boot.py` also turns SIGINT/SIGTERM into the same flag, so a parent that has
to kill sends the signal first and reads the exit code as the acknowledgement.

## Seams in the node layer

Two call points exist today and neither changes behaviour:

- `nodes/perception.py: _extract_tokens(...)` - the body is the in-process
  `extract_tokens` call.  L-C replaces the body with `worker.run(job, on_event)` and
  keeps the in-process call as the fallback when a child cannot be started.  Both
  token nodes (`SAM3DFeatureExtract`, `FlowHMRTokenCache`) go through it.
- `nodes/postprocess.py: _join(...)` - the per-channel join in Motion Concat, which
  is where the seam pass (lane L-D) and a chunked concat land.

## What W0 does not ship

- No stage implementations; no watchdog, no stderr drainer, no restart policy.
- No cancellation of a running kernel, only between steps.
- No shared-memory hand-off: a result crosses as a file path, not as tensors on a
  protocol line.
