"""The line protocol between the parent process and the worker child.

One JSON object per line on the child's stdout, each behind a prefix, so a stray
print from a library can never be read as an event.  stdout may arrive in pieces
and in arbitrary byte chunks, so the reader decodes UTF-8 incrementally and emits
one Event per complete line.

    reader = StreamDecoder()
    for event in reader.feed(chunk):   # one or more events, or none
        ...
    for event in reader.close():       # a last line without a trailing newline

A protocol line that never ends is dropped rather than buffered: the tail is kept
so the next newline still ends it, and the line is counted in the dropped counter
instead of failing the JSON parse somewhere in the middle.

Contract: docs/contracts/worker.md.
"""

import codecs
import json
from dataclasses import dataclass, field

PREFIX = "@@FLOWHMR@@"
MAX_LINE = 64 * 1024

PROGRESS = "progress"
COMPUTE_PLAN = "compute_plan"
READY = "ready"
RESULT = "result"
FAILED = "failed"
KINDS = (PROGRESS, COMPUTE_PLAN, READY, RESULT, FAILED)


class ProtocolError(ValueError):
    """A line that claims to be a protocol event and is not one."""


@dataclass(frozen=True)
class Event:
    """One event: a kind from KINDS, its JSON payload and the request it answers.

    The payload is the dict that goes over the wire, not a copy of it: handlers
    read it and never mutate it, because a second handler sees the same object.

    'id' is the job or offload request this event belongs to.  It is optional and
    omitted from the wire when None, so a child that predates it, a one-shot job
    and every existing construction keep the exact bytes they had before.  The id
    is a field of its own, never a key inside the payload: a handler comparing
    payloads sees what the stage wrote, no more.
    """

    kind: str
    payload: dict = field(default_factory=dict)
    id: int | None = None


def encode(event):
    """One protocol line, newline included, as UTF-8 bytes."""
    if event.kind not in KINDS:
        raise ProtocolError(f"unknown event kind {event.kind!r}, expected one of {KINDS}")
    body = {"kind": event.kind, "payload": event.payload}
    if event.id is not None:
        body["id"] = event.id
    line = PREFIX + json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return (line + "\n").encode("utf-8")


def decode(line):
    """The inverse of encode, for one line with or without its trailing newline."""
    if isinstance(line, (bytes, bytearray, memoryview)):
        line = bytes(line).decode("utf-8")
    text = line.rstrip("\r\n")
    if not text.startswith(PREFIX):
        raise ProtocolError(f"line does not start with {PREFIX!r}: {text[:80]!r}")
    try:
        body = json.loads(text[len(PREFIX):])
    except ValueError as error:
        raise ProtocolError(f"event body is not JSON: {error}") from error
    if not isinstance(body, dict):
        raise ProtocolError(f"event body is {type(body).__name__}, expected an object")
    kind = body.get("kind")
    if kind not in KINDS:
        raise ProtocolError(f"unknown event kind {kind!r}, expected one of {KINDS}")
    payload = body.get("payload", {})
    if not isinstance(payload, dict):
        raise ProtocolError(f"event payload is {type(payload).__name__}, expected an object")
    request_id = body.get("id")
    if request_id is not None and (not isinstance(request_id, int) or isinstance(request_id, bool)):
        raise ProtocolError(f"event id is {type(request_id).__name__}, expected an integer")
    return Event(kind, payload, request_id)


class StreamDecoder:
    """Child stdout bytes in, Events out.

    A multi-byte character split across two reads is still one character: the
    incremental decoder holds the partial sequence.  A line longer than MAX_LINE
    without a newline is truncated to its tail and then dropped when it finally
    ends - it cannot be JSON any more - and counted in dropped, so a child that
    prints a megabyte is visible instead of fatal.  Lines that are not protocol
    lines are kept in stray (the last few) for the log.
    """

    def __init__(self, limit=MAX_LINE, strays=32):
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._buffer = ""
        self._limit = limit
        self._strays = max(int(strays), 0)
        self._overflow = False
        self.dropped = 0
        self.stray = []

    def feed(self, chunk):
        """Events completed by this chunk, in order.  Accepts bytes-like or str."""
        if not chunk:
            return []
        text = chunk if isinstance(chunk, str) else self._decoder.decode(bytes(chunk))
        events = []
        start = 0
        while True:
            newline = text.find("\n", start)
            if newline < 0:
                self._buffer += text[start:]
                break
            self._buffer += text[start:newline]
            events.extend(self._take_line())
            start = newline + 1
        if len(self._buffer) > self._limit:
            self._buffer = self._buffer[-self._limit:]
            self._overflow = True
        return events

    def close(self):
        """Flush the decoder and take a last line that never got its newline."""
        tail = self._decoder.decode(b"", final=True)
        if tail:
            self._buffer += tail
        events = self._take_line() if self._buffer.strip() else []
        self._buffer = ""
        return events

    def _take_line(self):
        text, self._buffer = self._buffer.rstrip("\r"), ""
        overflow, self._overflow = self._overflow, False
        if overflow:
            self.dropped += 1
            return []
        if not text.startswith(PREFIX):
            self._stray_line(text)
            return []
        try:
            return [decode(text)]
        except ProtocolError:
            self.dropped += 1
            return []

    def _stray_line(self, text):
        if not text.strip() or not self._strays:
            return
        self.stray.append(text[-8192:])
        del self.stray[:-self._strays]