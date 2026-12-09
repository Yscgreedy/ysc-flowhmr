"""The worker line protocol: round trip, long lines, split UTF-8.

No GPU, no model, no process: these are the three ways the parent's reader can
lose an event, and the cancel contract it relies on.

    python -m unittest tests.test_worker_protocol
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowhmr_core.worker import protocol, runner


class RoundTrip(unittest.TestCase):
    def test_every_kind_survives_the_wire(self):
        for kind in protocol.KINDS:
            event = protocol.Event(kind, {"message": "hip 3.2 cm", "values": [1, 2, 3],
                                          "ok": True, "none": None})
            line = protocol.encode(event)
            self.assertTrue(line.startswith(protocol.PREFIX.encode("utf-8")))
            self.assertTrue(line.endswith(b"\n"))
            self.assertEqual(protocol.decode(line), event)

    def test_the_same_payload_writes_the_same_bytes_in_any_key_order(self):
        one = protocol.encode(protocol.Event(protocol.PROGRESS, {"b": 1, "a": 2}))
        two = protocol.encode(protocol.Event(protocol.PROGRESS, {"a": 2, "b": 1}))
        self.assertEqual(one, two)

    def test_a_line_without_its_newline_still_decodes(self):
        line = protocol.encode(protocol.Event(protocol.RESULT, {"frames": 16})).rstrip(b"\n")
        self.assertEqual(protocol.decode(line), protocol.Event(protocol.RESULT, {"frames": 16}))

    def test_lines_that_are_not_events_raise(self):
        bad = (
            "library says hello",
            protocol.PREFIX + "{not json",
            protocol.PREFIX + '{"kind":"nope"}',
            protocol.PREFIX + '{"kind":"progress","payload":7}',
            protocol.PREFIX + '["progress"]',
        )
        for line in bad:
            with self.assertRaises(protocol.ProtocolError, msg=line):
                protocol.decode(line)

    def test_an_unknown_kind_is_refused_before_it_is_written(self):
        with self.assertRaises(protocol.ProtocolError):
            protocol.encode(protocol.Event("telemetry", {}))

    def test_the_reader_assembles_lines_split_anywhere(self):
        first = protocol.Event(protocol.PROGRESS, {"step": 1, "total": 4})
        second = protocol.Event(protocol.RESULT, {"frames": 16})
        stream = protocol.encode(first) + protocol.encode(second)
        reader = protocol.StreamDecoder()
        events = []
        for index in range(len(stream)):
            events.extend(reader.feed(stream[index:index + 1]))
        events.extend(reader.close())
        self.assertEqual(events, [first, second])
        self.assertEqual(reader.dropped, 0)


class HalfLine(unittest.TestCase):
    def test_a_line_past_the_limit_is_dropped_and_counted(self):
        reader = protocol.StreamDecoder()
        self.assertEqual(reader.feed(b"x" * (protocol.MAX_LINE + 1024)), [])
        self.assertEqual(reader.feed(b"\n"), [])
        self.assertEqual(reader.dropped, 1)
        self.assertEqual(reader.stray, [])

    def test_the_next_event_after_a_dropped_line_still_arrives(self):
        reader = protocol.StreamDecoder()
        reader.feed(b"y" * (protocol.MAX_LINE + 1))
        reader.feed(b"\n")
        event = protocol.Event(protocol.PROGRESS, {"step": 2})
        self.assertEqual(reader.feed(protocol.encode(event)), [event])
        self.assertEqual(reader.dropped, 1)

    def test_a_line_exactly_at_the_limit_is_kept(self):
        head = (protocol.PREFIX + '{"kind":"progress","payload":{"pad":"').encode("utf-8")
        tail = b'"}}'
        line = head + b"a" * (protocol.MAX_LINE - len(head) - len(tail)) + tail
        self.assertEqual(len(line), protocol.MAX_LINE)
        reader = protocol.StreamDecoder()
        events = []
        for index in range(0, len(line), 4096):
            events.extend(reader.feed(line[index:index + 4096]))
        events.extend(reader.close())
        self.assertEqual([event.kind for event in events], [protocol.PROGRESS])
        self.assertEqual(reader.dropped, 0)

    def test_a_plain_print_is_kept_as_stray_and_never_as_an_event(self):
        reader = protocol.StreamDecoder(strays=2)
        self.assertEqual(reader.feed(b"library says hello\n"), [])
        self.assertEqual(reader.stray, ["library says hello"])
        for index in range(4):
            reader.feed(f"line {index}\n".encode("utf-8"))
        self.assertEqual(reader.stray, ["line 2", "line 3"])


class SplitUtf8(unittest.TestCase):
    def test_a_character_cut_in_any_byte_still_decodes_once(self):
        event = protocol.Event(protocol.PROGRESS,
                              {"message": "progress 3/16 \u9acb\u9ad8 3.2 cm"})
        stream = protocol.encode(event)
        cuts = [index for index in range(1, len(stream)) if stream[index] & 0xC0 == 0x80]
        self.assertTrue(cuts, "the payload has no multi-byte character to cut")
        for cut in cuts:
            reader = protocol.StreamDecoder()
            events = reader.feed(stream[:cut]) + reader.feed(stream[cut:])
            events.extend(reader.close())
            self.assertEqual(events, [event], f"cut at byte {cut}")

    def test_a_wide_character_payload_round_trips_through_one_byte_reads(self):
        event = protocol.Event(protocol.RESULT,
                              {"message": "\u9acb\u9ad8 3.2 cm \u00b7 16 frames \u2192 ok"})
        stream = protocol.encode(event)
        reader = protocol.StreamDecoder()
        events = []
        for index in range(len(stream)):
            events.extend(reader.feed(stream[index:index + 1]))
        events.extend(reader.close())
        self.assertEqual(events, [event])


class CorrelationId(unittest.TestCase):
    """An event may name the request it answers, and the wire stays compatible."""

    def test_an_event_without_an_id_writes_exactly_the_line_it_used_to(self):
        event = protocol.Event(protocol.PROGRESS, {"step": 1, "total": 4})
        expected = (protocol.PREFIX
                    + '{"kind":"progress","payload":{"step":1,"total":4}}'
                    + "\n").encode("utf-8")
        self.assertEqual(protocol.encode(event), expected)

    def test_an_id_survives_the_wire(self):
        event = protocol.Event(protocol.RESULT, {"frames": 16}, 7)
        line = protocol.encode(event)
        self.assertIn(b'"id":7', line)
        self.assertEqual(protocol.decode(line), event)

    def test_the_id_is_not_injected_into_the_payload(self):
        line = protocol.encode(protocol.Event(protocol.RESULT, {"frames": 16}, 7))
        body = json.loads(line[len(protocol.PREFIX):])
        self.assertEqual(body["payload"], {"frames": 16})
        self.assertEqual(body["id"], 7)

    def test_a_missing_or_null_id_decodes_as_none(self):
        for tail in ('{"kind":"progress","payload":{}}',
                     '{"kind":"progress","payload":{},"id":null}'):
            event = protocol.decode(protocol.PREFIX + tail)
            self.assertIsNone(event.id)

    def test_an_id_that_is_not_an_integer_is_refused(self):
        for tail in ('{"kind":"progress","payload":{},"id":"7"}',
                     '{"kind":"progress","payload":{},"id":true}',
                     '{"kind":"progress","payload":{},"id":[]}'):
            with self.assertRaises(protocol.ProtocolError, msg=tail):
                protocol.decode(protocol.PREFIX + tail)


class Cancel(unittest.TestCase):
    def test_the_flag_raises_between_steps(self):
        flag = runner.CancelFlag()
        self.assertFalse(flag.is_set())
        self.assertIsNone(flag.check())
        flag.set()
        self.assertTrue(flag.is_set())
        with self.assertRaises(runner.Cancelled):
            flag.check()

    def test_the_exit_codes_are_the_ones_the_parent_switches_on(self):
        self.assertEqual(runner.EXIT_OK, 0)
        self.assertEqual(runner.EXIT_FAILED, 1)
        self.assertEqual(runner.EXIT_CANCELLED, 2)

    def test_a_job_with_no_registered_stage_is_refused(self):
        with self.assertRaises(ValueError):
            runner.run({"stage": "sam3d_tokens"}, [].append)
        with self.assertRaises(TypeError):
            runner.run(["stage"], [].append)

    def test_a_stage_that_stops_half_way_reports_then_raises(self):
        def half(job, emit, cancel):
            emit(protocol.PROGRESS, step=1, total=2)
            cancel.set()
            cancel.check()
            return {"frames": 0}

        runner.STAGES["test_half"] = half
        events = []
        try:
            with self.assertRaises(runner.Cancelled):
                runner.run({"stage": "test_half"}, events.append)
        finally:
            runner.STAGES.pop("test_half", None)
        self.assertEqual([event.kind for event in events],
                         [protocol.PROGRESS, protocol.PROGRESS])
        self.assertEqual(events[-1].payload["step"], 1)

    def test_a_stage_result_becomes_the_result_event(self):
        def done(job, emit, cancel):
            return {"frames": 16}

        runner.STAGES["test_done"] = done
        events = []
        try:
            result = runner.run({"stage": "test_done"}, events.append)
        finally:
            runner.STAGES.pop("test_done", None)
        self.assertEqual(result, {"frames": 16})
        self.assertEqual(events[0].kind, protocol.PROGRESS)


if __name__ == "__main__":
    unittest.main()
