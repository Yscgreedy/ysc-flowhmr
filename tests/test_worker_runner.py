"""The worker child: a real process, a fake stage, and the cancel contract.

Nothing here loads a model.  The stage in worker_fake_stage.py is handed to the
child with --stages and counts what a real one would count - which process ran it
and whether it loaded anything - so the three promises the runner makes are the
three things tested: the protocol crosses a pipe intact, the process is reused so
the second job is not a second load, and a job that is stopped leaves neither a
process nor a '.part' file behind.

    python -m unittest tests.test_worker_runner
"""

import copy
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from multiprocessing import shared_memory
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import worker_boot

from flowhmr_core.worker import (Cancelled, Child, WorkerFailed, WorkerNotReady,
                                 WorkerUnavailable, jobs, payload, protocol, run, shutdown)
from flowhmr_core.worker import child as child_module
from flowhmr_core.worker import runner

FAKE = ROOT / "tests" / "worker_fake_stage.py"


class Payload(unittest.TestCase):
    """What crosses the boundary: written atomically, read back against its shapes."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="flowhmr-payload-")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_arrays_land_under_their_final_name_and_nowhere_else(self):
        path, shapes = payload.write(self.root, "result", {"tokens": np.zeros((4, 3), np.float32)})
        self.assertEqual(os.path.basename(path), "result.npz")
        self.assertEqual(shapes, {"tokens": [4, 3]})
        self.assertEqual(sorted(os.listdir(self.root)), ["result.npz"])
        self.assertEqual(payload.read(path)["tokens"].shape, (4, 3))

    def test_a_shape_that_is_not_what_the_writer_declared_is_refused(self):
        path, shapes = payload.write(self.root, "result", {"tokens": np.zeros((1, 2), np.float32)})
        with self.assertRaises(ValueError) as caught:
            payload.read(path, {"tokens": [3, 2]})
        self.assertIn("(1, 2)", str(caught.exception))
        self.assertIn("(3, 2)", str(caught.exception))

    def test_a_declared_array_that_is_missing_is_refused(self):
        path, shapes = payload.write(self.root, "result", {"tokens": np.zeros((2, 2), np.float32)})
        with self.assertRaises(ValueError):
            payload.read(path, {"hand_boxes": [2, 2, 4]})

    def test_sweep_removes_only_what_a_killed_writer_left(self):
        payload.write(self.root, "result", {"tokens": np.zeros((1, 1), np.float32)})
        for name in ("result.part.npz", "inputs.part.npz"):
            Path(self.root, name).write_bytes(b"half")
        self.assertEqual(sorted(payload.sweep(self.root)),
                         ["inputs.part.npz", "result.part.npz"])
        self.assertEqual(sorted(os.listdir(self.root)), ["result.npz"])

    def test_shared_memory_round_trip_and_shape_check(self):
        source = {
            "frames": np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3),
            "boxes": np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32),
        }
        shm, descriptor, shapes = payload.write_shm(source)
        try:
            got = payload.read_inputs({"shm": descriptor, "arrays": shapes})
            for key, arr in source.items():
                self.assertTrue(np.array_equal(got[key], arr))
            with self.assertRaises(ValueError):
                payload.read_shm(descriptor, {"frames": [1, 2, 2, 3], "boxes": [2, 4]})
        finally:
            payload.close_shm(shm)

    def test_directory_falls_back_to_npz_when_shm_fails(self):
        source = {"frames": np.zeros((2, 4, 4, 3), dtype=np.uint8)}
        with mock.patch.object(payload, "write_shm", side_effect=OSError("no shm")):
            with jobs._directory(source) as job:
                self.assertIn("path", job["inputs"])
                self.assertNotIn("shm", job["inputs"])
                got = payload.read_inputs(job["inputs"])
                self.assertTrue(np.array_equal(got["frames"], source["frames"]))


class Spawned(unittest.TestCase):
    """One resident child for the class; each job says what it wants run."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="flowhmr-worker-test-")

    @classmethod
    def tearDownClass(cls):
        shutdown()
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        self.output = tempfile.mkdtemp(prefix="flowhmr-worker-out-", dir=self.root)

    def tearDown(self):
        shutil.rmtree(self.output, ignore_errors=True)

    def job(self, **fields):
        job = {"stage": "probe", "output": {"dir": self.output}}
        job.update(fields)
        return job

    def parts(self):
        return sorted(name for name in os.listdir(self.output) if ".part" in name)

    def count(self, **fields):
        return run(self.job(mode="count", **fields), stages=(str(FAKE),))

    def test_a_job_and_its_progress_cross_the_pipe(self):
        events = []
        echo = {"hip": "3.2 cm", "name": "\u9acb\u9ad8"}
        result = run(self.job(mode="count", echo=echo, message=echo["hip"]), events.append,
                     stages=(str(FAKE),))
        self.assertNotEqual(result["pid"], os.getpid())
        self.assertEqual(result["echo"], echo)
        self.assertEqual([event.kind for event in events], [protocol.PROGRESS, protocol.PROGRESS])
        self.assertEqual(events[-1].payload["message"], echo["hip"])
        self.assertEqual(events[-1].payload, {"message": echo["hip"], "step": 1, "total": 2})
        self.assertEqual(events[0].payload["message"], "stage: probe")

    def test_the_second_job_reuses_the_process_and_what_it_loaded(self):
        first = self.count(model="resident")
        second = self.count(model="resident")
        self.assertEqual(second["pid"], first["pid"], "the child is resident, not per job")
        self.assertEqual(second["model"], first["model"], "the second job reloaded the model")

    def test_a_cancel_the_stage_hears_ends_the_job_at_once(self):
        self.count()                                    # warm the child first
        self.assertEqual(self.parts(), [])
        asked = []
        started = time.monotonic()

        def cancel():
            if not asked and time.monotonic() > started + 0.3:
                asked.append(time.monotonic())
            return bool(asked)

        with self.assertRaises(Cancelled):
            run(self.job(mode="part"), cancel=cancel, stages=(str(FAKE),))
        self.assertTrue(asked)
        self.assertLess(time.monotonic() - asked[0], 1.0, "a polling stage stops on the flag")
        self.assertEqual(self.parts(), [], "the half-written npz outlived the job")

    def test_a_stage_that_ignores_cancel_is_killed_within_two_seconds(self):
        self.count()                                    # warm the child first
        asked = []
        started = time.monotonic()

        def cancel():
            if not asked and time.monotonic() > started + 0.3:
                asked.append(time.monotonic())
            return bool(asked)

        with self.assertRaises(Cancelled):
            run(self.job(mode="sleep"), cancel=cancel, stages=(str(FAKE),))
        self.assertLess(time.monotonic() - asked[0], 2.0, "the process tree was not taken down")
        self.assertEqual(self.parts(), [], "the half-written npz outlived the job")

    def test_a_result_that_does_not_match_its_declared_shape_is_refused(self):
        result = run(self.job(mode="write"), stages=(str(FAKE),))
        with self.assertRaises(ValueError) as caught:
            payload.read(result["path"], result["arrays"])
        self.assertIn("declared (3, 2)", str(caught.exception))

    def test_a_stage_that_raises_takes_its_reason_up(self):
        with self.assertRaises(WorkerFailed) as caught:
            run(self.job(mode="boom"), stages=(str(FAKE),))
        self.assertIn("the stage broke on purpose", str(caught.exception))

    def test_a_child_that_cannot_start_is_unavailable(self):
        child = Child("probe", exe=os.path.join(self.root, "no-such-python"))
        with self.assertRaises(WorkerUnavailable):
            child.run(self.job())

    def test_shutdown_ends_the_process_and_the_next_job_gets_its_own(self):
        before = self.count(model="shutdown")
        shutdown("probe")
        after = self.count(model="shutdown")
        self.assertNotEqual(after["pid"], before["pid"])


class ReadyTimeout(unittest.TestCase):
    """A child that is not ready inside its budget is killed, and its lane stops trying.

    The module this child loads sleeps at import time, which is what an import
    stuck in a third-party DLL load looks like from the parent's side.  The budget
    here is set below even the boot cost of this build, which is the point: the
    number, not the import, decides - and the answer the node layer catches is the
    in-process one.
    """

    READY = "0.1"

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="flowhmr-ready-")
        cls.stalled = Path(cls.root, "stalled_stage.py")
        cls.stalled.write_text("import time\n\ntime.sleep(60)\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutdown()
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        self.output = tempfile.mkdtemp(prefix="flowhmr-ready-out-", dir=self.root)
        os.environ["FLOWHMR_WORKER_READY_TIMEOUT"] = self.READY

    def tearDown(self):
        os.environ.pop("FLOWHMR_WORKER_READY_TIMEOUT", None)
        shutdown()
        shutil.rmtree(self.output, ignore_errors=True)

    def job(self):
        return {"stage": "stalled", "output": {"dir": self.output}}

    def test_a_child_that_is_not_ready_in_time_hands_the_stage_back(self):
        started = time.monotonic()
        with self.assertRaises(WorkerNotReady) as caught:
            run(self.job(), stages=(str(self.stalled),))
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 10.0, "the budget, not the import, ends the wait")
        self.assertIn(f"not ready in {self.READY} s", str(caught.exception))
        self.assertIn("stalled", str(caught.exception))
        # The node layer's fallback is exactly this: a WorkerUnavailable answer.
        self.assertIsInstance(caught.exception, WorkerUnavailable)

    def test_the_lane_does_not_pay_the_budget_twice(self):
        with self.assertRaises(WorkerNotReady):
            run(self.job(), stages=(str(self.stalled),))
        started = time.monotonic()
        with self.assertRaises(WorkerNotReady) as again:
            run(self.job(), stages=(str(self.stalled),))
        self.assertLess(time.monotonic() - started, 0.2, "a second prompt must not re-pay it")
        self.assertIn("not retrying", str(again.exception))

    def test_off_switches_the_child_path_off_without_a_process(self):
        os.environ["FLOWHMR_WORKER"] = "off"
        try:
            started = time.monotonic()
            with self.assertRaises(WorkerUnavailable) as caught:
                run(self.job(), stages=(str(self.stalled),))
            self.assertLess(time.monotonic() - started, 0.2)
            self.assertIn("FLOWHMR_WORKER is off", str(caught.exception))
        finally:
            os.environ.pop("FLOWHMR_WORKER", None)


class TokenJob(unittest.TestCase):
    """The parent's half of the token job, without a model on the wire."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="flowhmr-token-job-")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def write(self, frames=2, width=3072):
        tokens = np.random.RandomState(0).rand(frames, width).astype(np.float32)
        boxes = np.zeros((frames, 2, 4), np.float32)
        path, shapes = payload.write(self.root, "result",
                                     {"tokens": tokens, "hand_boxes": boxes})
        event = {"path": path, "arrays": shapes, "frames": frames, "ladder": ["at 2: out of memory"]}
        return event, tokens, boxes

    def test_the_result_is_what_the_nodes_read(self):
        event, tokens, boxes = self.write()
        result = jobs.sam3d_result(event)
        self.assertTrue(bool((result["tokens"] == __import__("torch").from_numpy(tokens)).all()))
        self.assertEqual(result["tokens"].dtype, __import__("torch").float32)
        self.assertIsInstance(result["hand_boxes"], np.ndarray)
        self.assertEqual(result["hand_boxes"].shape, boxes.shape)
        self.assertEqual(result["ladder"], ["at 2: out of memory"])

    def test_weights_the_child_did_not_load_are_not_used(self):
        event, _, _ = self.write()
        event["checkpoint"] = os.path.join(self.root, "other.ckpt")
        with self.assertRaises(WorkerUnavailable):
            jobs.sam3d_result(event, checkpoint=os.path.join(self.root, "wanted.ckpt"))


class ResidentCase(unittest.TestCase):
    """One resident child over the fake stage, addressed directly.

    Direct Child, not worker.run(): the tests here need the request numbering and
    the job in flight, which the one-per-stage cache hides.
    """

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="flowhmr-resident-")

    @classmethod
    def tearDownClass(cls):
        shutdown()
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        self.output = tempfile.mkdtemp(prefix="flowhmr-resident-out-", dir=self.root)
        self.child = Child("probe", stages=(str(FAKE),))
        self.child.start()

    def tearDown(self):
        self.child.close()
        shutil.rmtree(self.output, ignore_errors=True)

    def job(self, **fields):
        job = {"stage": "probe", "output": {"dir": self.output}}
        job.update(fields)
        return job

    def parts(self):
        return sorted(name for name in os.listdir(self.output) if ".part" in name)


class Convergence(ResidentCase):
    """A caller that gives up mid-job must not leave that job behind it."""

    class Interrupt(BaseException):
        """Stands in for ComfyUI's interrupt: a BaseException, not an Exception."""

    def interrupt(self, event):
        raise self.Interrupt("the caller gave up")

    def test_an_on_event_that_raises_does_not_leak_into_the_next_job(self):
        with self.assertRaises(self.Interrupt):
            self.child.run(self.job(mode="progress", steps=40, delay=0.02, echo="one"),
                           self.interrupt)
        self.assertEqual(self.parts(), [], "the aborted job left a part file")
        result = self.child.run(self.job(mode="count", echo="two"))
        self.assertEqual(result["echo"], "two",
                         "the next job read the aborted job's answer")
        self.assertTrue(self.child.alive(), "a converged child was not reusable")

    def test_a_job_that_ignores_cancel_is_taken_down_before_the_caller_unwinds(self):
        started = time.monotonic()
        with self.assertRaises(self.Interrupt):
            self.child.run(self.job(mode="chatty", steps=1000, delay=0.005), self.interrupt)
        self.assertLess(time.monotonic() - started, 4.0,
                        "the abandoned job was not converged before returning")
        self.assertFalse(self.child.alive(), "the abandoned job kept running")
        self.assertEqual(self.parts(), [], "the half-written npz outlived the aborted job")
        result = self.child.run(self.job(mode="count", echo="after"))
        self.assertEqual(result["echo"], "after", "the killed child was not replaced")


class ChattyCancel(ResidentCase):
    """Events arriving faster than POLL cannot starve cancel or its deadline."""

    def test_cancel_is_seen_while_progress_keeps_arriving(self):
        started = time.monotonic()
        asked = []

        def cancel():
            if not asked and time.monotonic() > started + 0.2:
                asked.append(time.monotonic())
            return bool(asked)

        with self.assertRaises(Cancelled):
            self.child.run(self.job(mode="progress", steps=200, delay=0.02), cancel=cancel)
        self.assertLess(time.monotonic() - started, 2.0,
                        "the cancel was not sent while events flowed")
        self.assertEqual(self.parts(), [])

    def test_a_chatty_job_that_ignores_cancel_is_killed_at_the_grace(self):
        started = time.monotonic()
        asked = []

        def cancel():
            # After the job is running: a cancel that arrives before it starts is
            # answered by begin(), which is the pre-arrival case tested elsewhere.
            if not asked and time.monotonic() > started + 0.3:
                asked.append(time.monotonic())
            return bool(asked)

        with self.assertRaises(Cancelled):
            self.child.run(self.job(mode="chatty", steps=1000, delay=0.005), cancel=cancel)
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, child_module.CANCEL_GRACE * 0.9)
        self.assertLess(elapsed, 4.0, "CANCEL_GRACE was not enforced")
        self.assertFalse(self.child.alive(), "the chatty child survived the grace")
        self.assertEqual(self.parts(), [], "the half-written npz outlived the kill")


class CommandScope(unittest.TestCase):
    """The cancel scoping itself, without a process or a clock."""

    def setUp(self):
        self.flag = runner.CancelFlag()
        with mock.patch.object(worker_boot.threading, "Thread"):
            self.commands = worker_boot._Commands(mock.Mock(), self.flag)

    def cancel(self, request_id):
        self.commands._take(json.dumps({"op": "cancel", "id": request_id}).encode("utf-8"))

    def test_a_cancel_for_a_finished_job_is_dropped(self):
        self.commands.begin(1)
        self.cancel(1)
        self.assertTrue(self.flag.is_set())
        self.commands.end(1)
        self.flag.clear()
        self.commands.begin(2)
        self.cancel(1)
        self.assertFalse(self.flag.is_set(), "a stale cancel stopped the next job")
        self.assertNotIn(1, self.commands.cancelled, "a stale cancel was remembered")
        self.cancel(2)
        self.assertTrue(self.flag.is_set())

    def test_a_cancel_before_its_job_is_answered_when_it_starts(self):
        self.commands.begin(1)
        self.cancel(2)
        self.assertFalse(self.flag.is_set(), "a cancel for a future job stopped this one")
        self.assertIn(2, self.commands.cancelled)
        self.commands.end(1)
        self.commands.begin(2)
        self.assertTrue(self.flag.is_set())
        self.assertNotIn(2, self.commands.cancelled)
        self.commands.end(2)
        self.flag.clear()
        self.commands.begin(3)
        self.assertFalse(self.flag.is_set(), "the answered cancel leaked into job 3")

    def test_a_cancel_with_no_id_is_not_a_wildcard(self):
        self.commands.begin(1)
        self.cancel(None)
        self.assertFalse(self.flag.is_set())
        self.assertEqual(self.commands.cancelled, set())


class ScopedCancel(ResidentCase):
    """A cancel names one job; the job next to it is not the one that dies."""

    def test_a_late_cancel_for_the_previous_job_does_not_stop_this_one(self):
        first = self.child.run(self.job(mode="count"))
        self.assertEqual(first["model"], 1)
        sent = []

        def on_event(event):
            if not sent:
                sent.append(True)
                self.child._send({"op": "cancel", "id": 1})   # job 1 is over

        second = self.child.run(
            self.job(mode="progress", steps=40, delay=0.02, echo="two"), on_event)
        self.assertTrue(sent)
        self.assertEqual(second["echo"], "two", "a stale cancel stopped the wrong job")
        self.assertTrue(self.child.alive())

    def test_a_cancel_that_arrives_before_its_job_still_cancels_that_job(self):
        self.child.run(self.job(mode="count"))              # job 1
        future = self.child.job_id + 1                       # job 2, not started yet
        self.child._send({"op": "cancel", "id": future})
        time.sleep(0.2)                                      # let the reader take it
        with self.assertRaises(Cancelled):
            self.child.run(self.job(mode="progress", steps=40, delay=0.02))
        self.assertEqual(self.child.job_id, future)
        result = self.child.run(self.job(mode="count", echo="after"))
        self.assertEqual(result["echo"], "after", "the early cancel was not forgotten")
        self.assertTrue(self.child.alive())


class Offload(ResidentCase):
    """Offload is a numbered request: an error keeps the child, a silence kills it."""

    def test_an_offload_that_raises_keeps_the_resident_worker(self):
        self.assertFalse(self.child.offload("boom"))
        self.assertTrue(self.child.alive(), "an offload error killed the worker")
        result = self.child.run(self.job(mode="count"))
        self.assertEqual(result["model"], 1,
                         "the resident child had to reload after an offload error")
        self.assertTrue(self.child.offload("all"))

    def test_an_offload_that_never_answers_takes_the_child_down(self):
        with mock.patch.object(child_module, "OFFLOAD_TIMEOUT", 0.3):
            started = time.monotonic()
            self.assertFalse(self.child.offload("slow"))
        self.assertLess(time.monotonic() - started, 3.0)
        self.assertFalse(self.child.alive(), "a timed-out offload left its child running")
        self.assertFalse(self.child.offload("all"),
                         "an offload answered from a child that was gone")
        result = self.child.run(self.job(mode="count"))
        self.assertEqual(result["model"], 1)
        self.assertTrue(self.child.offload("all"), "the new child could not be offloaded")


class SharedMemorySafety(unittest.TestCase):
    """The receiver side of a SharedMemory hand-off: tracked, bounded, releasable."""

    def setUp(self):
        self.arrays = {
            "frames": np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3),
            "boxes": np.arange(8, dtype=np.float32).reshape(2, 4),
        }
        self.shm, self.descriptor, self.shapes = payload.write_shm(self.arrays)

    def tearDown(self):
        payload.close_shm(self.shm)

    def test_the_receiver_unregisters_its_attachment_on_posix(self):
        fake_os = mock.Mock()
        fake_os.name = "posix"
        with mock.patch.object(payload, "os", fake_os), \
                mock.patch("multiprocessing.resource_tracker.unregister") as unregister:
            got = payload.read_shm(self.descriptor, self.shapes)
        # On POSIX the tracker's key is the handle's own _name, leading slash and all.
        unregister.assert_any_call(self.shm._name, "shared_memory")
        self.assertTrue(np.array_equal(got["frames"], self.arrays["frames"]))

    def test_a_windows_reader_does_not_touch_the_resource_tracker(self):
        fake_os = mock.Mock()
        fake_os.name = "nt"
        with mock.patch.object(payload, "os", fake_os), \
                mock.patch("multiprocessing.resource_tracker.unregister") as unregister:
            payload.read_shm(self.descriptor, self.shapes)
        unregister.assert_not_called()

    def test_an_unregister_the_tracker_cannot_answer_is_harmless(self):
        fake_os = mock.Mock()
        fake_os.name = "posix"
        with mock.patch.object(payload, "os", fake_os), \
                mock.patch("multiprocessing.resource_tracker.unregister",
                           side_effect=KeyError("never registered")):
            got = payload.read_shm(self.descriptor, self.shapes)
        self.assertTrue(np.array_equal(got["boxes"], self.arrays["boxes"]))

    def test_a_layout_outside_the_segment_is_refused(self):
        for mutate in ({"offset": -1}, {"nbytes": -1},
                       {"offset": self.descriptor["size"], "nbytes": 1}):
            bad = copy.deepcopy(self.descriptor)
            bad["layout"]["frames"].update(mutate)
            with self.assertRaises(ValueError, msg=repr(mutate)):
                payload.read_shm(bad)
        self.assertTrue(np.array_equal(payload.read_shm(self.descriptor)["frames"],
                                       self.arrays["frames"]),
                        "a refused read left the segment unusable")

    def test_a_refused_read_closes_the_handle_it_opened(self):
        # A BufferError from the handler's finally would replace the ValueError
        # and leave the attachment open; the bounds error must be what surfaces.
        bad = copy.deepcopy(self.descriptor)
        bad["layout"]["boxes"]["offset"] = self.descriptor["size"]
        with self.assertRaises(ValueError):
            payload.read_shm(bad)

    def test_write_shm_releases_its_buffer_when_the_copy_fails(self):
        captured = {}

        def strict_close(shm):
            captured["shm"] = shm
            shm.close()             # a BufferError here is the leak this guard is for
            shm.unlink()

        with mock.patch.object(payload, "memoryview",
                               side_effect=RuntimeError("copy cut short"), create=True), \
                mock.patch.object(payload, "close_shm", side_effect=strict_close):
            with self.assertRaises(RuntimeError):
                payload.write_shm({"frames": np.zeros((4, 4), np.uint8)})
        self.assertIn("shm", captured)
        with self.assertRaises(FileNotFoundError):
            shared_memory.SharedMemory(name=captured["shm"].name, create=False)


class FirstJobProgress(unittest.TestCase):
    """A healthy first job is not killed for being longer than the ready budget."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="flowhmr-first-")
        cls.stalled = Path(cls.root, "silent_stage.py")
        cls.stalled.write_text("import time\n\ntime.sleep(60)\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutdown()
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        self.output = tempfile.mkdtemp(prefix="flowhmr-first-out-", dir=self.root)

    def tearDown(self):
        os.environ.pop("FLOWHMR_WORKER_READY_TIMEOUT", None)
        shutdown()
        shutil.rmtree(self.output, ignore_errors=True)

    def job(self, **fields):
        job = {"stage": "probe", "output": {"dir": self.output}}
        job.update(fields)
        return job

    def test_progress_keeps_a_first_job_alive_past_the_ready_budget(self):
        os.environ["FLOWHMR_WORKER_READY_TIMEOUT"] = "30"       # the boot budget
        child = Child("probe", stages=(str(FAKE),))
        child.start()
        os.environ["FLOWHMR_WORKER_READY_TIMEOUT"] = "0.5"      # the first-job budget
        child.ready_limit = child_module.ready_timeout()
        child_module._CHILDREN["probe"] = child
        result = run(self.job(mode="progress", steps=8, delay=0.1, echo="long"))
        self.assertEqual(result["echo"], "long")
        self.assertEqual(result["steps"], 8)
        self.assertNotIn("probe", child_module._BROKEN, "a healthy lane was latched broken")
        self.assertIs(child_module._CHILDREN["probe"], child)

    def test_a_first_job_that_never_says_anything_still_times_out(self):
        os.environ["FLOWHMR_WORKER_READY_TIMEOUT"] = "0.3"
        child = Child("silent", stages=(str(self.stalled),))
        started = time.monotonic()
        with mock.patch.object(Child, "_await_ready", lambda self: self):
            with self.assertRaises(WorkerNotReady) as caught:
                child.run(self.job())
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertIn("no event in 0.3 s", str(caught.exception))
        self.assertFalse(child.alive(), "the silent child was left running")
        shutdown()


if __name__ == "__main__":
    unittest.main()
