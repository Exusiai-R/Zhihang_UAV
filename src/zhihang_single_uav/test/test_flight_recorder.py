import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from zhihang_single_uav.flight_recorder import (
    FlightRecorder,
    StreamingIntervalStatistics,
    write_run_manifest,
)
from zhihang_single_uav.mission_core import MissionState, PoseTarget


class FlightRecorderTest(unittest.TestCase):
    def test_event_fields_are_appended_and_restart_preserves_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "flight"
            first = FlightRecorder(output, run_id="first", fsync_interval_sec=0.05)
            self.assertTrue(
                first.record_event(
                    sim_time=12.5,
                    wall_time=40.0,
                    state=MissionState.TAKEOFF,
                    pose=PoseTarget(1.0, 2.0, 3.0, 0.4),
                    target=(4.0, 5.0, 6.0, 0.7),
                    mode="OFFBOARD",
                    armed=True,
                    landed=False,
                    command="ARM",
                    disposition="publish",
                    reason="test",
                )
            )
            self.assertTrue(first.close(timeout=2.0))

            second = FlightRecorder(output, run_id="second", fsync_interval_sec=0.05)
            self.assertTrue(second.record_event(state="RETURNING", pose={"x": 0, "y": 0, "z": 10}))
            self.assertTrue(second.close(timeout=2.0))

            rows = [json.loads(line) for line in (output / "flight_events.jsonl").read_text().splitlines()]
            self.assertEqual([row["run_id"] for row in rows], ["first", "second"])
            event = rows[0]
            self.assertEqual(event["schema_version"], 2)
            self.assertEqual(event["state"], "TAKEOFF")
            self.assertEqual(event["pose"], {"x": 1.0, "y": 2.0, "yaw": 0.4, "z": 3.0})
            self.assertEqual(event["target"], {"x": 4.0, "y": 5.0, "yaw": 0.7, "z": 6.0})
            self.assertEqual(event["command"], "ARM")
            self.assertTrue(event["armed"])
            self.assertFalse(event["landed"])

    def test_memory_queue_is_bounded_and_keeps_newest_events(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            real_open = __import__("os").open
            writer_gate = threading.Event()

            def delayed_open(*args, **kwargs):
                writer_gate.wait(timeout=2.0)
                return real_open(*args, **kwargs)

            with patch("zhihang_single_uav.flight_recorder.os.open", side_effect=delayed_open):
                recorder = FlightRecorder(temporary, run_id="bounded", capacity=3)
                for index in range(10):
                    self.assertTrue(recorder.record_event(state=f"S{index}"))
                status = recorder.status()
                self.assertLessEqual(status.queue_depth, 3)
                self.assertEqual(status.dropped_events, 7)
                writer_gate.set()
                self.assertTrue(recorder.close(timeout=2.0))

            rows = [
                json.loads(line)
                for line in (Path(temporary) / "flight_events.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["state"] for row in rows], ["S7", "S8", "S9"])

    def test_terminal_summary_is_atomic_latched_and_follows_events(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "mission_summary.json").write_text('{"old":true}\n')
            recorder = FlightRecorder(output, run_id="terminal", fsync_interval_sec=0.05)
            self.assertTrue(recorder.record_event(state="LANDING"))
            self.assertTrue(
                recorder.write_terminal_summary(
                    sim_time=22.0,
                    wall_time=44.0,
                    state=MissionState.COMPLETE,
                    pose=(0.0, 0.0, 0.0),
                    mode="AUTO.LAND",
                    armed=False,
                    landed=True,
                    reason="nominal",
                )
            )
            self.assertFalse(recorder.record_event(state="ILLEGAL_LATE_EVENT"))
            self.assertFalse(recorder.write_terminal_summary(state="ABORTED"))
            self.assertTrue(recorder.close(timeout=2.0))

            summary = json.loads((output / "mission_summary.json").read_text())
            self.assertEqual(summary["state"], "COMPLETE")
            self.assertFalse(summary["armed"])
            self.assertTrue(summary["landed"])
            self.assertEqual(summary["recorder"]["written_events"], 1)
            self.assertFalse(list(output.glob(".mission_summary.json.tmp.*")))

    def test_official_and_symlinked_official_paths_are_disabled(self) -> None:
        direct = FlightRecorder("/home/exusiai/XTDrone/team_attempt")
        self.assertFalse(direct.status().enabled)
        self.assertIn("forbidden official root", direct.status().last_error)
        self.assertFalse(direct.record_event(state="MISSION"))

        with tempfile.TemporaryDirectory() as temporary:
            link = Path(temporary) / "official_link"
            link.symlink_to("/home/exusiai/zhihang_ws", target_is_directory=True)
            linked = FlightRecorder(link / "team_attempt")
            self.assertFalse(linked.status().enabled)
            self.assertIn("forbidden official root", linked.status().last_error)

    def test_writer_failure_is_contained_and_never_raises_to_record_call(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            writer_gate = threading.Event()

            def failed_open(*_args, **_kwargs):
                writer_gate.wait(timeout=2.0)
                raise OSError("synthetic disk failure")

            with patch(
                "zhihang_single_uav.flight_recorder.os.open",
                side_effect=failed_open,
            ):
                recorder = FlightRecorder(temporary, run_id="io-failure")
                self.assertTrue(recorder.record_event(state="TAKEOFF"))
                writer_gate.set()
                deadline = time.monotonic() + 2.0
                while recorder.status().writer_alive and time.monotonic() < deadline:
                    time.sleep(0.01)
                status = recorder.status()
                self.assertFalse(status.enabled)
                self.assertGreaterEqual(status.write_errors, 1)
                self.assertIn("synthetic disk failure", status.last_error)
                self.assertFalse(recorder.record_event(state="MISSION"))
                self.assertTrue(recorder.close(timeout=0.1))

    def test_invalid_payload_is_rejected_without_exception(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = FlightRecorder(temporary, run_id="invalid")
            self.assertFalse(recorder.record_event(sim_time=float("nan"), state="MISSION"))
            self.assertFalse(recorder.record_event(pose=(1.0, 2.0), state="MISSION"))
            status = recorder.status()
            self.assertEqual(status.rejected_events, 2)
            self.assertIn("pose sequence", status.last_error)
            self.assertTrue(recorder.close(timeout=2.0))

    def test_close_wait_is_bounded_when_writer_is_stuck(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            gate = threading.Event()
            real_open = __import__("os").open

            def delayed_open(*args, **kwargs):
                gate.wait(timeout=1.0)
                return real_open(*args, **kwargs)

            with patch("zhihang_single_uav.flight_recorder.os.open", side_effect=delayed_open):
                recorder = FlightRecorder(temporary, run_id="bounded-close")
                recorder.record_event(state="MISSION")
                started = time.monotonic()
                self.assertFalse(recorder.close(timeout=0.05))
                self.assertLess(time.monotonic() - started, 0.3)
                gate.set()
                self.assertTrue(recorder.close(timeout=2.0))

    def test_deferred_start_does_not_create_an_empty_run_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "not-created-before-accept"
            recorder = FlightRecorder(output, run_id="deferred", deferred_start=True)
            status = recorder.status()
            self.assertTrue(status.enabled)
            self.assertFalse(status.started)
            self.assertFalse(status.accepting_events)
            self.assertFalse(output.exists())
            self.assertFalse(recorder.record_event(state="PRESTREAM"))

            self.assertTrue(recorder.start())
            self.assertTrue(recorder.start())
            self.assertTrue(output.is_dir())
            self.assertTrue(recorder.record_event(state="PRESTREAM"))
            self.assertTrue(recorder.close(timeout=2.0))

    def test_streaming_interval_statistics_are_conservative_and_unbounded_by_count(self) -> None:
        statistics = StreamingIntervalStatistics()
        for index in range(3000):
            self.assertTrue(
                statistics.add("loop", (index + 1) / 100000.0, armed=index >= 1000)
            )
        for index in range(2500):
            self.assertTrue(
                statistics.add("setpoint", (index + 1) / 100000.0, armed=True)
            )

        summary = statistics.summary()
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["full"]["loop"]["count"], 3000)
        self.assertEqual(summary["armed"]["loop"]["count"], 2000)
        self.assertEqual(summary["full"]["setpoint"]["count"], 2500)
        self.assertEqual(summary["armed"]["setpoint"]["count"], 2500)
        self.assertGreaterEqual(summary["full"]["loop"]["p95_ms"], 28.5)
        self.assertLessEqual(summary["full"]["loop"]["p95_ms"], 28.6)
        self.assertAlmostEqual(summary["full"]["loop"]["max_ms"], 30.0)
        self.assertEqual(
            summary["method"], "streaming_fixed_histogram_upper_bound_v1"
        )

        # Cross the old 100,000-sample hard limit without invalidating timing
        # evidence or increasing the fixed histogram allocation.
        for _index in range(100001):
            self.assertTrue(statistics.add("loop", 0.066, armed=True))
        long_summary = statistics.summary()
        self.assertTrue(long_summary["valid"])
        self.assertEqual(long_summary["rejected_samples"], 0)
        self.assertEqual(long_summary["full"]["loop"]["count"], 103001)
        self.assertEqual(long_summary["overflowed_series"], [])

    def test_invalid_interval_is_fail_closed_and_injected_into_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = FlightRecorder(
                temporary,
                run_id="timing-invalid",
                fsync_interval_sec=0.05,
                armed_warmup_sec=0.0,
            )
            for value in (0.1, 0.2, 0.3, 2.5):
                self.assertTrue(recorder.record_interval("loop", value, armed=True))
            self.assertFalse(
                recorder.record_interval("loop", float("nan"), armed=True)
            )
            self.assertFalse(recorder.status().timing_valid)
            self.assertEqual(recorder.status().interval_samples, 4)
            self.assertTrue(
                recorder.write_terminal_summary(
                    sim_time=1.0,
                    wall_time=2.0,
                    state="ABORTED",
                    armed=False,
                    landed=True,
                    extra={"interval_statistics": {"valid": True}},
                )
            )
            self.assertTrue(recorder.close(timeout=2.0))

            summary = json.loads((Path(temporary) / "mission_summary.json").read_text())
            timing = summary["extra"]["interval_statistics"]
            self.assertFalse(timing["valid"])
            self.assertEqual(timing["full"]["loop"]["count"], 4)
            self.assertEqual(timing["armed"]["loop"]["count"], 4)
            self.assertEqual(timing["above_range_samples"]["full"]["loop"], 1)
            self.assertEqual(timing["overflowed_series"], [])
            self.assertEqual(timing["rejected_samples"], 1)
            self.assertFalse(summary["recorder"]["timing_valid"])

    def test_hot_status_and_started_queries_never_build_percentiles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = FlightRecorder(
                temporary, run_id="constant-time-status", armed_warmup_sec=0.0
            )
            self.assertTrue(recorder.record_interval("loop", 0.1, armed=True))
            statistics = recorder._interval_statistics
            self.assertIsNotNone(statistics)
            with patch.object(
                statistics,
                "summary",
                side_effect=AssertionError("hot status attempted percentile scan"),
            ):
                self.assertTrue(recorder.started)
                self.assertTrue(recorder.accepting_intervals)
                status = recorder.status()
                self.assertTrue(status.started)
                self.assertTrue(status.timing_valid)
                self.assertEqual(status.interval_samples, 1)
            self.assertTrue(recorder.close(timeout=2.0))

    def test_terminal_latch_stops_interval_sampling_without_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = FlightRecorder(
                temporary, run_id="terminal-interval-gate", armed_warmup_sec=0.0
            )
            self.assertTrue(recorder.record_interval("loop", 0.1, armed=True))
            before = recorder.status()
            self.assertTrue(recorder.accepting_intervals)
            self.assertTrue(
                recorder.write_terminal_summary(
                    state="COMPLETE", armed=False, landed=True
                )
            )
            self.assertTrue(recorder.started)
            self.assertFalse(recorder.accepting_intervals)
            after = recorder.status()
            self.assertEqual(after.rejected_events, before.rejected_events)
            self.assertEqual(after.interval_rejections, 0)
            self.assertTrue(recorder.close(timeout=2.0))

    def test_armed_warmup_excludes_startup_transient_from_armed_series(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recorder = FlightRecorder(
                temporary,
                run_id="armed-warmup",
                armed_warmup_sec=3.0,
                fsync_interval_sec=0.05,
            )
            # First armed sample starts the warmup clock; everything inside the
            # 3 s window must stay in the full series only.
            for _ in range(3):
                self.assertTrue(recorder.record_interval("loop", 0.72, armed=True))
            timing = recorder.interval_statistics()
            self.assertEqual(timing["full"]["loop"]["count"], 3)
            self.assertEqual(timing["armed"]["loop"]["count"], 0)
            self.assertEqual(timing["armed_warmup_excluded_samples"], 3)
            self.assertAlmostEqual(timing["armed_warmup_sec"], 3.0)
            self.assertTrue(recorder.close(timeout=2.0))

    def test_manifest_is_atomic_create_once_and_confined_to_allowed_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            allowed = Path(temporary) / "output"
            run = allowed / "flight" / "run-1"
            path = write_run_manifest(
                run,
                {"run_id": "run-1", "git_commit": "abc123"},
                allowed_root=allowed,
            )
            payload = json.loads(path.read_text())
            self.assertEqual(payload["manifest_schema_version"], 1)
            self.assertEqual(payload["run_id"], "run-1")
            self.assertFalse(list(run.glob(".run_manifest.json.tmp.*")))
            with self.assertRaises(FileExistsError):
                write_run_manifest(run, {"run_id": "replacement"}, allowed_root=allowed)
            self.assertEqual(json.loads(path.read_text())["run_id"], "run-1")
            with self.assertRaises(ValueError):
                write_run_manifest(
                    Path(temporary) / "outside",
                    {"run_id": "escape"},
                    allowed_root=allowed,
                )


if __name__ == "__main__":
    unittest.main()
