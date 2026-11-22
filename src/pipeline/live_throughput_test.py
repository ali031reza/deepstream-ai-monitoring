import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline.live_throughput import ThroughputTracker, read_writer_snapshot


class LiveThroughputTest(unittest.TestCase):
    def test_session_rates_use_wall_clock_and_time_inside_the_stage(self):
        tracker = ThroughputTracker()
        tracker.report(
            now=0.0, frames_seen=1, frames_sampled=0, completed=0, events=0,
            active_ms={}, kafka_delivered=0, writer=None,
        )
        report = tracker.report(
            now=10.0,
            frames_seen=51,
            frames_sampled=40,
            completed=40,
            events=4,
            active_ms={
                "preprocess": 500.0,
                "host_to_device": 40.0,
                "tensorrt": 200.0,
                "postprocess": 100.0,
                "result_manifest": 80.0,
                "event_storage": 250.0,
            },
            kafka_delivered=40,
            writer={
                "consumer": {"received": 40, "prepare_seconds": 0.2},
                "writer": {"persisted": 4, "db_time_ms": 50.0},
            },
        )
        rates = {row["name"]: row for row in report["sections"]}
        self.assertEqual(rates["DeepStream decode"]["session"], 5.1)
        self.assertEqual(rates["Sampling"]["session"], 4.0)
        self.assertEqual(rates["TensorRT"]["session"], 200.0)
        self.assertEqual(rates["Event storage"]["session"], 16.0)
        self.assertEqual(rates["PostgreSQL writes"]["session"], 80.0)
        self.assertEqual(rates["End to end"]["session"], 4.0)
        self.assertEqual(rates["End to end"]["count"], 40)

    def test_recent_pace_uses_about_five_seconds(self):
        tracker = ThroughputTracker()
        tracker.report(
            now=0.0, frames_seen=1, frames_sampled=1, completed=1, events=0,
            active_ms={"tensorrt": 10.0}, kafka_delivered=1, writer=None,
        )
        report = tracker.report(
            now=5.0, frames_seen=41, frames_sampled=41, completed=41, events=0,
            active_ms={"tensorrt": 210.0}, kafka_delivered=41, writer=None,
        )
        rates = {row["name"]: row for row in report["sections"]}
        self.assertEqual(rates["DeepStream decode"]["now"], 8.0)
        self.assertEqual(rates["TensorRT"]["now"], 200.0)
        self.assertEqual(rates["End to end"]["now"], 8.0)
        self.assertGreaterEqual(report["window_seconds"], 5.0)

    def test_missing_writer_file_leaves_database_rate_empty(self):
        self.assertIsNone(read_writer_snapshot(None))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "writer.json"
            path.write_text("{", encoding="utf-8")
            self.assertIsNone(read_writer_snapshot(str(path)))
            path.write_text(json.dumps({"consumer": {"received": 2, "prepare_seconds": 1}}), encoding="utf-8")
            self.assertEqual(read_writer_snapshot(str(path))["consumer"]["received"], 2)


if __name__ == "__main__":
    unittest.main()
