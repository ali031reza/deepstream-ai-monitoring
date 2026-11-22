import unittest

from src.dashboard.live_rows import (
    bucket_from_storage_root,
    matches_live_session,
    result_row,
)
from src.pipeline.live_source import require_live_stream_uri


class LiveRowTest(unittest.TestCase):
    def test_zero_detection_row_has_no_object_keys(self):
        row = result_row({
            "camera_id": "camera-01",
            "source_session_id": "abc",
            "frame_sequence": 4,
            "camera_config_version": 1,
            "model_id": "yolo11n-person",
            "processed_at_ms": 1_700_000_000_000,
            "is_event": False,
            "detections": [],
            "event_storage_root": "s3://camera-events/events/camera-01",
            "storage_key": "should-not-show",
            "boxed_key": "should-not-show",
        })
        self.assertEqual(row["detection_count"], 0)
        self.assertIsNone(row["strongest_confidence"])
        self.assertEqual(row["event_bucket"], "")
        self.assertEqual(row["clean_key"], "")
        self.assertFalse(row["is_event"])

    def test_event_row_uses_the_storage_root_bucket(self):
        self.assertEqual(
            bucket_from_storage_root("s3://camera-events/events/camera-01"),
            "camera-events",
        )
        row = result_row({
            "camera_id": "camera-01",
            "source_session_id": "abc",
            "frame_sequence": 9,
            "camera_config_version": 1,
            "model_id": "yolo11n-person",
            "processed_at_ms": 1_700_000_000_000,
            "is_event": True,
            "detections": [{"confidence": 0.4}, {"confidence": 0.91}],
            "event_storage_root": "s3://camera-events/events/camera-01",
            "storage_key": "events/camera-01/abc/000000000009.jpg",
            "boxed_key": "events/camera-01/abc/000000000009.boxed.jpg",
        })
        self.assertEqual(row["strongest_confidence"], 0.91)
        self.assertEqual(row["event_bucket"], "camera-events")
        self.assertEqual(row["clean_key"], "events/camera-01/abc/000000000009.jpg")
        self.assertTrue(row["is_event"])

    def test_old_sessions_are_filtered_out(self):
        fields = {"camera_id": "camera-01", "source_session_id": "old"}
        self.assertFalse(matches_live_session(
            fields, camera_id="camera-01", source_session_id="live"
        ))
        self.assertTrue(matches_live_session(
            {"camera_id": "camera-01", "source_session_id": "live"},
            camera_id="camera-01",
            source_session_id="live",
        ))

    def test_live_mode_rejects_a_video_file(self):
        with self.assertRaises(ValueError):
            require_live_stream_uri("videos/reliability/paris_city_walk.mp4")
        with self.assertRaises(ValueError):
            require_live_stream_uri("file:///workspace/videos/reliability/paris_city_walk.mp4")
        self.assertEqual(
            require_live_stream_uri("rtsp://host.docker.internal:8554/webcam"),
            "rtsp://host.docker.internal:8554/webcam",
        )


if __name__ == "__main__":
    unittest.main()
