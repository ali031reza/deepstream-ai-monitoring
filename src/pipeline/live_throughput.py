"""Stage rates for the live page. Collecting them does not wait on inference."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import threading


WINDOW_SECONDS = 5.0


def read_writer_snapshot(path: str | None) -> dict | None:
    """The writer publishes this file. A missing or partial file means the rate is not ready."""
    if not path:
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _per_second(count: float, seconds: float) -> float | None:
    if seconds <= 0:
        return None
    return round(count / seconds, 2)


class ThroughputTracker:
    """Session averages since the first decoded frame, and a recent pace."""

    def __init__(self) -> None:
        self._origin: float | None = None
        self._samples: deque[tuple[float, dict[str, float]]] = deque()
        self._lock = threading.Lock()

    def report(
        self,
        *,
        now: float,
        frames_seen: int,
        frames_sampled: int,
        completed: int,
        events: int,
        active_ms: dict,
        kafka_delivered: int,
        writer: dict | None,
    ) -> dict:
        consumer = (writer or {}).get("consumer") or {}
        stored = (writer or {}).get("writer") or {}
        counts = {
            "frames_seen": float(frames_seen),
            "frames_sampled": float(frames_sampled),
            "completed": float(completed),
            "events": float(events),
            "preprocess_s": float(active_ms.get("preprocess", 0.0)) / 1000.0,
            "host_to_device_s": float(active_ms.get("host_to_device", 0.0)) / 1000.0,
            "tensorrt_s": float(active_ms.get("tensorrt", 0.0)) / 1000.0,
            "postprocess_s": float(active_ms.get("postprocess", 0.0)) / 1000.0,
            "manifest_s": float(active_ms.get("result_manifest", 0.0)) / 1000.0,
            "storage_s": float(active_ms.get("event_storage", 0.0)) / 1000.0,
            "delivered": float(kafka_delivered),
            "validated": float(consumer.get("received") or 0),
            "prepare_s": float(consumer.get("prepare_seconds") or 0.0),
            "persisted": float(stored.get("persisted") or 0),
            "db_s": float(stored.get("db_time_ms") or 0.0) / 1000.0,
        }
        with self._lock:
            if self._origin is None and counts["frames_seen"] > 0:
                self._origin = now
            self._samples.append((now, counts))
            while len(self._samples) > 1 and now - self._samples[0][0] > 30:
                self._samples.popleft()
            recent_counts, recent_seconds = self._recent(now)
            wall = 0.0 if self._origin is None else now - self._origin
        sections = [
            _wall("DeepStream decode", "frames", counts["frames_seen"], recent_counts["frames_seen"], wall, recent_seconds),
            _wall("Sampling", "samples", counts["frames_sampled"], recent_counts["frames_sampled"], wall, recent_seconds),
            _stage("Preprocess", "samples", counts["completed"], recent_counts["completed"], counts["preprocess_s"], recent_counts["preprocess_s"]),
            _stage("Host-to-device copy", "samples", counts["completed"], recent_counts["completed"], counts["host_to_device_s"], recent_counts["host_to_device_s"]),
            _stage("TensorRT", "samples", counts["completed"], recent_counts["completed"], counts["tensorrt_s"], recent_counts["tensorrt_s"]),
            _stage("Postprocess", "samples", counts["completed"], recent_counts["completed"], counts["postprocess_s"], recent_counts["postprocess_s"]),
            _stage("Result manifest", "samples", counts["completed"], recent_counts["completed"], counts["manifest_s"], recent_counts["manifest_s"]),
            _stage("Event storage", "events", counts["events"], recent_counts["events"], counts["storage_s"], recent_counts["storage_s"]),
            _wall("Kafka delivery", "messages", counts["delivered"], recent_counts["delivered"], wall, recent_seconds),
            _stage("Consumer validation", "messages", counts["validated"], recent_counts["validated"], counts["prepare_s"], recent_counts["prepare_s"]),
            _stage("PostgreSQL writes", "rows", counts["persisted"], recent_counts["persisted"], counts["db_s"], recent_counts["db_s"]),
            _wall("End to end", "samples", counts["delivered"], recent_counts["delivered"], wall, recent_seconds),
        ]
        return {
            "window_seconds": round(recent_seconds, 3),
            "session_seconds": round(wall, 3),
            "sections": sections,
        }

    def _recent(self, now: float) -> tuple[dict[str, float], float]:
        chosen = self._samples[0]
        for item in self._samples:
            if now - item[0] >= WINDOW_SECONDS:
                chosen = item
            else:
                break
        return chosen[1], now - chosen[0]


def _wall(name: str, unit: str, count: float, recent_count: float, wall: float, recent_seconds: float) -> dict:
    return {
        "name": name,
        "unit": unit,
        "count": int(count),
        "now": _per_second(count - recent_count, recent_seconds),
        "session": _per_second(count, wall),
    }


def _stage(
    name: str,
    unit: str,
    count: float,
    recent_count: float,
    seconds: float,
    recent_seconds: float,
) -> dict:
    return {
        "name": name,
        "unit": unit,
        "count": int(count),
        "now": _per_second(count - recent_count, seconds - recent_seconds),
        "session": _per_second(count, seconds),
    }
