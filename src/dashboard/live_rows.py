"""Turn one Kafka InferenceResult into a dashboard row.

JPEG bytes stay out of this row. The browser never receives storage credentials.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Mapping, Sequence


def bucket_from_storage_root(root: str) -> str:
    """Match split_part(event_storage_root, '/', 3) for s3://bucket/key."""
    parts = (root or "").split("/")
    if len(parts) >= 3 and parts[0].endswith(":"):
        return parts[2]
    return ""


def strongest_confidence(detections: Sequence[Mapping]) -> float | None:
    values = []
    for item in detections:
        try:
            values.append(float(item["confidence"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not values:
        return None
    return max(values)


def result_row(fields: Mapping) -> dict:
    """One sampled result, including a frame with zero detections."""
    detections = list(fields.get("detections") or [])
    is_event = bool(fields.get("is_event"))
    root = str(fields.get("event_storage_root") or "")
    processed_at_ms = int(fields.get("processed_at_ms") or 0)
    timestamp = ""
    if processed_at_ms > 0:
        timestamp = datetime.fromtimestamp(
            processed_at_ms / 1000.0, timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "Z"
    row = {
        "timestamp": timestamp,
        "processed_at_ms": processed_at_ms,
        "frame_sequence": int(fields.get("frame_sequence") or 0),
        "camera_id": str(fields.get("camera_id") or ""),
        "source_session_id": str(fields.get("source_session_id") or ""),
        "config_version": int(fields.get("camera_config_version") or 0),
        "model_id": str(fields.get("model_id") or ""),
        "detection_count": len(detections),
        "strongest_confidence": strongest_confidence(detections),
        "is_event": is_event,
        "event_bucket": "",
        "clean_key": "",
        "boxed_key": "",
    }
    if is_event:
        row["event_bucket"] = bucket_from_storage_root(root)
        row["clean_key"] = str(fields.get("storage_key") or "")
        row["boxed_key"] = str(fields.get("boxed_key") or "")
    return row


def matches_live_session(fields: Mapping, *, camera_id: str, source_session_id: str) -> bool:
    return (
        str(fields.get("camera_id") or "") == camera_id
        and str(fields.get("source_session_id") or "") == source_session_id
        and bool(camera_id)
        and bool(source_session_id)
    )
