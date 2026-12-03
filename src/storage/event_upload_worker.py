"""Durable event-spool consumer: encode JPEG, upload to MinIO, then stage Kafka outbox.

The process never publishes an event before the referenced JPEG is confirmed in
MinIO. Ready spool directories are atomically committed by the DeepStream
capture process and are safe to replay after a crash.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import psycopg
from PIL import Image, UnidentifiedImageError
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src.storage.event_frame_store import EventFrameStore

LOGGER = logging.getLogger("event-upload-worker")
STOP = False
EVENT_ID_RE = re.compile(r"^evt_[A-Za-z0-9-]{8,80}$")
CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class PermanentEventError(ValueError):
    """The spool item is malformed and cannot succeed by retrying."""


def _signal_handler(_signum, _frame):
    global STOP
    STOP = True


def _database_config() -> dict[str, Any]:
    password = os.environ.get("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError("POSTGRES_PASSWORD is required")

    return {
        "host": os.getenv("POSTGRES_HOST", "postgres"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "dbname": os.getenv("POSTGRES_DB", "ai_monitoring"),
        "user": os.getenv("POSTGRES_USER", "ai_app"),
        "password": password,
        "connect_timeout": int(os.getenv("POSTGRES_CONNECT_TIMEOUT", "5")),
        "application_name": "event-image-uploader",
    }


def _parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value:
        raise PermanentEventError("event_timestamp is missing")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PermanentEventError("event_timestamp is not ISO-8601") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise PermanentEventError("event_timestamp must include a timezone")
    return timestamp


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_jpeg_cache(path: Path, payload: bytes) -> None:
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.unlink(missing_ok=True)
        with open(temp, "xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        _fsync_directory(path.parent)
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


class EventImageRetention:
    """Enforce a MinIO byte budget without deleting SQL event/outbox rows.

    Only JPEGs whose metadata outbox row has been acknowledged by Kafka are
    eligible. Pending or in-flight events remain protected.
    """

    def __init__(
        self,
        *,
        store: EventFrameStore,
        database_config: dict[str, Any],
        max_bytes: int,
    ):
        if max_bytes <= 0:
            raise ValueError("Retention max_bytes must be positive")
        self.store = store
        self.database_config = database_config
        self.max_bytes = max_bytes

    def _delivered_keys(self, keys: list[str]) -> set[str]:
        delivered: set[str] = set()
        for start in range(0, len(keys), 500):
            chunk = keys[start:start + 500]
            with psycopg.connect(
                **self.database_config, row_factory=dict_row
            ) as connection:
                rows = connection.execute(
                    """
                    SELECT payload #>> '{image,object_key}' AS object_key
                    FROM event_publish_outbox
                    WHERE status = 'delivered'
                      AND payload #>> '{image,bucket}' = %s
                      AND payload #>> '{image,object_key}' = ANY(%s)
                    """,
                    (self.store.bucket, chunk),
                ).fetchall()
            delivered.update(
                row["object_key"] for row in rows if row["object_key"]
            )
        return delivered

    def enforce(self) -> dict[str, int]:
        paginator = self.store.client.get_paginator("list_objects_v2")
        objects = []
        total_bytes = 0

        for page in paginator.paginate(Bucket=self.store.bucket):
            for item in page.get("Contents", []):
                key = item["Key"]
                size = int(item["Size"])
                total_bytes += size
                if key.lower().endswith(".jpg"):
                    objects.append({
                        "Key": key,
                        "Size": size,
                        "LastModified": item["LastModified"],
                    })

        if total_bytes <= self.max_bytes:
            return {
                "total_bytes": total_bytes,
                "deleted_bytes": 0,
                "remaining_bytes": total_bytes,
            }

        keys = [item["Key"] for item in objects]
        delivered = self._delivered_keys(keys) if keys else set()

        eligible = sorted(
            (item for item in objects if item["Key"] in delivered),
            key=lambda item: item["LastModified"],
        )

        selected = []
        projected = total_bytes
        for item in eligible:
            if projected <= self.max_bytes:
                break
            selected.append(item)
            projected -= item["Size"]

        if not selected:
            LOGGER.warning(
                "MinIO exceeds configured limit (%d > %d bytes), but no "
                "Kafka-acknowledged event images are eligible for deletion. "
                "Pending/unpublished objects are protected.",
                total_bytes,
                self.max_bytes,
            )
            return {
                "total_bytes": total_bytes,
                "deleted_bytes": 0,
                "remaining_bytes": total_bytes,
            }

        deleted_bytes = 0
        for start in range(0, len(selected), 1000):
            batch = selected[start:start + 1000]
            response = self.store.client.delete_objects(
                Bucket=self.store.bucket,
                Delete={
                    "Objects": [{"Key": item["Key"]} for item in batch],
                    "Quiet": False,
                },
            )

            deleted_keys = {
                item["Key"] for item in response.get("Deleted", [])
            }
            size_by_key = {item["Key"]: item["Size"] for item in batch}
            deleted_bytes += sum(size_by_key[key] for key in deleted_keys)

            for error in response.get("Errors", []):
                LOGGER.error(
                    "MinIO retention could not delete %s: %s",
                    error.get("Key"),
                    error.get("Message"),
                )

        remaining = max(0, total_bytes - deleted_bytes)
        LOGGER.warning(
            "MinIO retention: deleted=%d bytes, remaining=%d bytes, limit=%d bytes",
            deleted_bytes,
            remaining,
            self.max_bytes,
        )

        return {
            "total_bytes": total_bytes,
            "deleted_bytes": deleted_bytes,
            "remaining_bytes": remaining,
        }


class EventUploadWorker:
    def __init__(self):
        self.database_config = _database_config()
        self.spool_root = Path(
            os.getenv(
                "EVENT_SPOOL_DIR",
                "/workspace/var/event-spool",
            )
        )
        self.ready_dir = self.spool_root / "ready"
        self.failed_dir = self.spool_root / "failed"
        self.ready_dir.mkdir(parents=True, exist_ok=True)
        self.failed_dir.mkdir(parents=True, exist_ok=True)

        self.bucket = os.getenv("OBJECT_STORE_BUCKET", "ai-monitoring")
        self.camera_prefix = os.getenv("OBJECT_STORE_PREFIX", "camera_01")
        self.jpeg_quality = int(os.getenv("EVENT_JPEG_QUALITY", "88"))
        self.poll_seconds = float(os.getenv("EVENT_UPLOAD_POLL_SECONDS", "0.5"))
        self.retention_interval = float(
            os.getenv("EVENT_RETENTION_INTERVAL_SECONDS", "30")
        )
        self.retention_max_bytes = int(
            os.getenv("OBJECT_STORE_MAX_BYTES", str(5_000_000_000))
        )

        if not CAMERA_ID_RE.fullmatch(self.camera_prefix):
            raise ValueError("OBJECT_STORE_PREFIX must be a valid camera ID")
        if not 1 <= self.jpeg_quality <= 95:
            raise ValueError("EVENT_JPEG_QUALITY must be between 1 and 95")
        if self.poll_seconds <= 0 or self.retention_interval <= 0:
            raise ValueError("Poll and retention intervals must be positive")

        self.store = EventFrameStore(
            f"s3://{self.bucket}/{self.camera_prefix}",
            quality=self.jpeg_quality,
        )
        self.retention = EventImageRetention(
            store=self.store,
            database_config=self.database_config,
            max_bytes=self.retention_max_bytes,
        )

        self.retry_attempts: dict[str, int] = {}
        self.retry_after: dict[str, float] = {}

    def _acquire_singleton_lock(self):
        lock_connection = psycopg.connect(
            **self.database_config,
            autocommit=True,
        )
        row = lock_connection.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))",
            ("ai-monitoring:event-upload-worker",),
        ).fetchone()

        if not row or not row[0]:
            lock_connection.close()
            raise RuntimeError("Another event-upload-worker already holds the lock")

        return lock_connection

    def _scan_ready(self) -> list[Path]:
        entries = [
            path for path in self.ready_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        ]
        return sorted(entries, key=lambda path: path.stat().st_mtime)

    def _encode_or_reuse_jpeg(self, event_dir: Path, event: dict) -> bytes:
        jpeg_path = event_dir / "frame.jpg"
        if jpeg_path.exists():
            payload = jpeg_path.read_bytes()
            if not payload:
                raise PermanentEventError("Cached JPEG is empty")
            return payload

        raw_path = event_dir / "frame.rgb"
        if not raw_path.is_file():
            raise PermanentEventError("Spool item is missing frame.rgb")

        model_output = event.get("model_output")
        if not isinstance(model_output, dict):
            raise PermanentEventError("model_output must be an object")

        width = int(model_output.get("frame_width", 0))
        height = int(model_output.get("frame_height", 0))
        if width <= 0 or height <= 0 or width > 16384 or height > 16384:
            raise PermanentEventError("Invalid event frame dimensions")

        raw = raw_path.read_bytes()
        expected = width * height * 3
        if len(raw) != expected:
            raise PermanentEventError(
                f"RGB frame size mismatch: expected {expected}, received {len(raw)}"
            )

        try:
            image = Image.frombytes("RGB", (width, height), raw)
            buffer = BytesIO()
            image.save(
                buffer,
                format="JPEG",
                quality=self.jpeg_quality,
                subsampling=0,
                optimize=False,
                progressive=False,
            )
            payload = buffer.getvalue()
        except (ValueError, OSError) as exc:
            raise PermanentEventError(f"Could not encode event JPEG: {exc}") from exc

        _write_jpeg_cache(jpeg_path, payload)
        return payload

    def _insert_outbox(self, event: dict, topic: str) -> None:
        event_id = event["event_id"]
        camera_id = event["camera_id"]

        with psycopg.connect(
            **self.database_config,
            row_factory=dict_row,
        ) as connection:
            connection.execute(
                """
                INSERT INTO event_publish_outbox (
                    event_id, topic, camera_id, payload, status
                )
                VALUES (%s, %s, %s, %s, 'pending')
                ON CONFLICT (event_id) DO NOTHING
                """,
                (event_id, topic, camera_id, Jsonb(event)),
            )

            existing = connection.execute(
                """
                SELECT topic, camera_id, payload
                FROM event_publish_outbox
                WHERE event_id = %s
                """,
                (event_id,),
            ).fetchone()

            if existing is None:
                raise RuntimeError("Outbox row was not visible after insert")

            if (
                existing["topic"] != topic
                or existing["camera_id"] != camera_id
                or existing["payload"] != event
            ):
                raise PermanentEventError(
                    f"event_id collision: existing outbox payload differs for {event_id}"
                )

    def _process_directory(self, event_dir: Path) -> None:
        event_path = event_dir / "event.json"
        if not event_path.is_file():
            raise PermanentEventError("Spool item is missing event.json")

        try:
            event = json.loads(event_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise PermanentEventError(f"Invalid event.json: {exc}") from exc

        if not isinstance(event, dict):
            raise PermanentEventError("event.json must contain a JSON object")

        event_id = event.get("event_id")
        if (
            not isinstance(event_id, str)
            or not EVENT_ID_RE.fullmatch(event_id)
            or event_id != event_dir.name
        ):
            raise PermanentEventError("event_id is invalid or does not match spool directory")

        camera_id = event.get("camera_id")
        model_id = event.get("model_id")
        if not isinstance(camera_id, str) or not CAMERA_ID_RE.fullmatch(camera_id):
            raise PermanentEventError("camera_id is invalid")
        if camera_id != self.camera_prefix:
            raise PermanentEventError(
                f"Camera {camera_id} does not match configured prefix {self.camera_prefix}"
            )
        if not isinstance(model_id, str) or not MODEL_ID_RE.fullmatch(model_id):
            raise PermanentEventError("model_id is invalid")

        required = (
            "schema_version",
            "worker_id",
            "source_session_id",
            "assignment_epoch",
            "config_version",
            "frame_number",
            "source_timestamp",
            "event_timestamp",
            "model_version",
            "event_type",
            "model_output",
        )
        missing = [key for key in required if key not in event]
        if missing:
            raise PermanentEventError(f"Event envelope missing fields: {missing}")

        event_timestamp = _parse_timestamp(event["event_timestamp"])
        jpeg_bytes = self._encode_or_reuse_jpeg(event_dir, event)

        # The object is uploaded and verified before the event enters the
        # PostgreSQL outbox. The deterministic event key makes retries safe.
        image = self.store.put_jpeg(
            event_id=event_id,
            event_timestamp=event_timestamp,
            jpeg_bytes=jpeg_bytes,
        )

        event["image"] = {
            "bucket": self.bucket,
            "object_key": image.storage_key,
            "content_type": "image/jpeg",
            "sha256": image.image_sha256,
            "size_bytes": image.image_size_bytes,
        }

        topic = f"{model_id}.results"
        self._insert_outbox(event, topic)

        shutil.rmtree(event_dir)
        _fsync_directory(self.ready_dir)

        LOGGER.info(
            "Event committed: event_id=%s camera=%s topic=%s object=s3://%s/%s bytes=%d sha256=%s",
            event_id,
            camera_id,
            topic,
            self.bucket,
            image.storage_key,
            image.image_size_bytes,
            image.image_sha256,
        )

    def _quarantine(self, event_dir: Path, reason: str) -> None:
        destination = self.failed_dir / event_dir.name
        if destination.exists():
            destination = self.failed_dir / (
                event_dir.name + "_" + str(int(time.time()))
            )

        try:
            (event_dir / "error.txt").write_text(reason + "\n", encoding="utf-8")
            os.replace(event_dir, destination)
            _fsync_directory(self.failed_dir)
            LOGGER.error(
                "Quarantined malformed event spool item: %s: %s",
                destination,
                reason,
            )
        except OSError:
            LOGGER.exception("Could not quarantine invalid spool item %s", event_dir)

    def _process_ready(self) -> bool:
        now = time.monotonic()
        for event_dir in self._scan_ready():
            if self.retry_after.get(event_dir.name, 0.0) > now:
                continue

            try:
                self._process_directory(event_dir)
                self.retry_attempts.pop(event_dir.name, None)
                self.retry_after.pop(event_dir.name, None)
                return True
            except PermanentEventError as exc:
                self._quarantine(event_dir, str(exc))
                self.retry_attempts.pop(event_dir.name, None)
                self.retry_after.pop(event_dir.name, None)
                return True
            except Exception as exc:
                attempts = self.retry_attempts.get(event_dir.name, 0) + 1
                self.retry_attempts[event_dir.name] = attempts
                delay = min(60.0, 2.0 ** min(attempts, 6))
                self.retry_after[event_dir.name] = now + delay
                LOGGER.exception(
                    "Event %s processing failed; retry %d in %.1fs: %s",
                    event_dir.name,
                    attempts,
                    delay,
                    exc,
                )
                # Continue to other events; one unavailable object must not
                # starve the rest of the durable spool.
        return False

    def run(self) -> None:
        lock_connection = self._acquire_singleton_lock()
        LOGGER.info(
            "Event uploader started: spool=%s bucket=%s max_bytes=%d",
            self.spool_root,
            self.bucket,
            self.retention_max_bytes,
        )

        next_retention = 0.0
        try:
            while not STOP:
                did_work = self._process_ready()
                now = time.monotonic()

                if now >= next_retention:
                    try:
                        result = self.retention.enforce()
                        LOGGER.info("MinIO retention check: %s", result)
                    except Exception:
                        LOGGER.exception("MinIO retention check failed; no SQL rows were deleted")
                    next_retention = now + self.retention_interval

                if not did_work:
                    time.sleep(self.poll_seconds)
        finally:
            try:
                lock_connection.execute(
                    "SELECT pg_advisory_unlock(hashtextextended(%s, 0))",
                    ("ai-monitoring:event-upload-worker",),
                )
            finally:
                lock_connection.close()

        LOGGER.info("Event uploader stopped")


def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    worker = EventUploadWorker()
    worker.run()


if __name__ == "__main__":
    main()
