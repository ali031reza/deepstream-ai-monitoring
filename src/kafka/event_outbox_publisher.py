"""Publish PostgreSQL event_publish_outbox rows to Kafka after MinIO upload.

Rows are claimed with a time-limited publishing lease. Kafka delivery
acknowledgements are required before the outbox row is marked delivered.
Replays use the same event_id and are safe for idempotent downstream inserts.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import time
from typing import Any

import psycopg
from confluent_kafka import Producer
from psycopg.rows import dict_row

LOGGER = logging.getLogger("event-outbox-publisher")
STOP = False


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
        "application_name": "event-outbox-publisher",
    }


class EventOutboxPublisher:
    def __init__(self):
        self.database_config = _database_config()
        self.bootstrap_servers = os.getenv(
            "KAFKA_BOOTSTRAP_SERVERS", "kafka:9092"
        )
        self.batch_size = int(os.getenv("OUTBOX_PUBLISH_BATCH_SIZE", "100"))
        self.poll_seconds = float(os.getenv("OUTBOX_PUBLISH_POLL_SECONDS", "0.5"))
        self.lease_seconds = int(os.getenv("OUTBOX_PUBLISH_LEASE_SECONDS", "120"))
        self.flush_timeout = float(os.getenv("OUTBOX_PUBLISH_FLUSH_TIMEOUT_SECONDS", "30"))

        if self.batch_size < 1 or self.batch_size > 1000:
            raise ValueError("OUTBOX_PUBLISH_BATCH_SIZE must be 1..1000")
        if self.poll_seconds <= 0 or self.lease_seconds < 30:
            raise ValueError("Invalid outbox publisher polling/lease settings")
        if self.flush_timeout <= 0:
            raise ValueError("OUTBOX_PUBLISH_FLUSH_TIMEOUT_SECONDS must be positive")

        self.producer = Producer({
            "bootstrap.servers": self.bootstrap_servers,
            "client.id": "ai-monitoring-event-outbox-publisher",
            "enable.idempotence": True,
            "acks": "all",
            "retries": 2147483647,
            "compression.type": "lz4",
            "linger.ms": 5,
            "batch.size": 65536,
            "delivery.timeout.ms": max(120000, int(self.flush_timeout * 1000)),
            "message.timeout.ms": max(120000, int(self.flush_timeout * 1000)),
        })

    def _acquire_singleton_lock(self):
        connection = psycopg.connect(
            **self.database_config,
            autocommit=True,
        )
        row = connection.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))",
            ("ai-monitoring:event-outbox-publisher",),
        ).fetchone()
        if not row or not row[0]:
            connection.close()
            raise RuntimeError("Another event-outbox-publisher already holds the lock")
        return connection

    def _claim_batch(self) -> list[dict[str, Any]]:
        with psycopg.connect(
            **self.database_config,
            row_factory=dict_row,
        ) as connection:
            rows = connection.execute(
                """
                WITH picked AS (
                    SELECT event_id
                    FROM event_publish_outbox
                    WHERE status IN ('pending', 'publishing')
                      AND next_retry_at <= NOW()
                    ORDER BY created_at, event_id
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE event_publish_outbox AS outbox
                SET status = 'publishing',
                    attempts = outbox.attempts + 1,
                    next_retry_at = NOW() + (%s * INTERVAL '1 second')
                FROM picked
                WHERE outbox.event_id = picked.event_id
                RETURNING
                    outbox.event_id,
                    outbox.topic,
                    outbox.camera_id,
                    outbox.payload,
                    outbox.attempts
                """,
                (self.batch_size, self.lease_seconds),
            ).fetchall()

        return rows

    def _mark_delivered(self, row: dict[str, Any]) -> None:
        with psycopg.connect(**self.database_config) as connection:
            connection.execute(
                """
                UPDATE event_publish_outbox
                SET status = 'delivered',
                    delivered_at = NOW(),
                    last_error = NULL,
                    next_retry_at = NOW()
                WHERE event_id = %s
                  AND status = 'publishing'
                  AND attempts = %s
                """,
                (row["event_id"], row["attempts"]),
            )

    def _mark_retry(self, row: dict[str, Any], error: str) -> None:
        delay = min(300, 2 ** min(int(row["attempts"]), 8))
        with psycopg.connect(**self.database_config) as connection:
            connection.execute(
                """
                UPDATE event_publish_outbox
                SET status = 'pending',
                    last_error = %s,
                    next_retry_at = NOW() + (%s * INTERVAL '1 second')
                WHERE event_id = %s
                  AND status = 'publishing'
                  AND attempts = %s
                """,
                (
                    error[:2000],
                    delay,
                    row["event_id"],
                    row["attempts"],
                ),
            )

    def _publish_batch(self, rows: list[dict[str, Any]]) -> None:
        outcomes: dict[str, str | None] = {}

        for row in rows:
            event_id = row["event_id"]

            def delivery_callback(error, _message, current_id=event_id):
                outcomes[current_id] = str(error) if error else None

            value = json.dumps(
                row["payload"],
                ensure_ascii=False,
                separators=(",", ":"),
            )

            deadline = time.monotonic() + self.flush_timeout
            while True:
                try:
                    self.producer.produce(
                        topic=row["topic"],
                        key=row["camera_id"],
                        value=value,
                        on_delivery=delivery_callback,
                    )
                    break
                except BufferError:
                    self.producer.poll(0.1)
                    if time.monotonic() >= deadline:
                        outcomes[event_id] = "Kafka producer queue remained full"
                        break
                except Exception as exc:
                    outcomes[event_id] = f"{type(exc).__name__}: {exc}"
                    break

        remaining = self.producer.flush(self.flush_timeout)

        for row in rows:
            event_id = row["event_id"]
            error = outcomes.get(event_id)

            if event_id not in outcomes:
                error = (
                    f"Kafka flush timed out with {remaining} message(s) outstanding"
                )

            try:
                if error is None:
                    self._mark_delivered(row)
                    LOGGER.info(
                        "Kafka acknowledged event_id=%s topic=%s",
                        event_id,
                        row["topic"],
                    )
                else:
                    self._mark_retry(row, error)
                    LOGGER.error(
                        "Kafka delivery failed event_id=%s topic=%s: %s",
                        event_id,
                        row["topic"],
                        error,
                    )
            except Exception:
                # The row remains 'publishing' until its lease expires. It
                # will then be reclaimed and sent again with the same ID.
                LOGGER.exception(
                    "Could not update outbox state for event_id=%s",
                    event_id,
                )

    def run(self) -> None:
        lock_connection = self._acquire_singleton_lock()
        LOGGER.info(
            "Event outbox publisher started: brokers=%s batch_size=%d",
            self.bootstrap_servers,
            self.batch_size,
        )

        try:
            while not STOP:
                try:
                    rows = self._claim_batch()
                    if rows:
                        self._publish_batch(rows)
                    else:
                        self.producer.poll(0)
                        time.sleep(self.poll_seconds)
                except Exception:
                    LOGGER.exception("Outbox publisher loop failed")
                    time.sleep(min(5.0, self.poll_seconds * 4))
        finally:
            remaining = self.producer.flush(self.flush_timeout)
            if remaining:
                LOGGER.error(
                    "Publisher shutdown with %d Kafka message(s) unacknowledged",
                    remaining,
                )
            try:
                lock_connection.execute(
                    "SELECT pg_advisory_unlock(hashtextextended(%s, 0))",
                    ("ai-monitoring:event-outbox-publisher",),
                )
            finally:
                lock_connection.close()

        LOGGER.info("Event outbox publisher stopped")


def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    EventOutboxPublisher().run()


if __name__ == "__main__":
    main()
