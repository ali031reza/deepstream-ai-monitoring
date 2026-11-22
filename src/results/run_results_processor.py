"""Kafka results processor entry point with explicit lifecycle ownership."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import logging
import signal
import threading
from pathlib import Path

from src.kafka.consumer import KafkaResultConsumer
from src.kafka.runtime_config import RuntimeConfiguration
from src.kafka.dead_letter_publisher import DeadLetterPublisher
from src.kafka.async_batch_writer import AsyncBatchWriter
from src.database.client import DatabaseClient
from src.database.batch_result_repository import DatabaseBatchRepository
from src.results.results_processing_service import ResultsProcessingService


@dataclass(slots=True)
class ResultsProcessorApplication:
    config_path: str | Path | None = None
    max_messages: int | None = None
    stats_path: Path | None = None
    stats_interval_seconds: float = 0.0
    stop_event: threading.Event = field(default_factory=threading.Event, init=False)

    def request_shutdown(self, signum: int, _frame: object) -> None:
        logging.warning("Shutdown signal received: %s", signum)
        self.stop_event.set()

    def run(self) -> None:
        if self.max_messages is not None and self.max_messages <= 0:
            raise ValueError("max_messages must be positive")
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        config = RuntimeConfiguration.load(self.config_path)
        signal.signal(signal.SIGINT, self.request_shutdown)
        signal.signal(signal.SIGTERM, self.request_shutdown)
        database = DatabaseClient(**config.database)
        if not database.check_connection():
            raise RuntimeError("PostgreSQL connection check failed")
        repository = DatabaseBatchRepository(database)
        consumer = KafkaResultConsumer(config.consumer_config)
        dead_letter = DeadLetterPublisher(
            bootstrap_servers=config.bootstrap_servers,
            topic=config.dead_letter_topic,
            producer_config=config.dead_letter_producer_config,
            flush_timeout_seconds=config.dead_letter_flush_timeout_seconds,
        )
        batch = config.batch
        writer = AsyncBatchWriter(
            persist_batch=repository.persist_batch,
            dead_letter_publisher=dead_letter,
            batch_size=batch["batch_size"],
            flush_interval_ms=batch["flush_interval_ms"],
            queue_capacity=batch["queue_capacity"],
            retry_attempts=batch["retry_attempts"],
            retry_backoff_ms=batch["retry_backoff_ms"],
        )
        service = ResultsProcessingService(
            consumer=consumer,
            batch_writer=writer,
            dead_letter_publisher=dead_letter,
            topic_model_map=config.topic_model_map,
            poll_timeout_seconds=config.consumer_config.poll_timeout_seconds,
            shutdown_timeout_seconds=batch["shutdown_timeout_seconds"],
        )
        logging.info("Starting processor topics=%s batch_size=%d", list(config.topic_model_map), batch["batch_size"])
        stop_stats = threading.Event()
        stats_thread = None
        if self.stats_path is not None and self.stats_interval_seconds > 0:
            def publish() -> None:
                while not stop_stats.wait(self.stats_interval_seconds):
                    _write_stats(self.stats_path, service.snapshot())

            stats_thread = threading.Thread(target=publish, name="writer-stats", daemon=True)
            stats_thread.start()
        stats = None
        try:
            stats = service.run(stop_event=self.stop_event, max_messages=self.max_messages)
        finally:
            stop_stats.set()
            if stats_thread is not None:
                stats_thread.join(timeout=1)
        if self.stats_path is not None and stats is not None:
            self.stats_path.write_text(json.dumps({"consumer": stats, "writer": writer.stats()}), encoding="utf-8")


def _write_stats(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DeepStream Kafka Results Processor")
    parser.add_argument("--config", default=None, help="YAML config path, relative to the project root")
    parser.add_argument("--max-messages", type=int, default=None)
    parser.add_argument("--stats-path", type=Path)
    parser.add_argument("--stats-interval", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.max_messages is not None and args.max_messages <= 0:
        parser.error("--max-messages must be positive")
    if args.stats_interval < 0:
        parser.error("--stats-interval cannot be negative")
    ResultsProcessorApplication(
        args.config, args.max_messages, args.stats_path, args.stats_interval,
    ).run()


if __name__ == "__main__":
    main()
