"""Run camera-01 from the Windows webcam until Ctrl+C.

The file pipeline is unchanged. This entrypoint refuses a video file, starts the
existing results processor on its own Kafka group, and returns after the publisher
and that processor have drained.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

import yaml

from configs.settings import load_settings
from src.database.client import DatabaseClient
from src.pipeline.live_source import require_live_stream_uri
from src.pipeline.run_tensorrt_end_to_end import (
    load_camera,
    stop_results_processor,
    wait_for_consumer_group,
)


def _webcam_section(config_path) -> dict:
    with open(config_path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    section = raw.get("webcam") or {}
    if not isinstance(section, dict):
        raise ValueError("webcam must be a YAML mapping")
    return section


def _capture_health(url: str) -> dict:
    try:
        with urlopen(url, timeout=3) as response:
            payload = json.load(response)
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot reach the webcam capture at {url} ({exc}). "
            "On Windows run: python tools\\webcam_capture.py --device 0. "
            "If that reports the camera is busy, close the other program using it. "
            "The Paris video is not used instead."
        ) from exc
    if not payload.get("opened"):
        detail = payload.get("error") or "the camera is not open"
        raise RuntimeError(
            f"Webcam capture is up but not usable: {detail} "
            "The Paris video is not used instead."
        )
    return payload


def main(argv: list[str] | None = None) -> None:
    settings = load_settings()
    config_path = settings.paths.resolve(
        os.environ.get("APP_CONFIG_PATH") or settings.paths.config_file
    )
    webcam = _webcam_section(config_path)
    host = str(webcam.get("advertise_host") or "host.docker.internal")
    health_port = int(webcam.get("health_port") or 8555)
    preview_port = int(webcam.get("preview_port") or 8766)
    health = _capture_health(f"http://{host}:{health_port}/health")
    stream_uri = require_live_stream_uri(str(health.get("stream_uri") or ""))
    width = int(health["width"])
    height = int(health["height"])
    if width < 8 or height < 8:
        raise RuntimeError(f"Webcam frame size {width}x{height} is not usable.")

    camera_id = settings.source.camera_id
    database = DatabaseClient(**settings.database.connection_kwargs())
    if not database.check_connection():
        raise RuntimeError("PostgreSQL connection check failed")
    camera = load_camera(database, camera_id)
    session_id = uuid4().hex
    model_id = settings.yolo.model_id
    safe_model_id = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in model_id)
    writer_group = f"deepstream-{safe_model_id}-{session_id[:12]}"
    dashboard_group = str(webcam.get("dashboard_consumer_group") or "live-webcam-dashboard")
    if writer_group == dashboard_group:
        raise RuntimeError("The writer and dashboard Kafka groups must be different")

    topic = settings.kafka.topics[model_id]
    print(
        f"[LIVE] session={session_id} camera={camera_id} "
        f"config_version={camera['config_version']} stream={stream_uri} "
        f"frame={width}x{height} sample_fps=8 writer_group={writer_group} "
        f"dashboard_group={dashboard_group} topic={topic}",
        flush=True,
    )
    print(
        f"[LIVE] preview on port {preview_port}. "
        f"Dashboard: http://127.0.0.1:{int(webcam.get('dashboard_port') or 8080)}",
        flush=True,
    )

    writer_stats = settings.paths.root / "artifacts" / "live" / f"writer_{session_id}.json"
    os.environ["LIVE_WRITER_STATS"] = str(writer_stats)
    environment = os.environ.copy()
    environment["APP_CONFIG_PATH"] = str(config_path)
    environment["KAFKA_BOOTSTRAP_SERVERS"] = settings.kafka.bootstrap_servers
    environment["RESULTS_CONSUMER_GROUP_ID"] = writer_group
    environment["KAFKA_AUTO_OFFSET_RESET"] = "latest"
    processor = subprocess.Popen(
        [
            sys.executable, "-m", "src.results.run_results_processor",
            "--config", str(config_path),
            "--stats-path", str(writer_stats),
            "--stats-interval", "1",
        ],
        env=environment,
        cwd=str(settings.paths.root),
        start_new_session=True,
    )
    try:
        wait_for_consumer_group(
            settings.kafka.bootstrap_servers,
            writer_group,
            60.0,
            processor,
        )
        from src.pipeline.run_tensorrt_event_pipeline import main as run_producer

        run_producer(
            [
                "--live",
                "--source-uri", stream_uri,
                "--camera-id", camera_id,
                "--session-id", session_id,
                "--sample-fps", "8",
                "--fallback-source-fps", "30",
                "--batch-width", str(width),
                "--batch-height", str(height),
                "--preview-port", str(preview_port),
                "--topic", topic,
            ],
            event_root=camera["event_storage_root"],
            camera_config_version=int(camera["config_version"]),
        )
    finally:
        code = stop_results_processor(processor)
        print(f"[LIVE] results processor exit={code}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[LIVE] interrupted", flush=True)
