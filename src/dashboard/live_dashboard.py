"""Browser dashboard for the live webcam session.

This process is separate from inference and from the PostgreSQL writer.
Closing it does not stop the pipeline. Its Kafka group is not the writer group.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.request import urlopen

from configs.settings import load_settings
from src.dashboard.live_rows import matches_live_session, result_row
from src.proto.inference_result_pb2 import InferenceResult

ROW_LIMIT = 100
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Live webcam</title>
<style>
  body { margin: 0; font: 15px/1.4 sans-serif; background: #111; color: #eee; }
  header, #throughput { padding: 12px 16px; background: #1b1b1b; }
  h1 { margin: 0 0 6px; font-size: 20px; font-weight: 600; }
  p { margin: 4px 0; }
  #throughput { margin: 12px 12px 0; }
  #throughput table { max-width: 720px; }
  .end { font-weight: 600; }
  main { display: grid; grid-template-columns: minmax(280px, 42%) 1fr; gap: 12px; padding: 12px; }
  section { background: #1b1b1b; padding: 12px; min-width: 0; }
  h2 { margin: 0 0 8px; font-size: 16px; }
  img { width: 100%; background: #000; min-height: 180px; }
  .seq { font-size: 28px; font-weight: 600; margin: 8px 0; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 4px 6px; border-bottom: 1px solid #333; vertical-align: top; }
  th { position: sticky; top: 0; background: #1b1b1b; }
  .rows { max-height: 70vh; overflow: auto; }
  .event { color: #7dffa0; }
  .idle { color: #bbb; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>Live person detection</h1>
  <p id="session">Waiting for the live session.</p>
  <p>Green boxes are people at or above the event threshold (0.65). Those are the boxes stored for a qualifying event. Amber boxes are people at or above the detector threshold (0.35) and below 0.65. They appear on this preview only. Frames with nobody in them stay on screen. Match the frame sequence here with the same number in the Kafka table. The picture and the row can arrive at different times.</p>
</header>
<section id="throughput">
  <h2>Throughput</h2>
  <p>Now is the pace over the last few seconds. Session is the average since the first decoded frame. Preprocess through PostgreSQL divide work by time spent inside that stage. Decode, sampling, Kafka, and end to end divide by wall clock. End to end counts a sample when Kafka has acknowledged it.</p>
  <table>
    <thead>
      <tr><th>Section</th><th>Now</th><th>Session</th><th>Count</th></tr>
    </thead>
    <tbody id="rates"></tbody>
  </table>
</section>
<main>
  <section>
    <h2>Live detection</h2>
    <div class="seq" id="preview-seq">frame —</div>
    <img id="preview" alt="Latest sampled frame">
  </section>
  <section>
    <h2>Live Kafka results</h2>
    <div class="rows">
      <table>
        <thead>
          <tr>
            <th>Time</th><th>Frame</th><th>Camera</th><th>Config</th>
            <th>Model</th><th>Detections</th><th>Strongest</th><th>Event</th>
            <th>Bucket</th><th>Clean key</th><th>Boxed key</th>
          </tr>
        </thead>
        <tbody id="rows"></tbody>
      </table>
    </div>
  </section>
</main>
<script>
const img = document.getElementById("preview");
const previewSeq = document.getElementById("preview-seq");
const sessionLine = document.getElementById("session");
const body = document.getElementById("rows");
const rates = document.getElementById("rates");
function rateText(value, unit) {
  if (value == null) return "—";
  return Number(value).toFixed(2) + " " + unit + "/s";
}
function paintRates(throughput) {
  rates.replaceChildren();
  const sections = throughput && throughput.sections ? throughput.sections : [];
  if (!sections.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 4;
    td.textContent = "Waiting for the pipeline.";
    tr.appendChild(td);
    rates.appendChild(tr);
    return;
  }
  for (const row of sections) {
    const tr = document.createElement("tr");
    if (row.name === "End to end") tr.className = "end";
    for (const value of [
      row.name, rateText(row.now, row.unit), rateText(row.session, row.unit), row.count
    ]) {
      const td = document.createElement("td");
      td.textContent = value == null ? "" : String(value);
      tr.appendChild(td);
    }
    rates.appendChild(tr);
  }
}
function paint(row) {
  const tr = document.createElement("tr");
  const cells = [
    row.timestamp, row.frame_sequence, row.camera_id, row.config_version,
    row.model_id, row.detection_count,
    row.strongest_confidence == null ? "" : Number(row.strongest_confidence).toFixed(2),
    row.is_event ? "event" : "no event",
    row.event_bucket, row.clean_key, row.boxed_key
  ];
  for (const value of cells) {
    const td = document.createElement("td");
    td.textContent = value == null ? "" : String(value);
    tr.appendChild(td);
  }
  tr.className = row.is_event ? "event" : "idle";
  body.prepend(tr);
  while (body.children.length > 100) body.removeChild(body.lastChild);
}
async function refreshStatus() {
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    if (!response.ok) return;
    const status = await response.json();
    if (!status.source_session_id) {
      sessionLine.textContent = "Waiting for the live session.";
      return;
    }
    sessionLine.textContent = status.camera_id + "  session " + status.source_session_id
      + "  model " + status.model_id + "  config " + status.config_version;
    previewSeq.textContent = status.frame_sequence == null ? "frame —" : "frame " + status.frame_sequence;
    paintRates(status.throughput);
  } catch (err) {}
}
async function refreshPreview() {
  try {
    const response = await fetch("/api/preview.jpg", {cache: "no-store"});
    if (response.status !== 200) return;
    const blob = await response.blob();
    const next = URL.createObjectURL(blob);
    const previous = img.src;
    img.src = next;
    if (previous.startsWith("blob:")) URL.revokeObjectURL(previous);
  } catch (err) {}
}
const source = new EventSource("/api/results");
source.onmessage = (event) => {
  const row = JSON.parse(event.data);
  if (row.reset) { body.replaceChildren(); return; }
  paint(row);
};
setInterval(refreshStatus, 400);
setInterval(refreshPreview, 150);
refreshStatus();
refreshPreview();
</script>
</body>
</html>
"""


class ResultBoard:
    def __init__(self, limit: int = ROW_LIMIT) -> None:
        self._rows: deque[dict[str, Any]] = deque(maxlen=limit)
        self._condition = threading.Condition()
        self._version = 0
        self._next_id = 0

    def push(self, row: dict[str, Any]) -> None:
        with self._condition:
            self._next_id += 1
            stored = dict(row)
            stored["_id"] = self._next_id
            self._rows.append(stored)
            self._version += 1
            self._condition.notify_all()

    def clear(self) -> None:
        with self._condition:
            self._rows.clear()
            self._next_id += 1
            self._rows.append({"reset": True, "_id": self._next_id})
            self._version += 1
            self._condition.notify_all()

    def snapshot(self) -> list[dict[str, Any]]:
        with self._condition:
            return list(self._rows)

    def wait_for(self, version: int, timeout: float) -> int:
        with self._condition:
            if self._version == version:
                self._condition.wait(timeout=timeout)
            return self._version


class SessionWatch:
    def __init__(self, preview_url: str) -> None:
        self.preview_url = preview_url.rstrip("/")
        self.camera_id = ""
        self.source_session_id = ""
        self.model_id = ""
        self.config_version = 0
        self.frame_sequence: int | None = None
        self.detection_threshold = 0.35
        self.event_threshold = 0.65
        self.throughput: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._changed = False

    def refresh(self) -> None:
        try:
            with urlopen(self.preview_url + "/status", timeout=0.4) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return
        with self._lock:
            camera_id = str(payload.get("camera_id") or "")
            session_id = str(payload.get("source_session_id") or "")
            changed = session_id and session_id != self.source_session_id
            self.camera_id = camera_id
            self.source_session_id = session_id
            self.model_id = str(payload.get("model_id") or "")
            self.config_version = int(payload.get("config_version") or 0)
            sequence = payload.get("frame_sequence")
            self.frame_sequence = None if sequence is None else int(sequence)
            self.detection_threshold = float(payload.get("detection_threshold") or 0.35)
            self.event_threshold = float(payload.get("event_threshold") or 0.65)
            throughput = payload.get("throughput")
            self.throughput = throughput if isinstance(throughput, dict) else None
            if changed:
                self._changed = True
        try:
            with urlopen(self.preview_url + "/preview.jpg", timeout=0.4) as response:
                if response.status == 200:
                    body = response.read()
                    if body:
                        with self._lock:
                            self._jpeg = body
        except Exception:
            return

    def take_change(self) -> bool:
        with self._lock:
            changed = self._changed
            self._changed = False
            return changed

    def public_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "camera_id": self.camera_id,
                "source_session_id": self.source_session_id,
                "model_id": self.model_id,
                "config_version": self.config_version,
                "frame_sequence": self.frame_sequence,
                "detection_threshold": self.detection_threshold,
                "event_threshold": self.event_threshold,
                "throughput": self.throughput,
            }

    def jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg


def _fields_from_protobuf(result: InferenceResult) -> dict[str, Any]:
    detections = [
        {"confidence": float(item.confidence), "class_name": item.class_name}
        for item in result.detections
    ]
    return {
        "camera_id": result.camera_id,
        "source_session_id": result.source_session_id,
        "frame_sequence": int(result.frame_sequence),
        "camera_config_version": int(result.camera_config_version),
        "model_id": result.model_id,
        "processed_at_ms": int(result.processed_at_ms),
        "is_event": bool(result.is_event),
        "event_storage_root": result.event_storage_root,
        "storage_key": result.storage_key,
        "boxed_key": result.boxed_key,
        "detections": detections,
    }


def consume_results(
    *,
    bootstrap: str,
    topic: str,
    group_id: str,
    board: ResultBoard,
    watch: SessionWatch,
    stop: threading.Event,
) -> None:
    from confluent_kafka import Consumer

    consumer = Consumer({
        "bootstrap.servers": bootstrap,
        "group.id": group_id,
        "auto.offset.reset": "latest",
        "enable.auto.commit": True,
        "client.id": "live-webcam-dashboard",
    })
    consumer.subscribe([topic])
    try:
        while not stop.is_set():
            if watch.take_change():
                board.clear()
            message = consumer.poll(0.2)
            if message is None or message.error() or not message.value():
                continue
            result = InferenceResult()
            try:
                result.ParseFromString(message.value())
            except Exception:
                continue
            fields = _fields_from_protobuf(result)
            status = watch.public_status()
            if not matches_live_session(
                fields,
                camera_id=status["camera_id"],
                source_session_id=status["source_session_id"],
            ):
                continue
            board.push(result_row(fields))
    finally:
        consumer.close()


def serve(
    *,
    host: str,
    port: int,
    watch: SessionWatch,
    board: ResultBoard,
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = PAGE.encode("utf-8")
                self._send(200, "text/html; charset=utf-8", body)
                return
            if path == "/api/status":
                body = json.dumps(watch.public_status()).encode("utf-8")
                self._send(200, "application/json", body)
                return
            if path == "/api/preview.jpg":
                payload = watch.jpeg()
                if not payload:
                    self._send(204, "image/jpeg", b"")
                    return
                self._send(200, "image/jpeg", payload)
                return
            if path == "/api/results":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                version = 0
                last_id = 0
                try:
                    while True:
                        version = board.wait_for(version, 1.0)
                        for row in board.snapshot():
                            row_id = int(row.get("_id") or 0)
                            if row_id <= last_id:
                                continue
                            last_id = row_id
                            data = json.dumps(row).encode("utf-8")
                            self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    return
                return
            self._send(404, "text/plain", b"not found")

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body and code != 204:
                self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        raise RuntimeError(
            f"Dashboard port {port} is already in use ({exc}). "
            "Close the other dashboard process or choose another port."
        ) from exc
    print(f"Dashboard: http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


def _watch_loop(watch: SessionWatch, stop: threading.Event) -> None:
    while not stop.is_set():
        watch.refresh()
        time.sleep(0.15)


def main(argv: list[str] | None = None) -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Live webcam dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--preview-url",
        default=os.environ.get("LIVE_PREVIEW_URL", "http://host.docker.internal:8766"),
    )
    parser.add_argument(
        "--kafka-bootstrap-servers",
        default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", settings.kafka.bootstrap_servers),
    )
    parser.add_argument(
        "--topic",
        default=settings.kafka.topics[settings.yolo.model_id],
    )
    parser.add_argument("--consumer-group", default="live-webcam-dashboard")
    args = parser.parse_args(argv)
    writer_group = str(settings.kafka.options["results_consumer"]["group_id"])
    if args.consumer_group == writer_group:
        raise SystemExit(
            "The dashboard consumer group must stay separate from the "
            f"PostgreSQL writer group {writer_group}."
        )
    watch = SessionWatch(args.preview_url)
    board = ResultBoard()
    stop = threading.Event()
    threading.Thread(target=_watch_loop, args=(watch, stop), name="preview-watch", daemon=True).start()
    threading.Thread(
        target=consume_results,
        kwargs={
            "bootstrap": args.kafka_bootstrap_servers,
            "topic": args.topic,
            "group_id": args.consumer_group,
            "board": board,
            "watch": watch,
            "stop": stop,
        },
        name="dashboard-kafka",
        daemon=True,
    ).start()
    print(
        f"Kafka group {args.consumer_group} on {args.topic}; "
        f"writer group remains {writer_group}",
        flush=True,
    )
    serve(host=args.host, port=args.port, watch=watch, board=board)


if __name__ == "__main__":
    main()
