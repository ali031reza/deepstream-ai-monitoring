"""Latest annotated preview frame. A slow client never blocks inference."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any

from PIL import Image, ImageDraw
import numpy as np


class PreviewHub:
    """Holds one JPEG. offer() replaces it and returns immediately."""

    def __init__(
        self,
        *,
        camera_id: str,
        source_session_id: str,
        model_id: str,
        config_version: int,
        detection_threshold: float,
        event_threshold: float,
        detection_class: str,
        port: int,
    ) -> None:
        self.camera_id = camera_id
        self.source_session_id = source_session_id
        self.model_id = model_id
        self.config_version = config_version
        self.detection_threshold = detection_threshold
        self.event_threshold = event_threshold
        self.detection_class = detection_class
        self.port = port
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._frame_sequence: int | None = None
        self._offered = 0
        self._dropped = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._metrics = None

    def offer(
        self,
        rgb_array: np.ndarray,
        detections: list[dict[str, Any]],
        *,
        frame_sequence: int,
    ) -> None:
        """Encode and store the latest frame. Drop the update if a client holds the lock."""
        if not self._lock.acquire(blocking=False):
            self._dropped += 1
            return
        try:
            payload = render_preview_jpeg(
                rgb_array,
                detections,
                frame_sequence=frame_sequence,
                detection_threshold=self.detection_threshold,
                event_threshold=self.event_threshold,
                detection_class=self.detection_class,
            )
            self._jpeg = payload
            self._frame_sequence = frame_sequence
            self._offered += 1
        finally:
            self._lock.release()

    def snapshot(self) -> tuple[bytes | None, int | None]:
        with self._lock:
            return self._jpeg, self._frame_sequence

    def set_metrics(self, provider) -> None:
        """provider() returns the throughput table. A failure leaves the preview up."""
        self._metrics = provider

    def status(self) -> dict[str, Any]:
        _jpeg, sequence = self.snapshot()
        payload = {
            "camera_id": self.camera_id,
            "source_session_id": self.source_session_id,
            "model_id": self.model_id,
            "config_version": self.config_version,
            "frame_sequence": sequence,
            "detection_threshold": self.detection_threshold,
            "event_threshold": self.event_threshold,
            "detection_class": self.detection_class,
            "preview_ready": _jpeg is not None,
        }
        provider = self._metrics
        if provider is not None:
            try:
                payload["throughput"] = provider()
            except Exception:
                payload["throughput"] = None
        return payload

    def start(self) -> None:
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/status":
                    body = json.dumps(hub.status()).encode("utf-8")
                    self._send(200, "application/json", body)
                    return
                if path == "/preview.jpg":
                    payload, _sequence = hub.snapshot()
                    if payload is None:
                        self._send(204, "image/jpeg", b"")
                        return
                    self._send(200, "image/jpeg", payload)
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
            self._server = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        except OSError as exc:
            raise RuntimeError(
                f"Preview port {self.port} is already in use ({exc}). "
                "Stop the other live session or choose another --preview-port."
            ) from exc
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="live-preview",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        server = self._server
        if server is not None:
            server.shutdown()
            server.server_close()
            self._server = None


def render_preview_jpeg(
    rgb_array: np.ndarray,
    detections: list[dict[str, Any]],
    *,
    frame_sequence: int,
    detection_threshold: float,
    event_threshold: float,
    detection_class: str,
) -> bytes:
    """Draw person boxes for this frame. The JPEG is not written to disk."""
    image = Image.fromarray(np.ascontiguousarray(rgb_array), mode="RGB")
    draw = ImageDraw.Draw(image)
    wanted = detection_class.casefold()
    for item in detections:
        if str(item.get("class_name", "")).casefold() != wanted:
            continue
        confidence = float(item["confidence"])
        if confidence < detection_threshold:
            continue
        box = item.get("bbox_xyxy")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        event_box = confidence >= event_threshold
        color = (0, 220, 70) if event_box else (240, 170, 0)
        draw.rectangle(tuple(box), outline=color, width=max(2, round(min(image.size) / 360)))
        label = f"{detection_class} {confidence:.2f}"
        x1, y1, _x2, _y2 = box
        draw.text((x1 + 4, max(0, y1 - 14)), label, fill=color)
    draw.rectangle((0, 0, 220, 22), fill=(0, 0, 0))
    draw.text((6, 4), f"frame {frame_sequence}", fill=(255, 255, 255))
    from io import BytesIO

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()
