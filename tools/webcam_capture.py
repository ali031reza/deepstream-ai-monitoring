"""Open the Windows webcam once and serve it as a local RTSP JPEG stream.

The DeepStream container has no /dev/video0. This process stays on the Windows
host, binds to 127.0.0.1, and is the only capture path. It never opens a video file.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def split_jpeg(data: bytes) -> tuple[int, int, int, list[bytes], bytes]:
    """Return width, height, RTP type, quantization tables, and the scan bytes."""
    if len(data) < 4 or data[0:2] != b"\xff\xd8":
        raise ValueError("Camera frame is not a JPEG")
    quant: list[bytes] = []
    width = height = None
    rtp_type = 1
    index = 2
    while index < len(data) - 1:
        if data[index] != 0xFF:
            raise ValueError("Invalid JPEG marker")
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            break
        marker = data[index]
        index += 1
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xD9:
            break
        if index + 2 > len(data):
            raise ValueError("Truncated JPEG marker")
        length = int.from_bytes(data[index:index + 2], "big")
        if length < 2 or index + length > len(data):
            raise ValueError("Truncated JPEG segment")
        body = data[index + 2:index + length]
        if marker == 0xDB:
            cursor = 0
            while cursor < len(body):
                precision = body[cursor] >> 4
                cursor += 1
                size = 64 if precision == 0 else 128
                quant.append(body[cursor:cursor + size])
                cursor += size
        elif marker == 0xC0 and len(body) >= 6:
            height = int.from_bytes(body[1:3], "big")
            width = int.from_bytes(body[3:5], "big")
            if len(body) >= 8:
                sampling = body[7]
                rtp_type = 1 if sampling == 0x22 else 0
        elif marker == 0xDA:
            scan = data[index + length:]
            if scan.endswith(b"\xff\xd9"):
                scan = scan[:-2]
            if width is None or height is None or not quant or not scan:
                raise ValueError("JPEG is missing the size, tables, or scan")
            return width, height, rtp_type, quant, scan
        index += length
    raise ValueError("JPEG scan was not found")


def packetize_jpeg(
    data: bytes,
    *,
    sequence: int,
    timestamp: int,
    ssrc: int,
    payload_size: int = 1400,
) -> tuple[list[bytes], int]:
    """RFC 2435 JPEG-over-RTP packets. Returns packets and the next sequence."""
    width, height, rtp_type, tables, scan = split_jpeg(data)
    if width % 8 or height % 8 or width > 2040 or height > 2040:
        raise ValueError(f"Webcam frame {width}x{height} cannot be sent as RTP JPEG")
    luma = tables[0][:64]
    chroma = tables[1][:64] if len(tables) > 1 else luma
    qheader = b"\x00\x00" + (128).to_bytes(2, "big") + luma + chroma
    packets: list[bytes] = []
    offset = 0
    while offset < len(scan):
        extra = qheader if offset == 0 else b""
        take = min(len(scan) - offset, payload_size - 8 - len(extra))
        if take <= 0:
            raise ValueError("RTP packet size is too small for a JPEG header")
        last = offset + take >= len(scan)
        jpeg_header = bytes((
            0,
            (offset >> 16) & 0xFF,
            (offset >> 8) & 0xFF,
            offset & 0xFF,
            rtp_type,
            128,
            width // 8,
            height // 8,
        ))
        payload = jpeg_header + extra + scan[offset:offset + take]
        header = struct.pack(
            "!BBHII",
            0x80,
            (0x80 if last else 0x00) | 26,
            sequence & 0xFFFF,
            timestamp & 0xFFFFFFFF,
            ssrc & 0xFFFFFFFF,
        )
        packets.append(header + payload)
        sequence = (sequence + 1) & 0xFFFF
        offset += take
    return packets, sequence


def _send_interleaved(sock: socket.socket, packet: bytes) -> None:
    sock.sendall(b"$" + bytes((0, (len(packet) >> 8) & 0xFF, len(packet) & 0xFF)) + packet)


def _fill(sock: socket.socket, pending: bytearray, needed: int) -> bool:
    while len(pending) < needed:
        chunk = sock.recv(4096)
        if not chunk:
            return False
        pending.extend(chunk)
    return True


def _read_request(sock: socket.socket, pending: bytearray):
    """Read one RTSP request. Interleaved RTP/RTCP packets are discarded."""
    while True:
        if not _fill(sock, pending, 1):
            return None
        if pending[0:1] == b"$":
            if not _fill(sock, pending, 4):
                return None
            length = int.from_bytes(pending[2:4], "big")
            if not _fill(sock, pending, 4 + length):
                return None
            del pending[:4 + length]
            continue
        if not _fill(sock, pending, 4):
            return None
        if b"\r\n\r\n" not in pending:
            chunk = sock.recv(4096)
            if not chunk:
                return None
            pending.extend(chunk)
            continue
        head, _, rest = bytes(pending).partition(b"\r\n\r\n")
        lines = head.decode("latin1", "replace").split("\r\n")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip().casefold()] = value.strip()
        length = int(headers.get("content-length") or 0)
        body = bytearray(rest)
        while len(body) < length:
            chunk = sock.recv(4096)
            if not chunk:
                return None
            body.extend(chunk)
        return lines[0], headers, bytearray(body[length:])


def _respond(sock: socket.socket, code: int, cseq: str, headers: list[tuple[str, str]], body: bytes = b"") -> None:
    reason = {
        200: "OK",
        404: "Not Found",
        454: "Session Not Found",
        461: "Unsupported Transport",
        501: "Not Implemented",
    }.get(code, "OK")
    lines = [f"RTSP/1.0 {code} {reason}", f"CSeq: {cseq}"]
    lines.extend(f"{key}: {value}" for key, value in headers)
    if body:
        lines.append(f"Content-Length: {len(body)}")
    sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body)


class LatestFrame:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.count = 0
        self.width = 0
        self.height = 0
        self.error = ""

    def store(self, payload: bytes, width: int, height: int) -> None:
        with self._lock:
            self.jpeg = payload
            self.count += 1
            self.width = width
            self.height = height

    def copy(self) -> tuple[bytes | None, int, int, int, str]:
        with self._lock:
            return self.jpeg, self.count, self.width, self.height, self.error


def _serve_client(connection: socket.socket, frames: LatestFrame, stop: threading.Event) -> None:
    pending = bytearray()
    session = f"{int(time.time()) & 0x7FFFFFFF}"
    playing = threading.Event()
    sender_error: list[BaseException] = []

    def send_media() -> None:
        sequence = 0
        ssrc = int.from_bytes(os.urandom(4), "big")
        origin = time.monotonic()
        last_count = -1
        try:
            while playing.is_set() and not stop.is_set():
                jpeg, count, _width, _height, error = frames.copy()
                if error:
                    return
                if jpeg is None or count == last_count:
                    time.sleep(0.005)
                    continue
                last_count = count
                timestamp = int((time.monotonic() - origin) * 90000)
                packets, sequence = packetize_jpeg(
                    jpeg, sequence=sequence, timestamp=timestamp, ssrc=ssrc
                )
                for packet in packets:
                    if not playing.is_set():
                        return
                    _send_interleaved(connection, packet)
        except Exception as exc:
            sender_error.append(exc)
            playing.clear()

    sender: threading.Thread | None = None
    try:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.settimeout(1.0)
        while not stop.is_set():
            try:
                request = _read_request(connection, pending)
            except socket.timeout:
                if sender_error:
                    break
                continue
            if request is None:
                break
            line, headers, pending = request
            parts = line.split(" ")
            method = parts[0].upper() if parts else ""
            target = parts[1] if len(parts) > 1 else ""
            cseq = headers.get("cseq", "0")
            print(f"[WEBCAM] RTSP {method}", flush=True)
            if method == "OPTIONS":
                _respond(connection, 200, cseq, [
                    ("Public", "OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN, GET_PARAMETER"),
                ])
            elif method == "DESCRIBE":
                base = target if target.endswith("/") else target + "/"
                sdp = (
                    "v=0\r\n"
                    "o=- 0 0 IN IP4 127.0.0.1\r\n"
                    "s=webcam\r\n"
                    "t=0 0\r\n"
                    "m=video 0 RTP/AVP 26\r\n"
                    "a=rtpmap:26 JPEG/90000\r\n"
                    "a=control:track1\r\n"
                    "a=recvonly\r\n"
                ).encode("ascii")
                _respond(connection, 200, cseq, [
                    ("Content-Type", "application/sdp"),
                    ("Content-Base", base),
                ], sdp)
            elif method == "SETUP":
                transport = headers.get("transport", "")
                if "tcp" not in transport.casefold() and "interleaved" not in transport.casefold():
                    _respond(connection, 461, cseq, [])
                    continue
                _respond(connection, 200, cseq, [
                    ("Session", session),
                    ("Transport", "RTP/AVP/TCP;unicast;interleaved=0-1"),
                ])
            elif method == "PLAY":
                if headers.get("session") not in (None, "", session):
                    _respond(connection, 454, cseq, [])
                    continue
                _respond(connection, 200, cseq, [
                    ("Session", session),
                    ("Range", "npt=0.000-"),
                    ("RTP-Info", "url=track1"),
                ])
                if sender is None:
                    playing.set()
                    sender = threading.Thread(target=send_media, name="webcam-rtp", daemon=True)
                    sender.start()
            elif method == "TEARDOWN":
                _respond(connection, 200, cseq, [("Session", session)])
                break
            elif method == "GET_PARAMETER":
                _respond(connection, 200, cseq, [("Session", session)])
            else:
                _respond(connection, 501, cseq, [])
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}".encode("ascii", "backslashreplace").decode("ascii")
        print(f"[WEBCAM] client closed: {detail}", flush=True)
    finally:
        playing.clear()
        if sender is not None:
            sender.join(timeout=2)
        try:
            connection.close()
        except OSError:
            pass


def _health_server(frames: LatestFrame, bind: str, port: int, stream_uri: str, device: str, stop: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/health":
                self.send_response(404)
                self.end_headers()
                return
            jpeg, count, width, height, error = frames.copy()
            body = json.dumps({
                "opened": error == "" and jpeg is not None,
                "device": device,
                "width": width,
                "height": height,
                "frames": count,
                "error": error,
                "stream_uri": stream_uri,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    try:
        server = ThreadingHTTPServer((bind, port), Handler)
    except OSError as exc:
        raise RuntimeError(
            f"Health port {bind}:{port} is already in use ({exc}). "
            "Another capture process may still hold the webcam. Stop it and start again."
        ) from exc

    def serve() -> None:
        server.serve_forever()

    thread = threading.Thread(target=serve, name="webcam-health", daemon=True)
    thread.start()

    def shutdown() -> None:
        server.shutdown()
        server.server_close()

    return shutdown


def _open_camera(device: str):
    cv2 = _cv2()
    if device.isdigit():
        capture = cv2.VideoCapture(int(device), cv2.CAP_DSHOW)
        label = f"device {device}"
    else:
        capture = cv2.VideoCapture(f"video={device}", cv2.CAP_DSHOW)
        label = f"device {device!r}"
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Webcam {label} did not open. It is missing, disconnected, or already in use. "
            "Close the other program that holds it, or pass --device with another index. "
            "This capture does not switch to a recorded video."
        )
    ok, frame = capture.read()
    if not ok or frame is None:
        capture.release()
        raise RuntimeError(
            f"Webcam {label} opened but returned no frame. "
            "Close any other program using the camera and start this capture again. "
            "This capture does not switch to a recorded video."
        )
    return capture, frame


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required on the Windows host to open the webcam. "
            "The DeepStream container has no /dev/video0, so the camera stays on Windows."
        ) from exc
    return cv2


def _capture_loop(capture, frames: LatestFrame, stop: threading.Event) -> None:
    cv2 = _cv2()
    seen = 0
    warned = False
    try:
        while not stop.is_set():
            ok, frame = capture.read()
            if not ok or frame is None:
                frames.error = (
                    "The webcam stopped producing frames. It may have been unplugged "
                    "or taken by another program. Restart this capture after the camera is free. "
                    "A recorded video is not used instead."
                )
                print(f"[WEBCAM] {frames.error}", flush=True)
                stop.set()
                return
            height, width = frame.shape[:2]
            height -= height % 8
            width -= width % 8
            if height < 8 or width < 8:
                frames.error = f"Webcam frame {width}x{height} is too small."
                stop.set()
                return
            cropped = frame[:height, :width]
            seen += 1
            if not warned and seen == 8 and float(cropped.mean()) < 2.0:
                warned = True
                print(
                    "[WEBCAM] the camera is open but the frames are black. "
                    "A privacy shutter, Windows camera permission, or security software "
                    "can block this program while the Windows Camera app still shows a picture. "
                    "Allow this Python program to use the camera. A recorded video is not used instead.",
                    flush=True,
                )
            encoded, payload = cv2.imencode(
                ".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )
            if not encoded:
                continue
            frames.store(payload.tobytes(), width, height)
    finally:
        capture.release()
        print("[WEBCAM] camera released", flush=True)


def list_devices(limit: int = 5) -> int:
    cv2 = _cv2()
    found = 0
    for index in range(limit):
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        opened = capture.isOpened()
        shape = None
        if opened:
            ok, frame = capture.read()
            if ok and frame is not None:
                shape = (int(frame.shape[1]), int(frame.shape[0]))
                found += 1
        capture.release()
        if opened and shape:
            print(f"{index}\topen\t{shape[0]}x{shape[1]}")
        else:
            print(f"{index}\tunavailable")
    if found == 0:
        print("No webcam returned a frame. Close any program using the camera and try again.")
        return 1
    return 0


def serve(args: argparse.Namespace) -> int:
    capture, _first = _open_camera(args.device)
    frames = LatestFrame()
    stop = threading.Event()
    stream_uri = f"rtsp://{args.advertise_host}:{args.rtsp_port}/webcam"
    shutdown_health = None
    listener = None
    try:
        shutdown_health = _health_server(
            frames, args.bind, args.health_port, stream_uri, args.device, stop
        )
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((args.bind, args.rtsp_port))
        except OSError as exc:
            raise RuntimeError(
                f"RTSP port {args.bind}:{args.rtsp_port} is already in use ({exc}). "
                "Another capture process may still hold the webcam. Stop it and start again."
            ) from exc
        listener.listen(1)
        listener.settimeout(0.5)
        worker = threading.Thread(
            target=_capture_loop, args=(capture, frames, stop), name="webcam-read", daemon=True
        )
        worker.start()
        print(f"[WEBCAM] device={args.device} health=http://{args.bind}:{args.health_port}/health", flush=True)
        print(f"[WEBCAM] stream_uri={stream_uri}", flush=True)
        print("[WEBCAM] Ctrl+C releases the camera", flush=True)
        while not stop.is_set():
            try:
                connection, _address = listener.accept()
            except socket.timeout:
                continue
            _serve_client(connection, frames, stop)
    finally:
        stop.set()
        if listener is not None:
            listener.close()
        if shutdown_health is not None:
            shutdown_health()
        # The read loop releases the device. Join briefly, then release if it is still held.
        time.sleep(0.2)
        capture.release()
    return 1 if frames.error else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the Windows webcam as a local RTSP stream")
    parser.add_argument("--device", default="0", help="DirectShow index or camera name")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--rtsp-port", type=int, default=8554)
    parser.add_argument("--health-port", type=int, default=8555)
    parser.add_argument("--advertise-host", default="host.docker.internal")
    parser.add_argument("--list", action="store_true", help="Print webcam indexes and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.list:
            return list_devices()
        return serve(args)
    except KeyboardInterrupt:
        print("[WEBCAM] stopped", flush=True)
        return 0
    except RuntimeError as exc:
        print(f"[WEBCAM] {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
