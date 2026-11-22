"""Rules for the live webcam URI. File playback stays on the file entrypoint."""
from __future__ import annotations


def require_live_stream_uri(uri: str) -> str:
    """Accept only a live RTSP URI. A video file is never a substitute."""
    value = (uri or "").strip()
    lowered = value.casefold()
    if (
        not value
        or lowered.startswith("file:")
        or lowered.endswith(".mp4")
        or lowered.endswith(".mkv")
        or lowered.endswith(".avi")
        or "paris" in lowered
    ):
        raise ValueError(
            "Live webcam mode needs an rtsp:// stream from the Windows "
            "capture process. It does not open a video file."
        )
    if not lowered.startswith("rtsp://"):
        raise ValueError(
            f"Live source must be an rtsp:// URI, not {value!r}. "
            "Start tools/webcam_capture.py and use the stream_uri it prints."
        )
    return value
