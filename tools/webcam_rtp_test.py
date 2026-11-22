"""Packetize one real OpenCV JPEG without opening the webcam."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - container has no OpenCV
    cv2 = None
    np = None

from tools.webcam_capture import packetize_jpeg, split_jpeg


@unittest.skipIf(cv2 is None, "OpenCV is only required on the Windows capture host")
class WebcamRtpTest(unittest.TestCase):
    def test_packetize_round_trip_headers(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        self.assertTrue(ok)
        payload = encoded.tobytes()
        width, height, rtp_type, tables, scan = split_jpeg(payload)
        self.assertEqual((width, height), (640, 480))
        self.assertEqual(rtp_type, 1)
        self.assertTrue(tables)
        self.assertTrue(scan)
        packets, sequence = packetize_jpeg(payload, sequence=0, timestamp=90000, ssrc=7)
        self.assertGreater(len(packets), 1)
        self.assertEqual(sequence, len(packets) & 0xFFFF)
        self.assertEqual(packets[0][1] & 0x7F, 26)
        self.assertEqual(packets[-1][1] & 0x80, 0x80)


if __name__ == "__main__":
    unittest.main()
