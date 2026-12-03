from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import request_tracker as rt


class RequestTrackerPeakTests(unittest.TestCase):
    def setUp(self):
        rt.reset()

    def tearDown(self):
        rt.reset()

    def test_peak_total_active_reflects_concurrency(self):
        for _ in range(4):
            rt.start_request("10.0.0.1")
        snap = rt.snapshot()
        self.assertEqual(snap["total_active"], 4)
        self.assertEqual(snap["peak_total_active"], 4)

        for _ in range(4):
            rt.end_request("10.0.0.1")
        snap = rt.snapshot()
        self.assertEqual(snap["total_active"], 0)
        self.assertEqual(snap["peak_total_active"], 4)

    def test_peak_is_per_client(self):
        for _ in range(3):
            rt.start_request("a")
        for _ in range(5):
            rt.start_request("b")
        snap = rt.snapshot()
        ca = next(c for c in snap["clients"] if c["ip"] == "a")
        cb = next(c for c in snap["clients"] if c["ip"] == "b")
        self.assertEqual(ca["peak_active"], 3)
        self.assertEqual(cb["peak_active"], 5)
        self.assertEqual(snap["peak_total_active"], 8)

        for _ in range(5):
            rt.end_request("b")
        snap = rt.snapshot()
        cb = next(c for c in snap["clients"] if c["ip"] == "b")
        self.assertEqual(cb["active_requests"], 0)
        self.assertEqual(cb["peak_active"], 5)

    def test_peak_never_regresses_between_waves(self):
        for _ in range(6):
            rt.start_request("wave")
        for _ in range(6):
            rt.end_request("wave")
        for _ in range(2):
            rt.start_request("wave")
        snap = rt.snapshot()
        client = next(c for c in snap["clients"] if c["ip"] == "wave")
        self.assertEqual(snap["total_active"], 2)
        self.assertEqual(snap["peak_total_active"], 6)
        self.assertEqual(client["peak_active"], 6)

    def test_reset_clears_peaks(self):
        for _ in range(4):
            rt.start_request("10.0.0.9")
        self.assertEqual(rt.snapshot()["peak_total_active"], 4)
        rt.reset()
        snap = rt.snapshot()
        self.assertEqual(snap["peak_total_active"], 0)
        self.assertEqual(snap["total_active"], 0)
        self.assertEqual(snap["clients"], [])

    def test_peak_still_present_for_empty_snapshot(self):
        snap = rt.snapshot()
        self.assertIn("peak_total_active", snap)
        self.assertEqual(snap["peak_total_active"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
