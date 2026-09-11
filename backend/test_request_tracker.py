from __future__ import annotations

import sys
import unittest

sys.path.insert(0, "..")
from backend import request_tracker as rt


class RequestTrackerTests(unittest.TestCase):
    def setUp(self):
        rt.reset()

    def tearDown(self):
        rt.reset()

    def test_single_request_lifecycle(self):
        rt.start_request("1.2.3.4")
        snap = rt.snapshot()
        self.assertEqual(snap["total_active"], 1)
        client = next(c for c in snap["clients"] if c["ip"] == "1.2.3.4")
        self.assertEqual(client["total_requests"], 1)
        self.assertEqual(client["active_requests"], 1)

        rt.end_request("1.2.3.4")
        snap = rt.snapshot()
        client = next(c for c in snap["clients"] if c["ip"] == "1.2.3.4")
        self.assertEqual(client["active_requests"], 0)
        self.assertEqual(client["total_requests"], 1)  # total is cumulative, never decrements

    def test_multiple_clients_tracked_independently(self):
        rt.start_request("1.1.1.1")
        rt.start_request("2.2.2.2")
        rt.start_request("2.2.2.2")
        snap = rt.snapshot()
        self.assertEqual(snap["total_active"], 3)
        c1 = next(c for c in snap["clients"] if c["ip"] == "1.1.1.1")
        c2 = next(c for c in snap["clients"] if c["ip"] == "2.2.2.2")
        self.assertEqual(c1["active_requests"], 1)
        self.assertEqual(c2["active_requests"], 2)
        self.assertEqual(c2["total_requests"], 2)

    def test_concurrent_requests_from_same_client_tracked(self):
        # This is the actual feature the user asked for: "how many the
        # model is running at the same time for each user"
        rt.start_request("5.5.5.5")
        rt.start_request("5.5.5.5")
        rt.start_request("5.5.5.5")
        snap = rt.snapshot()
        client = next(c for c in snap["clients"] if c["ip"] == "5.5.5.5")
        self.assertEqual(client["active_requests"], 3)
        self.assertEqual(client["total_requests"], 3)

        rt.end_request("5.5.5.5")
        snap = rt.snapshot()
        client = next(c for c in snap["clients"] if c["ip"] == "5.5.5.5")
        self.assertEqual(client["active_requests"], 2)
        self.assertEqual(client["total_requests"], 3)  # unaffected by end_request

    def test_end_request_never_goes_negative(self):
        # Defensive: a bug elsewhere calling end_request twice for one
        # request must not corrupt the counter into a negative value.
        rt.start_request("9.9.9.9")
        rt.end_request("9.9.9.9")
        rt.end_request("9.9.9.9")  # extra, mismatched call
        snap = rt.snapshot()
        client = next(c for c in snap["clients"] if c["ip"] == "9.9.9.9")
        self.assertEqual(client["active_requests"], 0)

    def test_end_request_for_unknown_client_does_not_raise(self):
        rt.end_request("never-started.example")  # should be a silent no-op

    def test_snapshot_sorted_most_recent_first(self):
        rt.start_request("old.client")
        import time
        time.sleep(0.01)
        rt.start_request("new.client")
        snap = rt.snapshot()
        ips_in_order = [c["ip"] for c in snap["clients"]]
        self.assertEqual(ips_in_order[0], "new.client")

    def test_empty_snapshot_has_zero_active_and_no_clients(self):
        snap = rt.snapshot()
        self.assertEqual(snap["total_active"], 0)
        self.assertEqual(snap["clients"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
