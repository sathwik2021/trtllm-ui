"""Tests for the second hardening pass (unsafe extra_flags, port release,
local_host, exact Mann-Whitney)."""
from __future__ import annotations

import sys
import unittest

sys.path.insert(0, "..")
from backend import deployment_manager as dm
from backend import build_sweep as bs


class UnsafeFlags(unittest.TestCase):
    def test_extra_flags_trust_remote_code_detected(self):
        self.assertEqual(dm._unsafe_extra_flags({"trust_remote_code": True}), ["trust_remote_code"])
        self.assertEqual(dm._unsafe_extra_flags({"--custom-module-dirs": "/x"}), ["--custom-module-dirs"])

    def test_false_or_empty_values_are_not_unsafe(self):
        self.assertEqual(dm._unsafe_extra_flags({"trust_remote_code": False, "custom_module_dirs": ""}), [])
        self.assertEqual(dm._unsafe_extra_flags({"max_beam_width": 1}), [])


class LocalHost(unittest.TestCase):
    def test_specific_ip_used(self):
        self.assertEqual(dm.local_host({"config": {"publish_host": "192.168.1.5"}}), "192.168.1.5")

    def test_wildcard_and_default_use_loopback(self):
        self.assertEqual(dm.local_host({"config": {"publish_host": "0.0.0.0"}}), "127.0.0.1")
        self.assertEqual(dm.local_host({"config": {}}), "127.0.0.1")
        self.assertEqual(dm.local_host(None), "127.0.0.1")


class PortRelease(unittest.TestCase):
    def setUp(self):
        self._saved = dict(dm._deployments)
        dm._deployments.clear()

    def tearDown(self):
        dm._deployments.clear()
        dm._deployments.update(self._saved)

    def test_stopped_deployment_frees_port(self):
        dm._deployments["a"] = {"port": 8000, "status": "stopped"}
        dm._deployments["b"] = {"port": 8001, "status": "running"}
        dm._deployments["c"] = {"port": 8002, "status": "starting"}
        self.assertEqual(dm._occupied_ports("zzz"), {"b": 8001, "c": 8002})

    def test_exclude_self(self):
        dm._deployments["b"] = {"port": 8001, "status": "running"}
        self.assertEqual(dm._occupied_ports("b"), {})


class ExactMannWhitney(unittest.TestCase):
    def test_min_possible_p(self):
        self.assertAlmostEqual(bs.min_possible_p(3, 3), 0.10)
        self.assertAlmostEqual(bs.min_possible_p(4, 4), 2 / 70)

    def test_perfect_separation_3v3_not_significant(self):
        p = bs.mannwhitney_p([1, 2, 3], [4, 5, 6])
        self.assertAlmostEqual(p, 0.10, places=9)

    def test_perfect_separation_4v4(self):
        self.assertAlmostEqual(bs.mannwhitney_p([1, 2, 3, 4], [5, 6, 7, 8]), 2 / 70, places=9)

    def test_identical_samples_p_one(self):
        self.assertAlmostEqual(bs.mannwhitney_p([1, 2, 3], [1, 2, 3]), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
