from __future__ import annotations

"""New test 1 (from spec): four concurrent proxied requests must finish in
under 2s even when get_status sleeps 1s per call.

Before the patch, proxy_request() called deployment_manager.get_status()
synchronously inside `async def`, so four concurrent requests would have
been serialized at ~1s each (>=4s). After the patch the hot path uses
get_record_fast() (in-memory only) and get_status() only via
asyncio.to_thread() as a fallback.
"""

import asyncio
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import deployment_manager as dm  # noqa: E402
from backend import main as backend_main  # noqa: E402

DEPLOY_ID = "proxy-speed-test"
CONCURRENCY = 4
SLEEP_S = 1.0
BUDGET_S = 2.0

_sleep_calls: list[float] = []
_lock = threading.Lock()
# Records deliberately hidden from get_record_fast() so the fallback path
# can be exercised without touching the real in-memory table.
_shadow: dict[str, dict] = {}


class _Upstream(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        body = json.dumps({"ok": True, "echo": self.path}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST

    def log_message(self, *args):
        pass


def _slow_get_status(deployment_id: str) -> dict:
    t0 = time.perf_counter()
    time.sleep(SLEEP_S)
    with _lock:
        _sleep_calls.append((time.perf_counter() - t0) * 1000.0)
    with dm._lock:
        record = dm._deployments.get(deployment_id)
    if record is None:
        record = _shadow.get(deployment_id)
    if record is None:
        raise KeyError(deployment_id)
    return dict(record)


class ProxyNoBlockingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
        cls.upstream_port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

        cls._saved_get_status = dm.get_status
        dm.get_status = _slow_get_status

        with dm._lock:
            dm._deployments[DEPLOY_ID] = {
                "deployment_id": DEPLOY_ID,
                "container_name": "trtllm-ui-proxy-speed-test",
                "port": cls.upstream_port,
                "config": {},
                "status": "ready",
                "warnings": [],
                "command": [],
            }

    @classmethod
    def tearDownClass(cls):
        dm.get_status = cls._saved_get_status
        with dm._lock:
            dm._deployments.pop(DEPLOY_ID, None)
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        with _lock:
            _sleep_calls.clear()

    def _fire_concurrently(self, deployment_id: str) -> tuple[float, list[int]]:
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}

        async def go():
            transport = httpx.ASGITransport(app=backend_main.app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:8420", timeout=30.0
            ) as client:
                t0 = time.perf_counter()
                responses = await asyncio.gather(
                    *(
                        client.post(
                            f"/proxy/{deployment_id}/v1/chat/completions", json=payload
                        )
                        for _ in range(CONCURRENCY)
                    )
                )
                elapsed = time.perf_counter() - t0
                return elapsed, [r.status_code for r in responses]

        return asyncio.run(go())

    def test_four_concurrent_requests_finish_under_2s(self):
        elapsed, statuses = self._fire_concurrently(DEPLOY_ID)
        with _lock:
            sleeps = list(_sleep_calls)
        self.assertEqual(statuses, [200] * CONCURRENCY, f"statuses={statuses}")
        self.assertEqual(len(sleeps), 0, f"get_status called {len(sleeps)}x on hot path")
        self.assertLess(
            elapsed,
            BUDGET_S,
            f"{CONCURRENCY} concurrent proxied requests took {elapsed:.3f}s "
            f"(budget {BUDGET_S}s, get_status sleeps {SLEEP_S}s)",
        )

    def test_fallback_still_calls_get_status_when_record_missing(self):
        # Control: if the in-memory record is gone, the patched proxy must
        # fall back to get_status() (here the 1s-sleeping version), proving
        # the fast path is what makes the first test pass rather than an
        # accidental no-op.
        with dm._lock:
            saved = dm._deployments.pop(DEPLOY_ID)
        _shadow[DEPLOY_ID] = saved
        try:
            elapsed, statuses = self._fire_concurrently(DEPLOY_ID)
        finally:
            with dm._lock:
                dm._deployments[DEPLOY_ID] = saved
            _shadow.pop(DEPLOY_ID, None)
        with _lock:
            sleeps = list(_sleep_calls)
        self.assertEqual(statuses, [200] * CONCURRENCY, f"statuses={statuses}")
        self.assertEqual(len(sleeps), CONCURRENCY, f"sleep calls={len(sleeps)}")
        self.assertGreaterEqual(elapsed, SLEEP_S)


if __name__ == "__main__":
    unittest.main(verbosity=2)
