import unittest
import tempfile
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.security import LocalOnlyMiddleware
from backend import benchmark_manager


def make_app():
    app = FastAPI()
    app.add_middleware(LocalOnlyMiddleware)

    @app.get("/g")
    def g():
        return {"ok": 1}

    @app.post("/p")
    def p():
        return {"ok": 1}

    return app


class TestLocalOnlyMiddleware(unittest.TestCase):
    def setUp(self):
        self.c = TestClient(make_app(), base_url="http://127.0.0.1:8420")

    def test_plain_local_requests_pass(self):
        self.assertEqual(self.c.get("/g").status_code, 200)
        self.assertEqual(self.c.post("/p").status_code, 200)  # curl-style, no Origin

    def test_foreign_host_refused_dns_rebinding(self):
        self.assertEqual(self.c.get("/g", headers={"Host": "evil.example:8420"}).status_code, 403)

    def test_cross_origin_post_refused_even_text_plain(self):
        r = self.c.post("/p", content="{}", headers={"Origin": "http://evil.example", "Content-Type": "text/plain"})
        self.assertEqual(r.status_code, 403)

    def test_other_localhost_port_origin_refused(self):
        r = self.c.post("/p", headers={"Origin": "http://localhost:3000"})
        self.assertEqual(r.status_code, 403)

    def test_null_origin_refused(self):
        self.assertEqual(self.c.post("/p", headers={"Origin": "null"}).status_code, 403)

    def test_same_origin_post_passes(self):
        r = self.c.post("/p", headers={"Origin": "http://127.0.0.1:8420"})
        self.assertEqual(r.status_code, 200)

    def test_cross_origin_get_not_blocked_but_cannot_be_read_by_page(self):
        # GET is not state-changing; browsers hide the response without CORS.
        r = self.c.get("/g", headers={"Origin": "http://evil.example"})
        self.assertEqual(r.status_code, 200)

    def test_extra_allowed_host_env(self):
        with mock.patch.dict("os.environ", {"TRTLLM_UI_ALLOWED_HOSTS": "mybox.lan"}):
            c = TestClient(make_app(), base_url="http://mybox.lan:8420")
            self.assertEqual(c.get("/g").status_code, 200)


class TestBenchmarkIdValidation(unittest.TestCase):
    def test_traversal_ids_rejected_not_read(self):
        with tempfile.TemporaryDirectory() as d:
            settings = mock.Mock()
            with mock.patch.object(benchmark_manager, "_benchmarks_dir", return_value=Path(d)):
                outside = Path(d).parent / "secret.json"
                outside.write_text('{"x":1}')
                try:
                    for bad in ["..", "../secret", "..\\secret", "a/b", "C:\\x", "", ".hidden", "a" * 65]:
                        with self.assertRaises(KeyError, msg=bad):
                            benchmark_manager.get_result(settings, bad)
                        benchmark_manager.delete_result(settings, bad)  # must be a no-op
                    self.assertTrue(outside.exists())
                finally:
                    outside.unlink()

    def test_uuid_and_sweep_style_ids_still_work(self):
        with tempfile.TemporaryDirectory() as d:
            settings = mock.Mock()
            with mock.patch.object(benchmark_manager, "_benchmarks_dir", return_value=Path(d)):
                for good in ["3f2b8a1e-0c1d-4e5f-9a7b-1234567890ab", "sweep_base-r1"]:
                    (Path(d) / f"{good}.json").write_text('{"id":"%s"}' % good)
                    self.assertEqual(benchmark_manager.get_result(settings, good)["id"], good)


if __name__ == "__main__":
    unittest.main()
