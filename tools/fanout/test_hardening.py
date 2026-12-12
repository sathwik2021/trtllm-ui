import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.fanout import cli, core


class TestDenyListExtended(unittest.TestCase):
    def test_new_secret_names_denied(self):
        root = Path(tempfile.mkdtemp()).resolve()
        for n in ["id_ed25519", "id_ecdsa", ".git-credentials", ".pgpass", "a.kdbx",
                  "k.ppk", ".bash_history", "kubeconfig", "s.jks", ".kube/config", ".docker/config.json"]:
            p = root / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
            self.assertIsNotNone(core.resolve_path(n, root)[1], n)

    def test_normal_files_still_allowed(self):
        root = Path(tempfile.mkdtemp()).resolve()
        (root / "main.py").write_text("x")
        self.assertIsNone(core.resolve_path("main.py", root)[1])


class TestBoundedRead(unittest.IsolatedAsyncioTestCase):
    async def _run_one(self, root, name, cap_tokens=10):
        import httpx
        calls = []

        async def handler(request):
            import json
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 5, "completion_tokens": 1}})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            res = await core._one(raw=name, instruction="i", root_resolved=root, client=client,
                                  semaphore=asyncio.Semaphore(1), base_url="http://x/v1", model="m",
                                  max_tokens=8, per_file_token_cap=cap_tokens)
        return res, calls

    async def test_huge_file_is_not_fully_read(self):
        root = Path(tempfile.mkdtemp()).resolve()
        big = root / "big.txt"
        with open(big, "wb") as fh:
            fh.seek(200 * 1024 * 1024 - 1)  # sparse 200 MB
            fh.write(b"x")
        real_open = open
        read_sizes = []

        class Spy:
            def __init__(self, f): self.f = f
            def __enter__(self): self.f.__enter__(); return self
            def __exit__(self, *a): return self.f.__exit__(*a)
            def read(self, n=-1):
                read_sizes.append(n); return self.f.read(n)
        with mock.patch("tools.fanout.core.open", lambda p, m="r", *a, **k: Spy(real_open(p, m, *a, **k)), create=True):
            res, _ = await self._run_one(root, "big.txt")
        self.assertEqual(res["status"], "truncated")
        self.assertTrue(read_sizes and all(0 < n < 10_000 for n in read_sizes), read_sizes)

    async def test_small_file_unchanged_and_multibyte_cut_ok(self):
        root = Path(tempfile.mkdtemp()).resolve()
        (root / "a.txt").write_text("hello", encoding="utf-8")
        res, _ = await self._run_one(root, "a.txt", cap_tokens=100)
        self.assertEqual(res["status"], "ok")
        (root / "m.txt").write_text("é" * 5000, encoding="utf-8")  # 2 bytes/char, will be cut
        res, _ = await self._run_one(root, "m.txt", cap_tokens=10)
        self.assertEqual(res["status"], "truncated")

    async def test_directory_and_bad_utf8_are_errors(self):
        root = Path(tempfile.mkdtemp()).resolve()
        (root / "d").mkdir()
        res, _ = await self._run_one(root, "d")
        self.assertEqual(res["status"], "error")
        (root / "bin.dat").write_bytes(b"\xff\xfe\x00bad")
        res, _ = await self._run_one(root, "bin.dat")
        self.assertEqual(res["status"], "error")


class TestOutDirContainment(unittest.IsolatedAsyncioTestCase):
    async def test_parent_traversal_output_refused(self):
        root = Path(tempfile.mkdtemp()).resolve()
        (root / "a.txt").write_text("A")
        out = Path(tempfile.mkdtemp()).resolve()
        args = mock.Mock(paths=[], base_url=None, model=None, nonce=None, per_file_nonce=False)
        res = await cli.run_batch([Path("../" + root.name + "/a.txt")], "i", root, out, False, args)
        self.assertTrue(res["meta"].get("rejected"), res)
        self.assertFalse((root / "a.txt.fanout.md").exists())


if __name__ == "__main__":
    unittest.main()
