"""F0 tap: Continue -> this process -> the real engine, fully logged.

A forwarding proxy for the OpenAI-compatible endpoint. Every request is
relayed upstream (SSE streams included, chunk by chunk) and exactly one
JSONL record is appended per request, which answers the three F questions
in a single setup:

  * what Continue really sends -> method, path, headers, raw_body, json,
    plus the extracted fields model / stream / parallel_tool_calls /
    n_tools / n_messages and the "Run ID: <nonce>" trial marker
  * whether the real server accepts it -> resp.status, resp.headers,
    resp.error (502 means this tap could not reach the engine)
  * what the model produces -> resp.text, resp.tool_calls,
    resp.finish_reason, resp.usage, assembled from the relayed stream
  plus per-request timing: iso_start, t_start, t_end, duration_s

    python tools/fanout/capture_server.py --port 18973 --upstream http://127.0.0.1:8000

The output file (tests/results/continue_capture.jsonl) contains full
prompts and file contents: it is gitignored and deleted after replay.
Request logging is OFF unless --log is passed (shipped-gateway default:
no request bodies on disk unless asked). G reuses the same tap for its
timing (wall = first request t_start of a trial -> last request t_end of
that trial) and runs it with --log --strip-fields parallel_tool_calls.

Not a backend change: binds its own spare port and touches no backend file.
"""

from __future__ import annotations

import argparse
import datetime
import http.client
import json
import re
import socket
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "tests" / "results" / "continue_capture.jsonl"
DEFAULT_UPSTREAM = "http://127.0.0.1:8000"

# RFC 7230 hop-by-hop headers are never forwarded either way; framing is
# decided per hop (upstream length/chunked -> re-encoded for the client).
HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
})
RUN_ID_RE = re.compile(r"Run ID:\s*([A-Za-z0-9._-]+)")
MAX_CAPTURE = 4 * 1024 * 1024      # hard cap on logged body/response text
READ_CHUNK = 64 * 1024

_lock = threading.Lock()
OUT: Path = DEFAULT_OUT
UPSTREAM: tuple[str, int] = ("127.0.0.1", 8000)
UPSTREAM_TIMEOUT: float = 300.0
# Request logging is OFF by default in the shipped gateway (full bodies,
# including file contents, must not land on disk unless asked for). G and
# F evidence runs start the tap with --log.
LOG_ENABLED = True
# F finding (2026-10-10): Continue's Agent requests always carry
# parallel_tool_calls (False), which TRT-LLM rejects with 400
# extra_forbidden. With --strip-fields the listed keys are removed from the
# forwarded copy only; raw_body in the log keeps the original request.
STRIP_FIELDS: frozenset[str] = frozenset()


def _append(record: dict) -> None:
    if not LOG_ENABLED:
        return
    with _lock:
        with open(OUT, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_request_body(handler: BaseHTTPRequestHandler) -> bytes:
    if (handler.headers.get("Transfer-Encoding") or "").lower() == "chunked":
        parts = []
        while True:
            size_line = handler.rfile.readline()
            if not size_line:
                break
            try:
                size = int(size_line.split(b";")[0].strip() or b"0", 16)
            except ValueError:
                break
            if size == 0:
                while True:  # drain optional trailer section
                    line = handler.rfile.readline()
                    if not line or line in (b"\r\n", b"\n"):
                        break
                break
            remaining = size
            while remaining:
                data = handler.rfile.read(remaining)
                if not data:
                    break
                parts.append(data)
                remaining -= len(data)
            handler.rfile.read(2)  # CRLF after chunk data
        return b"".join(parts)
    length = int(handler.headers.get("Content-Length") or 0)
    return handler.rfile.read(length) if length > 0 else b""


def _extract_trial(parsed) -> str | None:
    """Find the G trial marker: a 'Run ID: <nonce>' line in any message."""
    if not isinstance(parsed, dict):
        return None
    for message in parsed.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            match = RUN_ID_RE.search(content)
            if match:
                return match.group(1)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    match = RUN_ID_RE.search(part["text"])
                    if match:
                        return match.group(1)
    return None


def _parse_sse(raw: str) -> dict:
    """Assemble streamed deltas into final text / tool_calls / usage."""
    texts: list[str] = []
    calls: dict = {}
    finish = None
    usage = None
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except ValueError:
            continue
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                texts.append(delta["content"])
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(
                    call.get("index", 0),
                    {"id": "", "name": "", "arguments": ""},
                )
                if call.get("id"):
                    slot["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    slot["name"] = function["name"]
                if function.get("arguments"):
                    slot["arguments"] += function["arguments"]
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    return {
        "text": "".join(texts),
        "tool_calls": [calls[index] for index in sorted(calls)],
        "finish_reason": finish,
        "usage": usage,
    }


def _parse_json_response(payload: bytes) -> dict:
    try:
        obj = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}
    if not isinstance(obj, dict):
        return {}
    choice = (obj.get("choices") or [{}])[0] or {}
    message = choice.get("message") or {}
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        calls.append({
            "id": call.get("id", ""),
            "name": function.get("name", ""),
            "arguments": function.get("arguments", ""),
        })
    return {
        "text": message.get("content") or "",
        "tool_calls": calls,
        "finish_reason": choice.get("finish_reason"),
        "usage": obj.get("usage"),
    }


def _now_iso(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(epoch).isoformat(timespec="milliseconds")


class _TapHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FanoutTap/2.0"

    def log_message(self, fmt, *args):  # route through our own logging
        print("[tap] %s" % (fmt % args), flush=True)

    def _send_problem(self, status: int, error: str) -> None:
        body = json.dumps({"error": error}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _handle(self, method: str) -> None:
        body = _read_request_body(self)
        t_start = time.time()

        parsed = None
        if body and len(body) <= MAX_CAPTURE:
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                parsed = None
        is_dict = isinstance(parsed, dict)
        record = {
            "iso_start": _now_iso(t_start),
            "t_start": t_start,
            "method": method,
            "path": self.path,
            "client": "%s:%s" % self.client_address[:2],
            "trial": _extract_trial(parsed),
            "headers": dict(self.headers.items()),
            "body_bytes": len(body),
            "raw_body": body[:MAX_CAPTURE].decode("utf-8", errors="replace"),
            "json": parsed,
            "fields": sorted(parsed.keys()) if is_dict else None,
            "model": parsed.get("model") if is_dict else None,
            "stream": parsed.get("stream") if is_dict else None,
            "parallel_tool_calls": (
                parsed.get("parallel_tool_calls") if is_dict else None
            ),
            "n_tools": len(parsed.get("tools") or []) if is_dict else None,
            "n_messages": len(parsed.get("messages") or []) if is_dict else None,
            "stripped": [],
            "resp": None,
        }

        forward_body = body
        if is_dict and STRIP_FIELDS:
            drop = sorted(k for k in parsed if k in STRIP_FIELDS)
            if drop:
                pruned = {k: v for k, v in parsed.items() if k not in STRIP_FIELDS}
                forward_body = json.dumps(pruned).encode("utf-8")
                record["stripped"] = drop

        conn = None
        try:
            conn = http.client.HTTPConnection(
                UPSTREAM[0], UPSTREAM[1], timeout=UPSTREAM_TIMEOUT
            )
            forward_headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in HOP_BY_HOP
                and key.lower() not in ("host", "content-length")
            }
            forward_headers["Host"] = "%s:%d" % UPSTREAM
            forward_headers["Connection"] = "close"
            if forward_body:
                forward_headers["Content-Length"] = str(len(forward_body))
            conn.request(method, self.path, body=forward_body or None,
                         headers=forward_headers)
            upstream = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            error = "%s: %s" % (type(exc).__name__, exc)
            t_end = time.time()
            record["t_end"] = t_end
            record["duration_s"] = round(t_end - t_start, 3)
            record["resp"] = {
                "status": 502, "headers": {}, "mode": "error",
                "bytes": 0, "error": error, "raw": "", "text": "",
                "tool_calls": [], "finish_reason": None, "usage": None,
            }
            _append(record)
            print("[tap] %s %s -> 502 %s" % (method, self.path, error),
                  flush=True)
            if conn is not None:
                conn.close()
            self._send_problem(502, "tap could not reach upstream: %s" % error)
            return

        status = upstream.status
        upstream_headers = upstream.getheaders()
        kept = [
            (key, value) for key, value in upstream_headers
            if key.lower() not in HOP_BY_HOP
            and key.lower() not in ("content-length", "transfer-encoding")
        ]
        length_header = upstream.getheader("Content-Length")
        upstream_chunked = (
            (upstream.getheader("Transfer-Encoding") or "").lower() == "chunked"
        )
        if upstream_chunked and self.request_version == "HTTP/1.1":
            mode = "stream"
        elif length_header is not None and not upstream_chunked:
            mode = "buffered"
        else:
            mode = "close"

        try:
            self.send_response(status)
            for key, value in kept:
                self.send_header(key, value)
            if mode == "buffered":
                self.send_header("Content-Length", length_header)
            elif mode == "stream":
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
        except (OSError, socket.timeout) as exc:
            record["resp"] = {
                "status": status, "headers": dict(upstream_headers),
                "mode": "header-error", "bytes": 0,
                "error": "%s: %s" % (type(exc).__name__, exc),
                "raw": "", "text": "", "tool_calls": [], "finish_reason": None,
                "usage": None,
            }
            _append(record)
            conn.close()
            return

        captured: list[bytes] = []
        captured_bytes = 0
        response_bytes = 0
        relay_error = ""
        read1 = getattr(upstream, "read1", upstream.read)
        try:
            while True:
                chunk = read1(READ_CHUNK)
                if not chunk:
                    break
                response_bytes += len(chunk)
                if captured_bytes < MAX_CAPTURE:
                    keep = chunk[: MAX_CAPTURE - captured_bytes]
                    captured.append(keep)
                    captured_bytes += len(keep)
                if mode == "stream":
                    self.wfile.write(("%X\r\n" % len(chunk)).encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                else:
                    self.wfile.write(chunk)
            if mode == "stream":
                self.wfile.write(b"0\r\n\r\n")
        except (OSError, socket.timeout) as exc:
            relay_error = "%s: %s" % (type(exc).__name__, exc)
            if mode == "stream":
                try:
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    pass
        finally:
            conn.close()

        if mode == "buffered":
            try:
                if length_header is not None and \
                        response_bytes != int(length_header):
                    relay_error = relay_error or "short body: %d/%s" % (
                        response_bytes, length_header)
                    self.close_connection = True
            except ValueError:
                pass

        raw_response = b"".join(captured)
        content_type = (upstream.getheader("Content-Type") or "").lower()
        if "text/event-stream" in content_type or mode == "stream":
            parsed_resp = _parse_sse(raw_response.decode("utf-8", errors="replace"))
        elif raw_response:
            parsed_resp = _parse_json_response(raw_response)
        else:
            parsed_resp = {}

        t_end = time.time()
        record["t_end"] = t_end
        record["duration_s"] = round(t_end - t_start, 3)
        record["resp"] = {
            "status": status,
            "headers": dict(upstream_headers),
            "mode": mode,
            "bytes": response_bytes,
            "error": relay_error,
            "raw": raw_response[:MAX_CAPTURE].decode("utf-8", errors="replace"),
            "text": parsed_resp.get("text", "")[:MAX_CAPTURE],
            "tool_calls": parsed_resp.get("tool_calls") or [],
            "finish_reason": parsed_resp.get("finish_reason"),
            "usage": parsed_resp.get("usage"),
        }
        _append(record)
        print(
            "[tap] %s %s -> %d mode=%s trial=%s %.3fs req=%dB resp=%dB%s%s"
            % (method, self.path, status, mode, record["trial"] or "-",
               record["duration_s"], len(body), response_bytes,
               (" error=" + relay_error) if relay_error else "",
               (" stripped=" + ",".join(record["stripped"]))
               if record["stripped"] else ""),
            flush=True,
        )

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_PUT(self):
        self._handle("PUT")

    def do_DELETE(self):
        self._handle("DELETE")

    def do_PATCH(self):
        self._handle("PATCH")

    def do_HEAD(self):
        self._handle("HEAD")

    def do_OPTIONS(self):
        self._handle("OPTIONS")


def build_server(
    host: str,
    port: int,
    out: str | Path,
    upstream: tuple[str, int],
    timeout: float = 300.0,
    strip_fields: frozenset[str] | set[str] = frozenset(),
    log: bool = True,
) -> ThreadingHTTPServer:
    """Configure module state and return a ready (not yet serving) server."""
    global OUT, UPSTREAM, UPSTREAM_TIMEOUT, STRIP_FIELDS, LOG_ENABLED
    OUT = Path(out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    UPSTREAM = upstream
    UPSTREAM_TIMEOUT = timeout
    STRIP_FIELDS = frozenset(strip_fields)
    LOG_ENABLED = log
    server = ThreadingHTTPServer((host, port), _TapHandler)
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="capture_server")
    parser.add_argument("--port", type=int, default=18973)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--upstream", default=DEFAULT_UPSTREAM,
        help="real engine base URL (default %s); http only" % DEFAULT_UPSTREAM,
    )
    parser.add_argument("--upstream-timeout", type=float, default=300.0,
                        help="socket inactivity timeout toward upstream, seconds")
    parser.add_argument(
        "--strip-fields", default="",
        help="comma-separated JSON body keys removed from the forwarded "
             "request only (logged raw_body keeps the original); e.g. "
             "parallel_tool_calls, which TRT-LLM rejects with 400 "
             "extra_forbidden",
    )
    parser.add_argument(
        "--log", action="store_true",
        help="append one JSONL record per request to --out (full bodies, "
             "including file contents). Off by default: the shipped gateway "
             "must not write request bodies to disk unless asked.",
    )
    args = parser.parse_args(argv)

    url = urllib.parse.urlparse(args.upstream)
    if url.scheme != "http":
        print("[tap] refusing non-http upstream: %s" % args.upstream,
              file=sys.stderr)
        return 2
    upstream = (url.hostname or "127.0.0.1", url.port or 80)
    strip_fields = frozenset(
        f.strip() for f in args.strip_fields.split(",") if f.strip()
    )

    server = build_server(args.host, args.port, args.out, upstream,
                          args.upstream_timeout, strip_fields,
                          log=args.log)
    print("[tap] listening on http://%s:%d -> upstream http://%s:%d"
          % (args.host, args.port, upstream[0], upstream[1]), flush=True)
    if strip_fields:
        print("[tap] stripping from forwarded bodies: %s"
              % ", ".join(sorted(strip_fields)), flush=True)
    if args.log:
        print("[tap] request logging to %s" % OUT, flush=True)
    else:
        print("[tap] request logging OFF (pass --log to record bodies)",
              flush=True)
    print("[tap] point Continue's model at http://%s:%d/v1 "
          "(capabilities: [tool_use])" % (args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
