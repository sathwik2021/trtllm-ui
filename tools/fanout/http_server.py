"""HTTP context-provider endpoint: Continue @fanout -> fan-out -> context.

Implements the server side of Continue's HttpContextProvider
(https://docs.continue.dev/customize/deep-dives/custom-providers#http):

  Continue POSTs {query, fullInput, options, workspacePath} and expects
  200 OK with a ContextItem or array of {name, description, content}.

Wire-up in config.yaml:

  context:
    - provider: http
      name: fanout
      params:
        url: "http://127.0.0.1:18974/"
        headers:
          - X-Fanout-Secret: "<token>"     # only if FANOUT_HTTP_SECRET set

Usage: type '@fanout README.md backend/main.py <question>'. Path-like tokens
in the query are resolved against FANOUT_ROOT (same allow/deny rules as the
CLI and MCP tool); fullInput becomes the shared instruction. The response
content is the fan-out's labelled summary blocks - model output, never raw
file text.

Security: binds loopback only; any request carrying an Origin header is
refused (a browser page cannot call it); optional shared-secret header; no
CORS headers; only metadata is logged.

    FANOUT_ROOT=D:\\Documents\\trtllm-ui python -m tools.fanout.http_server
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.fanout import core  # noqa: E402

DEFAULT_PORT = 18974
MAX_BODY = 256 * 1024
SECRET_HEADER = "X-Fanout-Secret"
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
RUN_ID_RE = re.compile(r"Run ID:\s*([A-Za-z0-9._-]+)")

SECRET = ""  # set from FANOUT_HTTP_SECRET at startup ("" = disabled)
LOG_LOCK = threading.Lock()


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _append_log(record: dict) -> None:
    """Metadata-only JSONL (G-C timing). Never content, never bodies."""
    target = os.environ.get("FANOUT_HTTP_LOG")
    if not target:
        return
    with LOG_LOCK:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_paths(query: str, root: Path, full_input: str = "") -> tuple[list[str], list[str]]:
    """Path-like tokens from @fanout mention -> (accepted, skipped notes).
    Continue sends empty query for chip invocations; paths are in fullInput.
    """
    # Use full_input if query is empty (Continue sends paths in fullInput for chips)
    source = query if query else (full_input or "")
    # Strip Run ID line if present
    lines = source.splitlines()
    if lines and lines[0].lstrip().startswith("Run ID:"):
        source = "\n".join(lines[1:])
    accepted: list[str] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for token in source.replace(",", " ").replace('"', " ").replace("'", " ").split():
        token = token.strip("()[]{}:;")
        if not token or token in seen:
            continue
        seen.add(token)
        resolved, error = core.resolve_path(token, root)
        if error:
            skipped.append("%s (%s)" % (token, error))
        elif not resolved.is_file():
            skipped.append("%s (not a file under root)" % token)
        else:
            accepted.append(token)
    return accepted, skipped


async def _fan_out_async(paths: list[str], instruction: str) -> dict:
    return await core.fan_out(
        paths,
        instruction,
        root=os.environ["FANOUT_ROOT"],
        base_url=os.environ.get("FANOUT_BASE_URL") or core.DEFAULT_BASE_URL,
        model=os.environ.get("FANOUT_MODEL") or core.DEFAULT_MODEL,
        max_tokens=_env_int("FANOUT_MAX_TOKENS", core.DEFAULT_MAX_TOKENS),
        max_concurrency=_env_int(
            "FANOUT_MAX_CONCURRENCY", core.DEFAULT_MAX_CONCURRENCY
        ),
        max_paths=_env_int("FANOUT_MAX_PATHS", core.DEFAULT_MAX_PATHS),
        per_file_token_cap=_env_int(
            "FANOUT_PER_FILE_TOKEN_CAP", core.DEFAULT_PER_FILE_TOKEN_CAP
        ),
    )


def handle_payload(payload: dict) -> tuple[int, list[dict]]:
    """Turn a Continue context-provider POST body into (status, items)."""
    # DEBUG: log raw payload for one-time capture
    import json as _json
    debug_log = os.environ.get("FANOUT_HTTP_DEBUG_RAW")
    if debug_log:
        try:
            with open(debug_log, "a", encoding="utf-8") as _fh:
                _fh.write(_json.dumps({
                    "query": payload.get("query") if isinstance(payload, dict) else None,
                    "fullInput": payload.get("fullInput") if isinstance(payload, dict) else None,
                    "options": payload.get("options") if isinstance(payload, dict) else None,
                    "has_workspacePath": "workspacePath" in payload if isinstance(payload, dict) else False,
                    "headers": {k: v for k, v in _Handler._last_headers.items()} if hasattr(_Handler, "_last_headers") else {},
                }, ensure_ascii=False) + "\n")
        except Exception:
            pass

    root_raw = os.environ.get("FANOUT_ROOT")
    if not root_raw:
        return 500, [{
            "name": "fanout",
            "description": "configuration error",
            "content": "ERROR: FANOUT_ROOT is not set on the fanout server.",
        }]
    root = Path(root_raw).expanduser().resolve()

    query = payload.get("query") if isinstance(payload, dict) else None
    full_input = payload.get("fullInput") if isinstance(payload, dict) else None
    query = query if isinstance(query, str) else ""
    full_input = full_input if isinstance(full_input, str) else ""

    paths, skipped = extract_paths(query, root, full_input)
    if not paths:
        content = (
            "@fanout did not find any usable file paths in: %r\n"
            "Type '@fanout <file> [<file> ...] <question>' with paths "
            "inside %s." % (query[:200] if query else full_input[:200], root)
        )
        if skipped:
            content += "\nSkipped: " + "; ".join(skipped[:10])
        return 200, [{"name": "fanout", "description": "no usable paths",
                      "content": content}]

    instruction = full_input.strip() or "Summarize each file in two sentences."
    bundle = asyncio.run(_fan_out_async(paths, instruction))
    meta = bundle["meta"]
    if meta.get("rejected"):
        return 200, [{
            "name": "fanout", "description": "rejected",
            "content": "ERROR: %s" % meta["error"],
        }]
    description = "%d file(s), %ss" % (
        meta.get("n_ok", 0) + meta.get("n_err", 0),
        meta.get("wall_s", "?"),
    )
    if skipped:
        description += ", %d path(s) skipped" % len(skipped)
    content = core.render_output(bundle)
    if skipped:
        content += "\n\nSkipped: " + "; ".join(skipped[:10])
    return 200, [{
        "name": "fanout",
        "description": description,
        "content": content,
    }]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FanoutHttpProvider/1.0"

    def log_message(self, fmt, *args):  # metadata only, never bodies
        print("[fanout-http] %s - %s" % (self.client_address[0], fmt % args),
              flush=True)

    def _reply(self, status: int, items: list[dict]) -> None:
        body = json.dumps(items if len(items) != 1 else items[0]).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        _Handler._last_headers = dict(self.headers)
        t_received = time.time()
        started = t_received
        # DNS-rebinding guard: only our own loopback addresses, with or
        # without the port Continue actually connected to.
        port = self.server.server_address[1]
        host_header = (self.headers.get("Host") or "").lower()
        allowed_hosts = {
            "127.0.0.1:%d" % port, "localhost:%d" % port,
            "127.0.0.1", "localhost", "[::1]:%d" % port, "[::1]",
        }
        if host_header not in allowed_hosts:
            print("[fanout-http] refused: Host %r" % host_header, flush=True)
            self._reply(403, [{"name": "fanout", "description": "forbidden",
                               "content": "ERROR: Host header refused."}])
            return
        length = min(int(self.headers.get("Content-Length") or 0), MAX_BODY)
        raw = self.rfile.read(length) if length > 0 else b""
        if self.headers.get("Origin"):
            print("[fanout-http] refused: Origin header present", flush=True)
            self._reply(403, [{"name": "fanout", "description": "forbidden",
                               "content": "ERROR: Origin header refused."}])
            return
        if SECRET and self.headers.get(SECRET_HEADER) != SECRET:
            print("[fanout-http] refused: bad/missing %s" % SECRET_HEADER,
                  flush=True)
            self._reply(403, [{"name": "fanout", "description": "forbidden",
                               "content": "ERROR: shared secret required."}])
            return
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._reply(400, [{"name": "fanout", "description": "bad request",
                               "content": "ERROR: body is not JSON."}])
            return

        # test-only slow injection (pre-trial smoke: does Continue wait?)
        delay = 0.0
        try:
            delay = float(os.environ.get("FANOUT_HTTP_DELAY_S") or 0.0)
        except ValueError:
            delay = 0.0
        if delay > 0:
            time.sleep(delay)

        try:
            status, items = handle_payload(payload)
        except Exception as exc:  # one bad request must not kill the server
            status = 500
            items = [{"name": "fanout", "description": "server error",
                      "content": "ERROR: %s: %s" % (type(exc).__name__, exc)}]

        full_input = payload.get("fullInput") if isinstance(payload, dict) else ""
        nonce_match = RUN_ID_RE.search(full_input or "")
        paths, _skipped = extract_paths(
            (payload.get("query") or "") if isinstance(payload, dict) else "",
            Path(os.environ.get("FANOUT_ROOT") or REPO),
            full_input if isinstance(full_input, str) else "")
        t_end = time.time()
        # Log BEFORE replying: the client must never observe the response
        # before the timing record exists (G-C duplicate/one-per-trial check).
        _append_log({
            "t_received": t_received,
            "t_end": t_end,
            "iso_received": datetime.datetime.fromtimestamp(
                t_received).isoformat(timespec="milliseconds"),
            "nonce": nonce_match.group(1) if nonce_match else None,
            "n_paths": len(paths),
            "status": status,
            "delay_s": delay,
            "duration_s": round(t_end - started, 3),
        })
        self._reply(status, items)
        print("[fanout-http] POST %s -> %d nonce=%s paths=%d %.2fs" % (
            self.path, status, nonce_match.group(1) if nonce_match else "-",
            len(paths), t_end - started), flush=True)

    def do_GET(self) -> None:
        self._reply(200, [{"name": "fanout",
                           "description": "health",
                           "content": "fanout http context provider; POST JSON "
                                      "{query, fullInput}."}])


def build_server(host: str, port: int) -> ThreadingHTTPServer:
    global SECRET
    SECRET = os.environ.get("FANOUT_HTTP_SECRET") or ""
    if host not in LOOPBACK:
        raise SystemExit("refusing to bind non-loopback host: %s" % host)
    if not os.environ.get("FANOUT_ROOT"):
        raise SystemExit("FANOUT_ROOT is required")
    server = ThreadingHTTPServer((host, port), _Handler)
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="fanout_http_server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    server = build_server(args.host, args.port)
    print("[fanout-http] listening on http://%s:%d (loopback only, Origin "
          "refused, secret %s)" % (args.host, args.port,
                                   "on" if SECRET else "off"), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
