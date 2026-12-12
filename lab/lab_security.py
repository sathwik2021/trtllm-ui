"""Local-only guard for the lab (copy of backend/security.py; the lab stays independent of backend code).

Two attacks reach a loopback-only web app from a page in the user's browser:

* DNS rebinding: an attacker's hostname is re-pointed at 127.0.0.1, so the
  request arrives with a foreign Host header. Defence: Host allow-list.
* Cross-site request forgery: a page on another site fires a "simple" POST
  (e.g. text/plain body, or no body) with no CORS preflight. Defence: for
  state-changing methods, a request carrying an Origin header must be
  same-origin (Origin host == Host header).

Non-browser clients (curl, scripts, Continue) send no Origin header and pass.
Extra allowed hostnames (e.g. a LAN name you use for the panel) can be added
with TRTLLM_UI_ALLOWED_HOSTS="name1,name2".
"""
from __future__ import annotations

import os
from urllib.parse import urlsplit

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
LOOPBACK_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})


def _hostname(host_header: str) -> str:
    """Hostname without port, handling [::1]:8420."""
    h = host_header.strip().lower()
    if h.startswith("["):
        return h[1: h.find("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


class LocalOnlyMiddleware:
    def __init__(self, app, extra_hosts=None):
        self.app = app
        env = os.environ.get("TRTLLM_UI_ALLOWED_HOSTS", "")
        extra = set(extra_hosts or ()) | {x.strip().lower() for x in env.split(",") if x.strip()}
        self.allowed = set(LOOPBACK_NAMES) | extra

    async def _deny(self, scope, receive, send, why: str):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = ('{"detail":"%s"}' % why).encode()
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        host = headers.get(b"host", b"").decode("latin-1")
        if _hostname(host) not in self.allowed:
            return await self._deny(scope, receive, send, "host not allowed")
        origin = headers.get(b"origin")
        method = scope.get("method", "GET")
        if origin is not None and (scope["type"] == "websocket" or method not in SAFE_METHODS):
            o = origin.decode("latin-1")
            if o == "null" or urlsplit(o).netloc.lower() != host.strip().lower():
                return await self._deny(scope, receive, send, "cross-origin request refused")
        return await self.app(scope, receive, send)
