"""Streaming reverse proxy into a deployment, shared by the control panel
(loopback) and the optional standalone proxy app (see proxy_app.py).

Kept in one module so request_tracker (process-global) sees every request
regardless of which listener it arrived on.
"""
from __future__ import annotations

import asyncio

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from . import deployment_manager, request_tracker

# Hop-by-hop headers must not be forwarded (RFC 7230 6.1); host/content-length
# are recomputed by httpx.
_DROP_REQUEST_HEADERS = frozenset({
    "host", "content-length", "connection", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade",
    "accept-encoding",
})


async def forward(deployment_id: str, path: str, request: Request):
    """Reverse proxy into a running deployment, existing SPECIFICALLY to
    give this app real per-client visibility that it otherwise cannot
    have. Confirmed directly from this project's own container logs:
    every external client -- including a genuinely different device on
    the LAN -- shows up as the same NAT'd bridge-gateway IP
    ("172.17.0.1") when connecting straight to the container's published
    port. That's a Docker networking property, not a logging gap; no
    amount of parsing container logs fixes it.

    Routing through THIS endpoint instead means requests hit our own
    process first, where request.client.host is the real, distinguishable
    source IP -- which request_tracker.py then counts.

    REAL TRADEOFF, stated plainly: this only works if the client is
    actually configured to point here (e.g. Continue's apiBase set to
    http://<this-host>:8421/proxy/<deployment_id>/v1 (standalone listener, see proxy_app.py) instead of directly
    at the container's own port) -- it's not automatic for existing
    connections.
    """
    record = deployment_manager.get_record_fast(deployment_id)
    if record is None or not record.get("port"):
        try:
            record = await asyncio.to_thread(deployment_manager.get_status, deployment_id)
        except KeyError:
            raise HTTPException(404, f"deployment not found: {deployment_id}")

    port = record.get("port")
    if not port:
        raise HTTPException(503, f"deployment '{deployment_id}' has no known port")

    upstream_url = f"http://{deployment_manager.local_host(record)}:{port}/{path}"
    client_ip = request.client.host if request.client else "unknown"
    body = await request.body()
    forward_headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROP_REQUEST_HEADERS}
    # Ask upstream for an uncompressed body: the response is streamed raw and
    # Content-Encoding is stripped below, so a compressed reply would reach
    # the client as undecodable bytes.
    forward_headers["accept-encoding"] = "identity"

    request_tracker.start_request(client_ip)
    client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))
    released = False

    def _release_count() -> None:
        # idempotent: the count must drop exactly once per request, whichever
        # path (error, cancel, generator finally, response background task) runs first
        nonlocal released
        if not released:
            released = True
            request_tracker.end_request(client_ip)

    try:
        upstream_req = client.build_request(
            request.method, upstream_url, content=body, headers=forward_headers, params=request.query_params,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
    except BaseException as exc:  # includes asyncio.CancelledError (client went away mid-send)
        _release_count()
        try:
            await asyncio.shield(client.aclose())
        except BaseException:
            pass
        if isinstance(exc, httpx.ConnectError):
            raise HTTPException(502, f"could not reach deployment on port {port}: {exc}")
        if isinstance(exc, Exception):
            raise HTTPException(502, f"proxy error: {exc}")
        raise

    async def _close_upstream() -> None:
        try:
            await upstream_resp.aclose()
        finally:
            try:
                await client.aclose()
            finally:
                _release_count()

    async def stream_and_cleanup():
        try:
            async for chunk in upstream_resp.aiter_raw():
                yield chunk
        finally:
            await _close_upstream()

    response_headers = {
        k: v for k, v in upstream_resp.headers.items()
        if k.lower() not in ("content-encoding", "content-length", "transfer-encoding", "connection")
    }
    # background= is a second release path for a response that is torn down
    # before its body generator ever starts; _release_count is idempotent.
    return StreamingResponse(stream_and_cleanup(), status_code=upstream_resp.status_code,
                             headers=response_headers, background=BackgroundTask(_close_upstream))
