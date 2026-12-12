"""Standalone proxy listener: ONLY /proxy/... , nothing else.

The control panel (backend.main) must stay on loopback because it has no
authentication and can start/stop containers. Docker NATs every LAN client to
the bridge gateway, so per-client counting needs a proxy that LAN devices can
reach. This app exposes just that route, in the same process as the panel so
request_tracker is shared. Enable with env vars (see run.py):

    TRTLLM_UI_PROXY_HOST=0.0.0.0   TRTLLM_UI_PROXY_PORT=8421

Clients then use http://<this-laptop>:8421/proxy/<deployment_id>/v1.
No authentication: anyone on the network can use your GPU through it.
"""
from __future__ import annotations

from fastapi import FastAPI, Request

from .proxy import forward

app = FastAPI(title="TRT-LLM proxy", docs_url=None, redoc_url=None, openapi_url=None)


@app.api_route("/proxy/{deployment_id}/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy_request(deployment_id: str, path: str, request: Request):
    return await forward(deployment_id, path, request)
