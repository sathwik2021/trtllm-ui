import os
import threading

import uvicorn

from backend.main import app


def _start_proxy_listener() -> None:
    """Optional second listener exposing ONLY the proxy route (off by default)."""
    host = os.environ.get("TRTLLM_UI_PROXY_HOST")
    if not host:
        return
    from backend.proxy_app import app as proxy_app
    port = int(os.environ.get("TRTLLM_UI_PROXY_PORT", "8421"))
    server = uvicorn.Server(uvicorn.Config(proxy_app, host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, name="proxy-listener", daemon=True).start()
    print(f"[proxy] listening on {host}:{port} (route /proxy/<deployment_id>/... only)")


if __name__ == "__main__":
    _start_proxy_listener()
    uvicorn.run(app, host="127.0.0.1", port=8420)
