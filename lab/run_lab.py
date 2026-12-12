"""Standalone launcher for the lab (use this if you do not want to touch trtllm-ui yet).

    python run_lab.py --base-url http://127.0.0.1:8000 --container my-trtllm
    then open http://127.0.0.1:8430/lab
"""
from __future__ import annotations

import argparse
import logging

import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

import lab_backend
from lab_security import LocalOnlyMiddleware
from lab_backend import CFG, router

app = FastAPI(title="TRT-LLM Lab")
app.add_middleware(LocalOnlyMiddleware)
app.include_router(router)


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse("/lab")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8430)
    ap.add_argument("--base-url", help="trtllm-serve URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--container", help="docker container name (for log scan and CPU stats)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.base_url:
        CFG["base_url"] = CFG["upstream"] = args.base_url
    if args.container:
        CFG["container"] = args.container
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("trtlab").info("data dir: %s", lab_backend.DATA_DIR)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
