"""MCP stdio server exposing one tool: analyze_files.

Configuration is environment-only. FANOUT_ROOT is mandatory in MCP mode:
there is no interactive cwd to fall back on, so an unset root is reported
instead of guessed.

Run: python -m tools.fanout.mcp_server   (stdio transport; stdout is protocol)
"""

from __future__ import annotations

import asyncio
import os
import secrets
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from tools.fanout import core  # noqa: E402

mcp = FastMCP("fanout")

MISSING_ROOT = (
    "ERROR: FANOUT_ROOT is not set; refusing to guess a workspace root. "
    "Set it in the MCP server's env block."
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def prompt_prefix() -> str:
    """TEST-ONLY cache buster for G (FANOUT_NONCE=1).

    G cache rule: every trial's user message starts with a unique
    'Run ID: <nonce>' line, so Continue's conversation prefix misses cache
    for both arms. Fan-out prompts are built fresh by this server, so
    without a nonce they would keep hitting cache across trials while
    tool-off gets no such help - biasing the primary result toward the
    tool. With FANOUT_NONCE set, each call gets its own 'Run ID: <hex>'
    line and fan-out misses cache too (the conservative, cache-busted
    primary). Unset (normal use) -> no prefix, no cost.
    """
    if not os.environ.get("FANOUT_NONCE"):
        return ""
    return "Run ID: %s" % secrets.token_hex(8)


async def _analyze_files_async(paths: list[str], instruction: str) -> str:
    root = os.environ.get("FANOUT_ROOT")
    if not root:
        return MISSING_ROOT

    bundle = await core.fan_out(
        paths,
        instruction,
        root=root,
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
        prompt_prefix=prompt_prefix(),
    )
    if bundle["meta"].get("rejected"):
        return "ERROR: %s" % bundle["meta"]["error"]
    return core.render_output(bundle)


def analyze_files_impl(paths: list[str], instruction: str) -> str:
    """Synchronous entry point, for callers outside the MCP event loop."""
    return asyncio.run(_analyze_files_async(paths, instruction))


@mcp.tool(structured_output=False)
async def analyze_files(paths: list[str], instruction: str) -> str:
    """Analyse several files with one instruction, concurrently.

    paths are resolved against FANOUT_ROOT (workspace root); at most
    FANOUT_MAX_PATHS (default 16) files per call. Output is one labeled
    block per file plus a meta line with timings.
    """
    return await _analyze_files_async(paths, instruction)


if __name__ == "__main__":
    mcp.run(transport="stdio")
