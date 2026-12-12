"""CLI: python -m tools.fanout <paths...> --instruction "..."

Exit codes: 0 all good, 1 at least one file failed, 2 call rejected.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

from . import core

FANOUT_OUTPUT_MARKER = "<!-- fanout-output -->"
OUTPUT_SUFFIX = ".fanout.md"


def default_out_dir() -> Path:
    """Return a fresh scratch directory outside any workspace tree."""
    return Path(tempfile.gettempdir()) / f"fanout_batch_{uuid.uuid4().hex[:8]}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.fanout",
        description="Run one instruction across many files concurrently.",
    )
    # mutually exclusive: either paths or glob
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("paths", nargs="*", help="files to analyse (root-relative ok)")
    group.add_argument("--glob", "-g", help="glob pattern to match files (root-relative)")
    parser.add_argument("--instruction", "-i", required=True, help="the shared prompt")
    parser.add_argument("--root", default=None, help="workspace root (default: cwd)")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="output directory for batch mode (default: scratch folder outside source tree)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing output files in batch mode")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--via-proxy", default=None, metavar="ID", help="route through the UI proxy")
    parser.add_argument("--port", type=int, default=8000, help="direct engine port")
    parser.add_argument("--model", default=None, help="model name")
    parser.add_argument(
        "--max-concurrency", type=int, default=core.DEFAULT_MAX_CONCURRENCY
    )
    parser.add_argument("--max-paths", type=int, default=core.DEFAULT_MAX_PATHS)
    parser.add_argument("--max-tokens", type=int, default=core.DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--nonce",
        default=None,
        help="bench-only: prepend 'Run ID: <nonce>' to every prompt so no "
             "prefix matches an earlier request (cache buster)",
    )
    parser.add_argument(
        "--per-file-nonce",
        action="store_true",
        help="append -<idx> to Run ID nonce for each file in a batch",
    )
    parser.add_argument(
        "--per-file-token-cap",
        type=int,
        default=core.DEFAULT_PER_FILE_TOKEN_CAP,
        help="prompt bodies longer than this many tokens are truncated",
    )
    parser.add_argument(
        "--max-inflight-tokens",
        type=int,
        default=None,
        help="admission control: cap total in-flight prompt tokens "
             "(default %d, env FANOUT_MAX_INFLIGHT_TOKENS)" % core.DEFAULT_MAX_INFLIGHT_TOKENS,
    )
    parser.add_argument(
        "--no-keepalive",
        action="store_true",
        help="never reuse a pooled connection (diagnoses stale keep-alive drops)",
    )
    parser.add_argument(
        "--retries", type=int, default=2,
        help="retries on connection-level failure, backoff 0.5s then 2s "
             "(0 = count every drop)",
    )
    return parser


def resolve_base_url(args: argparse.Namespace) -> str:
    if args.base_url:
        return args.base_url
    if args.via_proxy:
        return "http://127.0.0.1:8420/proxy/%s/v1" % args.via_proxy
    env_url = os.environ.get("FANOUT_BASE_URL")
    if env_url:
        return env_url
    return "http://127.0.0.1:%d/v1" % args.port


def resolve_model(args: argparse.Namespace) -> str:
    return args.model or os.environ.get("FANOUT_MODEL") or core.DEFAULT_MODEL


def expand_glob(
    root: Path, glob_pattern: str, exclude_dir: Path | None = None
) -> list[Path]:
    """Expand a glob pattern to matching file paths, relative to root.

    Skips files carrying the tool's own output suffix (`.fanout.md`),
    `manifest.json`, and any path recorded as an `output_file` in
    `exclude_dir/manifest.json` so a glob matching an output directory
    never feeds generated outputs back as inputs while still allowing
    an output directory that shares an input folder.
    """
    root_resolved = root.resolve()
    manifest_outputs = (
        _manifest_output_paths(exclude_dir.resolve() / "manifest.json")
        if exclude_dir is not None
        else set()
    )
    matched = [p for p in root_resolved.rglob(glob_pattern) if p.is_file()]
    out: list[Path] = []
    for p in matched:
        rp = p.resolve()
        if rp in manifest_outputs:
            continue
        if p.name.endswith(OUTPUT_SUFFIX) or p.name == "manifest.json":
            continue
        out.append(p.relative_to(root_resolved))
    return sorted(out)


def _manifest_output_paths(manifest_path: Path) -> set[Path]:
    """Return resolved output_file paths recorded in a previous manifest.json."""
    if not manifest_path.is_file():
        return set()
    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    if not isinstance(entries, list):
        return set()
    paths: set[Path] = set()
    for entry in entries:
        if isinstance(entry, dict) and entry.get("output_file"):
            try:
                paths.add(Path(entry["output_file"]).resolve())
            except Exception:
                pass
    return paths


def _is_fanout_owned(out_file: Path, manifest_outputs: set[Path]) -> bool:
    """True only if out_file carries our marker header or came from a prior manifest."""
    if out_file.resolve() in manifest_outputs:
        return True
    try:
        head = out_file.read_text(encoding="utf-8", errors="replace")[:256]
    except Exception:
        return False
    return head.startswith(FANOUT_OUTPUT_MARKER)


def validate_batch_paths(paths: list[Path], root: Path) -> list[str]:
    """Validate paths against root and deny-list. Returns list of errors."""
    errors = []
    root_resolved = Path(root).resolve()
    for path in paths:
        resolved, error = core.resolve_path(str(path), root_resolved)
        if error:
            errors.append("%s: %s" % (path, error))
    return errors


async def run_batch(
    paths: list[Path],
    instruction: str,
    root: Path,
    out_dir: Path | None,
    force: bool,
    args: argparse.Namespace,
) -> dict:
    """Run batch processing across `paths` and write per-file results to out_dir."""
    root_resolved = root.resolve()
    out_dir_resolved = (out_dir if out_dir is not None else default_out_dir()).resolve()

    if out_dir_resolved == root_resolved:
        msg = "--out-dir must not equal workspace root"
        print("ERROR: %s" % msg, file=sys.stderr)
        return {"results": [], "meta": {"rejected": True, "error": msg}}

    target_paths = [str(p) for p in (paths or getattr(args, "paths", []))]
    input_resolved: set[Path] = set()
    for rel in target_paths:
        resolved, err = core.resolve_path(rel, root_resolved)
        if resolved is not None:
            input_resolved.add(resolved)

    manifest_path = out_dir_resolved / "manifest.json"
    manifest_outputs = _manifest_output_paths(manifest_path)

    planned_outputs: list[tuple[str, Path]] = []
    for path_rel in target_paths:
        out_file = (out_dir_resolved / (str(path_rel) + OUTPUT_SUFFIX)).resolve()
        if out_dir_resolved not in out_file.parents:
            msg = "refusing output outside --out-dir: %s" % out_file
            print("ERROR: %s" % msg, file=sys.stderr)
            return {"results": [], "meta": {"rejected": True, "error": msg}}
        if out_file in input_resolved:
            msg = "refusing to overwrite input file: %s" % out_file
            print("ERROR: %s" % msg, file=sys.stderr)
            return {"results": [], "meta": {"rejected": True, "error": msg}}
        if out_file.exists() and force and not _is_fanout_owned(out_file, manifest_outputs):
            msg = (
                "refusing --force overwrite of non-fanout file: %s "
                "(missing marker header and not in manifest)" % out_file
            )
            print("ERROR: %s" % msg, file=sys.stderr)
            return {"results": [], "meta": {"rejected": True, "error": msg}}
        planned_outputs.append((path_rel, out_file))

    out_dir_resolved.mkdir(parents=True, exist_ok=True)

    base_url = resolve_base_url(args)
    model = resolve_model(args)
    nonce = getattr(args, "nonce", None) or str(uuid.uuid4())[:8]
    per_file_nonce = bool(getattr(args, "per_file_nonce", False))

    bundle = await core.fan_out(
        target_paths,
        instruction,
        root=str(root_resolved),
        base_url=base_url,
        model=model,
        max_tokens=args.max_tokens,
        max_concurrency=args.max_concurrency,
        max_paths=len(target_paths),
        per_file_token_cap=args.per_file_token_cap,
        prompt_prefix="Run ID: %s\n" % nonce,
        per_file_nonce=per_file_nonce,
        max_inflight_tokens=args.max_inflight_tokens,
        no_keepalive=args.no_keepalive,
        retries=args.retries,
    )

    meta = bundle["meta"]
    results = bundle["results"]
    manifest = []

    for i, (path_rel, out_file) in enumerate(planned_outputs):
        out_file.parent.mkdir(parents=True, exist_ok=True)

        if out_file.exists() and not force:
            manifest.append({
                "path": str(path_rel),
                "status": "skipped",
                "error": "output exists (use --force to overwrite)",
                "latency_s": 0,
                "finish_reason": "",
                "completion_tokens": 0,
                "output_file": str(out_file),
            })
            continue

        result = results[i] if i < len(results) else {}
        if meta.get("rejected") or meta.get("engine_dead"):
            output_text = "%s\nERROR: %s" % (FANOUT_OUTPUT_MARKER, meta["error"])
        elif result.get("status") == "error":
            output_text = "%s\nERROR: %s" % (
                FANOUT_OUTPUT_MARKER,
                result.get("error", "unknown error"),
            )
        else:
            output_text = "\n".join(
                [FANOUT_OUTPUT_MARKER, core.header_for(result), result.get("text", "")]
            )

        out_file.write_text(output_text, encoding="utf-8")

        manifest.append({
            "path": str(path_rel),
            "status": result.get("status", "error"),
            "latency_s": result.get("latency_s", 0),
            "t_start": result.get("t_start"),
            "t_end": result.get("t_end"),
            "finish_reason": result.get("finish_reason", ""),
            "completion_tokens": result.get("completion_tokens", 0),
            "prompt_tokens": result.get("prompt_tokens"),
            "est_tokens": result.get("est_tokens"),
            "gate_weight": result.get("gate_weight"),
            "output_file": str(out_file),
        })

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    meta_path = out_dir_resolved / "meta.json"
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ok_count = sum(1 for m in manifest if m["status"] in ("ok", "truncated"))
    err_count = sum(1 for m in manifest if m["status"] == "error")
    skipped = sum(1 for m in manifest if m["status"] == "skipped")

    print("Batch complete: %d ok, %d errors, %d skipped" % (ok_count, err_count, skipped))
    print("Manifest: %s" % manifest_path)

    return bundle  # Return the full bundle for benchmarking


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    root = args.root or os.getcwd()

    # If glob mode, expand and run batch
    if args.glob:
        root_path = Path(root).resolve()
        out_dir_path = (
            Path(args.out_dir).resolve() if args.out_dir else default_out_dir()
        )
        if out_dir_path == root_path:
            print("ERROR: --out-dir must not equal workspace root", file=sys.stderr)
            return 2
        paths = expand_glob(root_path, args.glob, exclude_dir=out_dir_path)
        if not paths:
            print("ERROR: no files matched by glob", file=sys.stderr)
            return 2

        # Validate paths
        errors = validate_batch_paths(paths, root_path)
        if errors:
            for e in errors:
                print("ERROR: %s" % e, file=sys.stderr)
            return 2

        # Run batch
        bundle = asyncio.run(run_batch(
            paths=paths,
            instruction=args.instruction,
            root=root_path,
            out_dir=out_dir_path,
            force=args.force,
            args=args,
        ))
        meta = bundle["meta"]
        if meta.get("rejected"):
            return 2
        if meta.get("engine_dead") or meta.get("n_err", 0) > 0:
            return 1
        return 0

    # Original single/multi file mode
    if not args.paths:
        print("ERROR: no paths given", file=sys.stderr)
        return 2

    root = args.root or os.getcwd()

    bundle = asyncio.run(
        core.fan_out(
            args.paths,
            args.instruction,
            root=root,
            base_url=args.base_url,
            model=resolve_model(args),
            max_tokens=args.max_tokens,
            max_concurrency=args.max_concurrency,
            max_paths=args.max_paths,
            per_file_token_cap=args.per_file_token_cap,
            prompt_prefix="Run ID: %s" % args.nonce if args.nonce else "",
            max_inflight_tokens=args.max_inflight_tokens,
            no_keepalive=args.no_keepalive,
            retries=args.retries,
        )
    )

    meta = bundle["meta"]
    if meta.get("rejected"):
        print("ERROR: %s" % meta["error"], file=sys.stderr)
        return 2
    if meta.get("engine_dead"):
        print("ERROR: %s" % meta["error"], file=sys.stderr)
        return 1

    print(core.render_output(bundle))
    return 1 if meta.get("n_err", 0) > 0 else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())