"""TRT-LLM Lab backend: measurement router for trtllm-ui.

Mount it in your FastAPI app with two lines:

    from lab_backend import router as lab_router
    app.include_router(lab_router)          # UI at /lab, API at /api/lab/*

Design principles
  * Every request the lab makes is traced end-to-end and streamed to the UI as
    events (full body, timings, token arrival times, raw output). Nothing is
    summarised before you can see it.
  * One test runs at a time (a GPU benchmark must not overlap another one).
  * Results carry effect size + CI + p together, and a validity flag. A run with
    more than 10% failed requests is marked INVALID rather than silently reported.
  * Missing data is None, never 0.0.
"""
from __future__ import annotations

import asyncio
import codecs
import functools
import hashlib
import json
import logging
import math
import os
import platform
import queue
import random
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

import lab_stats as S

log = logging.getLogger("trtlab")

SCHEMA_VERSION = "trtlab.1.0"
HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("TRTLAB_DATA", str(HERE / "lab_data")))
(DATA_DIR / "runs").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "capture").mkdir(parents=True, exist_ok=True)

MAX_FAILURE_RATE = 0.10
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class LabError(Exception):
    """Domain error raised for bad parameters or unusable server responses."""


# --------------------------------------------------------------------------- utils
def clean_json(o: Any) -> Any:
    """Make an object strictly JSON-safe (NaN/inf -> None)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean_json(v) for v in o]
    return o


def dumps(o: Any) -> str:
    return json.dumps(clean_json(o), ensure_ascii=False, allow_nan=False)


def atomic_json_write(path: Path, obj: Any) -> None:
    """tmp -> flush -> fsync -> replace, plus a .sha256 sidecar."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(clean_json(obj), ensure_ascii=False, allow_nan=False, indent=1))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")


def norm_base(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    return u[:-3] if u.endswith("/v1") else u


CFG: dict[str, Any] = {
    "base_url": "http://127.0.0.1:8000", "model": "", "container": "",
    "upstream": "http://127.0.0.1:8000", "label": "", "notes": "",
    "extra_body": "{}", "api_key": "", "request_timeout": 300, "poll_engine": False,
}
_cfg_path = DATA_DIR / "config.json"
if _cfg_path.exists():
    try:
        CFG.update(json.loads(_cfg_path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        log.warning("could not read %s", _cfg_path)


def public_cfg() -> dict:
    return {k: v for k, v in CFG.items() if k != "api_key"} | {"api_key_set": bool(CFG.get("api_key"))}


def auth_headers() -> dict:
    h = {"Accept-Encoding": "identity", "Content-Type": "application/json"}
    if CFG.get("api_key"):
        h["Authorization"] = f"Bearer {CFG['api_key']}"
    return h


def parse_extra_body() -> dict:
    raw = (CFG.get("extra_body") or "").strip() or "{}"
    try:
        v = json.loads(raw)
    except ValueError as e:
        raise LabError(f"Setup > extra request body is not valid JSON: {e}")
    if not isinstance(v, dict):
        raise LabError("Setup > extra request body must be a JSON object")
    return v


# --------------------------------------------------------------------------- event bus
class BackgroundWriter:
    """All appends to disk happen on one background thread, so a slow disk (antivirus scan, a sync client
    holding the file) can never block the asyncio event loop that is timing your requests."""

    def __init__(self) -> None:
        self.q: "queue.SimpleQueue[Optional[tuple]]" = queue.SimpleQueue()
        self.handles: dict[str, Any] = {}
        threading.Thread(target=self._run, daemon=True, name="lab-writer").start()

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                return
            kind, path, data = item
            try:
                if kind == "append":
                    fh = self.handles.get(path)
                    if fh is None:
                        fh = self.handles[path] = open(path, "a", encoding="utf-8")
                    fh.write(data)
                    fh.flush()
                elif kind == "close":
                    fh = self.handles.pop(path, None)
                    if fh:
                        fh.close()
            except OSError:
                log.exception("background write failed: %s", path)

    def append(self, path: Any, text: str) -> None:
        self.q.put(("append", str(path), text))

    def close(self, path: Any) -> None:
        self.q.put(("close", str(path), None))


WRITER = BackgroundWriter()


class Bus:
    """Append-only event log: replayable (SSE backlog), live (queues), persisted (JSONL)."""

    def __init__(self, path: Optional[Path] = None):
        self.events: list[dict] = []
        self.subs: set[asyncio.Queue] = set()
        self._path = path

    def emit(self, type_: str, **data: Any) -> dict:
        ev = {"i": len(self.events), "t": round(time.time(), 3), "type": type_}
        ev.update(clean_json(data))
        self.events.append(ev)
        if self._path:
            WRITER.append(self._path, json.dumps(ev, ensure_ascii=False, allow_nan=False) + "\n")
        for q in list(self.subs):
            q.put_nowait(ev)
        return ev

    def close(self) -> None:
        if self._path:
            WRITER.close(self._path)
            self._path = None


def sse_fmt(ev: dict) -> str:
    return f"id: {ev.get('i', 0)}\ndata: {json.dumps(ev, ensure_ascii=False, allow_nan=False)}\n\n"


async def sse_stream(bus: Bus, since: int = 0):
    q: asyncio.Queue = asyncio.Queue()
    backlog = bus.events[since:]
    bus.subs.add(q)  # no await between snapshot and subscribe -> no lost events
    try:
        for ev in backlog:
            yield sse_fmt(ev)
            if ev["type"] == "run.end":
                return
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), 15)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue
            yield sse_fmt(ev)
            if ev["type"] == "run.end":
                return
    finally:
        bus.subs.discard(q)


# --------------------------------------------------------------------------- telemetry hub
THROTTLE_BITS = {
    0x1: "gpu_idle", 0x2: "app_clocks_setting", 0x4: "SW_power_cap", 0x8: "HW_slowdown",
    0x10: "sync_boost", 0x20: "SW_thermal", 0x40: "HW_thermal", 0x80: "HW_power_brake",
    0x100: "display_clock_setting",
}


def decode_throttle(hexstr: Optional[str]) -> list[str]:
    try:
        val = int(str(hexstr), 16)
    except (TypeError, ValueError):
        return []
    return [name for bit, name in THROTTLE_BITS.items() if val & bit and name != "gpu_idle"]


def _f(x: str) -> Optional[float]:
    x = x.strip()
    if not x or x.startswith("[") or x.upper() in ("N/A", "NAN"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def flatten_numeric(obj: Any, prefix: str = "", out: Optional[dict] = None, depth: int = 0) -> dict:
    out = {} if out is None else out
    if depth > 5 or len(out) > 400:
        return out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out[prefix or "value"] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            flatten_numeric(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    return out


PROM_LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|[+-]?Inf)\s*$")


def parse_prometheus(text: str) -> dict:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE.match(line.strip())
        if not m:
            continue
        try:
            val = float(m.group(3))
        except ValueError:
            continue
        if math.isfinite(val):
            labels = m.group(2) or ""
            keep = re.findall(r'(?:finished_reason|engine_type|type|le)="([^"]*)"', labels)
            key = m.group(1) + ("{" + ",".join(keep) + "}" if keep else "")
            out[key] = val
        if len(out) > 400:
            break
    return out


class Hub:
    """Shared samplers (GPU, engine stats, host CPU, container CPU).

    Runs only while somebody is listening (UI telemetry strip or an active run).
    Events look like {"kind": "gpu"|"engine"|"cpu"|"docker", "v": {...}}.
    """

    def __init__(self) -> None:
        self.subs: set[asyncio.Queue] = set()
        self.taps: set[Callable[[dict], None]] = set()
        self.latest: dict[str, dict] = {}
        self._tasks: list[asyncio.Task] = []
        self.engine_path: Optional[str] = None

    def consumers(self) -> int:
        return len(self.subs) + len(self.taps)

    def ensure(self) -> None:
        """Make sure EVERY sampler is running. Samplers exit independently (when
        consumers drop to 0, or nvidia-smi dies); restarting only when all are
        dead left e.g. the GPU sampler dead forever while cpu/docker kept going."""
        loop = asyncio.get_running_loop()
        makers = (self._gpu, self._engine, self._cpu, self._docker)
        if len(self._tasks) != len(makers):
            self._tasks = [None] * len(makers)  # type: ignore[list-item]
        for i, make in enumerate(makers):
            t = self._tasks[i]
            if t is None or t.done():
                self._tasks[i] = loop.create_task(self._guard(make()))

    async def _guard(self, coro) -> None:
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("telemetry loop crashed")

    def publish(self, kind: str, v: dict) -> None:
        ev = {"kind": kind, "v": clean_json(v), "wall": round(time.time(), 3)}
        self.latest[kind] = ev
        for q in list(self.subs):
            if q.qsize() < 400:
                q.put_nowait(ev)
        for tap in list(self.taps):
            try:
                tap(ev)
            except Exception:
                log.exception("telemetry tap failed")

    async def _idle_wait(self, secs: float) -> bool:
        await asyncio.sleep(secs)
        return self.consumers() > 0

    # -- GPU: one persistent nvidia-smi process, read in a thread (works on any event-loop policy)
    async def _gpu(self) -> None:
        base = ["index", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "temperature.gpu",
                "power.draw", "power.limit", "clocks.sm", "clocks.max.sm", "clocks.mem"]
        variants = [base + ["clocks_throttle_reasons.active"], base + ["clocks_event_reasons.active"], base]
        loop = asyncio.get_running_loop()
        for fields in variants:
            q: asyncio.Queue = asyncio.Queue()
            holder: list[subprocess.Popen] = []
            cmd = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-lms", "500"]

            def worker() -> None:
                try:
                    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                         bufsize=1, creationflags=NO_WINDOW)
                except Exception as e:  # nvidia-smi missing
                    loop.call_soon_threadsafe(q.put_nowait, ("err", str(e)))
                    return
                holder.append(p)
                try:
                    for line in p.stdout:  # type: ignore[union-attr]
                        loop.call_soon_threadsafe(q.put_nowait, ("line", line.rstrip("\n")))
                except (ValueError, RuntimeError):
                    pass
                loop.call_soon_threadsafe(q.put_nowait, ("end", p.poll()))

            threading.Thread(target=worker, daemon=True).start()
            got_data = False
            try:
                while self.consumers() > 0:
                    try:
                        kind, payload = await asyncio.wait_for(q.get(), 5)
                    except asyncio.TimeoutError:
                        continue
                    if kind == "err":
                        self.publish("gpu", {"error": f"nvidia-smi not runnable: {payload}"})
                        return
                    if kind == "end":
                        break
                    parts = [p.strip() for p in payload.split(",")]
                    if len(parts) != len(fields) or not parts[0].isdigit():
                        break  # error text or unsupported field -> try next variant
                    if parts[0] != "0":
                        continue
                    got_data = True
                    v = {f: (parts[i] if f.endswith(".active") else _f(parts[i])) for i, f in enumerate(fields) if f != "index"}
                    thr = v.pop("clocks_throttle_reasons.active", None) or v.pop("clocks_event_reasons.active", None)
                    v["throttle_hex"] = thr
                    v["throttle"] = decode_throttle(thr)
                    self.publish("gpu", v)
            finally:
                for p in holder:
                    try:
                        p.terminate()
                    except OSError:
                        pass
            if got_data or self.consumers() == 0:
                return

    async def _engine(self) -> None:
        candidates = ["/metrics", "/prometheus/metrics"]
        async with httpx.AsyncClient(timeout=15) as cli:  # /metrics can take seconds when idle
            last_discovery = 0.0
            while self.consumers() > 0:
                if not CFG.get("poll_engine", False):
                    self.publish("engine", {"available": False, "note": "engine polling is switched off in Setup"})
                    if not await self._idle_wait(2.0):
                        return
                    continue
                base = norm_base(CFG["base_url"])
                paths = [self.engine_path] if self.engine_path else candidates
                found = False
                for path in paths:
                    try:
                        r = await cli.get(base + path, headers=auth_headers())
                    except httpx.HTTPError as e:
                        self.publish("engine", {"available": False, "note": f"{type(e).__name__} {e} - the engine stats endpoint answered too slowly or not at all"})
                        break
                    if r.status_code != 200:
                        continue
                    found = True
                    self.engine_path = path
                    txt = r.text
                    try:
                        data = json.loads(txt)
                        items = data if isinstance(data, list) else [data]
                        last = items[-1] if items else {}
                        flat = flatten_numeric(last)
                        for k in ("numActiveRequests", "numQueuedRequests"):
                            vals = [it.get(k) for it in items if isinstance(it, dict) and isinstance(it.get(k), (int, float))]
                            if vals:
                                flat["peak_" + k] = max(vals)
                        self.publish("engine", {"available": True, "fmt": "json", "iters_drained": len(items), "m": flat, "note": None if items else "endpoint answers with an empty list: no engine iterations since the last poll (idle)"})
                    except ValueError:
                        self.publish("engine", {"available": True, "fmt": "prometheus", "m": parse_prometheus(txt)})
                    break
                if not found and time.time() - last_discovery > 20:
                    last_discovery = time.time()
                    self.engine_path = None
                    self.publish("engine", {"available": False, "note": "no /metrics endpoint answered 200 "
                                            "(enable enable_iter_perf_stats in the server config, then relaunch)"})
                if not await self._idle_wait(0.5 if self.taps else 1.0):
                    return

    async def _cpu(self) -> None:
        try:
            import psutil  # type: ignore
        except ImportError:
            self.publish("cpu", {"error": "psutil not installed (pip install psutil) - host CPU unavailable"})
            return
        psutil.cpu_percent(percpu=True)
        while await self._idle_wait(1.0):
            per = psutil.cpu_percent(percpu=True)
            self.publish("cpu", {"max_core": max(per) if per else None, "mean": sum(per) / len(per) if per else None,
                                 "cores": len(per)})

    async def _docker(self) -> None:
        backoff, last_name = 2.0, None
        while self.consumers() > 0:
            name = (CFG.get("container") or "").strip()
            if name != last_name:
                backoff, last_name = 2.0, name  # config changed: try again promptly
            if name:
                t0 = time.perf_counter()
                try:
                    cp = await asyncio.to_thread(
                        subprocess.run, ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}|{{.MemUsage}}", name],
                        capture_output=True, encoding="utf-8", errors="replace", timeout=15, creationflags=NO_WINDOW)
                    slow = time.perf_counter() - t0
                    if cp.returncode == 0 and "|" in (cp.stdout or ""):
                        cpu, mem = cp.stdout.strip().split("|", 1)
                        self.publish("docker", {"cpu_pct": _f(cpu.replace("%", "")), "mem": mem, "call_ms": round(slow * 1000)})
                        backoff = 2.0
                    else:
                        err = ((cp.stderr or "") or (cp.stdout or "")).strip()[:200]
                        self.publish("docker", {"error": err, "call_ms": round(slow * 1000),
                                                "note": f"backing off to every {min(backoff * 2, 30):.0f}s after this failure" if backoff < 30 else None})
                        backoff = min(backoff * 2, 30)  # a wrong/unreachable container must not be polled every 2s
                except (OSError, subprocess.SubprocessError) as e:
                    self.publish("docker", {"error": f"{type(e).__name__}: {e}", "call_ms": round((time.perf_counter() - t0) * 1000)})
                    backoff = min(backoff * 2, 30)
            if not await self._idle_wait(backoff):
                return


hub = Hub()


# --------------------------------------------------------------------------- SSE stream accumulator
class StreamAcc:
    """Accumulates an OpenAI-style SSE stream and records when content arrived."""

    def __init__(self) -> None:
        self.text: list[str] = []
        self.reasoning: list[str] = []
        self.tool: dict[int, dict] = {}
        self.usage: Optional[dict] = None
        self.finish: Optional[str] = None
        self.chunk_t: list[float] = []
        self.events = 0
        self.bad_lines = 0
        self.done = False

    def feed(self, line: str, now: float) -> None:
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if payload == "[DONE]":
            self.done = True
            return
        try:
            obj = json.loads(payload)
        except ValueError:
            self.bad_lines += 1
            return
        if not isinstance(obj, dict):
            self.bad_lines += 1
            return
        self.events += 1
        if isinstance(obj.get("usage"), dict):
            self.usage = _clean_usage(obj["usage"])
        choices = obj.get("choices")
        for ch in (choices if isinstance(choices, list) else []):
            if not isinstance(ch, dict):
                continue
            d = ch.get("delta")
            d = d if isinstance(d, dict) else {}
            got = False
            c = d.get("content") if d else ch.get("text")
            if c:
                self.text.append(c)
                got = True
            rc = d.get("reasoning_content") or d.get("reasoning")
            if rc:
                self.reasoning.append(rc)
                got = True
            for tc in (d.get("tool_calls") if isinstance(d.get("tool_calls"), list) else []):
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index")
                idx = idx if isinstance(idx, int) and not isinstance(idx, bool) else 0
                slot = self.tool.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                slot["name"] += fn.get("name") if isinstance(fn.get("name"), str) else ""
                slot["arguments"] += fn.get("arguments") if isinstance(fn.get("arguments"), str) else ""
                got = True
            if got:
                self.chunk_t.append(now)
            if ch.get("finish_reason"):
                self.finish = ch["finish_reason"]

    def tool_calls(self) -> list[dict]:
        return [self.tool[k] for k in sorted(self.tool)]


def _num(x: Any) -> Optional[float]:
    """A finite real number, else None. Upstream JSON is untrusted: a string or
    null where a count is expected must not crash a run or reach the UI as markup."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return x if math.isfinite(x) else None


def _clean_usage(u: Any) -> dict:
    if not isinstance(u, dict):
        return {}
    out = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = _num(u.get(k))
        if v is not None:
            out[k] = int(v) if float(v).is_integer() else v
    return out


HERMES_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_hermes_calls(content: str) -> list[dict]:
    """Client-side parse of <tool_call>{json}</tool_call> blocks (what a server parser would do)."""
    calls = []
    for m in HERMES_CALL.finditer(content or ""):
        try:
            obj = json.loads(m.group(1))
            calls.append({"name": obj.get("name"), "arguments": obj.get("arguments"), "ok": True})
        except ValueError:
            calls.append({"name": None, "arguments": m.group(1)[:200], "ok": False})
    return calls


def body_preview(body: dict, limit: int = 1500) -> dict:
    """Request body with long message contents truncated (for the event log)."""
    b = json.loads(json.dumps(body))
    for m in b.get("messages") or []:
        c = m.get("content")
        if isinstance(c, str) and len(c) > limit:
            m["content"] = c[:limit] + f"\n...[+{len(c) - limit} chars truncated in log]"
    if isinstance(b.get("prompt"), str) and len(b["prompt"]) > limit:
        b["prompt"] = b["prompt"][:limit] + f"...[+{len(b['prompt']) - limit} chars]"
    return b


# --------------------------------------------------------------------------- run context (request engine)
class RunCtx:
    """Per-run request engine. Every request is traced and emitted as events."""

    def __init__(self, run: "Run") -> None:
        self.run = run
        self.bus = run.bus
        self.t0 = time.perf_counter()
        self.client: Optional[httpx.AsyncClient] = None
        self.inflight = 0
        self.max_inflight = 0
        self._rid = 0
        self.total = 0
        self.failed = 0
        self.reasons: Counter = Counter()
        self.lag_samples: list[float] = []
        self.salt = ""
        self.stalls: list[tuple[float, float]] = []   # (start, end) in run-relative seconds
        self.beat = 0.0
        self.loop_tid = 0
        self.dropped = {"stalled": 0, "bunched": 0}

    def rel(self) -> float:
        return time.perf_counter() - self.t0

    def next_rid(self, prefix: str = "r") -> str:
        self._rid += 1
        return f"{prefix}{self._rid}"

    def note(self, level: str, text: str, **kw: Any) -> None:
        self.bus.emit("note", level=level, text=text, ts=self.rel(), **kw)

    def phase(self, name: str, **kw: Any) -> None:
        self.bus.emit("phase", name=name, ts=self.rel(), **kw)

    def url(self, path: str = "/v1/chat/completions") -> str:
        return norm_base(CFG["base_url"]) + path

    def body(self, messages: list, max_tokens: int, *, stream: bool = True, temperature: float = 0.0, **extra: Any) -> dict:
        if not CFG.get("model"):
            raise LabError("No model name set. Open Setup and press 'Detect model'.")
        b: dict[str, Any] = {"model": CFG["model"], "messages": messages, "max_tokens": max_tokens,
                             "temperature": temperature, "stream": stream}
        if stream:
            b["stream_options"] = {"include_usage": True}
        b.update(parse_extra_body())
        b.update(extra)
        return b

    async def lag_probe(self) -> None:
        """Measures event-loop lag of the load generator itself (validity check)."""
        stalls = 0
        self.loop_tid = threading.get_ident()
        while True:
            t = time.perf_counter()
            self.beat = t
            await asyncio.sleep(0.05)
            lag = (time.perf_counter() - t - 0.05) * 1000.0
            if lag > 250:
                self.stalls.append((t + 0.05 - self.t0, time.perf_counter() - self.t0))
            if len(self.lag_samples) < 40000:
                self.lag_samples.append(lag)
            if lag > 250 and stalls < 25:
                stalls += 1
                self.note("warn", f"The lab's own event loop stalled for {lag:.0f} ms. Requests in flight now have inflated timings that are not the server's fault.", kind="lab_stall", lag_ms=lag)

    def is_stalled(self, rec: dict) -> bool:
        """True if this request was in flight while the lab's own event loop was frozen (its timings are then wrong)."""
        return any(rec["ts_send"] < e and rec["ts_end"] > s for s, e in self.stalls)

    def _account(self, rec: dict) -> None:
        self.total += 1
        if rec["status"] != "ok":
            self.failed += 1
            self.reasons[rec["status"] + (f":{rec['http']}" if rec.get("http") not in (None, 200) else "")] += 1

    async def stream(self, group: str, body: dict, *, label: str = "", meta: Optional[dict] = None) -> dict:
        """One streaming chat request. Returns a compact record (also emitted as req.* events)."""
        assert self.client is not None
        rid = self.next_rid()
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        t_send = time.perf_counter()
        ts_send = t_send - self.t0
        self.bus.emit("req.sent", rid=rid, group=group, label=label, ts=ts_send, inflight=self.inflight,
                      body=body_preview(body), body_bytes=len(json.dumps(body)), meta=meta or {})
        acc, status, http, err, t_first, cancelled = StreamAcc(), "ok", None, None, None, False
        try:
            async with self.client.stream("POST", self.url(), json=body, headers=auth_headers()) as resp:
                http = resp.status_code
                if http != 200:
                    status, err = "http_error", (await resp.aread()).decode("utf-8", "replace")[:2000]
                else:
                    async for line in resp.aiter_lines():
                        now = time.perf_counter()
                        before = len(acc.chunk_t)
                        acc.feed(line, now)
                        if t_first is None and len(acc.chunk_t) > before:
                            t_first = now
                            self.bus.emit("req.first", rid=rid, ts=now - self.t0)
        except asyncio.CancelledError:
            status, cancelled = "cancelled", True
        except httpx.TimeoutException as e:
            status, err = "timeout", repr(e)
        except Exception as e:  # noqa: BLE001 - recorded, never swallowed silently
            status, err = "error", f"{type(e).__name__}: {e}"
        t_end = time.perf_counter()
        self.inflight -= 1
        if status == "ok" and not acc.chunk_t and not acc.usage:
            status, err = "empty", "HTTP 200 but no content and no usage"
        usage = acc.usage or {}
        ct = usage.get("completion_tokens")
        estimated = ct is None
        if estimated:
            ct = len(acc.chunk_t) if acc.chunk_t else None
        rate = None
        if ct is not None and ct >= 16 and t_first is not None and acc.chunk_t and acc.chunk_t[-1] > t_first:
            rate = (ct - 1) / (acc.chunk_t[-1] - t_first)  # tokens after the first / time after the first
        all_gaps = [(b - a) * 1000 for a, b in zip(acc.chunk_t, acc.chunk_t[1:])]
        gaps = [round(g, 2) for g in all_gaps][:800]
        burst_frac = (sum(1 for g in all_gaps if g < 1.0) / len(all_gaps)) if len(all_gaps) >= 16 else None
        text = "".join(acc.text)
        rec = {
            "rid": rid, "group": group, "label": label, "status": status, "http": http, "error": err, "meta": meta or {},
            "ts_send": ts_send, "ts_first": (t_first - self.t0) if t_first else None, "ts_end": t_end - self.t0,
            "ttft_ms": (t_first - t_send) * 1000 if t_first else None, "total_ms": (t_end - t_send) * 1000,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": ct, "tokens_estimated": estimated,
            "decode_tps": rate, "n_chunks": len(acc.chunk_t), "finish_reason": acc.finish,
            "tool_calls": acc.tool_calls(), "text_len": len(text), "bad_sse_lines": acc.bad_lines,
            "burst_frac": burst_frac, "gap_median_ms": S.median(all_gaps), "max_gap_ms": max(all_gaps) if all_gaps else None,
        }
        self._account(rec)
        self.bus.emit("req.done", **rec, gaps_ms=gaps, text=text[:3000], reasoning=("".join(acc.reasoning))[:1000])
        if cancelled:
            raise asyncio.CancelledError()
        return rec

    async def post(self, group: str, body: dict, *, label: str = "", meta: Optional[dict] = None) -> dict:
        """One non-streaming request (used by the tool-calling probe). Adds 'json' to the record."""
        assert self.client is not None
        rid = self.next_rid()
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        t_send = time.perf_counter()
        self.bus.emit("req.sent", rid=rid, group=group, label=label, ts=t_send - self.t0, inflight=self.inflight,
                      body=body_preview(body), body_bytes=len(json.dumps(body)), meta=meta or {})
        status, http, err, obj, raw, cancelled = "ok", None, None, None, "", False
        try:
            r = await self.client.post(self.url(), json=body, headers=auth_headers())
            http, raw = r.status_code, r.text
            if http != 200:
                status, err = "http_error", raw[:2000]
            else:
                obj = r.json()
        except asyncio.CancelledError:
            status, cancelled = "cancelled", True
        except httpx.TimeoutException as e:
            status, err = "timeout", repr(e)
        except Exception as e:  # noqa: BLE001
            status, err = "error", f"{type(e).__name__}: {e}"
        t_end = time.perf_counter()
        self.inflight -= 1
        if not isinstance(obj, dict):
            obj = {}
        _ch = obj.get("choices")
        _ch0 = _ch[0] if isinstance(_ch, list) and _ch and isinstance(_ch[0], dict) else {}
        msg = _ch0.get("message") if isinstance(_ch0.get("message"), dict) else {}
        usage = _clean_usage(obj.get("usage"))
        rec = {
            "rid": rid, "group": group, "label": label, "status": status, "http": http, "error": err, "meta": meta or {},
            "ts_send": t_send - self.t0, "ts_first": t_end - self.t0, "ts_end": t_end - self.t0,
            "ttft_ms": None, "total_ms": (t_end - t_send) * 1000,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "tokens_estimated": False, "decode_tps": None, "n_chunks": 0,
            "overall_tps": (usage.get("completion_tokens") / ((t_end - t_send))) if usage.get("completion_tokens") and t_end > t_send else None,
            "finish_reason": _ch0.get("finish_reason"),
            "tool_calls": msg.get("tool_calls") or [], "text_len": len(msg.get("content") or ""), "bad_sse_lines": 0,
        }
        self._account(rec)
        self.bus.emit("req.done", **rec, gaps_ms=[], text=(msg.get("content") or "")[:3000], reasoning="",
                      raw=raw[:6000])
        if cancelled:
            raise asyncio.CancelledError()
        rec["content"] = msg.get("content") or ""
        return rec

    async def burst(self, group: str, bodies: list[dict], *, label: str = "") -> list[dict]:
        """Launch len(bodies) streaming requests at the same instant (barrier start)."""
        go = asyncio.Event()

        async def one(i: int, b: dict) -> dict:
            await go.wait()
            return await self.stream(group, b, label=label, meta={"i": i, "of": len(bodies)})

        tasks = [asyncio.create_task(one(i, b)) for i, b in enumerate(bodies)]
        await asyncio.sleep(0)
        go.set()
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for t in tasks:
                t.cancel()
            raise

    async def ensure_model(self) -> None:
        if CFG.get("model"):
            return
        assert self.client is not None
        try:
            r = await self.client.get(self.url("/v1/models"), headers=auth_headers())
            ids = [m.get("id") for m in r.json().get("data", [])]
        except Exception as e:  # noqa: BLE001
            raise LabError(f"Cannot reach {self.url('/v1/models')} to detect the model: {e}")
        if not ids:
            raise LabError("/v1/models returned no models")
        CFG["model"] = ids[0]
        self.note("info", f"model auto-detected: {ids[0]}")


def start_watchdog(ctx: "RunCtx", loop: asyncio.AbstractEventLoop) -> threading.Event:
    """Separate thread: if the event loop stops ticking for >1 s, record WHERE the loop thread is stuck."""
    stop = threading.Event()

    def run() -> None:
        reported, n = 0.0, 0
        while not stop.wait(0.25):
            b, tid = ctx.beat, ctx.loop_tid
            if not tid or not b:
                continue
            age = time.perf_counter() - b
            if age > 1.0 and b != reported and n < 12:
                frame = sys._current_frames().get(tid)
                if frame is None:
                    continue
                reported, n = b, n + 1
                summ = traceback.extract_stack(frame, limit=6)
                inner = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(summ))
                top = summ[-1] if summ else None  # innermost frame = what the loop thread is doing right now
                idle = bool(top) and (top.name in ("select", "_poll", "_run_once", "run_forever")
                                      or any(k in top.filename for k in ("selectors", "windows_events", "proactor_events")))
                why = ("The loop was idle-waiting: no code of ours was running, so Windows was not scheduling this process (power or background throttling) or its timers were paused."
                       if idle else "The loop was executing our code, which is what blocked it.")
                try:
                    loop.call_soon_threadsafe(functools.partial(ctx.note, "warn", f"Event loop frozen for over {age:.1f} s. Stuck in: {inner}. {why}",
                                                                kind="lab_stall_stack", stack=traceback.format_stack(frame, limit=8)))
                except RuntimeError:
                    return

    threading.Thread(target=run, daemon=True, name="lab-watchdog").start()
    return stop


def wall_of(recs: list[dict]) -> Optional[float]:
    ok = [r for r in recs if r.get("ts_end") is not None]
    return (max(r["ts_end"] for r in ok) - min(r["ts_send"] for r in ok)) if ok else None


# --------------------------------------------------------------------------- runs
class Run:
    def __init__(self, test: str, params: dict, label: str) -> None:
        self.id = str(uuid.uuid4())
        self.test, self.params, self.label = test, params, label
        self.status = "queued"
        self.created = time.time()
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.task: Optional[asyncio.Task] = None
        self.bus = Bus(DATA_DIR / "runs" / f"{self.id}.events.jsonl")

    def summary(self) -> dict:
        r = self.result or {}
        return {"id": self.id, "test": self.test, "label": self.label, "status": self.status, "created": self.created,
                "valid": (r.get("quality") or {}).get("valid"), "params": self.params, "error": self.error}


RUNS: "OrderedDict[str, Run]" = OrderedDict()
ACTIVE: Optional[Run] = None
_STATIC_GPU: dict = {}


_SECRET_FLAG = re.compile(r"(key|token|secret|passw|auth)", re.I)


def _redacted_argv() -> list:
    """argv is saved into every run file and served over the API: never persist secrets from it."""
    out, redact_next = [], False
    for a in sys.argv:
        if redact_next:
            out.append("***"); redact_next = False; continue
        if a.startswith("-") and _SECRET_FLAG.search(a):
            if "=" in a:
                out.append(a.split("=", 1)[0] + "=***")
            else:
                out.append(a); redact_next = True
            continue
        out.append(a)
    return out


def env_snapshot() -> dict:
    global _STATIC_GPU
    if not _STATIC_GPU:
        try:
            cp = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit,power.default_limit,power.max_limit",
                                 "--format=csv,noheader"], capture_output=True, encoding="utf-8", errors="replace", timeout=10, creationflags=NO_WINDOW)
            _STATIC_GPU = {"nvidia_smi": (cp.stdout or "").strip() or (cp.stderr or "").strip()}
        except (OSError, subprocess.SubprocessError) as e:
            _STATIC_GPU = {"nvidia_smi": f"unavailable: {e}"}
    return {"python": sys.version.split()[0], "platform": platform.platform(), "httpx": httpx.__version__,
            "argv": _redacted_argv(), "cwd": os.getcwd(), **_STATIC_GPU}


def quality_of(ctx: RunCtx, needs_requests: bool = True) -> dict:
    rate = ctx.failed / max(ctx.total, 1)
    lag = ctx.lag_samples
    return {"n_requests": ctx.total, "n_failed": ctx.failed, "failure_rate": round(rate, 6),
            "failure_reasons": dict(ctx.reasons), "valid": rate <= MAX_FAILURE_RATE and (ctx.total > 0 or not needs_requests),
            "max_inflight_client": ctx.max_inflight, "stalls_over_250ms": sum(1 for x in lag if x > 250),
            "client_lag_ms": {"p50": S.percentile(lag, 50), "p95": S.percentile(lag, 95), "max": max(lag) if lag else None}}


async def execute(run: Run) -> None:
    import lab_tests  # local import: lab_tests imports this module

    global ACTIVE
    ctx = RunCtx(run)
    run.status = "running"
    result: dict = {}
    hub.taps.add(tap := (lambda ev: run.bus.emit("tele", ts=ctx.rel(), kind=ev["kind"], v=ev["v"])))
    hub.ensure()
    lag_task: Optional[asyncio.Task] = None
    wd_stop: Optional[threading.Event] = None
    try:
        run.bus.emit("run.start", id=run.id, test=run.test, label=run.label, params=run.params, env=env_snapshot(),
                     cfg=public_cfg(), schema_version=SCHEMA_VERSION)
        timeout = httpx.Timeout(connect=15, read=float(CFG.get("request_timeout") or 300), write=60, pool=None)
        limits = httpx.Limits(max_connections=2000, max_keepalive_connections=2000)
        async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
            ctx.client = client
            if run.test != "server_info":
                await ctx.ensure_model()
                parse_extra_body()
            ctx.salt = (str(run.params.get("salt") or "").strip() or uuid.uuid4().hex[:8])
            lag_task = asyncio.create_task(ctx.lag_probe())
            wd_stop = start_watchdog(ctx, asyncio.get_running_loop())
            ctx.phase("baseline", detail="1s of idle telemetry before load")
            await asyncio.sleep(1.0)
            result = await lab_tests.RUNNERS[run.test](ctx, run.params)
            if run.test != "server_info":
                result["note"] = ((result.get("note") or "") + f" Prompt salt: {ctx.salt}. Every run uses fresh prompts so the server's KV cache cannot carry hits over from an earlier run; enter this salt in the test's 'salt' field to replay identical prompts (cache hits will then be expected).").strip()
            ctx.phase("cooldown", detail="1s of idle telemetry after load")
            await asyncio.sleep(1.0)
        run.status = "done"
    except asyncio.CancelledError:
        run.status = "cancelled"
        result = {"summary": [{"level": "warn", "title": "Run cancelled", "detail": "No statistics were computed."}]}
    except LabError as e:
        run.status, run.error = "failed", str(e)
        result = {"summary": [{"level": "fail", "title": "Run could not start or finish", "detail": str(e)}]}
    except Exception as e:  # noqa: BLE001
        log.exception("run crashed")
        run.status, run.error = "failed", f"{type(e).__name__}: {e}"
        result = {"summary": [{"level": "fail", "title": "Internal error in the lab", "detail": run.error}]}
    finally:
        hub.taps.discard(tap)
        if lag_task:
            lag_task.cancel()
        if wd_stop:
            wd_stop.set()
    try:
        q = quality_of(ctx, needs_requests=run.test != "server_info")
        result["quality"] = q
        if not q["valid"] and run.status == "done":
            result.setdefault("summary", []).insert(0, {
                "level": "fail", "title": "Result INVALID: too many failed requests",
                "detail": f"{q['n_failed']}/{q['n_requests']} requests failed ({q['failure_rate']:.1%}, budget {MAX_FAILURE_RATE:.0%}). "
                          f"Reasons: {q['failure_reasons']}. Statistics below must not be trusted."})
        if q["stalls_over_250ms"]:
            result.setdefault("summary", []).append({
                "level": "warn", "title": f"The lab's own event loop stalled {q['stalls_over_250ms']} time(s), worst {q['client_lag_ms']['max']:.0f} ms",
                "detail": "Requests in flight during a stall have inflated timings that are not the server's fault. The event log has an 'event loop stalled' note at each one. "
                          "Possible causes I cannot tell apart from here: a blocked disk write (for example antivirus scanning the lab_data folder), another heavy program, or the laptop pausing."})
        if ctx.dropped["stalled"] or ctx.dropped["bunched"]:
            result.setdefault("summary", []).insert(0, {
                "level": "warn", "title": f"Discarded measurements: {ctx.dropped['stalled']} touched by a lab stall, {ctx.dropped['bunched']} streams with bunched chunk timing",
                "detail": "Their timings reflect the lab freezing (or chunks being buffered before reaching it), not the server, so they were excluded from every statistic below. The remaining n is smaller: check 'valid/total runs' in the tables."})
        lagp95 = q["client_lag_ms"]["p95"]
        if lagp95 is not None and lagp95 > 35:  # Windows timers tick at ~15.6 ms, so ~15 ms is the floor there
            result.setdefault("summary", []).append({
                "level": "warn", "title": "Load generator was slow",
                "detail": f"Client event-loop lag p95 = {lagp95:.1f} ms (about 15 ms is normal on Windows because of its timer tick). Timing of fast requests may be inflated by the lab itself, not the server."})
        run.result = clean_json(result)
        final = {"schema_version": SCHEMA_VERSION, "experiment_id": run.id, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "test": run.test, "label": run.label, "status": run.status, "error": run.error, "params": run.params,
                 "cfg": public_cfg(), "env": env_snapshot(), "result": run.result, "n_events": len(run.bus.events) + 1}
        try:
            await asyncio.to_thread(atomic_json_write, DATA_DIR / "runs" / f"{run.id}.json", final)
        except OSError:
            log.exception("could not save run")
    except Exception as e:  # noqa: BLE001
        log.exception("run finalisation failed")
        if run.status == "done":
            run.status = "failed"
        run.error = run.error or f"finalisation failed: {type(e).__name__}: {e}"
        run.result = run.result or clean_json({"summary": [{"level": "fail", "title": "Lab could not finalise this run", "detail": run.error}]})
    finally:
        run.bus.emit("run.end", status=run.status, error=run.error, result=run.result)
        run.bus.close()
        ACTIVE = None


def load_run_file(run_id: str) -> dict:
    p = DATA_DIR / "runs" / f"{run_id}.json"
    if not re.fullmatch(r"[0-9a-f-]{36}", run_id) or not p.exists():
        raise HTTPException(404, "run not found")
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- capture proxy (what does the client REALLY send?)
CAP: "OrderedDict[str, dict]" = OrderedDict()
CAP_SUBS: set[asyncio.Queue] = set()
CAP_STATE: dict[str, Any] = {"active": 0, "max_active": 0, "count": 0, "last_end": None, "sess_key": None,
                             "sess_n": 0, "turn": 0, "last_prompt_tokens": None}
TAG_RE = re.compile(r"<([a-zA-Z_][\w-]*)>")


def request_facts(body_bytes: bytes) -> dict:
    facts: dict[str, Any] = {"bytes": len(body_bytes), "is_json": False}
    try:
        b = json.loads(body_bytes)
    except ValueError:
        return facts
    if not isinstance(b, dict):
        return facts
    facts["is_json"] = True
    msgs = b.get("messages") or []
    sys_text = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict) and m.get("role") == "system")
    users = [str(m.get("content") or "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
    tools = b.get("tools") or []
    facts.update({
        "model": b.get("model"), "stream": b.get("stream"), "max_tokens": b.get("max_tokens") or b.get("max_completion_tokens"),
        "temperature": b.get("temperature"), "n_messages": len(msgs),
        "roles": "".join((m.get("role") or "?")[0] for m in msgs if isinstance(m, dict)),
        "chars_total": sum(len(str(m.get("content") or "")) for m in msgs if isinstance(m, dict)) + len(str(b.get("prompt") or "")),
        "has_tools_param": bool(tools), "tool_names": [((t.get("function") or {}).get("name")) for t in tools if isinstance(t, dict)],
        "tool_choice": b.get("tool_choice"), "system_head": sys_text[:600], "system_chars": len(sys_text),
        "system_tags": sorted(set(TAG_RE.findall(sys_text)))[:60], "last_user_head": (users[-1] if users else str(b.get("prompt") or ""))[:400],
        "first_user_key": hashlib.sha1((str(b.get("model")) + (users[0] if users else str(b.get("prompt") or ""))[:2000]).encode()).hexdigest()[:10],
        "extra_keys": sorted(k for k in b if k not in {"model", "messages", "stream", "max_tokens", "temperature", "tools", "prompt"}),
    })
    return facts


def cap_publish(kind: str, entry: dict) -> None:
    ev = {"kind": kind, "entry": clean_json(cap_summary(entry))}
    for q in list(CAP_SUBS):
        if q.qsize() < 500:
            q.put_nowait(ev)


def cap_summary(e: dict) -> dict:
    keep = ("id", "seq", "method", "path", "wall", "status", "http", "session", "turn", "active_at_start", "gap_ms", "done")
    out = {k: e.get(k) for k in keep}
    out["req"] = {k: (e.get("req") or {}).get(k) for k in ("model", "stream", "n_messages", "roles", "chars_total", "has_tools_param", "tool_names", "max_tokens", "bytes", "last_user_head")}
    out["resp"] = {k: (e.get("resp") or {}).get(k) for k in ("ttft_ms", "total_ms", "prompt_tokens", "completion_tokens", "finish_reason", "n_native_tool_calls", "n_hermes_in_content", "shared_tags", "decode_tps", "error")}
    return out


HOP_HEADERS = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding", "keep-alive", "upgrade"}


def _finish_capture(entry: dict, acc: "StreamAcc", raw: bytes, is_sse: bool, t0: float, t_first: Optional[float],
                    t_fb: Optional[float], error: Optional[str]) -> None:
    """Never lets a malformed upstream body leave the in-flight counter or the entry stuck."""
    try:
        _finish_capture_inner(entry, acc, raw, is_sse, t0, t_first, t_fb, error)
    except Exception as e:  # noqa: BLE001
        log.exception("capture bookkeeping failed")
        if not entry.get("done"):
            entry["resp"] = entry.get("resp") or {"error": f"capture failed: {type(e).__name__}: {e}"}
            entry["done"] = True
            entry["status"] = "error"
            CAP_STATE["active"] = max(0, CAP_STATE["active"] - 1)
            CAP_STATE["last_end"] = time.perf_counter()
            try:
                cap_publish("done", entry)
            except Exception:  # noqa: BLE001
                pass


def _finish_capture_inner(entry: dict, acc: "StreamAcc", raw: bytes, is_sse: bool, t0: float, t_first: Optional[float],
                          t_fb: Optional[float], error: Optional[str]) -> None:
    t_end = time.perf_counter()
    resp: dict[str, Any] = {"error": error}
    text, native, usage, finish = "", [], None, None
    if is_sse:
        text, native, usage, finish = "".join(acc.text), acc.tool_calls(), acc.usage, acc.finish
    elif raw:
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                # e.g. /metrics-style JSON lists, null, strings: keep the raw text, skip chat parsing
                text = raw.decode("utf-8", "replace")[:2000]
            else:
                _c = obj.get("choices")
                ch = _c[0] if isinstance(_c, list) and _c and isinstance(_c[0], dict) else {}
                msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
                _t = msg.get("content") or ch.get("text") or ""
                text = _t if isinstance(_t, str) else ""
                _n = msg.get("tool_calls")
                native, usage, finish = (_n if isinstance(_n, list) else []), obj.get("usage"), ch.get("finish_reason")
                if error is None and "error" in obj:
                    resp["error"] = json.dumps(obj["error"])[:500]
        except ValueError:
            text = raw.decode("utf-8", "replace")[:2000]
    usage = usage if is_sse else _clean_usage(usage)
    usage = usage or {}
    ct = _num(usage.get("completion_tokens"))
    rate = None
    if is_sse and ct and ct >= 16 and t_first and acc.chunk_t and acc.chunk_t[-1] > t_first:
        rate = (ct - 1) / (acc.chunk_t[-1] - t_first)
    resp_tags = Counter(TAG_RE.findall(text))
    sys_tags = set((entry.get("req") or {}).get("system_tags") or [])
    resp.update({
        "ttft_ms": ((t_first or t_fb) - t0) * 1000 if (t_first or t_fb) else None,
        "first_byte_ms": (t_fb - t0) * 1000 if t_fb else None, "total_ms": (t_end - t0) * 1000,
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": ct, "finish_reason": finish,
        "text": text[:20000], "text_len": len(text), "native_tool_calls": native, "n_native_tool_calls": len(native),
        "n_hermes_in_content": len(parse_hermes_calls(text)), "shared_tags": {t: c for t, c in resp_tags.items() if t in sys_tags},
        "decode_tps": rate, "n_chunks": len(acc.chunk_t),
        "gaps_ms": [round((b - a) * 1000, 2) for a, b in zip(acc.chunk_t, acc.chunk_t[1:])][:300],
    })
    entry["resp"] = resp
    entry["done"] = True
    http = entry.get("http")
    entry["status"] = "error" if (error or resp.get("error") or (isinstance(http, int) and http >= 400)) else "ok"
    CAP_STATE["active"] = max(0, CAP_STATE["active"] - 1)
    CAP_STATE["last_end"] = t_end
    CAP_STATE["last_prompt_tokens"] = usage.get("prompt_tokens")
    cap_publish("done", entry)
    WRITER.append(DATA_DIR / "capture" / (time.strftime("%Y-%m-%d") + ".jsonl"), dumps(entry) + "\n")


# --------------------------------------------------------------------------- router
router = APIRouter()


@router.get("/lab", response_class=HTMLResponse)
async def lab_page() -> HTMLResponse:
    return HTMLResponse((HERE / "lab.html").read_text(encoding="utf-8"))


@router.get("/api/lab/config")
async def get_config() -> dict:
    return public_cfg()


@router.post("/api/lab/config")
async def set_config(request: Request) -> dict:
    data = await request.json()
    if not isinstance(data, dict):
        raise HTTPException(400, "config body must be a JSON object")
    for k in ("base_url", "upstream", "model", "container", "label", "extra_body"):
        if k in data and data[k] is not None and not isinstance(data[k], str):
            raise HTTPException(400, f"{k} must be a string")
    if data.get("container") and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", data["container"]):
        raise HTTPException(400, "container must be a plain docker container name")
    previous = dict(CFG)
    for k in CFG:
        if k in data and (k != "api_key" or data[k] != "__keep__"):
            CFG[k] = data[k]
    try:
        parse_extra_body()
        float(CFG["request_timeout"])
    except (LabError, TypeError, ValueError) as e:
        CFG.clear()
        CFG.update(previous)  # a rejected update must not leave partial state behind
        raise HTTPException(400, str(e))
    try:
        await asyncio.to_thread(atomic_json_write, _cfg_path, {k: v for k, v in CFG.items() if k != "api_key"})
    except OSError:
        log.warning("could not persist config")
    hub.engine_path = None
    return public_cfg()


@router.post("/api/lab/detect-model")
async def detect_model() -> dict:
    async with httpx.AsyncClient(timeout=10) as cli:
        try:
            r = await cli.get(norm_base(CFG["base_url"]) + "/v1/models", headers=auth_headers())
            ids = [m.get("id") for m in r.json().get("data", [])]
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"cannot reach server: {type(e).__name__}: {e}")
    if ids:
        CFG["model"] = ids[0]
    return {"models": ids, "selected": CFG["model"]}


@router.get("/api/lab/tests")
async def get_tests() -> list:
    import lab_tests
    return lab_tests.CATALOG


@router.post("/api/lab/runs")
async def start_run(request: Request) -> dict:
    import lab_tests
    global ACTIVE
    data = await request.json()
    spec = lab_tests.spec(data.get("test"))
    if spec is None:
        raise HTTPException(404, "unknown test")
    if ACTIVE is not None and ACTIVE.status in ("queued", "running"):
        raise HTTPException(409, f"another run is active ({ACTIVE.test}); cancel it first")
    try:
        params = lab_tests.coerce_params(spec, data.get("params") or {})
    except LabError as e:
        raise HTTPException(400, str(e))
    run = Run(spec["id"], params, (data.get("label") or CFG.get("label") or "").strip())
    # runs are persisted to disk; keep only the most recent finished ones in memory
    finished = [k for k, v in RUNS.items() if v.status not in ("queued", "running")]
    for k in finished[:-20]:
        RUNS.pop(k, None)
    RUNS[run.id] = run
    ACTIVE = run
    run.task = asyncio.create_task(execute(run))
    return {"id": run.id}


@router.get("/api/lab/runs")
async def list_runs() -> list:
    out = []
    seen = set()
    for r in reversed(list(RUNS.values())):
        if r.status in ("queued", "running"):
            out.append(r.summary())
            seen.add(r.id)
    for p in sorted((DATA_DIR / "runs").glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:200]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get("experiment_id"), str) or "test" not in d:
            continue  # a stray or hand-edited file must not 500 the whole history list
        if d.get("experiment_id") in seen:
            continue
        out.append({"id": d["experiment_id"], "test": d["test"], "label": d.get("label"), "status": d.get("status"),
                    "created": d.get("timestamp"), "valid": ((d.get("result") or {}).get("quality") or {}).get("valid"),
                    "params": d.get("params"), "error": d.get("error"),
                    "samples": sorted(((d.get("result") or {}).get("samples") or {}).keys())})
    return out


@router.get("/api/lab/runs/{run_id}")
async def get_run(run_id: str) -> dict:
    r = RUNS.get(run_id)
    if r is not None and r.status in ("queued", "running"):
        return r.summary()
    return load_run_file(run_id)


@router.get("/api/lab/runs/{run_id}/events")
async def run_events(run_id: str, since: int = 0) -> StreamingResponse:
    hdr = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    r = RUNS.get(run_id)
    if r is not None:
        return StreamingResponse(sse_stream(r.bus, since), media_type="text/event-stream", headers=hdr)
    p = DATA_DIR / "runs" / f"{run_id}.events.jsonl"
    if not re.fullmatch(r"[0-9a-f-]{36}", run_id) or not p.exists():
        raise HTTPException(404, "events not found")

    async def from_file():
        with open(p, encoding="utf-8") as f:
            for n, line in enumerate(f):
                if n < since or not line.strip():
                    continue
                yield f"id: {n}\ndata: {line.strip()}\n\n"
                if n % 200 == 0:
                    await asyncio.sleep(0)

    return StreamingResponse(from_file(), media_type="text/event-stream", headers=hdr)


@router.post("/api/lab/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict:
    r = RUNS.get(run_id)
    if r is None or r.task is None or r.status not in ("queued", "running"):
        raise HTTPException(404, "no such active run")
    r.task.cancel()
    return {"cancelling": True}


@router.get("/api/lab/telemetry")
async def telemetry() -> StreamingResponse:
    async def gen():
        q: asyncio.Queue = asyncio.Queue()
        hub.subs.add(q)
        hub.ensure()
        try:
            for ev in list(hub.latest.values()):
                yield f"data: {dumps(ev)}\n\n"
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), 15)
                except asyncio.TimeoutError:
                    hub.ensure()
                    yield ": keepalive\n\n"
                    continue
                yield f"data: {dumps(ev)}\n\n"
        finally:
            hub.subs.discard(q)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/api/lab/compare")
async def compare(request: Request) -> dict:
    d = await request.json()

    def samples(spec: dict) -> tuple[list[float], dict]:
        r = load_run_file(str(spec.get("run")))
        sm = ((r.get("result") or {}).get("samples") or {}).get(spec.get("cond"))
        if sm is None:
            raise HTTPException(404, f"run {spec.get('run')} has no samples '{spec.get('cond')}'")
        return [x["v"] for x in sm if not x.get("warmup") and x.get("v") is not None], {
            "label": r.get("label"), "test": r.get("test"), "cond": spec.get("cond"), "run": spec.get("run")}

    (va, ma), (vb, mb) = samples(d["a"]), samples(d["b"])
    out = S.compare_groups(va, vb, seed=int(d.get("seed", 0)))
    out.update({"a": ma, "b": mb, "values_a": va, "values_b": vb})
    return clean_json(out)


@router.get("/api/lab/capture")
async def capture_list() -> dict:
    return {"state": {k: CAP_STATE[k] for k in ("active", "max_active", "count")},
            "entries": [cap_summary(e) for e in list(CAP.values())[-300:]][::-1], "upstream": CFG.get("upstream")}


@router.get("/api/lab/capture/events")
async def capture_events() -> StreamingResponse:
    async def gen():
        q: asyncio.Queue = asyncio.Queue()
        CAP_SUBS.add(q)
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), 15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                ev["state"] = {k: CAP_STATE[k] for k in ("active", "max_active", "count")}
                yield f"data: {dumps(ev)}\n\n"
        finally:
            CAP_SUBS.discard(q)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/api/lab/capture/clear")
async def capture_clear() -> dict:
    CAP.clear()
    CAP_STATE.update({"max_active": CAP_STATE["active"], "count": 0, "sess_key": None, "sess_n": 0, "turn": 0, "last_end": None})
    return {"cleared": True}


@router.get("/api/lab/capture/{cap_id}")
async def capture_get(cap_id: str) -> dict:
    e = CAP.get(cap_id)
    if e is None:
        raise HTTPException(404, "entry expired (only the last 400 are kept in memory; see capture/*.jsonl)")
    return clean_json(e)


@router.api_route("/api/lab/proxy/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def capture_proxy(path: str, request: Request) -> Response:
    """Transparent logging proxy. Point Continue's apiBase at /api/lab/proxy/v1 to see its exact traffic.

    One compatibility strip: trtllm-serve rejects `parallel_tool_calls` with 400
    extra_forbidden, and Continue adds it whenever a tools param is present. The
    recorded entry keeps the ORIGINAL client body; only the forwarded bytes drop
    that one key (`req.forward_stripped` says what was dropped).
    """
    body_bytes = await request.body()
    base = norm_base(CFG.get("upstream") or CFG["base_url"])
    url = f"{base}/{path}" + (f"?{request.url.query}" if request.url.query else "")
    t0 = time.perf_counter()
    facts = request_facts(body_bytes) if body_bytes else {}
    forward_bytes = body_bytes
    forward_stripped: list[str] = []
    if facts.get("is_json"):
        try:
            _parsed = json.loads(body_bytes)
        except ValueError:
            _parsed = None
        if isinstance(_parsed, dict) and "parallel_tool_calls" in _parsed:
            _parsed.pop("parallel_tool_calls")
            forward_stripped.append("parallel_tool_calls")
            forward_bytes = json.dumps(_parsed, ensure_ascii=False).encode("utf-8")
    CAP_STATE["count"] += 1
    CAP_STATE["active"] += 1
    CAP_STATE["max_active"] = max(CAP_STATE["max_active"], CAP_STATE["active"])
    gap = None
    if CAP_STATE["active"] == 1 and CAP_STATE["last_end"] is not None:
        gap = (t0 - CAP_STATE["last_end"]) * 1000
    key = facts.get("first_user_key")
    if key and (key != CAP_STATE["sess_key"] or (gap is not None and gap > 600_000)):
        CAP_STATE["sess_key"], CAP_STATE["sess_n"], CAP_STATE["turn"] = key, CAP_STATE["sess_n"] + 1, 0
    if key:
        CAP_STATE["turn"] += 1
    try:
        pretty = json.dumps(json.loads(body_bytes), indent=1, ensure_ascii=False) if facts.get("is_json") else body_bytes.decode("utf-8", "replace")
    except ValueError:
        pretty = body_bytes.decode("utf-8", "replace")
    entry: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12], "seq": CAP_STATE["count"], "method": request.method, "path": "/" + path,
        "wall": time.time(), "status": "running", "http": None, "done": False, "gap_ms": gap,
        "session": CAP_STATE["sess_n"] if key else None, "turn": CAP_STATE["turn"] if key else None,
        "active_at_start": CAP_STATE["active"], "req": {**facts, "forward_stripped": forward_stripped, "body": pretty[:300000], "body_truncated": len(pretty) > 300000}, "resp": {},
    }
    CAP[entry["id"]] = entry
    while len(CAP) > 400:
        CAP.popitem(last=False)
    cap_publish("start", entry)
    fwd = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    fwd["accept-encoding"] = "identity"
    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=float(CFG.get("request_timeout") or 300), write=60, pool=None))
    try:
        resp = await client.send(client.build_request(request.method, url, content=forward_bytes, headers=fwd), stream=True)
    except Exception as e:  # noqa: BLE001
        await client.aclose()
        _finish_capture(entry, StreamAcc(), b"", False, t0, None, None, f"{type(e).__name__}: {e}")
        return JSONResponse({"error": f"lab proxy could not reach upstream {url}: {e}"}, status_code=502)
    entry["http"] = resp.status_code
    is_sse = "text/event-stream" in resp.headers.get("content-type", "")
    out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in {"content-length", "transfer-encoding", "content-encoding", "connection"}}

    async def gen():
        acc, buf, raw = StreamAcc(), "", bytearray()
        dec = codecs.getincrementaldecoder("utf-8")("replace")  # a multibyte char can straddle two network chunks
        t_first = t_fb = None
        error = None
        try:
            async for chunk in resp.aiter_raw():
                if t_fb is None:
                    t_fb = time.perf_counter()
                yield chunk
                if is_sse:
                    buf += dec.decode(chunk)
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        before = len(acc.chunk_t)
                        acc.feed(line.rstrip("\r"), time.perf_counter())
                        if t_first is None and len(acc.chunk_t) > before:
                            t_first = time.perf_counter()
                elif len(raw) < 300000:
                    raw.extend(chunk)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        finally:
            await resp.aclose()
            await client.aclose()
            _finish_capture(entry, acc, bytes(raw), is_sse, t0, t_first, t_fb, error)

    return StreamingResponse(gen(), status_code=resp.status_code, headers=out_headers, media_type=resp.headers.get("content-type"))
