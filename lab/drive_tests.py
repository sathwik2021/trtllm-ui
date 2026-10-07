"""Drive the lab over HTTP exactly like the UI does; print verdicts and event stats."""
from __future__ import annotations
import json, sys, time
import httpx

LAB = "http://127.0.0.1:8430"

def run(test, params, label="t", timeout=600):
    c = httpx.Client(timeout=timeout)
    r = c.post(f"{LAB}/api/lab/runs", json={"test": test, "params": params, "label": label})
    if r.status_code != 200:
        print("START FAILED", r.status_code, r.text); return None
    rid = r.json()["id"]
    types = {}
    end = None
    with c.stream("GET", f"{LAB}/api/lab/runs/{rid}/events") as s:
        for line in s.iter_lines():
            if not line.startswith("data:"): continue
            ev = json.loads(line[5:])
            types[ev["type"]] = types.get(ev["type"], 0) + 1
            if ev["type"] == "run.end": end = ev; break
    print(f"\n=== {test} [{end['status']}] events={types}")
    res = end["result"]
    for s in res.get("summary", []): print(f"  [{s['level']}] {s['title']}\n        {s['detail'][:230]}")
    for t in res.get("tables", []):
        print(f"  TABLE {t['title']}")
        for row in t["rows"][:8]: print("     ", [str(x)[:38] for x in row])
    q = res["quality"]; print("  quality:", {k: q[k] for k in ("n_requests","n_failed","valid","max_inflight_client")}, "lag p95", q["client_lag_ms"]["p95"])
    return rid, end

if __name__ == "__main__":
    which = sys.argv[1:] or ["server_info"]
    P = {
     "server_info": {},
     "tool_probe": {"repeats": 6, "parser_note": "mock parser off"},
     "rate_ab": {"concurrencies": [1, 4], "repeats": 8, "warmups": 1, "max_tokens": 128},
     "prefill": {"ctx_tokens": [1024, 2048], "concurrencies": [1, 2, 4], "repeats": 4},
     "prefix_cache": {"ctx_tokens": 2000, "repeats": 4},
     "fanout": {"n_list": [2, 4], "repeats": 4, "decode_tokens": 100, "prefill_ctx": 2000},
    }
    for w in which:
        t = time.time(); run(w, P[w]); print(f"  ({time.time()-t:.1f}s)")
