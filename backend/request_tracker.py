from __future__ import annotations

"""
request_tracker.py -- per-client-IP request counters.

Exists specifically because Docker's port-publishing NATs every inbound
connection through the bridge gateway -- confirmed directly from this
project's own captured container logs, where EVERY external client
(including a genuinely different laptop on the LAN) showed up as the
same "172.17.0.1" source. The container itself can never distinguish
external users this way; no amount of log parsing fixes it.

This module only tracks counters; it holds no opinion about HOW a
request reached it. The actual client-IP visibility only exists if
requests are routed through THIS app's own reverse proxy (main.py's
/proxy/{deployment_id}/{path} route) rather than hitting the deployment
container's published port directly -- see that route for the real
constraint this implies for API consumers.
"""

import threading
import time
from typing import Any

_lock = threading.Lock()
_stats: dict[str, dict[str, Any]] = {}
_peak_total_active: int = 0


def start_request(client_ip: str) -> None:
    global _peak_total_active
    with _lock:
        entry = _stats.setdefault(
            client_ip, {"total": 0, "active": 0, "peak_active": 0, "last_seen": None}
        )
        entry["total"] += 1
        entry["active"] += 1
        entry["peak_active"] = max(entry["peak_active"], entry["active"])
        entry["last_seen"] = time.time()
        total_active = sum(v["active"] for v in _stats.values())
        _peak_total_active = max(_peak_total_active, total_active)


def end_request(client_ip: str) -> None:
    with _lock:
        entry = _stats.get(client_ip)
        if entry:
            # Never let a mismatched end_request (e.g. called twice for
            # the same request due to a bug elsewhere) drive this negative --
            # a negative "active" count is worse than a merely-stale one.
            entry["active"] = max(0, entry["active"] - 1)


def snapshot() -> dict[str, Any]:
    with _lock:
        clients = [
            {
                "ip": ip,
                "total_requests": v["total"],
                "active_requests": v["active"],
                "peak_active": v["peak_active"],
                "last_seen": v["last_seen"],
            }
            for ip, v in _stats.items()
        ]
        total_active = sum(v["active"] for v in _stats.values())
        peak_total_active = _peak_total_active
    clients.sort(key=lambda c: c["last_seen"] or 0, reverse=True)
    return {
        "clients": clients,
        "total_active": total_active,
        "peak_total_active": peak_total_active,
    }


def reset() -> None:
    """Testing/ops convenience -- clears all tracked state."""
    global _peak_total_active
    with _lock:
        _stats.clear()
        _peak_total_active = 0
