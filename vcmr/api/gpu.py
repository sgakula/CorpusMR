"""On-demand GPU server for the public demo.

The always-on CPU server calls ``wake()`` for every search it answers itself. If the GPU instance is stopped, it is
started in the background; Caddy sends searches to it once its /health answers (deploy/demo/Caddyfile). The GPU
server powers itself off when idle (deploy/demo/gpu). Starts are limited per day; the log survives restarts.
"""
from __future__ import annotations

import threading
import time
import urllib.request
from pathlib import Path

from loguru import logger

from vcmr.config import settings

_lock = threading.Lock()
_last_attempt = 0.0
_started_at = 0.0
_health = (0.0, False)  # (checked at, answered)


def _starts_log() -> Path:
    return Path(settings.llm_ledger_path or "results/demo/x").parent / "gpu_starts.log"


def starts_last_day(now: float) -> int:
    try:
        return sum(now - float(line) < 86400 for line in _starts_log().read_text().split())
    except FileNotFoundError:
        return 0


def _ec2():
    import boto3
    return boto3.client("ec2", region_name=settings.gpu_region)


def _start() -> None:
    global _started_at
    try:
        ec2 = _ec2()
        r = ec2.describe_instances(InstanceIds=[settings.gpu_instance_id])
        state = r["Reservations"][0]["Instances"][0]["State"]["Name"]
        if state in ("pending", "running"):
            _started_at = _started_at or time.time()
            return
        if state != "stopped":  # stopping: a later search tries again
            return
        now = time.time()
        if starts_last_day(now) >= settings.gpu_max_starts_per_day:
            logger.warning("GPU start limit for the last 24 h reached; staying on the CPU")
            return
        ec2.start_instances(InstanceIds=[settings.gpu_instance_id])
        _started_at = now
        log = _starts_log()
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            f.write(f"{now:.0f}\n")
        logger.info("GPU instance starting")
    except Exception as e:  # no capacity, missing permission, ...: the CPU keeps answering
        logger.warning(f"Could not start the GPU instance: {e}")


def wake() -> None:
    """Start the GPU instance if it is stopped. Returns at once; at most one attempt every 30 s."""
    global _last_attempt
    if not settings.gpu_instance_id:
        return
    with _lock:
        if time.time() - _last_attempt < 30:
            return
        _last_attempt = time.time()
    threading.Thread(target=_start, daemon=True).start()


def status() -> str | None:
    """None (no GPU server configured), "ready", "starting" or "asleep". Blocks up to 2 s."""
    global _health, _started_at
    if not settings.gpu_instance_id:
        return None
    checked, ok = _health
    if time.time() - checked > 5:
        try:
            with urllib.request.urlopen(settings.gpu_health_url, timeout=2) as r:
                ok = r.status == 200
        except Exception:
            ok = False
        _health = (time.time(), ok)
    if ok:
        return "ready"
    return "starting" if time.time() - _started_at < 600 else "asleep"
