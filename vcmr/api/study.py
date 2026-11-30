"""User-study routes (study/PROTOCOL.md). Enabled only when VCMR_STUDY=1.

GET  /study         the study page (study/index.html)
GET  /study/tasks   practice task + target moments (study/tasks.json, scripts/make_study_tasks.py)
POST /study/log     appends one event to VCMR_STUDY_LOG (default results/study/log.jsonl)
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = ROOT / "study"
LOG = Path(os.environ.get("VCMR_STUDY_LOG", ROOT / "results/study/log.jsonl"))
_lock = threading.Lock()

router = APIRouter()


@router.get("/study")
async def study_page():
    return FileResponse(STUDY_DIR / "index.html", media_type="text/html")


@router.get("/study/tasks")
async def study_tasks():
    return JSONResponse(json.loads((STUDY_DIR / "tasks.json").read_text()))


@router.post("/study/log")
async def study_log(request: Request):
    event = await request.json()
    if not isinstance(event, dict) or not str(event.get("pid", "")).strip():
        return JSONResponse({"error": "event needs a pid"}, status_code=400)
    event["server_ts"] = time.time()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with _lock, LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    return {"ok": True}
