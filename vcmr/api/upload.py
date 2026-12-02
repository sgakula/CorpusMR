from __future__ import annotations

import asyncio
import re
import threading
import uuid
from pathlib import Path

import boto3
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from loguru import logger
from pydantic import BaseModel

from vcmr.api.auth import get_current_user
from vcmr.config import settings

router = APIRouter(prefix="/upload", tags=["upload"])
local_router = APIRouter(prefix="/upload", tags=["upload"])  # server-side uploads only (all the public demo mounts)


# ── Job tracker (DynamoDB on AWS, in-memory locally) ─────────


class _InMemoryJobStore:
    def __init__(self):
        self._jobs: dict[str, dict] = {}

    def set(self, video_id: str, status: str, message: str = ""):
        self._jobs[video_id] = {"status": status, "message": message}

    def get(self, video_id: str) -> dict | None:
        return self._jobs.get(video_id)


class _DynamoJobStore:
    def __init__(self):
        self._table = None

    def _get_table(self):
        if self._table is None:
            dynamodb = boto3.resource("dynamodb", region_name=settings.s3_region)
            self._table = dynamodb.Table(settings.dynamodb_table)
        return self._table

    def set(self, video_id: str, status: str, message: str = ""):
        self._get_table().put_item(Item={
            "video_id": video_id,
            "status": status,
            "message": message,
        })

    def get(self, video_id: str) -> dict | None:
        resp = self._get_table().get_item(Key={"video_id": video_id})
        return resp.get("Item")


def _get_job_store():
    if settings.use_dynamodb:
        return _DynamoJobStore()
    return _InMemoryJobStore()


job_store = _get_job_store()


# ── S3 client helper ─────────────────────────────────────────


def _s3_client():
    kwargs = {"region_name": settings.s3_region}
    if settings.aws_profile:
        session = boto3.Session(profile_name=settings.aws_profile)
        return session.client("s3", **kwargs)
    return boto3.client("s3", **kwargs)


# ── Schemas ──────────────────────────────────────────────────


class InitiateUploadRequest(BaseModel):
    filename: str
    content_type: str = "video/mp4"
    file_size: int


class InitiateUploadResponse(BaseModel):
    upload_id: str
    video_id: str
    s3_key: str
    part_count: int
    chunk_size: int


class PresignedPartRequest(BaseModel):
    upload_id: str
    s3_key: str
    part_number: int


class PresignedPartResponse(BaseModel):
    url: str
    part_number: int


class CompleteUploadRequest(BaseModel):
    upload_id: str
    s3_key: str
    video_id: str
    parts: list[dict]


class IngestStatusResponse(BaseModel):
    video_id: str
    status: str
    message: str = ""


class AbortUploadRequest(BaseModel):
    upload_id: str
    s3_key: str


class TriggerIngestRequest(BaseModel):
    video_id: str
    s3_key: str


# ── Multipart upload flow ────────────────────────────────────

CHUNK_SIZE = 50 * 1024 * 1024


@router.post("/initiate", response_model=InitiateUploadResponse)
async def initiate_upload(req: InitiateUploadRequest, user_id: str = Depends(get_current_user)):
    if not settings.s3_bucket:
        raise HTTPException(status_code=500, detail="S3 bucket not configured")

    video_id = f"{uuid.uuid4().hex[:12]}_{Path(req.filename).stem}"
    s3_key = f"{settings.s3_video_prefix}{video_id}{Path(req.filename).suffix}"

    s3 = _s3_client()
    response = s3.create_multipart_upload(
        Bucket=settings.s3_bucket,
        Key=s3_key,
        ContentType=req.content_type,
    )
    upload_id = response["UploadId"]
    part_count = max(1, -(-req.file_size // CHUNK_SIZE))

    logger.info(f"Initiated multipart upload: {video_id} ({part_count} parts)")

    return InitiateUploadResponse(
        upload_id=upload_id,
        video_id=video_id,
        s3_key=s3_key,
        part_count=part_count,
        chunk_size=CHUNK_SIZE,
    )


@router.post("/presign-part", response_model=PresignedPartResponse)
async def presign_part(req: PresignedPartRequest):
    s3 = _s3_client()
    url = s3.generate_presigned_url(
        "upload_part",
        Params={
            "Bucket": settings.s3_bucket,
            "Key": req.s3_key,
            "UploadId": req.upload_id,
            "PartNumber": req.part_number,
        },
        ExpiresIn=3600,
    )
    return PresignedPartResponse(url=url, part_number=req.part_number)


@router.post("/complete")
async def complete_upload(req: CompleteUploadRequest, user_id: str = Depends(get_current_user)):
    """Complete S3 multipart upload and automatically trigger ingestion."""
    s3 = _s3_client()
    s3.complete_multipart_upload(
        Bucket=settings.s3_bucket,
        Key=req.s3_key,
        UploadId=req.upload_id,
        MultipartUpload={"Parts": req.parts},
    )

    logger.info(f"Upload complete: {req.video_id} -> s3://{settings.s3_bucket}/{req.s3_key}")

    job_store.set(req.video_id, "processing", "Upload complete, starting ingestion...")

    _start_ingestion(req.video_id, req.s3_key, user_id)

    return {"video_id": req.video_id, "status": "processing"}


@router.post("/abort")
async def abort_upload(req: AbortUploadRequest):
    s3 = _s3_client()
    s3.abort_multipart_upload(
        Bucket=settings.s3_bucket,
        Key=req.s3_key,
        UploadId=req.upload_id,
    )
    return {"status": "aborted"}


# ── Ingestion ────────────────────────────────────────────────


def _send_sqs_message(video_id: str, s3_key: str, user_id: str | None = None):
    """Send ingestion job to SQS queue."""
    import json

    sqs = boto3.client("sqs", region_name=settings.sqs_region)
    sqs.send_message(
        QueueUrl=settings.sqs_queue_url,
        MessageBody=json.dumps({"video_id": video_id, "s3_key": s3_key, "user_id": user_id}),
    )
    logger.info(f"Sent SQS message for {video_id}")


_INGESTION = None
_INGEST_LOCK = threading.Lock()


def _ingest_local_file(video_id: str, local_path: Path, user_id: str | None = None):
    """Ingest a video already on local disk, update the job store, refresh BM25 and the query cache.

    One ingestion pipeline (and its loaded models) is reused; uploads are ingested one at a time.
    """
    global _INGESTION

    def on_status(status: str, message: str):
        job_store.set(video_id, status, message)

    from vcmr.ingestion.pipeline import IngestionPipeline

    with _INGEST_LOCK:
        if _INGESTION is None:
            _INGESTION = IngestionPipeline()
            _INGESTION.store.ensure_collections()
        _INGESTION._on_status = on_status
        _INGESTION.ingest_video(local_path, video_id=video_id, user_id=user_id)

    job_store.set(video_id, "completed", "Video ingested and indexed successfully")
    logger.info(f"Ingestion completed: {video_id}")

    from vcmr.api.app import pipeline
    if pipeline and hasattr(pipeline, "bm25_index"):
        pipeline.bm25_index.refresh()
        pipeline.clear_cache()
        logger.info("BM25 index refreshed after ingestion")


def _start_ingestion(video_id: str, s3_key: str, user_id: str | None = None):
    """Start ingestion via SQS (if configured) or background thread."""

    if settings.sqs_queue_url:
        _send_sqs_message(video_id, s3_key, user_id)
        return

    def _run():
        try:
            s3 = _s3_client()
            local_dir = Path(settings.video_dir)
            local_dir.mkdir(parents=True, exist_ok=True)

            suffix = Path(s3_key).suffix
            local_path = local_dir / f"{video_id}{suffix}"

            job_store.set(video_id, "processing", "Downloading from S3...")
            s3.download_file(settings.s3_bucket, s3_key, str(local_path))
            _ingest_local_file(video_id, local_path, user_id)
        except Exception as e:
            logger.exception(f"Ingestion failed: {video_id}")
            job_store.set(video_id, "failed", str(e))

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()


# ── Local mode (no S3): direct upload to the server's video folder ──

_pending: dict[str, str] = {}  # uploads being ingested: video_id -> user_id
_GUEST_ID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")
_UPLOAD_NAME_RE = re.compile(r"^[0-9a-f]{12}_")  # how upload_local names files; the shared videos are named v_...


def _check_demo_upload(user_id: str) -> None:
    """Raise the reason this visitor cannot upload another video to the public demo now."""
    from vcmr import llm
    from vcmr.api.app import pipeline
    if not _GUEST_ID_RE.match(user_id):  # requests without a browser ID share one name, so they would not be private
        raise HTTPException(status_code=403, detail="Uploads need a browser ID")
    if llm.ledger.total() >= settings.demo_upload_budget_usd:
        raise HTTPException(status_code=503, detail="This demo's upload budget is used up; searching still works")
    if len(_pending) >= 3:
        raise HTTPException(status_code=429, detail="Other uploads are being processed; please try again in a few minutes")
    stored = sum(bool(_UPLOAD_NAME_RE.match(p.name)) for p in Path(settings.video_dir).iterdir())
    if stored >= settings.demo_upload_max_total:
        raise HTTPException(status_code=503, detail="This demo's upload space is full; searching still works")
    own = {v["video_id"] for v in pipeline.store.list_indexed_videos(user_id=user_id, own_only=True)}
    own |= {v for v, u in list(_pending.items()) if u == user_id}
    if len(own) >= settings.demo_upload_max_videos:
        raise HTTPException(status_code=403, detail=f"Each visitor can keep {settings.demo_upload_max_videos} videos; "
                                                    "delete one in the Corpus tab first")


def _duration_problem(path: Path) -> str | None:
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps, frames = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    readable = cap.read()[0]
    cap.release()
    if not readable or fps <= 0 or frames <= 0:
        return "This file could not be read as a video"
    if frames / fps > settings.demo_upload_max_sec:
        return f"Videos are limited to {settings.demo_upload_max_sec // 60} minutes in this demo"
    return None


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


@local_router.get("/mode")
async def upload_mode():
    """"s3" when uploads go to S3 via presigned URLs, "local" when the server stores them itself."""
    return {"mode": "s3" if settings.s3_bucket else "local"}


@local_router.post("/local")
async def upload_local(file: UploadFile = File(...), user_id: str = Depends(get_current_user)):
    if settings.s3_bucket:
        raise HTTPException(status_code=400, detail="This server uses S3 uploads (/upload/initiate)")
    name = Path(file.filename or "video.mp4")
    suffix = name.suffix.lower()
    if suffix not in VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type {suffix or '(none)'}")
    if settings.demo_uploads:
        await asyncio.to_thread(_check_demo_upload, user_id)
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", name.stem)[:40] or "video"
    video_id = f"{uuid.uuid4().hex[:12]}_{stem}"

    local_dir = Path(settings.video_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    dest = local_dir / f"{video_id}{suffix}"
    size, limit = 0, settings.demo_upload_max_mb * 1024 * 1024 if settings.demo_uploads else 0
    with dest.open("wb") as out:
        while chunk := await file.read(8 * 1024 * 1024):
            size += len(chunk)
            if limit and size > limit:
                break
            out.write(chunk)
    problem = None
    if limit and size > limit:
        problem = f"Videos are limited to {settings.demo_upload_max_mb} MB in this demo"
    elif settings.demo_uploads:
        problem = await asyncio.to_thread(_duration_problem, dest)
    if problem:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=problem)
    logger.info(f"Local upload saved: {dest} ({dest.stat().st_size} bytes)")

    job_store.set(video_id, "processing", "Upload received, starting ingestion")
    _pending[video_id] = user_id

    def _run():
        try:
            _ingest_local_file(video_id, dest, user_id)
        except Exception as e:
            logger.exception(f"Ingestion failed: {video_id}")
            job_store.set(video_id, "failed", "Ingestion failed" if settings.demo_uploads else str(e))
            if settings.demo_uploads:
                dest.unlink(missing_ok=True)
        finally:
            _pending.pop(video_id, None)

    threading.Thread(target=_run, daemon=True).start()
    return {"video_id": video_id, "status": "processing"}


@router.post("/ingest")
async def trigger_ingest(req: TriggerIngestRequest, user_id: str = Depends(get_current_user)):
    """Manually trigger ingestion (also called by the S3 Lambda trigger)."""
    job_store.set(req.video_id, "processing", "Ingestion triggered")
    _start_ingestion(req.video_id, req.s3_key, user_id)
    return {"video_id": req.video_id, "status": "processing"}


@local_router.get("/status/{video_id}", response_model=IngestStatusResponse)
async def ingestion_status(video_id: str, _: str = Depends(get_current_user)):
    job = job_store.get(video_id)
    if not job:
        raise HTTPException(status_code=404, detail="No ingestion job found for this video")
    return IngestStatusResponse(
        video_id=video_id,
        status=job["status"],
        message=job.get("message", ""),
    )
