import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from loguru import logger

from vcmr import progress
from vcmr.api import gpu
from vcmr.api.auth import get_current_user
from vcmr.api.schemas import ClarifyPrompt, MomentResult, QueryRequest, QueryResponse
from vcmr.api.upload import local_router as local_upload_router
from vcmr.api.upload import router as upload_router
from vcmr.config import settings
from vcmr.observability import RequestIdMiddleware, configure_logging
from vcmr.retrieval.pipeline import RetrievalPipeline


pipeline: RetrievalPipeline | None = None
_s3_client = None
_s3_lock = __import__("threading").Lock()


def _get_s3():
    global _s3_client
    if _s3_client is None:
        with _s3_lock:
            if _s3_client is None:
                kwargs = {"region_name": settings.s3_region}
                if settings.aws_profile:
                    session = boto3.Session(profile_name=settings.aws_profile)
                    _s3_client = session.client("s3", **kwargs)
                else:
                    _s3_client = boto3.client("s3", **kwargs)
    return _s3_client


_VIDEO_ID_RE = __import__("re").compile(r"^[A-Za-z0-9_-]{1,64}$")


def _qdrant_keepalive(stop):
    """Touch a remote Qdrant now and then so a free cloud cluster is not suspended while the demo is up."""
    while not stop.wait(settings.qdrant_keepalive_hours * 3600):
        try:
            pipeline.store.client.count(settings.text_collection, exact=False)
            logger.info("Qdrant keep-alive ok")
        except Exception as e:
            logger.warning(f"Qdrant keep-alive failed: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    configure_logging()
    logger.info("Initializing retrieval pipeline...")
    pipeline = RetrievalPipeline()
    try:
        pipeline.store.ensure_collections()  # a fresh self-hosted Qdrant starts empty
    except Exception:
        logger.exception("Could not create Qdrant collections")
    import threading
    stop = threading.Event()
    if settings.demo_readonly:
        threading.Thread(target=_readonly_listing, daemon=True).start()
    if settings.qdrant_url and settings.qdrant_keepalive_hours > 0:
        threading.Thread(target=_qdrant_keepalive, args=(stop,), daemon=True).start()
    yield
    stop.set()
    logger.info("Shutting down")


app = FastAPI(
    title="VCMR — Video Corpus Moment Retrieval",
    description="Search across video corpora with natural-language queries",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(RequestIdMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["ETag", "X-Request-Id"],
)

if not settings.demo_readonly:
    app.include_router(upload_router)
if not settings.demo_readonly or settings.demo_uploads:
    app.include_router(local_upload_router)


def require_own_video_access():
    """Deleting one's own upload: also allowed in a read-only demo that takes uploads (delete_video checks the owner)."""
    if settings.demo_readonly and not settings.demo_uploads:
        raise HTTPException(status_code=403, detail="This demo is read-only")


def require_writable():
    """Dependency of every route that changes or exposes server state: 403 in the read-only demo."""
    if settings.demo_readonly:
        raise HTTPException(status_code=403, detail="This demo is read-only")

import os as _os  # noqa: E402
if _os.environ.get("VCMR_STUDY") == "1":  # user-study page and logging (study/PROTOCOL.md)
    from vcmr.api.study import router as study_router  # noqa: E402
    app.include_router(study_router)


_index_checked = 0.0


def _search(*args):
    """pipeline.search, after picking up uploads or deletions made through the demo's other server."""
    global _index_checked
    if settings.demo_uploads and time.time() - _index_checked > 10:
        _index_checked = time.time()
        try:
            if pipeline.store.client.count(settings.text_collection, exact=True).count != len(pipeline.bm25_index._payloads):
                pipeline.bm25_index.refresh()
                pipeline.clear_cache()
        except Exception as e:
            logger.warning(f"Index check failed: {e}")
    return pipeline.search(*args)


_progress: OrderedDict[str, list[str]] = OrderedDict()  # recent searches: progress_id -> stages started so far


@app.get("/query/progress/{progress_id}")
async def query_progress(progress_id: str):
    return {"stages": list(_progress.get(progress_id, []))}


@app.post("/query", response_model=QueryResponse)
async def query_videos(request: QueryRequest, user_id: str = Depends(get_current_user)):
    import asyncio
    if settings.demo_readonly:
        limit = settings.demo_max_query_chars
        if len(request.query) > limit or len(request.context or "") > limit:
            raise HTTPException(status_code=422, detail=f"Queries and answers are limited to {limit} characters")
    gpu.wake()
    if settings.demo_activity_file:
        Path(settings.demo_activity_file).touch()
    if request.progress_id:
        stages: list[str] = []
        _progress[request.progress_id] = stages
        while len(_progress) > 500:
            _progress.popitem(last=False)
        progress.callback.set(stages.append)  # to_thread copies the context, so only this search reports here
    outcome = await asyncio.to_thread(
        _search, request.query, request.top_k, user_id,
        request.context, request.context_relation,
    )
    results = outcome.results

    moments = [
        MomentResult(
            video_id=r.video_id,
            start_sec=r.start_sec,
            end_sec=r.end_sec,
            confidence=r.confidence,
            caption=r.caption,
            is_null=r.is_null,
        )
        for r in results
    ]

    is_null = len(moments) == 1 and moments[0].is_null

    return QueryResponse(
        query=request.query,
        results=moments,
        is_null=is_null,
        clarify=ClarifyPrompt(**outcome.clarify) if outcome.clarify else None,
        used_context=outcome.used_context,
        stage_ms=outcome.stage_ms,
        backend=settings.demo_backend,
    )


@app.get("/debug/stage-health", dependencies=[Depends(require_writable)])
async def stage_health(reset: bool = False):
    """Per-stage Gemini call counts: calls, truncated, empty, errors, fallback (see vcmr/llm.py)."""
    from vcmr import llm
    return llm.stage_stats(reset=reset)


@app.get("/videos/{video_id}")
async def serve_video(video_id: str):
    if settings.s3_bucket:
        s3 = _get_s3()

        # Fast path: exact prefix + extension (covers user uploads)
        for ext in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
            s3_key = f"{settings.s3_video_prefix}{video_id}{ext}"
            try:
                s3.head_object(Bucket=settings.s3_bucket, Key=s3_key)
                url = s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": settings.s3_bucket, "Key": s3_key},
                    ExpiresIn=3600,
                )
                return RedirectResponse(url=url)
            except s3.exceptions.ClientError:
                continue

        # Slow path: scan bucket for any key whose filename stem matches video_id
        # (covers benchmark videos stored under different prefixes)
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=settings.s3_bucket):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                stem = key.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                if stem == video_id:
                    url = s3.generate_presigned_url(
                        "get_object",
                        Params={"Bucket": settings.s3_bucket, "Key": key},
                        ExpiresIn=3600,
                    )
                    return RedirectResponse(url=url)

    video_dir = Path(settings.video_dir)
    for ext in (".mp4", ".mkv", ".avi", ".mov", ".webm"):
        path = video_dir / f"{video_id}{ext}"
        if path.exists():
            return FileResponse(path, media_type="video/mp4")

    if settings.video_fallback_url and _VIDEO_ID_RE.match(video_id):
        return RedirectResponse(url=settings.video_fallback_url.format(video_id=video_id))

    return JSONResponse({"error": "Video not found"}, status_code=404)


_listing: list[dict] | None = None
_listing_lock = __import__("threading").Lock()


def _readonly_listing() -> list[dict]:
    """The shared corpus of a read-only demo never changes, so its list is read from the index once."""
    global _listing
    with _listing_lock:
        if _listing is None:
            # The shared corpus only: "shared-only" is not a browser ID, so it owns nothing.
            _listing = pipeline.store.list_indexed_videos(user_id="shared-only")
        return _listing


@app.get("/corpus/videos")
def list_videos(user_id: str = Depends(get_current_user)):
    """List all indexed videos with event/subclip counts."""
    if settings.demo_readonly:
        own = pipeline.store.list_indexed_videos(user_id=user_id, own_only=True) if settings.demo_uploads else []
        return {"videos": own + _readonly_listing()}
    return {"videos": pipeline.store.list_indexed_videos(user_id=user_id)}


@app.get("/corpus/stats")
def corpus_stats(user_id: str = Depends(get_current_user)):
    """Collection info; point counts are those this visitor can see (shared corpus + own uploads)."""
    from qdrant_client.models import Filter
    info = pipeline.store.collection_info()
    for name, d in info.items():
        if d.get("status") != "not_found":
            try:
                d["points_count"] = pipeline.store.client.count(
                    name, count_filter=Filter(must=[pipeline.store._user_condition(user_id)]), exact=True).count
            except Exception:
                pass
    return info


@app.delete("/corpus/videos/{video_id}", dependencies=[Depends(require_own_video_access)])
async def delete_video(video_id: str, user_id: str = Depends(get_current_user)):
    """Remove a video the caller uploaded: Qdrant embeddings, S3 files, DynamoDB job record, local files.

    Only the uploader can delete: nothing is touched unless the video is indexed under the caller's user_id
    (shared-corpus videos have no owner and cannot be deleted through the API)."""
    if not _VIDEO_ID_RE.match(video_id) or not pipeline.store.owns_video(video_id, user_id):
        return JSONResponse({"error": "Video not found"}, status_code=404)
    deleted = {"video_id": video_id, "qdrant": False, "s3": [], "dynamodb": False, "local": []}

    # 1. Delete from Qdrant (both collections)
    pipeline.store.delete_video(video_id, user_id=user_id)
    deleted["qdrant"] = True

    # 2. Delete from S3
    if settings.s3_bucket:
        s3 = _get_s3()
        for ext in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
            s3_key = f"{settings.s3_video_prefix}{video_id}{ext}"
            try:
                s3.delete_object(Bucket=settings.s3_bucket, Key=s3_key)
                deleted["s3"].append(s3_key)
            except Exception:
                pass

    # 3. Delete from DynamoDB
    if settings.use_dynamodb:
        try:
            dynamodb = boto3.resource("dynamodb", region_name=settings.s3_region)
            table = dynamodb.Table(settings.dynamodb_table)
            table.delete_item(Key={"video_id": video_id})
            deleted["dynamodb"] = True
        except Exception:
            pass

    # 4. Delete local video file
    video_dir = Path(settings.video_dir)
    for ext in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
        local_path = video_dir / f"{video_id}{ext}"
        if local_path.exists():
            local_path.unlink()
            deleted["local"].append(str(local_path))

    # 5. Delete checkpoint file
    checkpoint = Path(settings.segments_dir) / f"{video_id}.checkpoint.json"
    if checkpoint.exists():
        checkpoint.unlink()

    # 6. Refresh BM25 index + clear query cache
    pipeline.bm25_index.refresh()
    pipeline.clear_cache()

    logger.info(f"Deleted video {video_id}: {deleted}")
    return deleted


@app.post("/corpus/refresh-bm25", dependencies=[Depends(require_writable)])
async def refresh_bm25():
    """Rebuild BM25 index after external ingestion (e.g. SQS worker)."""
    pipeline.bm25_index.refresh()
    pipeline.clear_cache()
    return {"status": "refreshed", "documents": len(pipeline.bm25_index._payloads)}


@app.get("/config")
def client_config():
    """What the web UI needs to know about this server."""
    return {"readonly": settings.demo_readonly,
            "max_query_chars": settings.demo_max_query_chars if settings.demo_readonly else None,
            "search_seconds": settings.demo_search_seconds or None,
            "uploads": {"max_videos": settings.demo_upload_max_videos, "max_mb": settings.demo_upload_max_mb,
                        "max_minutes": settings.demo_upload_max_sec // 60} if settings.demo_uploads else None,
            "gpu": gpu.status()}


@app.get("/health")
async def health():
    return {"status": "ok"}
