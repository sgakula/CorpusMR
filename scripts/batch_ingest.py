"""Batch ingestion for benchmark corpora, in stages, producing the same index as scripts/ingest.py.

The per-video pipeline runs segment -> caption -> embed -> index one video at a time, so CPU-bound CLIP
encoding and network-bound Gemini captioning never overlap. For a benchmark corpus this script splits them:

  caption       segment + Gemini caption/transcript for many videos concurrently (checkpointed)
  caption-batch the same through the Gemini Batch API at half price (results within ~24 h, usually minutes)
  index-text    BGE-embed event captions and upsert them (enough for text-only search and evaluation)
  index-visual  CLIP-encode 5 s sub-clips and upsert them (slow on CPU; can run later)

Checkpoints use the same format as vcmr/ingestion/pipeline.py, so the regular pipeline can resume them.

Usage:
  python scripts/batch_ingest.py caption      data/benchmarks/anetcaps/videos --workers 4
  python scripts/batch_ingest.py index-text   data/benchmarks/anetcaps/videos
  python scripts/batch_ingest.py index-visual data/benchmarks/anetcaps/videos
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger  # noqa: E402

from vcmr import llm  # noqa: E402
from vcmr.config import settings  # noqa: E402
from vcmr.ingestion.pipeline import IngestionPipeline as P  # noqa: E402

EXTS = (".mp4", ".mkv", ".avi", ".mov", ".webm")


def ckpt_path(video_id: str) -> Path:
    return Path(settings.segments_dir) / f"{video_id}.checkpoint.json"


def load(video_id: str) -> dict:
    return P._load_checkpoint(ckpt_path(video_id))


def save(video_id: str, data: dict) -> None:
    ckpt_path(video_id).parent.mkdir(parents=True, exist_ok=True)
    P._save_checkpoint(ckpt_path(video_id), data)


def stage_caption(videos: list[Path], workers: int) -> dict:
    from vcmr.ingestion.captioner import VisualCaptioner
    from vcmr.ingestion.segmenter import VideoSegmenter

    seg, cap = VideoSegmenter(), VisualCaptioner(model=settings.captioner_model)

    def one(path: Path) -> dict:
        vid = path.stem
        ck = load(vid)
        if ck.get("caption_done"):
            return {"video_id": vid, "skipped": True, "events": len(ck["events"])}
        t0 = time.perf_counter()
        if "events" not in ck:
            events, subclips = seg.segment_video(path, vid)
            ck["events"] = [P._event_to_dict(e) for e in events]
            ck["subclips"] = [P._subclip_to_dict(s) for s in subclips]
            save(vid, ck)
        events = [P._dict_to_event(d) for d in ck["events"]]
        cap.caption_and_transcribe_events(path, events)
        ck["events"] = [P._event_to_dict(e) for e in events]
        ck["asr_done"] = ck["caption_done"] = True
        save(vid, ck)
        return {"video_id": vid, "events": len(events), "captioned": sum(1 for e in events if e.caption),
                "transcribed": sum(1 for e in events if e.transcript), "sec": round(time.perf_counter() - t0, 1)}

    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, p): p for p in videos}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:
                logger.exception(f"caption failed for {futs[f].stem}")
                r = {"video_id": futs[f].stem, "error": str(e)}
            out.append(r)
            logger.info(f"[{i}/{len(videos)}] {r}")
    return {"videos": out}


def stage_caption_batch(videos: list[Path], workers: int, chunk: int = 1500, poll_sec: int = 30, max_videos: int = 0, max_usd: float = 0) -> dict:
    """Caption + transcribe every event with the Gemini Batch API (50% of the standard price).

    Each video is uploaded once to the Files API; every event is one request that references the upload
    with start/end offsets, so no per-clip transcoding is needed. Requests go in inline batch jobs of up to
    ``chunk`` requests. Costs are checked against the ledger cap before submission and charged per response.
    Requests that fail in the batch are retried once through the standard API.
    """
    import google.genai as genai
    from google.genai import types

    from vcmr.ingestion.captioner import CAPTION_PROMPT, COMBINED_PROMPT, SYSTEM_INSTRUCTION, VisualCaptioner
    from vcmr.ingestion.segmenter import VideoSegmenter

    client = genai.Client(api_key=settings.gemini_api_key)
    seg = VideoSegmenter()
    todo = [p for p in videos if not load(p.stem).get("caption_done")]
    if max_videos:  # the Files API holds ~20 GB per project, so large collections go in several calls
        todo = todo[:max_videos]
    logger.info(f"batch captioning {len(todo)} of {len(videos)} videos")

    # 1. Segment (CPU, parallel) and checkpoint the events.
    def segment(path: Path):
        ck = load(path.stem)
        if "events" not in ck:
            events, subclips = seg.segment_video(path, path.stem)
            ck["events"] = [P._event_to_dict(e) for e in events]
            ck["subclips"] = [P._subclip_to_dict(s) for s in subclips]
            save(path.stem, ck)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(segment, todo))

    # 2. Estimate cost and check the cap before uploading anything.
    events = {p.stem: load(p.stem)["events"] for p in todo}
    n_req = sum(len(v) for v in events.values())
    video_sec = sum(min(e["end_sec"] - e["start_sec"], settings.max_event_sec) for v in events.values() for e in v)
    est = (video_sec * 90 + n_req * 700) * settings.llm_price_input_per_m / 1e6 + n_req * 300 * settings.llm_price_output_per_m / 1e6
    est *= settings.llm_batch_discount
    logger.info(f"{n_req} requests, {video_sec / 3600:.2f} h of video, estimated ${est:.2f} at batch price")
    llm.ledger.check("caption_batch", est)
    if max_usd and est > max_usd:
        raise SystemExit(f"estimated ${est:.2f} exceeds --max-usd {max_usd}; nothing uploaded")

    # 3. Upload videos (parallel) and wait until they are processed.
    def upload(path: Path):
        f = client.files.upload(file=str(path), config={"mime_type": "video/mp4"})
        while f.state and str(f.state).endswith("PROCESSING"):
            time.sleep(3)
            f = client.files.get(name=f.name)
        if not str(f.state).endswith("ACTIVE"):
            raise RuntimeError(f"upload of {path.name} ended in state {f.state}")
        return path.stem, f
    with ThreadPoolExecutor(max_workers=8) as ex:
        uploads = dict(ex.map(upload, todo))
    logger.info(f"uploaded {len(uploads)} videos")

    tc, head = llm.thinking_config(settings.captioner_model, settings.captioner_thinking_budget, settings.captioner_thinking_level)
    prompt = CAPTION_PROMPT + "\n\n" + COMBINED_PROMPT
    reqs = []
    for vid, evs in events.items():
        for e in evs:
            end = min(e["end_sec"], e["start_sec"] + settings.max_event_sec)
            reqs.append(types.InlinedRequest(
                contents=[types.Content(role="user", parts=[
                    types.Part(file_data=types.FileData(file_uri=uploads[vid].uri, mime_type="video/mp4"),
                               video_metadata=types.VideoMetadata(start_offset=f"{e['start_sec']:.3f}s", end_offset=f"{end:.3f}s")),
                    types.Part.from_text(text=prompt)])],
                config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0.1, thinking_config=tc,
                                                   max_output_tokens=settings.captioner_max_output_tokens + head),
                metadata={"key": f"{vid}|{e['event_id']}"}))

    # 4. Submit in chunks, poll, collect.
    results: dict[str, str] = {}
    failed: list[str] = []
    spent = 0.0
    jobs = []
    for i in range(0, len(reqs), chunk):
        part = reqs[i:i + chunk]
        job = client.batches.create(model=settings.captioner_model, src=part,
                                    config={"display_name": f"corpusmr-caption-{i // chunk}"})
        jobs.append((job, [r.metadata["key"] for r in part]))
        logger.info(f"submitted {job.name} with {len(part)} requests")
    done_states = ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED")
    for job, keys in jobs:
        while str(job.state).split(".")[-1] not in done_states:
            time.sleep(poll_sec)
            job = client.batches.get(name=job.name)
        logger.info(f"{job.name}: {job.state}")
        responses = (job.dest.inlined_responses if job.dest else None) or []
        seen = set()
        for pos, r in enumerate(responses):
            # Match on the request's metadata key; fall back to position if the API drops metadata.
            key = (r.metadata or {}).get("key") or (keys[pos] if pos < len(keys) else None)
            if key is None:
                continue
            seen.add(key)
            if r.response is not None and (r.response.text or "").strip():
                spent += llm.ledger.charge("caption_batch", settings.captioner_model, r.response.usage_metadata, batch=True)
                results[key] = r.response.text.strip()
                llm.record("caption_batch", "calls")
            else:
                if r.response is not None:
                    spent += llm.ledger.charge("caption_batch", settings.captioner_model, r.response.usage_metadata, batch=True)
                failed.append(key)
                llm.record("caption_batch", "failed")
        failed.extend(k for k in keys if k not in seen)
    logger.info(f"batch done: {len(results)} ok, {len(failed)} failed, ${spent:.3f} charged")

    # 5. Retry failures through the standard API (clip extraction as in the per-video pipeline).
    if failed:
        cap = VisualCaptioner(model=settings.captioner_model)
        by_key = {f"{vid}|{e['event_id']}": (vid, e) for vid, evs in events.items() for e in evs}
        paths = {p.stem: p for p in todo}

        def retry(key):
            vid, e = by_key[key]
            ev = P._dict_to_event(e)
            caption, transcript = cap.caption_and_transcribe_event(paths[vid], ev)
            return key, caption, transcript
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for key, caption, transcript in ex.map(retry, failed):
                if caption:
                    results[key] = f"CAPTION: {caption}\nTRANSCRIPT: {transcript or 'NO DIALOGUE'}"

    # 6. Write captions into checkpoints and clean up uploads.
    out = []
    for vid, evs in events.items():
        ck = load(vid)
        n_cap = n_tr = 0
        for e in ck["events"]:
            text = results.get(f"{vid}|{e['event_id']}", "")
            e["caption"], e["transcript"] = VisualCaptioner._parse_combined_response(text)
            n_cap += bool(e["caption"])
            n_tr += bool(e["transcript"])
        ck["asr_done"] = ck["caption_done"] = True
        save(vid, ck)
        out.append({"video_id": vid, "events": len(ck["events"]), "captioned": n_cap, "transcribed": n_tr})
    for f in uploads.values():
        try:
            client.files.delete(name=f.name)
        except Exception:
            pass
    return {"videos": out, "requests": len(reqs), "batch_failed": len(failed), "charged_usd": round(spent, 4),
            "estimated_usd": round(est, 4)}


def stage_index(videos: list[Path], visual: bool) -> dict:
    from vcmr.indexing.qdrant_store import QdrantStore

    store = QdrantStore()
    store.ensure_collections()
    if visual:
        from vcmr.ingestion.visual_encoder import VisualEncoder
        enc = VisualEncoder()
    else:
        from vcmr.ingestion.text_embedder import TextEmbedder
        enc = TextEmbedder()

    out = []
    for i, path in enumerate(videos, 1):
        vid = path.stem
        ck = load(vid)
        if not ck.get("caption_done"):
            logger.warning(f"{vid}: not captioned yet, skipping")
            continue
        flag = "visual_indexed" if visual else "text_indexed"
        if ck.get(flag):
            continue
        t0 = time.perf_counter()
        if visual:
            subclips = [P._dict_to_subclip(d) for d in ck["subclips"]]
            store.upsert_subclips(subclips, enc.encode_subclips(path, subclips))
            n = len(subclips)
        else:
            events = [P._dict_to_event(d) for d in ck["events"]]
            store.upsert_events(events, enc.embed_events(events))
            n = len(events)
        ck[flag] = True
        if ck.get("text_indexed") and ck.get("visual_indexed"):
            ck["completed"] = True
        save(vid, ck)
        out.append({"video_id": vid, "items": n, "sec": round(time.perf_counter() - t0, 1)})
        logger.info(f"[{i}/{len(videos)}] {flag} {vid}: {n} items in {out[-1]['sec']}s")
    return {"videos": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["caption", "caption-batch", "index-text", "index-visual"])
    ap.add_argument("video_dir")
    ap.add_argument("--workers", type=int, default=4, help="videos captioned concurrently")
    ap.add_argument("--log", default=None)
    ap.add_argument("--max-videos", type=int, default=0, help="caption-batch: at most this many uncaptioned videos")
    ap.add_argument("--max-usd", type=float, default=0, help="caption-batch: abort before uploading if the estimate exceeds this")
    ap.add_argument("--tag", default="", help="suffix for the result file (results/naacl/batch_<stage><tag>.json)")
    args = ap.parse_args()
    if args.log:
        logger.remove()
        logger.add(args.log, level="INFO", enqueue=True)

    videos = sorted(p for p in Path(args.video_dir).iterdir() if p.suffix.lower() in EXTS)
    t0 = time.time()
    if args.stage == "caption":
        res = stage_caption(videos, args.workers)
    elif args.stage == "caption-batch":
        res = stage_caption_batch(videos, args.workers, max_videos=args.max_videos, max_usd=args.max_usd)
    else:
        res = stage_index(videos, visual=args.stage == "index-visual")
    res.update({"stage": args.stage, "n_videos": len(videos), "wall_sec": round(time.time() - t0, 1),
                "stage_health": llm.stage_stats(), "captioner_model": settings.captioner_model})
    out = Path("results/naacl") / f"batch_{args.stage}{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    logger.info(f"DONE {args.stage}: {len(res['videos'])} videos in {res['wall_sec']}s; health {res['stage_health']}")
    print(f"DONE {args.stage}: {len(res['videos'])} videos in {res['wall_sec']}s")


if __name__ == "__main__":
    main()
