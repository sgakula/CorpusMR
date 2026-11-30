from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from loguru import logger

from vcmr.config import settings
from vcmr.observability import metrics
from vcmr.indexing.qdrant_store import QdrantStore
from vcmr.ingestion.asr import ASREngine
from vcmr.ingestion.captioner import VisualCaptioner
from vcmr.ingestion.segmenter import VideoSegmenter
from vcmr.ingestion.text_embedder import TextEmbedder
from vcmr.ingestion.visual_encoder import VisualEncoder


class IngestionPipeline:
    """End-to-end offline ingestion: video -> segments -> embeddings -> index."""

    def __init__(self, on_status: Callable[[str, str], None] | None = None):
        self.segmenter = VideoSegmenter()
        self.asr = ASREngine()
        self.captioner = VisualCaptioner(model=settings.captioner_model)
        self.text_embedder = TextEmbedder()
        self.visual_encoder = VisualEncoder()
        self.store = QdrantStore()
        self._on_status = on_status

    def _report(self, video_id: str, stage: str, message: str):
        logger.info(f"[{video_id}] {stage}: {message}")
        if self._on_status:
            self._on_status("processing", f"{stage}: {message}")

    def _embed_and_index(
        self, video_id: str, video_path: Path, events: list, subclips: list,
        user_id: str | None = None,
    ) -> dict:
        """Steps 4-6: embed events + subclips in parallel, upsert to Qdrant in parallel."""
        from concurrent.futures import ThreadPoolExecutor

        t0 = time.perf_counter()
        text_embeddings = {}
        visual_embeddings = {}

        if settings.clip_enabled:
            self._report(video_id, "Embedding", f"Text + Visual embedding in parallel...")
            with ThreadPoolExecutor(max_workers=2) as executor:
                text_future = executor.submit(self.text_embedder.embed_events, events)
                visual_future = executor.submit(self.visual_encoder.encode_subclips, video_path, subclips)
                text_embeddings = text_future.result()
                visual_embeddings = visual_future.result()
        else:
            self._report(video_id, "Embedding", f"Text-embedding {len(events)} events...")
            text_embeddings = self.text_embedder.embed_events(events)
        metrics.put_timing("ingestion_embed", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        self._report(video_id, "Indexing", "Upserting to Qdrant...")
        self.store.upsert_events(events, text_embeddings, user_id=user_id)
        if settings.clip_enabled and visual_embeddings:
            self.store.upsert_subclips(subclips, visual_embeddings, user_id=user_id)
        metrics.put_timing("ingestion_index", (time.perf_counter() - t0) * 1000)

        return {
            "text_embeddings": len(text_embeddings),
            "visual_embeddings": len(visual_embeddings),
        }

    def ingest_video(self, video_path: str | Path, video_id: str | None = None, user_id: str | None = None) -> dict:
        video_path = Path(video_path)
        if video_id is None:
            video_id = video_path.stem

        ingest_start = time.perf_counter()
        checkpoint_path = Path(settings.segments_dir) / f"{video_id}.checkpoint.json"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = self._load_checkpoint(checkpoint_path)

        if checkpoint.get("completed"):
            logger.info(f"[{video_id}] Found completed checkpoint, skipping to re-indexing")
            events = [self._dict_to_event(d) for d in checkpoint["events"]]
            subclips = [self._dict_to_subclip(d) for d in checkpoint["subclips"]]
            embed_counts = self._embed_and_index(video_id, video_path, events, subclips, user_id=user_id)
            checkpoint["completed_at"] = time.time()
            self._save_checkpoint(checkpoint_path, checkpoint)
            total_sec = time.perf_counter() - ingest_start
            summary = {
                "video_id": video_id,
                "events": len(events),
                "subclips": len(subclips),
                **embed_counts,
                "total_duration_sec": round(total_sec, 2),
                "from_checkpoint": True,
            }
            self._report(video_id, "Done", f"Re-indexed from checkpoint: {summary}")
            metrics.put_timing("ingestion_total", total_sec * 1000, dimensions={"video_id": video_id})
            metrics.flush()
            return summary

        # 1. Segment
        t0 = time.perf_counter()
        if "events" not in checkpoint:
            self._report(video_id, "Segmenting", "Detecting scenes and creating sub-clips...")
            events, subclips = self.segmenter.segment_video(video_path, video_id)
            checkpoint["events"] = [self._event_to_dict(e) for e in events]
            checkpoint["subclips"] = [self._subclip_to_dict(sc) for sc in subclips]
            self._save_checkpoint(checkpoint_path, checkpoint)
        else:
            events = [self._dict_to_event(d) for d in checkpoint["events"]]
            subclips = [self._dict_to_subclip(d) for d in checkpoint["subclips"]]
            self._report(video_id, "Segmenting", f"Restored {len(events)} events from checkpoint")

        self._report(video_id, "Segmenting", f"{len(events)} events, {len(subclips)} sub-clips")
        metrics.put_timing("ingestion_segment", (time.perf_counter() - t0) * 1000)

        if settings.gemini_asr:
            # Combined ASR + Captioning via Gemini (single call per event)
            t0 = time.perf_counter()
            if "caption_done" not in checkpoint:
                self._report(video_id, "Caption+ASR", f"Gemini caption+transcribe {len(events)} events...")
                self.captioner.caption_and_transcribe_events(video_path, events)
                checkpoint["events"] = [self._event_to_dict(e) for e in events]
                checkpoint["asr_done"] = True
                checkpoint["caption_done"] = True
                self._save_checkpoint(checkpoint_path, checkpoint)
            else:
                self._report(video_id, "Caption+ASR", "Restored from checkpoint")
            metrics.put_timing("ingestion_caption_asr", (time.perf_counter() - t0) * 1000)
        else:
            # 2. ASR (Whisper)
            t0 = time.perf_counter()
            if "asr_done" not in checkpoint:
                self._report(video_id, "ASR", "Transcribing audio...")
                transcript_segments = self.asr.transcribe(video_path)
                self.asr.assign_transcripts_to_events(transcript_segments, events)
                checkpoint["events"] = [self._event_to_dict(e) for e in events]
                checkpoint["asr_done"] = True
                self._save_checkpoint(checkpoint_path, checkpoint)
            else:
                self._report(video_id, "ASR", "Restored from checkpoint")
            metrics.put_timing("ingestion_asr", (time.perf_counter() - t0) * 1000)

            # 3. Visual captioning
            t0 = time.perf_counter()
            if "caption_done" not in checkpoint:
                self._report(video_id, "Captioning", f"Captioning {len(events)} events...")
                self.captioner.caption_events(video_path, events)
                checkpoint["events"] = [self._event_to_dict(e) for e in events]
                checkpoint["caption_done"] = True
                self._save_checkpoint(checkpoint_path, checkpoint)
            else:
                self._report(video_id, "Captioning", "Restored from checkpoint")
            metrics.put_timing("ingestion_caption", (time.perf_counter() - t0) * 1000)

        # 4-6. Embed and index
        embed_counts = self._embed_and_index(video_id, video_path, events, subclips, user_id=user_id)

        # Mark checkpoint as completed
        if settings.checkpoint_retain:
            checkpoint["completed"] = True
            checkpoint["completed_at"] = time.time()
            self._save_checkpoint(checkpoint_path, checkpoint)
        else:
            checkpoint_path.unlink(missing_ok=True)

        total_sec = time.perf_counter() - ingest_start
        summary = {
            "video_id": video_id,
            "events": len(events),
            "subclips": len(subclips),
            **embed_counts,
            "total_duration_sec": round(total_sec, 2),
        }
        self._report(video_id, "Done", f"Ingested: {summary}")
        metrics.put_timing("ingestion_total", total_sec * 1000, dimensions={"video_id": video_id})
        metrics.flush()
        return summary

    def ingest_directory(
        self,
        directory: str | Path,
        extensions: tuple = (".mp4", ".mkv", ".avi", ".mov"),
    ) -> list[dict]:
        directory = Path(directory)
        video_files = sorted(
            f for f in directory.iterdir() if f.suffix.lower() in extensions
        )
        logger.info(f"Found {len(video_files)} videos in {directory}")

        results = []
        for i, video_path in enumerate(video_files):
            logger.info(f"[{i + 1}/{len(video_files)}] Ingesting {video_path.name}")
            try:
                summary = self.ingest_video(video_path)
                results.append(summary)
            except Exception:
                logger.exception(f"Failed to ingest {video_path}")
                results.append({"video_id": video_path.stem, "error": True})
        return results

    # ── Checkpoint helpers ───────────────────────────────────

    @staticmethod
    def _load_checkpoint(path: Path) -> dict:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                return {}
        return {}

    @staticmethod
    def _save_checkpoint(path: Path, data: dict) -> None:
        path.write_text(json.dumps(data, default=str))

    @staticmethod
    def _event_to_dict(e) -> dict:
        return {
            "video_id": e.video_id,
            "event_id": e.event_id,
            "start_sec": e.start_sec,
            "end_sec": e.end_sec,
            "caption": e.caption,
            "transcript": e.transcript,
            "subclip_ids": e.subclip_ids,
        }

    @staticmethod
    def _dict_to_event(d: dict):
        from vcmr.models import Event

        return Event(
            video_id=d["video_id"],
            event_id=d["event_id"],
            start_sec=d["start_sec"],
            end_sec=d["end_sec"],
            caption=d.get("caption", ""),
            transcript=d.get("transcript", ""),
            subclip_ids=d.get("subclip_ids", []),
        )

    @staticmethod
    def _subclip_to_dict(sc) -> dict:
        return {
            "video_id": sc.video_id,
            "subclip_id": sc.subclip_id,
            "event_id": sc.event_id,
            "start_sec": sc.start_sec,
            "end_sec": sc.end_sec,
        }

    @staticmethod
    def _dict_to_subclip(d: dict):
        from vcmr.models import SubClip

        return SubClip(
            video_id=d["video_id"],
            subclip_id=d["subclip_id"],
            event_id=d["event_id"],
            start_sec=d["start_sec"],
            end_sec=d["end_sec"],
        )
