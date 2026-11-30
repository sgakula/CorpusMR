from __future__ import annotations

import math
from pathlib import Path

import cv2
from loguru import logger
from scenedetect import ContentDetector, SceneManager, open_video

from vcmr.config import settings
from vcmr.models import Event, SubClip


class VideoSegmenter:
    """Segments videos into events (scene-based) and fixed sub-clips on a shared clock."""

    def __init__(self, subclip_duration: float = settings.subclip_duration_sec):
        self.subclip_duration = subclip_duration

    def detect_scenes(self, video_path: str | Path) -> list[tuple[float, float]]:
        video = open_video(str(video_path))
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=settings.scene_threshold))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            cap = cv2.VideoCapture(str(video_path))
            duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            return [(0.0, duration)]

        return [(s[0].get_seconds(), s[1].get_seconds()) for s in scene_list]

    def create_subclips(
        self, video_id: str, event: Event
    ) -> list[SubClip]:
        n_clips = max(1, math.ceil(event.duration / self.subclip_duration))
        clip_dur = event.duration / n_clips
        subclips = []
        for i in range(n_clips):
            start = event.start_sec + i * clip_dur
            end = start + clip_dur
            sc = SubClip(
                video_id=video_id,
                subclip_id=f"{event.event_id}_sc{i:04d}",
                event_id=event.event_id,
                start_sec=round(start, 3),
                end_sec=round(end, 3),
            )
            subclips.append(sc)
        return subclips

    @staticmethod
    def normalize_scenes(
        scenes: list[tuple[float, float]],
        min_sec: float = settings.min_event_sec,
        max_sec: float = settings.max_event_sec,
    ) -> list[tuple[float, float]]:
        """Merge cuts shorter than ``min_sec`` into the next one, then split anything longer than ``max_sec``.

        Splitting matters because the captioner sends at most ``max_event_sec`` of video per event: before
        this, the tail of every long scene was never captioned (27% of benchmark video time).
        """
        merged: list[list[float]] = []
        for start, end in scenes:
            if merged and min_sec > 0 and (merged[-1][1] - merged[-1][0]) < min_sec:
                merged[-1][1] = end
            else:
                merged.append([start, end])
        if len(merged) > 1 and min_sec > 0 and (merged[-1][1] - merged[-1][0]) < min_sec:
            last = merged.pop()
            merged[-1][1] = last[1]

        out: list[tuple[float, float]] = []
        for start, end in merged:
            n = max(1, math.ceil((end - start) / max_sec - 1e-9)) if max_sec > 0 else 1
            step = (end - start) / n
            out.extend((start + i * step, start + (i + 1) * step) for i in range(n))
        return out

    def segment_video(
        self, video_path: str | Path, video_id: str
    ) -> tuple[list[Event], list[SubClip]]:
        logger.info(f"Segmenting {video_id}")
        raw = self.detect_scenes(video_path)
        scenes = self.normalize_scenes(raw)
        if len(scenes) != len(raw):
            logger.info(f"{video_id}: {len(raw)} scene cuts -> {len(scenes)} events after merge/split")
        events: list[Event] = []
        all_subclips: list[SubClip] = []

        for idx, (start, end) in enumerate(scenes):
            event = Event(
                video_id=video_id,
                event_id=f"{video_id}_evt{idx:04d}",
                start_sec=round(start, 3),
                end_sec=round(end, 3),
            )
            subclips = self.create_subclips(video_id, event)
            event.subclip_ids = [sc.subclip_id for sc in subclips]
            events.append(event)
            all_subclips.extend(subclips)

        logger.info(f"{video_id}: {len(events)} events, {len(all_subclips)} sub-clips")
        return events, all_subclips
