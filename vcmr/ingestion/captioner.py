from __future__ import annotations

import concurrent.futures
import subprocess
from pathlib import Path

import cv2
from loguru import logger

from vcmr import llm
from vcmr.config import settings
from vcmr.models import Event

SYSTEM_INSTRUCTION = """You are a video search-index captioner. Your captions are the ONLY text a search engine uses to find clips. If you miss a detail, the clip is permanently unfindable.

RULES:
- BANNED words: "a person", "someone", "an individual", "a figure", "an object", "a thing", "a beverage", "a drink", "items". Use specific nouns instead.
- ALWAYS start by describing objects and actions BEFORE describing camera angles or shot types.
- ALWAYS describe what people are holding in their hands — this is the single most searched detail.
- Write exactly ONE dense paragraph of 150-250 words. No bullet points, no labels, no headers.
- Describe only what you see. Do not guess identities or brand names unless text is visible."""

CAPTION_PROMPT = """Write a detailed search-index caption for these video frames.

EXAMPLE of a good caption:
"A middle-aged man in a dark three-piece suit holds a short crystal glass of amber liquid in his right hand while leaning against a wooden bar counter. A lit cigarette rests in a brass ashtray beside two empty pint glasses and a dark green bottle on the counter. A second man in a gray flat cap and brown wool overcoat stands facing him with his hands in his pockets. The first man has short slicked-back dark brown hair, a thick mustache, and a serious expression. He wears a charcoal waistcoat over a white collared shirt with a dark tie. The setting is a dimly lit English pub with dark wood paneling, a stone fireplace with glowing embers, and shelves of glass bottles behind the bar. Warm amber light from wall-mounted lamps casts soft shadows across their faces. Two wooden chairs and a small round table are visible in the background near a frosted glass window."

NOW write a caption for the provided frames following that same style and level of detail. Cover these in order:
1. OBJECTS held in hands (glasses, cigarettes, weapons, phones, tools, food, papers — be exact about type, material, color, contents)
2. OBJECTS on surfaces and in background (furniture, bottles, plates, decorations, vehicles, animals, visible text/signs)
3. ACTIONS each person is doing (holding, drinking, sitting, walking, talking, fighting — use precise verbs)
4. PEOPLE appearance (gender, age, hair color/style, facial hair, build, expression, clothing head-to-toe with colors and materials)
5. SETTING (indoor/outdoor, room type, architecture, furniture, era clues, weather)
6. LIGHTING (source, brightness, warm/cool tones, shadows, atmosphere like smoke or fog)

Your caption MUST mention every object anyone is holding. This is critical for search."""

COMBINED_PROMPT = """Analyze this video clip and provide TWO things:

1. A detailed VISUAL CAPTION (same as above instructions — objects first, then actions, people, setting, lighting)
2. An exact TRANSCRIPT of all spoken dialogue/narration in the clip. If no one speaks, write "NO DIALOGUE".

Respond in this EXACT format (keep the labels):
CAPTION: <your visual caption here as one dense paragraph>
TRANSCRIPT: <exact words spoken in the clip>"""

FRAME_LABEL = "Frame {n} (t={t:.1f}s):"


class VisualCaptioner:
    """Generates captions for video events using Google Gemini API."""

    def __init__(self, model: str = settings.captioner_model):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
            logger.info(f"Initialized Gemini client (model={self.model})")
        return self._client

    def extract_keyframes(
        self, video_path: str | Path, start_sec: float, end_sec: float, n_frames: int = 4
    ) -> list[tuple[bytes, float]]:
        """Extract keyframes as (JPEG bytes, timestamp) tuples."""
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            cap.release()
            return []

        duration = end_sec - start_sec
        step = max(duration / (n_frames + 1), 1.0 / fps)

        frames = []
        for i in range(1, n_frames + 1):
            t = start_sec + i * step
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ret, frame = cap.read()
            if ret:
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                frames.append((buf.tobytes(), t))
        cap.release()
        return frames

    def extract_clip(
        self, video_path: str | Path, start_sec: float, end_sec: float,
        max_duration: float | None = None, max_bytes: int = 15_000_000,
        include_audio: bool = False,
    ) -> bytes | None:
        """Extract MP4 clip bytes via ffmpeg, piped to stdout."""
        if max_duration is None:
            max_duration = settings.max_event_sec
        if end_sec - start_sec > max_duration + 0.5:
            llm.record("caption", "clip_truncated")
            logger.warning(f"Event {start_sec:.1f}-{end_sec:.1f}s exceeds {max_duration}s; only the start is captioned")
        duration = min(end_sec - start_sec, max_duration)
        cmd = [
            "ffmpeg", "-ss", str(start_sec), "-i", str(video_path),
            "-t", str(duration), "-c:v", "libx264", "-preset", "fast",
            "-crf", "28",
            "-vf", "scale='min(640,iw)':-2",
            "-movflags", "+frag_keyframe+empty_moov",
        ]
        if include_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "64k"])
        else:
            cmd.append("-an")
        cmd.extend(["-f", "mp4", "pipe:1"])
        try:
            result = subprocess.run(
                cmd,
                capture_output=True, timeout=30,
            )
            if result.returncode != 0:
                logger.warning(f"ffmpeg clip extraction failed: {result.stderr[:200]}")
                return None
            clip_bytes = result.stdout
            if len(clip_bytes) > max_bytes:
                logger.warning(f"Clip too large ({len(clip_bytes)} bytes), falling back to frames")
                return None
            logger.debug(f"Extracted clip: {len(clip_bytes)} bytes, {duration:.1f}s")
            return clip_bytes
        except Exception as e:
            logger.warning(f"Clip extraction error: {e}")
            return None

    def caption_event(self, video_path: str | Path, event: Event) -> str:
        client = self._get_client()
        try:
            from google.genai import types

            parts = []
            used_video = False

            if settings.captioner_use_video:
                clip_bytes = self.extract_clip(video_path, event.start_sec, event.end_sec)
                if clip_bytes:
                    parts.append(types.Part.from_bytes(data=clip_bytes, mime_type="video/mp4"))
                    used_video = True

            if not used_video:
                frames = self.extract_keyframes(video_path, event.start_sec, event.end_sec, n_frames=8)
                if not frames:
                    return ""
                for idx, (frame_bytes, timestamp) in enumerate(frames, 1):
                    parts.append(types.Part.from_text(text=FRAME_LABEL.format(n=idx, t=timestamp)))
                    parts.append(types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"))

            prompt_text = CAPTION_PROMPT.replace("these video frames", "this video clip") if used_video else CAPTION_PROMPT
            parts.append(types.Part.from_text(text=prompt_text))

            return llm.generate(
                client, "caption", parts,
                model=self.model,
                max_output_tokens=settings.captioner_max_output_tokens,
                temperature=0.1,
                thinking_budget=settings.captioner_thinking_budget,
                thinking_level=settings.captioner_thinking_level,
                system_instruction=SYSTEM_INSTRUCTION,
                allow_truncated=True,
            )
        except Exception as e:
            llm.record("caption", "fallback")
            logger.warning(f"Gemini caption failed for {event.event_id}: {e}")
            return ""

    def caption_and_transcribe_event(self, video_path: str | Path, event: Event) -> tuple[str, str]:
        """Single Gemini call that returns both visual caption and transcript."""
        client = self._get_client()
        try:
            from google.genai import types

            parts = []
            clip_bytes = self.extract_clip(
                video_path, event.start_sec, event.end_sec, include_audio=True,
            )
            if clip_bytes:
                parts.append(types.Part.from_bytes(data=clip_bytes, mime_type="video/mp4"))
            else:
                frames = self.extract_keyframes(video_path, event.start_sec, event.end_sec, n_frames=8)
                if not frames:
                    return "", ""
                for idx, (frame_bytes, timestamp) in enumerate(frames, 1):
                    parts.append(types.Part.from_text(text=FRAME_LABEL.format(n=idx, t=timestamp)))
                    parts.append(types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"))

            parts.append(types.Part.from_text(text=CAPTION_PROMPT + "\n\n" + COMBINED_PROMPT))

            text = llm.generate(
                client, "caption_asr", parts,
                model=self.model,
                max_output_tokens=settings.captioner_max_output_tokens,
                temperature=0.1,
                thinking_budget=settings.captioner_thinking_budget,
                thinking_level=settings.captioner_thinking_level,
                system_instruction=SYSTEM_INSTRUCTION,
                allow_truncated=True,
            )
            if text and "TRANSCRIPT:" not in text:
                llm.record("caption_asr", "no_transcript_label")
            return self._parse_combined_response(text)
        except Exception as e:
            llm.record("caption_asr", "fallback")
            logger.warning(f"Gemini caption+transcribe failed for {event.event_id}: {e}")
            return "", ""

    @staticmethod
    def _parse_combined_response(text: str) -> tuple[str, str]:
        caption = ""
        transcript = ""
        if "CAPTION:" in text and "TRANSCRIPT:" in text:
            parts = text.split("TRANSCRIPT:", 1)
            caption = parts[0].replace("CAPTION:", "").strip()
            transcript = parts[1].strip()
            if transcript.upper() == "NO DIALOGUE":
                transcript = ""
        else:
            caption = text
        return caption, transcript

    def caption_and_transcribe_events(self, video_path: str | Path, events: list[Event]) -> None:
        """Combined caption + transcript in one Gemini call per event (parallel)."""
        def _process_one(idx_event: tuple[int, Event]) -> tuple[int, str, str]:
            idx, event = idx_event
            caption, transcript = self.caption_and_transcribe_event(video_path, event)
            return idx, caption, transcript

        with concurrent.futures.ThreadPoolExecutor(max_workers=settings.captioner_max_workers) as executor:
            futures = {
                executor.submit(_process_one, (i, event)): i
                for i, event in enumerate(events)
            }
            for future in concurrent.futures.as_completed(futures):
                idx, caption, transcript = future.result()
                events[idx].caption = caption
                events[idx].transcript = transcript
                if caption:
                    logger.debug(f"[{idx+1}/{len(events)}] {events[idx].event_id}: {caption[:80]}...")
                else:
                    logger.debug(f"[{idx+1}/{len(events)}] {events[idx].event_id}: (no caption)")

        captioned = sum(1 for e in events if e.caption)
        transcribed = sum(1 for e in events if e.transcript)
        logger.info(f"Captioned {captioned}/{len(events)}, transcribed {transcribed}/{len(events)} via {self.model}")

    def caption_events(self, video_path: str | Path, events: list[Event]) -> None:
        """Caption-only mode (used when Whisper handles ASR separately)."""
        def _caption_one(idx_event: tuple[int, Event]) -> tuple[int, str]:
            idx, event = idx_event
            caption = self.caption_event(video_path, event)
            return idx, caption

        with concurrent.futures.ThreadPoolExecutor(max_workers=settings.captioner_max_workers) as executor:
            futures = {
                executor.submit(_caption_one, (i, event)): i
                for i, event in enumerate(events)
            }
            for future in concurrent.futures.as_completed(futures):
                idx, caption = future.result()
                events[idx].caption = caption
                if caption:
                    logger.debug(f"[{idx+1}/{len(events)}] {events[idx].event_id}: {caption[:80]}...")
                else:
                    logger.debug(f"[{idx+1}/{len(events)}] {events[idx].event_id}: (no caption)")

        captioned = sum(1 for e in events if e.caption)
        logger.info(f"Captioned {captioned}/{len(events)} events via {self.model}")
