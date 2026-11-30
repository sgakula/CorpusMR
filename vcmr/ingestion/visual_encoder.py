from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from loguru import logger

from vcmr.config import settings
from vcmr.models import SubClip

ENCODE_BATCH_SIZE = 8


class VisualEncoder:
    """Encodes sub-clips into visual embeddings using a CLIP-style model."""

    def __init__(self, model_name: str = settings.visual_embed_model):
        self.model_name = model_name
        self._model = None
        self._processor = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def _load_model(self):
        if self._model is not None:
            return
        from transformers import CLIPModel, CLIPProcessor

        self._processor = CLIPProcessor.from_pretrained(self.model_name)
        self._model = CLIPModel.from_pretrained(self.model_name)
        self._model.eval()
        self._model = self._model.to(self._device)
        logger.info(f"Loaded visual encoder: {self.model_name} on {self._device}")

    def _extract_frames(
        self, video_path: str | Path, start_sec: float, end_sec: float, n_frames: int = 4
    ) -> list[np.ndarray]:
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
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames

    @staticmethod
    def _extract_tensor(output) -> torch.Tensor:
        """Extract tensor from model output regardless of transformers version."""
        if isinstance(output, torch.Tensor):
            return output
        if hasattr(output, "pooler_output") and output.pooler_output is not None:
            return output.pooler_output
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state[:, 0]
        return output[1]

    @torch.no_grad()
    def _encode_frames(self, frames: list[np.ndarray]) -> np.ndarray:
        """Encode a list of frames into a single pooled vector."""
        self._load_model()
        if not frames:
            return np.zeros(settings.visual_embed_dim, dtype=np.float32)

        inputs = self._processor(images=frames, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        output = self._model.get_image_features(**inputs)
        features = self._extract_tensor(output)
        features = features / features.norm(dim=-1, keepdim=True)
        pooled = features.mean(dim=0)
        pooled = pooled / pooled.norm()
        return pooled.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def _batch_encode_pooled(
        self, all_frames: list[np.ndarray], frame_counts: list[int]
    ) -> list[np.ndarray]:
        """Encode all frames in one forward pass, then pool per subclip."""
        if not all_frames:
            return [np.zeros(settings.visual_embed_dim, dtype=np.float32)] * len(frame_counts)

        inputs = self._processor(images=all_frames, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        output = self._model.get_image_features(**inputs)
        features = self._extract_tensor(output)
        features = features / features.norm(dim=-1, keepdim=True)

        results = []
        offset = 0
        for count in frame_counts:
            if count > 0:
                pooled = features[offset : offset + count].mean(dim=0)
                pooled = pooled / pooled.norm()
                results.append(pooled.cpu().numpy().astype(np.float32))
            else:
                results.append(np.zeros(settings.visual_embed_dim, dtype=np.float32))
            offset += count
        return results

    def encode_subclip(self, video_path: str | Path, subclip: SubClip) -> np.ndarray:
        frames = self._extract_frames(video_path, subclip.start_sec, subclip.end_sec)
        return self._encode_frames(frames)

    @torch.no_grad()
    def encode_text_query(self, query: str) -> np.ndarray:
        """Encode a text query into the vision-language space (Path B query embedding)."""
        self._load_model()
        inputs = self._processor(text=[query], return_tensors="pt", padding=True)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        output = self._model.get_text_features(**inputs)
        features = self._extract_tensor(output)
        features = features / features.norm(dim=-1, keepdim=True)
        return features[0].cpu().numpy().astype(np.float32)

    def encode_subclips(
        self,
        video_path: str | Path,
        subclips: list[SubClip],
        on_progress: callable = None,
    ) -> dict[str, np.ndarray]:
        """Encode sub-clips with single video open and true batched inference."""
        self._load_model()
        results = {}
        total = len(subclips)

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            cap.release()
            logger.warning("Could not read video FPS, falling back to individual encoding")
            for sc in subclips:
                results[sc.subclip_id] = self.encode_subclip(video_path, sc)
            return results

        all_frames: list[tuple[str, list[np.ndarray]]] = []
        for sc in subclips:
            duration = sc.end_sec - sc.start_sec
            n_frames = 4
            step = max(duration / (n_frames + 1), 1.0 / fps)
            frames = []
            for i in range(1, n_frames + 1):
                t = sc.start_sec + i * step
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ret, frame = cap.read()
                if ret:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            all_frames.append((sc.subclip_id, frames))
        cap.release()

        for i in range(0, total, ENCODE_BATCH_SIZE):
            batch = all_frames[i : i + ENCODE_BATCH_SIZE]

            combined_frames = []
            frame_counts = []
            for _, frames in batch:
                combined_frames.extend(frames)
                frame_counts.append(len(frames))

            if combined_frames:
                pooled_vectors = self._batch_encode_pooled(combined_frames, frame_counts)
                for j, (subclip_id, _) in enumerate(batch):
                    results[subclip_id] = pooled_vectors[j]
            else:
                for subclip_id, _ in batch:
                    results[subclip_id] = np.zeros(settings.visual_embed_dim, dtype=np.float32)

            done = min(i + ENCODE_BATCH_SIZE, total)
            if on_progress:
                on_progress("visual_embed", done, total)
            if done % 50 == 0 or done == total:
                logger.info(f"Visual encoding: {done}/{total} sub-clips")

        return results
