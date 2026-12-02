from __future__ import annotations

import math
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from loguru import logger

from vcmr import progress
from vcmr.config import settings
from vcmr.indexing.qdrant_store import QdrantStore
from vcmr.ingestion.text_embedder import TextEmbedder
from vcmr.ingestion.visual_encoder import VisualEncoder
from vcmr.models import QueryResult, RetrievalCandidate, SearchOutcome
from vcmr.observability import metrics
from vcmr.retrieval.bm25 import BM25Index
from vcmr.retrieval.fusion import reciprocal_rank_fusion
from vcmr.retrieval.grounder import TemporalGrounder
from vcmr.retrieval.intent import IntentClassifier
from vcmr.retrieval.reranker import TextReranker, VideoLLMReranker
from vcmr.retrieval.decomposer import QueryDecomposer
from vcmr.retrieval.rewriter import QueryRewriter
from vcmr.retrieval.video_selector import VideoSelector


def _tick(timings: dict[str, float], stage: str, t0: float) -> None:
    """Add the elapsed ms since t0 to a stage (stages can run more than once, e.g. HyDE retry)."""
    timings[stage] = round(timings.get(stage, 0.0) + (time.perf_counter() - t0) * 1000, 1)


_AFTER_CUES = re.compile(r"\b(just after|right after|after that|afterwards|following that|followed by|then later)\b")
_BEFORE_CUES = re.compile(r"\b(just before|right before|before that|prior to|earlier|previously)\b")


def _infer_relation(context: str, explicit_relation: str | None) -> str:
    """Respect an explicit before/after choice; otherwise infer from natural-language temporal cues."""
    if explicit_relation in ("before", "after"):
        return explicit_relation
    low = context.lower()
    if _AFTER_CUES.search(low) and not _BEFORE_CUES.search(low):
        return "after"
    return "before"


class RetrievalPipeline:
    """Full query-time pipeline: classify -> embed -> retrieve -> fuse -> rerank -> gate -> ground."""

    def __init__(self):
        self.text_embedder = TextEmbedder()
        self.visual_encoder = VisualEncoder()
        self.store = QdrantStore()
        self.text_reranker = TextReranker()
        self.video_reranker = VideoLLMReranker()
        self.grounder = TemporalGrounder()
        self.intent_classifier = IntentClassifier()
        self.rewriter = QueryRewriter()
        self.decomposer = QueryDecomposer()
        self.bm25_index = BM25Index(self.store)
        self.video_selector = VideoSelector()
        self._executor = ThreadPoolExecutor(max_workers=6)
        self._query_cache: OrderedDict[str, SearchOutcome] = OrderedDict()
        self._cache_max_size = 128

        try:
            self.bm25_index.build()
        except Exception:
            logger.warning("BM25 index build failed at startup, keyword search disabled")

        self._preload_models()

    def _preload_models(self):
        """Pre-load ML models at startup so first query isn't slow."""
        try:
            logger.info("Pre-loading text embedder...")
            self.text_embedder.embed_text("warmup")
            if settings.clip_enabled:
                logger.info("Pre-loading visual encoder...")
                self.visual_encoder.encode_text_query("warmup")
            logger.info("Pre-loading text reranker...")
            self.text_reranker._load_model()
            logger.info("All models pre-loaded")
        except Exception:
            logger.warning("Model pre-loading failed, will load on first query")

    def clear_cache(self):
        """Clear the query result cache."""
        self._query_cache.clear()

    def query(self, query_text: str, top_k: int = 5, user_id: str | None = None) -> list[QueryResult]:
        """Backward-compatible entry point: results only."""
        return self.search(query_text, top_k=top_k, user_id=user_id).results

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        user_id: str | None = None,
        context: str | None = None,
        relation: str | None = None,
    ) -> SearchOutcome:
        """Search for moments.

        ``context`` is the user's answer to the follow-up question "what happened just before (or after)
        this moment?"; ``relation`` is "before" (default) or "after". When given, the answer is matched
        against each candidate's neighbouring events on the video timeline (see ``_apply_context``).
        """
        context = (context or "").strip() or None
        explicit_rel = relation if relation in ("before", "after") else None
        relation = _infer_relation(context, explicit_rel) if context else "before"
        cache_key = f"{user_id}::{query_text}::{top_k}::{context}::{relation if context else ''}"
        if cache_key in self._query_cache:
            logger.info(f"Cache hit: {query_text}")
            return self._query_cache[cache_key]

        timings: dict[str, float] = {}
        total_start = time.perf_counter()
        logger.info(f"Query: {query_text}" + (f" | context ({relation}): {context}" if context else ""))

        # 1. Intent classification + query decomposition (parallel)
        progress.stage("intent")
        t0 = time.perf_counter()
        intent_future = (
            self._executor.submit(self.intent_classifier.classify, query_text)
            if settings.intent_classification_enabled else None
        )
        decompose_future = (
            self._executor.submit(self.decomposer.decompose, query_text)
            if settings.query_decomposition_enabled else None
        )

        intent = intent_future.result() if intent_future else "hybrid"
        sub_queries = decompose_future.result() if decompose_future else [query_text]
        _tick(timings, "intent", t0)

        logger.info(f"Intent: {intent}, sub_queries: {len(sub_queries)}", duration_ms=round((time.perf_counter() - t0) * 1000, 2))
        metrics.put_count("intent_classification", dimensions={"intent": intent})

        if context:
            reranked, visual_vector = self._retrieve_with_context(
                query_text, context, intent, user_id=user_id, timings=timings,
            )
        elif len(sub_queries) > 1:
            logger.info(f"Decomposed into {len(sub_queries)} sub-queries: {sub_queries}")
            metrics.put_count("query_decomposed")
            reranked, visual_vector = self._retrieve_decomposed(sub_queries, intent, original_query=query_text, user_id=user_id)
        else:
            reranked, visual_vector = self._retrieve_and_rerank(query_text, intent, user_id=user_id, timings=timings)

        # 3. Retrieval gate — check if results are good enough
        if settings.gate_enabled and reranked and not context:
            top = reranked[0]
            threshold = (
                settings.gate_visual_threshold if top.source == "visual"
                else settings.gate_text_threshold
            )

            if top.score < threshold:
                logger.info(
                    f"Gate miss: top_score={top.score:.4f} < threshold={threshold} "
                    f"(source={top.source}), attempting HyDE rewrite"
                )
                metrics.put_count("gate_miss")

                progress.stage("rewrite")
                t0 = time.perf_counter()
                rewritten = self.rewriter.rewrite_hyde(query_text, intent)
                _tick(timings, "hyde_rewrite", t0)
                if rewritten != query_text:
                    retry_results, _ = self._retrieve_and_rerank(rewritten, intent, cached_visual_vector=visual_vector, user_id=user_id, timings=timings)
                    if retry_results and retry_results[0].score > top.score:
                        logger.info(
                            f"HyDE improved: {top.score:.4f} -> {retry_results[0].score:.4f}"
                        )
                        reranked = retry_results
                    else:
                        logger.info("HyDE did not improve results, keeping original")
            else:
                logger.info(f"Gate passed: top_score={top.score:.4f} >= {threshold}")

        if context and reranked:
            reranked = self._apply_context(query_text, context, relation, reranked, user_id, timings)

        # 4. Null-result threshold
        if not reranked or reranked[0].score < settings.null_threshold:
            logger.info(f"No match above null threshold ({settings.null_threshold})")
            metrics.put_count("null_result")
            timings["total"] = round((time.perf_counter() - total_start) * 1000, 1)
            return SearchOutcome(
                results=[QueryResult(
                    video_id="", start_sec=0, end_sec=0,
                    confidence=reranked[0].score if reranked else 0.0,
                    is_null=True,
                )],
                clarify=None if context else self._clarify_prompt(reranked),
                stage_ms=timings,
                used_context=bool(context),
                candidates=list(reranked or []),
            )

        # 5. Temporal grounding on top candidates
        # Merge adjacent events from the same video to cover wider GT windows
        progress.stage("ground")
        t0 = time.perf_counter()
        results = []
        seen_videos: dict[str, QueryResult] = {}
        # Ground candidates in parallel (one Gemini call each), then merge in rank order.
        grounded = list(self._executor.map(lambda c: self.ground_candidate(c, query_text), reranked[:top_k]))
        for result in grounded:
            vid = result.video_id
            if vid in seen_videos and settings.merge_gap_sec > 0:
                prev = seen_videos[vid]
                gap = max(result.start_sec, prev.start_sec) - min(result.end_sec, prev.end_sec)
                if gap <= settings.merge_gap_sec:
                    merged = QueryResult(
                        video_id=vid,
                        start_sec=min(prev.start_sec, result.start_sec),
                        end_sec=max(prev.end_sec, result.end_sec),
                        confidence=max(prev.confidence, result.confidence),
                        caption=prev.caption,
                    )
                    idx = next(i for i, r in enumerate(results) if r.video_id == vid)
                    results[idx] = merged
                    seen_videos[vid] = merged
                    continue
            seen_videos[vid] = result
            results.append(result)
        _tick(timings, "ground", t0)

        total_ms = (time.perf_counter() - total_start) * 1000
        timings["total"] = round(total_ms, 1)
        logger.info(f"Returning {len(results)} results", total_duration_ms=round(total_ms, 2))
        metrics.put_timing("query_latency", total_ms)
        metrics.flush()

        outcome = SearchOutcome(
            results=results,
            clarify=None if context else self._clarify_prompt(reranked),
            stage_ms=timings,
            used_context=bool(context),
            candidates=list(reranked),
        )
        self._query_cache[cache_key] = outcome
        if len(self._query_cache) > self._cache_max_size:
            self._query_cache.popitem(last=False)
        return outcome

    def ground_candidate(self, candidate: RetrievalCandidate, query: str) -> QueryResult:
        """Boundary tightening; with settings.ground_expand the grounder also sees adjacent events and may expand."""
        neighbours = None
        if settings.ground_expand:
            try:
                neighbours = self.store.get_video_events(candidate.video_id)
            except Exception:
                neighbours = None
        if neighbours:
            return self.grounder.ground(candidate, query=query, neighbours=neighbours)
        return self.grounder.ground(candidate, query=query)

    # ── Follow-up context question ───────────────────────────

    def _neighbour_hints(self, reranked: list[RetrievalCandidate]) -> list[dict]:
        """Extract adjacent before/after captions for the top two competing videos (zero LLM cost)."""
        seen: set[str] = set()
        picked: list[RetrievalCandidate] = []
        for c in reranked:
            if c.video_id not in seen:
                seen.add(c.video_id)
                picked.append(c)
                if len(picked) == 2:
                    break
        hints: list[dict] = []
        for c in picked:
            try:
                events = self.store.get_video_events(c.video_id)
            except Exception:
                events = []
            before_evs = [e for e in events if float(e.get("start_sec", 0.0)) < c.start_sec - 1e-3]
            after_evs = [e for e in events if float(e.get("start_sec", 0.0)) > c.start_sec + 1e-3]
            before_cap = (before_evs[-1].get("caption") or "").strip()[:120] if before_evs else ""
            after_cap = (after_evs[0].get("caption") or "").strip()[:120] if after_evs else ""
            if before_cap or after_cap:
                hints.append({
                    "video_id": c.video_id,
                    "start_sec": c.start_sec,
                    "end_sec": c.end_sec,
                    "before": before_cap,
                    "after": after_cap,
                })
        return hints

    def _clarify_prompt(self, reranked: list[RetrievalCandidate]) -> dict | None:
        """Offer the follow-up question when the best two videos are too close to call."""
        if not settings.clarify_enabled or len(reranked) < 2:
            return None
        top = reranked[0]
        runner_up = next((c for c in reranked[1:] if c.video_id != top.video_id), None)
        if runner_up is None:
            return None
        margin = (top.score - runner_up.score) / max(abs(top.score), 1e-9)
        # Always returned so the UI can offer the question on demand; "suggested" means the system itself asks.
        suggested = margin < settings.ask_margin_threshold
        return {
            "question": ("A few videos match that description. What happened just before this moment? "
                         "(Or tell me what happened right after.)") if suggested else
                        "Not the moment you meant? Tell me what happened just before it (or right after).",
            "relations": ["before", "after"],
            "reason": f"The two best-matching videos score {top.score:.2f} and {runner_up.score:.2f}.",
            "margin": round(margin, 3),
            "suggested": suggested,
            "hints": self._neighbour_hints(reranked),
        }

    def _apply_context(
        self,
        query_text: str,
        context: str,
        relation: str,
        candidates: list[RetrievalCandidate],
        user_id: str | None,
        timings: dict[str, float],
        side_override: list[float] | None = None,
    ) -> list[RetrievalCandidate]:
        """Re-score candidates using the answer as a description of a NEIGHBOURING event.

        ``side_override`` (evaluation controls only) replaces c_side(e) with given values, e.g. 1/0 for
        "has an event on the asked side", so the answer's content is not used; everything else is unchanged.

        Candidates arrive scored against query + answer (a(e)). Then
          joint(e) = q(e)/q_scale + lambda * c_side(e)/c_scale
        where q is the cross-encoder score of the query alone and c_side(e) is the strongest proximity-weighted
        match of the answer among events of the same video strictly before e ("before") or after e ("after"),
        combining background-floored dense similarity and BM25 overlap.
        The answer is never matched against the candidate itself: it describes what surrounds the moment.
        Videos' representative events are ranked by max_e a(e)/a_scale + mu * max_e joint(e), while secondary
        events in the same video are scored only by their own evidence so one video cannot monopolize top-k.
        """
        progress.stage("context")
        t0 = time.perf_counter()
        a_scores = [c.score for c in candidates]
        q_scores = self.text_reranker.score(query_text, candidates)
        if side_override is not None:
            return self._combine_context_scores(candidates, a_scores, q_scores, list(side_override), relation, timings, t0)
        c_vec = self.text_embedder.embed_query(context)

        bm25_by_id: dict[str, float] = {}
        bm25_by_ts: dict[tuple[str, float], float] = {}
        if getattr(self.bm25_index, "is_ready", False):
            try:
                for bh in self.bm25_index.search(context, top_k=500, user_id=user_id):
                    sc = float(bh["score"])
                    if bh.get("event_id"):
                        bm25_by_id[bh["event_id"]] = sc
                    bm25_by_ts[(bh["video_id"], round(float(bh["start_sec"]), 2))] = sc
            except Exception:
                logger.warning("BM25 neighbour lookup failed; falling back to dense similarity")

        videos = list(dict.fromkeys(c.video_id for c in candidates))[: settings.context_max_videos]
        futs = {
            v: self._executor.submit(self.store.search_events, c_vec, 1000, v, user_id)
            for v in videos
        }
        dense_floor = settings.context_dense_floor
        dense_span = max(1.0 - dense_floor, 1e-6)
        bm25_weight = settings.context_bm25_weight

        timeline: dict[str, list[tuple[float, float, float]]] = {}
        for v, f in futs.items():
            evs: list[tuple[float, float, float]] = []
            for h in f.result():
                st = float(h["start_sec"])
                en = float(h.get("end_sec", st))
                dense_cal = max(0.0, float(h["score"]) - dense_floor) / dense_span
                ev_id = h.get("event_id")
                bm25_s = bm25_by_id.get(ev_id, 0.0) if ev_id else 0.0
                if not bm25_s:
                    bm25_s = bm25_by_ts.get((v, round(st, 2)), 0.0)
                evs.append((st, en, dense_cal + bm25_weight * bm25_s))
            timeline[v] = evs

        eps = 1e-3
        decay = settings.context_decay_sec
        side_scores: list[float] = []
        for c in candidates:
            evs = timeline.get(c.video_id, [])
            best = 0.0
            for st, en, sim_val in evs:
                if relation == "after":
                    if st <= c.start_sec + eps:
                        continue
                    gap = max(0.0, st - c.end_sec)
                else:
                    if st >= c.start_sec - eps:
                        continue
                    gap = max(0.0, c.start_sec - en)
                prox = math.exp(-gap / decay) if decay > 0 else 1.0
                weighted = sim_val * prox
                if weighted > best:
                    best = weighted
            side_scores.append(best)
        return self._combine_context_scores(candidates, a_scores, q_scores, side_scores, relation, timings, t0)

    def _combine_context_scores(self, candidates, a_scores, q_scores, side_scores, relation, timings, t0):
        """joint(e) = q(e)/q_scale + lambda * c_side(e)/c_scale, then the video-level aggregation (see _apply_context)."""
        score_floor = settings.context_score_floor
        q_scale = max(max(q_scores), score_floor)
        c_scale = max(max(side_scores), score_floor)
        a_scale = max(max(a_scores), score_floor)
        lam, mu = settings.context_lambda, settings.context_mu
        joint = [q / q_scale + lam * s / c_scale for q, s in zip(q_scores, side_scores)]  # in [0, 1 + lam]

        best_a: dict[str, float] = {}
        best_j: dict[str, float] = {}
        rep_idx: dict[str, int] = {}
        for idx, (c, a, j) in enumerate(zip(candidates, a_scores, joint)):
            vid = c.video_id
            if a > best_a.get(vid, float("-inf")):
                best_a[vid] = a
            if j > best_j.get(vid, float("-inf")) or (
                j == best_j.get(vid, float("-inf")) and a > a_scores[rep_idx[vid]]
            ):
                best_j[vid] = j
                rep_idx[vid] = idx

        denom = 1.0 + mu * (1.0 + lam)
        for idx, (c, a, j) in enumerate(zip(candidates, a_scores, joint)):
            vid = c.video_id
            if idx == rep_idx[vid]:
                raw = best_a[vid] / a_scale + mu * best_j[vid]
            else:
                raw = a / a_scale + mu * j
            c.score = min(1.0, max(0.0, raw / denom))
        candidates.sort(key=lambda c: c.score, reverse=True)
        _tick(timings, "context", t0)
        logger.info(f"Context ({relation}) re-scored {len(candidates)} candidates; "
                    f"top={candidates[0].video_id} {candidates[0].start_sec:.1f}s score={candidates[0].score:.3f}")
        return candidates

    def _select_candidate_videos(
        self,
        text_hits: list[dict],
        visual_hits: list[dict],
        bm25_hits: list[dict],
        n_videos: int,
    ) -> list[str]:
        """Stage 1: aggregate RRF scores by video_id to identify top candidate videos.

        Caps each video's segment contribution at video_rrf_max_segs_per_video so that
        hub videos with many generic segments cannot dominate the ranking.
        """
        from collections import defaultdict
        max_segs = settings.video_rrf_max_segs_per_video
        video_scores: dict[str, float] = defaultdict(float)

        for source_hits in (text_hits, visual_hits, bm25_hits):
            seg_count: dict[str, int] = defaultdict(int)
            for rank, hit in enumerate(source_hits):
                vid = hit["video_id"]
                if seg_count[vid] < max_segs:
                    video_scores[vid] += 1.0 / (settings.rrf_k + rank + 1)
                    seg_count[vid] += 1

        return sorted(video_scores, key=lambda v: -video_scores[v])[:n_videos]

    def _retrieve_decomposed(
        self, sub_queries: list[str], intent: str,
        original_query: str | None = None,
        user_id: str | None = None,
    ) -> tuple[list[RetrievalCandidate], np.ndarray | None]:
        """Retrieve for each sub-query in parallel, merge scores to boost multi-aspect matches."""
        from collections import defaultdict

        candidate_scores: dict[str, float] = defaultdict(float)
        candidate_hits: dict[str, int] = defaultdict(int)
        candidate_data: dict[str, RetrievalCandidate] = {}
        visual_vector = None

        def _retrieve_for_subquery(sq: str) -> tuple[list[RetrievalCandidate], np.ndarray | None]:
            vis_vector = None
            text_vector = self.text_embedder.embed_query(sq)  # always: captions describe visuals too
            if settings.clip_enabled and intent != "transcript":
                vis_vector = self.visual_encoder.encode_text_query(sq)

            text_hits = (
                self.store.search_events(text_vector, top_k=settings.top_k_text, user_id=user_id)
                if text_vector is not None else []
            )
            visual_hits = (
                self.store.search_subclips(vis_vector, top_k=settings.top_k_visual, user_id=user_id)
                if vis_vector is not None else []
            )
            bm25_hits = []
            if self.bm25_index.is_ready:
                bm25_hits = self.bm25_index.search(sq, top_k=settings.top_k_text, user_id=user_id)

            candidate_videos = self._select_candidate_videos(
                text_hits, visual_hits, bm25_hits,
                n_videos=settings.top_k_video_candidates,
            )
            if settings.gemini_api_key and settings.video_selector_enabled:
                candidate_videos = self.video_selector.select(
                    sq, candidate_videos, self.store,
                    text_hits=text_hits,
                    output_k=settings.video_selector_output_k,
                )
            deep_text_hits: list[dict] = []
            deep_visual_hits: list[dict] = []
            for vid in candidate_videos:
                if text_vector is not None:
                    deep_text_hits.extend(self.store.search_events(text_vector, settings.top_k_within_video, vid, user_id))
                if vis_vector is not None:
                    deep_visual_hits.extend(self.store.search_subclips(vis_vector, settings.top_k_within_video, vid, user_id))
            candidate_set = set(candidate_videos)
            deep_bm25 = [h for h in bm25_hits if h["video_id"] in candidate_set]

            return reciprocal_rank_fusion(
                deep_text_hits, deep_visual_hits, intent=intent,
                bm25_hits=deep_bm25 if deep_bm25 else None,
            ), vis_vector

        t0 = time.perf_counter()
        futures = [self._executor.submit(_retrieve_for_subquery, sq) for sq in sub_queries]
        results = [f.result() for f in futures]

        for sq, (fused, vis_vec) in zip(sub_queries, results):
            if vis_vec is not None and visual_vector is None:
                visual_vector = vis_vec
            for c in fused:
                key = c.event_id or f"{c.video_id}_{c.start_sec}"
                candidate_scores[key] += c.score
                candidate_hits[key] += 1
                if key not in candidate_data or c.score > candidate_data[key].score:
                    candidate_data[key] = c
            logger.debug(f"Sub-query '{sq}': {len(fused)} candidates")

        logger.info(
            f"Decomposed retrieval done",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

        n_queries = len(sub_queries)
        merged: list[RetrievalCandidate] = []
        for key, candidate in candidate_data.items():
            hit_ratio = candidate_hits[key] / n_queries
            candidate.score = candidate_scores[key] * (1.0 + hit_ratio)
            merged.append(candidate)

        merged.sort(key=lambda c: c.score, reverse=True)
        logger.info(f"Decomposed retrieval: {len(merged)} candidates from {n_queries} sub-queries")

        if not merged:
            return [], visual_vector

        rerank_query = original_query or " ".join(sub_queries)
        reranked = self.text_reranker.rerank(rerank_query, merged[:settings.rerank_stage1_input_cap])
        if settings.vlm_rerank_enabled and settings.gemini_api_key and reranked:
            reranked = self.video_reranker.rerank(rerank_query, reranked)

        return reranked, visual_vector

    @staticmethod
    def _candidate_key(c: RetrievalCandidate) -> str:
        return c.event_id or f"{c.video_id}:{c.start_sec:.3f}:{c.end_sec:.3f}"

    @staticmethod
    def _merge_candidate_pools(
        primary: list[RetrievalCandidate],
        secondary: list[RetrievalCandidate],
        cap: int,
    ) -> list[RetrievalCandidate]:
        """Interleave two fused pools without duplicates so neither query nor query+context crowds out the other."""
        merged: list[RetrievalCandidate] = []
        seen: set[str] = set()
        i = j = 0
        while len(merged) < cap and (i < len(primary) or j < len(secondary)):
            for src_list, idx in ((primary, i), (secondary, j)):
                if len(merged) >= cap:
                    break
                if idx < len(src_list):
                    c = src_list[idx]
                    key = RetrievalPipeline._candidate_key(c)
                    if key not in seen:
                        seen.add(key)
                        merged.append(c)
            i += 1
            j += 1
        return merged

    def _retrieve_fused(
        self, query_text: str, intent: str,
        cached_visual_vector: np.ndarray | None = None,
        user_id: str | None = None,
        timings: dict[str, float] | None = None,
    ) -> tuple[list[RetrievalCandidate], np.ndarray | None]:
        """Run embedding, multi-path search, video pre-selection, and RRF fusion (no cross-encoder)."""
        timings = {} if timings is None else timings
        stage_start = time.perf_counter()

        # 1. Embed query for both paths (parallel). Text search always runs: event captions describe
        # what is visible, so "visual" queries need it too; intent only changes the fusion weights.
        t0 = time.perf_counter()
        text_vector = None
        visual_vector = None

        progress.stage("retrieve")
        text_future = self._executor.submit(self.text_embedder.embed_query, query_text)
        if settings.clip_enabled and intent != "transcript":
            if cached_visual_vector is not None:
                visual_vector = cached_visual_vector
            else:
                visual_future = self._executor.submit(self.visual_encoder.encode_text_query, query_text)
                visual_vector = visual_future.result()
        if text_future is not None:
            text_vector = text_future.result()

        logger.debug("Embedding done", duration_ms=round((time.perf_counter() - t0) * 1000, 2))

        # 2. Retrieve from indexes (parallel)
        t0 = time.perf_counter()
        text_fut = (
            self._executor.submit(self.store.search_events, text_vector, settings.top_k_text, None, user_id)
            if text_vector is not None else None
        )
        vis_fut = (
            self._executor.submit(self.store.search_subclips, visual_vector, settings.top_k_visual, None, user_id)
            if visual_vector is not None else None
        )
        bm25_fut = (
            self._executor.submit(self.bm25_index.search, query_text, settings.top_k_text, user_id)
            if self.bm25_index.is_ready else None
        )

        text_hits = text_fut.result() if text_fut else []
        visual_hits = vis_fut.result() if vis_fut else []
        bm25_hits = bm25_fut.result() if bm25_fut else []

        logger.info(
            f"Retrieval: text={len(text_hits)}, visual={len(visual_hits)}, bm25={len(bm25_hits)}",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
        metrics.put_count("path_a_hits", len(text_hits))
        metrics.put_count("path_b_hits", len(visual_hits))
        metrics.put_count("bm25_hits", len(bm25_hits))

        # 2b. Two-stage video pre-selection: find top candidate videos, then search deeply within them
        t0 = time.perf_counter()
        candidate_videos = self._select_candidate_videos(
            text_hits, visual_hits, bm25_hits,
            n_videos=settings.top_k_video_candidates,
        )
        logger.info(f"Video pre-selection (BGE): {candidate_videos}")

        # Stage 1.5: Gemini narrows BGE candidates to the most semantically relevant videos
        if settings.gemini_api_key and settings.video_selector_enabled:
            candidate_videos = self.video_selector.select(
                query_text, candidate_videos, self.store,
                text_hits=text_hits,
                output_k=settings.video_selector_output_k,
            )
            logger.info(f"Video pre-selection (Gemini): {candidate_videos}")

        deep_text_hits: list[dict] = []
        deep_visual_hits: list[dict] = []
        vid_futs = [
            (
                self._executor.submit(self.store.search_events, text_vector, settings.top_k_within_video, vid, user_id)
                if text_vector is not None else None,
                self._executor.submit(self.store.search_subclips, visual_vector, settings.top_k_within_video, vid, user_id)
                if visual_vector is not None else None,
            )
            for vid in candidate_videos
        ]
        for tf, vf in vid_futs:
            if tf:
                deep_text_hits.extend(tf.result())
            if vf:
                deep_visual_hits.extend(vf.result())

        candidate_set = set(candidate_videos)
        deep_bm25 = [h for h in bm25_hits if h["video_id"] in candidate_set]

        text_hits, visual_hits, bm25_hits = deep_text_hits, deep_visual_hits, deep_bm25
        logger.info(
            f"Deep retrieval: text={len(text_hits)}, visual={len(visual_hits)}, bm25={len(bm25_hits)}",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

        # 3. Fuse with intent-weighted RRF
        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(
            text_hits, visual_hits,
            intent=intent,
            bm25_hits=bm25_hits if bm25_hits else None,
        )
        logger.info(
            f"Fused: {len(fused)} candidates, sources: {[c.source for c in fused[:6]]}",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

        _tick(timings, "retrieve", stage_start)
        return fused, visual_vector

    def _rerank_candidates(
        self,
        rerank_query: str,
        vlm_query: str,
        fused: list[RetrievalCandidate],
        keep: int,
        timings: dict[str, float],
    ) -> list[RetrievalCandidate]:
        """Run Stage-1 text cross-encoder (and optional Stage-2 VLM) on fused candidates."""
        if not fused:
            return []
        progress.stage("rerank")
        capped = fused[: settings.rerank_stage1_input_cap]
        t0 = time.perf_counter()
        reranked = self.text_reranker.rerank(rerank_query, capped, top_k=keep)
        _tick(timings, "rerank_text", t0)
        if reranked:
            logger.info(
                f"Stage-1: top={reranked[0].score:.4f} source={reranked[0].source}",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
            metrics.put_timing("rerank_stage1", (time.perf_counter() - t0) * 1000)

        if settings.vlm_rerank_enabled and settings.gemini_api_key and reranked:
            if reranked[0].score >= settings.stage2_skip_threshold:
                logger.info(f"Stage-2 skipped: Stage-1 score {reranked[0].score:.4f} >= {settings.stage2_skip_threshold}")
            else:
                t0 = time.perf_counter()
                reranked = self.video_reranker.rerank(vlm_query, reranked)
                _tick(timings, "rerank_vlm", t0)
                logger.info(
                    f"Stage-2: top={reranked[0].score:.4f}",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
                metrics.put_timing("rerank_stage2", (time.perf_counter() - t0) * 1000)

        if reranked:
            metrics.put_metric("rerank_top_score", reranked[0].score)
        return reranked

    def _retrieve_and_rerank(
        self, query_text: str, intent: str,
        cached_visual_vector: np.ndarray | None = None,
        user_id: str | None = None,
        timings: dict[str, float] | None = None,
        keep: int | None = None,
        rerank_text: str | None = None,
    ) -> tuple[list[RetrievalCandidate], np.ndarray | None]:
        """Core retrieval + fusion + reranking loop (used for initial query and HyDE retry)."""
        timings = {} if timings is None else timings
        fused, visual_vector = self._retrieve_fused(
            query_text, intent, cached_visual_vector=cached_visual_vector,
            user_id=user_id, timings=timings,
        )
        reranked = self._rerank_candidates(
            rerank_text or query_text, query_text, fused,
            keep=keep or settings.rerank_stage1_keep, timings=timings,
        )
        return reranked, visual_vector

    def _retrieve_with_context(
        self,
        query_text: str,
        context: str,
        intent: str,
        user_id: str | None = None,
        timings: dict[str, float] | None = None,
    ) -> tuple[list[RetrievalCandidate], np.ndarray | None]:
        """Union query-only and query+context pools so neither crowds out the other, and allow HyDE."""
        timings = {} if timings is None else timings
        qa_text = f"{query_text} {context}"
        cap = settings.rerank_stage1_input_cap

        fused_q, visual_vector = self._retrieve_fused(
            query_text, intent, user_id=user_id, timings=timings,
        )
        fused_qa, _ = self._retrieve_fused(
            qa_text, intent, user_id=user_id, timings=timings,
        )
        pool = self._merge_candidate_pools(fused_q, fused_qa, cap)
        reranked = self._rerank_candidates(qa_text, qa_text, pool, keep=cap, timings=timings)

        if settings.gate_enabled and reranked:
            top = reranked[0]
            threshold = (
                settings.gate_visual_threshold if top.source == "visual"
                else settings.gate_text_threshold
            )
            if top.score < threshold:
                logger.info(
                    f"Context gate miss: top_score={top.score:.4f} < threshold={threshold}, attempting HyDE rewrite"
                )
                metrics.put_count("gate_miss")
                progress.stage("rewrite")
                t0 = time.perf_counter()
                rewritten = self.rewriter.rewrite_hyde(qa_text, intent)
                _tick(timings, "hyde_rewrite", t0)
                if rewritten != qa_text:
                    fused_hyde, _ = self._retrieve_fused(
                        rewritten, intent, cached_visual_vector=visual_vector,
                        user_id=user_id, timings=timings,
                    )
                    retry_results = self._rerank_candidates(
                        rewritten, qa_text, fused_hyde, keep=cap, timings=timings,
                    )
                    if retry_results and retry_results[0].score > top.score:
                        logger.info(f"Context HyDE improved: {top.score:.4f} -> {retry_results[0].score:.4f}")
                        by_key = {self._candidate_key(c): c for c in reranked}
                        for c in retry_results:
                            k = self._candidate_key(c)
                            if k not in by_key or c.score > by_key[k].score:
                                by_key[k] = c
                        reranked = sorted(by_key.values(), key=lambda c: c.score, reverse=True)[:cap]
        return reranked, visual_vector
