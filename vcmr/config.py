from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "VCMR_", "env_file": ".env", "env_file_encoding": "utf-8"}

    # Storage
    video_dir: Path = Path("data/videos")
    segments_dir: Path = Path("data/segments")
    frames_dir: Path = Path("data/frames")

    # Qdrant (use your Qdrant Cloud cluster URL)
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: str = ""  # if set, use embedded local Qdrant at this path instead of a server
    text_collection: str = "vcmr_events"
    visual_collection: str = "vcmr_subclips"

    # AWS
    s3_bucket: str = ""
    s3_video_prefix: str = "videos/"
    s3_region: str = "us-east-1"
    aws_profile: str = ""
    dynamodb_table: str = "vcmr-ingestion-jobs"
    use_dynamodb: bool = False

    # SQS (async ingestion)
    sqs_queue_url: str = ""
    sqs_region: str = "us-east-1"
    sqs_visibility_timeout: int = 3600

    # Gemini API (for captioning + Stage-2 reranking).
    # gemini-2.5-flash is deprecated: from 2026-12-01 its requests are routed to gemini-3.5-flash-lite,
    # so we use that model directly (same price: $0.30/M input incl. audio, $2.50/M output).
    gemini_api_key: str = ""
    captioner_model: str = "gemini-3.5-flash-lite"
    reranker_llm_model: str = "gemini-3.5-flash-lite"
    intent_model: str = "gemini-3.5-flash-lite"
    rewriter_model: str = "gemini-3.5-flash-lite"

    # Local models (run on CPU — no GPU needed)
    text_embed_model: str = "BAAI/bge-large-en-v1.5"
    text_embed_dim: int = 1024
    visual_embed_model: str = "openai/clip-vit-large-patch14"
    visual_embed_dim: int = 768
    # bge-reranker-base: 40 caption pairs in ~8 s on a 6-thread CPU vs ~30 s for bge-reranker-v2-m3.
    reranker_model: str = "BAAI/bge-reranker-base"
    whisper_model: str = "medium"

    # Visual encoding
    clip_enabled: bool = True

    # Segmentation
    subclip_duration_sec: float = 5.0
    scene_threshold: float = 27.0
    # Events longer than this are split into equal parts, so the captioner (which sends at most this
    # much video per call) sees every second. Events shorter than min_event_sec merge into the next.
    # 4 s: on 69 ActivityNet videos, merging shorter cuts gave 40% fewer caption calls and a slightly
    # higher best-possible moment overlap (IoU>=0.5: 36.7% -> 38.8%) than keeping every cut.
    max_event_sec: float = 30.0
    min_event_sec: float = 4.0

    # Retrieval
    top_k_text: int = 40
    top_k_visual: int = 40
    top_k_video_candidates: int = 20
    top_k_within_video: int = 10
    rerank_stage1_input_cap: int = 20
    video_selector_enabled: bool = False
    video_selector_top_k: int = 10
    video_selector_output_k: int = 3
    video_rrf_max_segs_per_video: int = 2
    rrf_k: int = 60
    rerank_stage1_keep: int = 12
    # Stage-2 Gemini (VLM) rerank. The old default stage2_skip_threshold=0.0 skipped it on every query
    # (cross-encoder scores are >= 0), so it is now an explicit switch. When enabled it runs unless the
    # Stage-1 top score is >= stage2_skip_threshold.
    vlm_rerank_enabled: bool = False
    stage2_skip_threshold: float = 1.01
    null_threshold: float = 0.02
    # Same-video results whose windows are within this gap are merged into one result (0 disables).
    # Off by default: merging produced windows of 100+ s against moments of ~20 s.
    merge_gap_sec: float = 0.0

    # Follow-up context question ("what happened just before / after?")
    clarify_enabled: bool = True
    # Hosted demo: the operator's corpus (indexed with no user, e.g. the paper's 1,000 videos) is searchable by every
    # visitor; a visitor's own uploads stay visible only to that visitor (browser ID), and deletes only touch own uploads.
    public_corpus: bool = False
    # Read-only public demo: no upload routes, no deletes or maintenance endpoints, queries limited in length.
    demo_readonly: bool = False
    demo_max_query_chars: int = 300
    # On-demand GPU server (vcmr/api/gpu.py): set on the always-on CPU server. Off when the instance ID is empty.
    gpu_instance_id: str = ""
    gpu_region: str = "us-east-1"
    gpu_health_url: str = ""
    gpu_max_starts_per_day: int = 12
    demo_backend: str = ""  # "cpu" or "gpu", reported with each answer
    demo_activity_file: str = ""  # touched at every search (the GPU server's idle shutdown reads it)
    # Uploads in the read-only demo: a few short videos per browser, private to it; everything else stays read-only.
    demo_uploads: bool = False
    demo_upload_max_videos: int = 3      # per browser (its own videos now in the index)
    demo_upload_max_mb: int = 100
    demo_upload_max_sec: int = 300
    demo_upload_max_total: int = 100     # uploaded videos stored at once, all visitors
    demo_upload_budget_usd: float = 3.0  # no new uploads past this spend, so searches keep the rest of the cap
    demo_search_seconds: int = 0  # typical search time shown on the demo page (0 = no note)
    # Playback fallback for videos not stored locally, e.g. a public mirror:
    # "https://huggingface.co/datasets/Alexyhzou/anet/resolve/main/{video_id}.mp4" ({video_id} is filled in).
    video_fallback_url: str = ""
    # Qdrant Cloud free clusters are suspended after a week without requests; ping every N hours (0 = off).
    qdrant_keepalive_hours: float = 12.0
    # Ask the question when the best two videos' scores differ by less than this relative margin. 0.5 asks ~25% of
    # the 76 dev queries (results/naacl/dev_v4_base.json); the old 0.1 asked only 5% with the cross-encoder scorer.
    ask_margin_threshold: float = 0.5
    context_lambda: float = 1.0          # weight of the answer matched on the timeline (within a video)
    context_mu: float = 0.25             # weight of the timeline match in the video score
    context_max_videos: int = 20         # candidate videos whose timelines are searched for the answer
    context_decay_sec: float = 0.0       # proximity decay for "just before / after" (0 = off). Off: on the BM25 human-index
                                         # test (results/naacl/pilot_full.json) decay never helped and hurt VR@1 under every answer condition
    context_dense_floor: float = 0.45    # BGE background cosine floor subtracted before scaling neighbours
    context_score_floor: float = 0.20    # denominator floor preventing tiny-score inflation
    context_bm25_weight: float = 0.50    # lexical BM25 weight when scoring neighbouring events
    # Boundary tightening may also EXPAND over adjacent events (the moment can span several scene cuts).
    # On: dev R@1/.5 11.8 -> 21.1 for Timeline (results/naacl/dev_v4_*.json); test 22.9 vs 17.4 for whole-video output.
    ground_expand: bool = True
    ground_expand_neighbours: int = 2    # events on each side of the candidate shown to the grounder

    # Intent classification
    intent_classification_enabled: bool = True
    intent_visual_weight: float = 2.0
    intent_text_weight: float = 2.0

    # Query decomposition
    query_decomposition_enabled: bool = False

    # Retrieval gate + query rewriting
    gate_enabled: bool = True
    gate_text_threshold: float = 0.04
    gate_visual_threshold: float = 0.03

    # Thinking control (see vcmr/llm.py). Thinking tokens count against max_output_tokens.
    # Gemini 2.5: thinking_budget (0 = off). Gemini 3.x: thinking_level (lowest "minimal"; cannot be
    # fully disabled, so llm_output_headroom tokens are added to every limit).
    llm_thinking_budget: int = 0
    llm_thinking_level: str = "minimal"
    llm_output_headroom: int = 256
    llm_max_retries: int = 4  # retries with exponential backoff on transient Gemini errors

    # Gemini spend tracking and hard cap (vcmr/llm.py). Prices are USD per 1M tokens for the configured
    # model (gemini-3.5-flash-lite, checked 2026-11-16: $0.30 input incl. audio/video, $2.50 output incl.
    # thinking; Batch API 50% off). Ledger path empty = no tracking; budget <= 0 = no cap.
    llm_price_input_per_m: float = 0.30
    llm_price_output_per_m: float = 2.50
    llm_batch_discount: float = 0.5
    llm_ledger_path: str = ""
    llm_budget_usd: float = 0.0
    llm_budget_reserve_usd: float = 0.02  # stop this much short of the cap (one call's worst case)

    # Captioner
    captioner_use_video: bool = True
    captioner_thinking_budget: int = 0
    captioner_thinking_level: str = "minimal"
    captioner_max_output_tokens: int = 2048
    gemini_asr: bool = True

    # Parallelism
    captioner_max_workers: int = 4
    reranker_llm_max_workers: int = 6

    # Checkpoint
    checkpoint_retain: bool = True

    # Observability
    structured_logging: bool = True
    cloudwatch_enabled: bool = False
    cloudwatch_namespace: str = "VCMR"

    # Auth (Supabase)
    supabase_jwt_secret: str = ""
    supabase_url: str = ""
    supabase_anon_key: str = ""

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
