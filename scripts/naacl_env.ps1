# Settings for every NAACL 2027 experiment run (dot-source it:  . .\scripts\naacl_env.ps1 ).
# Environment variables override .env, so runs do not depend on whatever .env currently says.
$env:VCMR_QDRANT_PATH = 'data/qdrant_naacl'            # embedded local Qdrant (no server)
$env:VCMR_SEGMENTS_DIR = 'data/segments_naacl'
$env:VCMR_VIDEO_DIR = 'data/benchmarks/anetcaps/videos'
$env:VCMR_CAPTIONER_MODEL = 'gemini-3.5-flash-lite'
$env:VCMR_RERANKER_LLM_MODEL = 'gemini-3.5-flash-lite'
$env:VCMR_INTENT_MODEL = 'gemini-3.5-flash-lite'
$env:VCMR_REWRITER_MODEL = 'gemini-3.5-flash-lite'
$env:VCMR_GEMINI_ASR = 'true'
$env:VCMR_MAX_EVENT_SEC = '30'
$env:VCMR_MIN_EVENT_SEC = '4'
$env:VCMR_NULL_THRESHOLD = '0'                         # ranked evaluation: always return results
$env:VCMR_TOP_K_TEXT = '40'
$env:VCMR_TOP_K_VISUAL = '40'
$env:VCMR_RERANKER_MODEL = 'BAAI/bge-reranker-base'
$env:VCMR_RERANK_STAGE1_INPUT_CAP = '20'
$env:VCMR_RERANK_STAGE1_KEEP = '20'
$env:VCMR_GROUND_EXPAND = 'true'
$env:VCMR_MERGE_GAP_SEC = '0'
$env:VCMR_CLIP_ENABLED = 'false'                       # visual index not built yet; CLIP is an ablation
$env:VCMR_CLOUDWATCH_ENABLED = 'false'                 # no AWS metric calls during measurement
$env:VCMR_USE_DYNAMODB = 'false'
# Spend: every Gemini call is logged here; calls stop at the cap (USD, includes earlier spend).
$env:VCMR_LLM_LEDGER_PATH = 'results/naacl/llm_spend.jsonl'
$env:VCMR_LLM_BUDGET_USD = '30'
