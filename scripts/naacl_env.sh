# Settings for every NAACL 2027 experiment run: bash port of naacl_env.ps1 (keep the two in sync).
# Source it from the repo root:  source scripts/naacl_env.sh
# Environment variables override .env, so runs do not depend on whatever .env currently says.
export VCMR_QDRANT_PATH='data/qdrant_naacl'            # embedded local Qdrant (no server)
export VCMR_SEGMENTS_DIR='data/segments_naacl'
export VCMR_VIDEO_DIR='data/benchmarks/anetcaps/videos'
export VCMR_CAPTIONER_MODEL='gemini-3.5-flash-lite'
export VCMR_RERANKER_LLM_MODEL='gemini-3.5-flash-lite'
export VCMR_INTENT_MODEL='gemini-3.5-flash-lite'
export VCMR_REWRITER_MODEL='gemini-3.5-flash-lite'
export VCMR_GEMINI_ASR='true'
export VCMR_MAX_EVENT_SEC='30'
export VCMR_MIN_EVENT_SEC='4'
export VCMR_NULL_THRESHOLD='0'                         # ranked evaluation: always return results
export VCMR_TOP_K_TEXT='40'
export VCMR_TOP_K_VISUAL='40'
export VCMR_RERANKER_MODEL='BAAI/bge-reranker-base'
export VCMR_RERANK_STAGE1_INPUT_CAP='20'
export VCMR_RERANK_STAGE1_KEEP='20'   # same candidate pool for every condition (was 12 before the review runs)
export VCMR_GROUND_EXPAND='true'   # boundary step may expand over adjacent events
export VCMR_MERGE_GAP_SEC='0'
export VCMR_CLIP_ENABLED='false'                       # visual index not built yet; CLIP is an ablation
export VCMR_CLOUDWATCH_ENABLED='false'                 # no AWS metric calls during measurement
export VCMR_USE_DYNAMODB='false'
# Spend: every Gemini call is logged here; calls stop at the cap (USD, includes earlier spend).
# Without these two lines the cap is OFF (config default llm_budget_usd = 0).
export VCMR_LLM_LEDGER_PATH='results/naacl/llm_spend.jsonl'
export VCMR_LLM_BUDGET_USD='30'
