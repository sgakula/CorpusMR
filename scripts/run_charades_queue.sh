#!/usr/bin/env bash
# Charades-STA test (second dataset): 1,334 test videos as the collection, the deployed system's settings except
# VCMR_MAX_EVENT_SEC=10 (Charades videos average 30 s; ActivityNet ones 2 min, where the 30 s cap applies).
# Captions via the Gemini Batch API (aborts before uploading if its estimate exceeds $3.00), text index in its own
# Qdrant folder, then 200 random test queries with an answer. Each log ends with "EXIT <code>"; stops on a failure.
set -u
cd /home/ubuntu/VCMR && source .venv/bin/activate && source scripts/naacl_env.sh
export VCMR_QDRANT_PATH=data/qdrant_charades VCMR_SEGMENTS_DIR=data/segments_charades \
       VCMR_VIDEO_DIR=data/benchmarks/charades_sta/videos VCMR_MAX_EVENT_SEC=10
L=results/naacl/logs
until grep -q "^DONE" $L/download_charades.log 2>/dev/null; do sleep 20; done
step() { name=$1; shift; "$@" > $L/$name.log 2>&1; rc=$?; echo "EXIT $rc" >> $L/$name.log; [ $rc -eq 0 ] || { echo "FAILED $name" > $L/run_charades.done; exit $rc; }; }
V=data/benchmarks/charades_sta/videos
step charades_ann python scripts/make_charades_ann.py
step caption_charades python scripts/batch_ingest.py caption-batch $V --workers 8 --max-usd 3.0 --tag _charades
step index_charades python scripts/batch_ingest.py index-text $V --tag _charades
step context_charades python scripts/eval_context.py --ann data/benchmarks/charades_sta/charades_test.json \
     --split-file results/naacl/charades_split.json --split test --top-k 5 --limit 200 \
     --conditions query,append,append_qloc_rel,timeline --out results/naacl/context_charades.json
echo OK > $L/run_charades.done
