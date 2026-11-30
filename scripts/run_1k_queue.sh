#!/usr/bin/env bash
# 1,000-video index: the 96 deployed videos plus 904 distractors (scripts/download_anet_mirror.py).
# Captions via the Gemini Batch API, text index in a copy of the 96-video Qdrant, then the same test run as
# context_96_expand with the extra videos as distractors. Each log ends with "EXIT <code>"; stops on a failure.
set -u
cd /home/ubuntu/VCMR && source .venv/bin/activate && source scripts/naacl_env.sh
L=results/naacl/logs
until grep -q "^DONE" results/naacl/download_extra.log 2>/dev/null; do sleep 30; done
step() { name=$1; shift; "$@" > $L/$name.log 2>&1; rc=$?; echo "EXIT $rc" >> $L/$name.log; [ $rc -eq 0 ] || { echo "FAILED $name" > $L/run_1k.done; exit $rc; }; }
EXTRA=data/benchmarks/anetcaps/videos_extra
for i in 1 2 3 4; do step caption_1k_$i python scripts/batch_ingest.py caption-batch $EXTRA --workers 8 --max-videos 250 --tag _1k_$i; done
[ -d data/qdrant_naacl_1k ] || cp -r data/qdrant_naacl data/qdrant_naacl_1k
export VCMR_QDRANT_PATH=data/qdrant_naacl_1k
step index_1k python scripts/batch_ingest.py index-text $EXTRA --tag _1k
SPLIT="--split-file results/naacl/context_split.json --top-k 5 --distractors"
C="--conditions query,append,append_qloc_rel,timeline,hybrid"
step dev_1k_expand python scripts/eval_context.py --out results/naacl/dev_1k_expand.json $SPLIT --split dev $C
step context_1k_expand python scripts/eval_context.py --out results/naacl/context_1k_expand.json $SPLIT --split test $C
step analyze_1k python scripts/analyze_deployed.py results/naacl/context_1k_expand.json --out results/naacl/context_1k_expand_analysis.json
echo OK > $L/run_1k.done
