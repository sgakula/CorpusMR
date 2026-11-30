#!/usr/bin/env bash
# Move the remaining ActivityNet analyses to the 1,000-video index with the deployed (expanding) boundaries:
# second-annotator answers, three-keyword answers, and the detail-question comparison. Same settings as
# context_1k_expand (run_1k_queue.sh). Each log ends with "EXIT <code>"; stops on a failure.
set -u
cd /home/ubuntu/VCMR && source .venv/bin/activate && source scripts/naacl_env.sh
export VCMR_QDRANT_PATH=data/qdrant_naacl_1k
L=results/naacl/logs
step() { name=$1; shift; "$@" > $L/$name.log 2>&1; rc=$?; echo "EXIT $rc" >> $L/$name.log; [ $rc -eq 0 ] || { echo "FAILED $name" > $L/run_1k_more.done; exit $rc; }; }
S="--split-file results/naacl/context_split.json --split test --top-k 5 --distractors"
step val2_1k python scripts/eval_context.py $S --answers val2 --conditions query,append,append_qloc_rel,timeline --out results/naacl/context_1k_val2.json
step keywords_1k python scripts/eval_context.py $S --answers keywords --conditions query,append,append_qloc_rel,timeline --out results/naacl/context_1k_keywords.json
step detail_1k python scripts/eval_context.py $S --conditions query,append,append_qloc_rel,timeline,detail,detail_timeline --out results/naacl/context_1k_detail.json
echo OK > $L/run_1k_more.done
