#!/usr/bin/env bash
# Charades-STA, larger: (1) every test query with an answer (1,629), reusing the 200-query run via --seed-records
# (same code and settings); (2, skipped) the fixed-pool control. Same settings as run_charades_queue.sh.
set -u
cd /home/ubuntu/VCMR && source .venv/bin/activate && source scripts/naacl_env.sh
export VCMR_QDRANT_PATH=data/qdrant_charades VCMR_SEGMENTS_DIR=data/segments_charades \
       VCMR_VIDEO_DIR=data/benchmarks/charades_sta/videos VCMR_MAX_EVENT_SEC=10
L=results/naacl/logs
until [ -f $L/run_charades.done ]; do sleep 30; done
grep -q OK $L/run_charades.done || exit 1
step() { name=$1; shift; "$@" > $L/$name.log 2>&1; rc=$?; echo "EXIT $rc" >> $L/$name.log; [ $rc -eq 0 ] || { echo "FAILED $name" > $L/run_charades_more.done; exit $rc; }; }
A="--ann data/benchmarks/charades_sta/charades_test.json --split-file results/naacl/charades_split.json --split test"
step context_charades_all python scripts/eval_context.py $A --top-k 5 --conditions query,append,append_qloc_rel,timeline \
     --seed-records results/naacl/context_charades.json --out results/naacl/context_charades_all.json
# skipped (low power: the right video is in only ~1 in 5 pools): step fixed_pool_charades python scripts/eval_fixed_pool.py $A --limit 800 --out results/naacl/fixed_pool_charades.json
echo OK > $L/run_charades_more.done
