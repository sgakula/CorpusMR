#!/usr/bin/env bash
# Fixed-pool control (review v4, item 2): 96-video index, then the 1,000-video index. Logs end with "EXIT <code>".
cd /home/ubuntu/VCMR && source .venv/bin/activate && source scripts/naacl_env.sh
L=results/naacl/logs
python scripts/eval_fixed_pool.py --split-file results/naacl/context_split.json --split test --out results/naacl/fixed_pool_96.json > $L/fixed_pool_96.log 2>&1; echo "EXIT $?" >> $L/fixed_pool_96.log
VCMR_QDRANT_PATH=data/qdrant_naacl_1k python scripts/eval_fixed_pool.py --split-file results/naacl/context_split.json --split test --distractors --out results/naacl/fixed_pool_1k.json > $L/fixed_pool_1k.log 2>&1; echo "EXIT $?" >> $L/fixed_pool_1k.log
