"""Write the query IDs of every evaluation split to results/naacl/query_ids.json (released with the paper).

A query ID is "<ActivityNet video id>#<sentence index in val_1>". The splits are regenerated with the exact code
and seeds the experiments used, and checked against the saved result files where those list IDs.

Usage:  python scripts/export_query_ids.py data/benchmarks/anetcaps/captions_zip/val_1.json \
            data/benchmarks/anetcaps/captions_zip/val_2.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import pilot_human_index as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("val1")
    ap.add_argument("val2")
    ap.add_argument("--out", default=str(ROOT / "results" / "naacl" / "query_ids.json"))
    args = ap.parse_args()

    v1 = json.load(open(args.val1, encoding="utf-8"))
    v2 = json.load(open(args.val2, encoding="utf-8"))
    vids = sorted(set(v1) & set(v2))
    qs = P.make_queries(v1, vids)
    random.Random(0).shuffle(qs)  # same seed and order as pilot_human_index.py
    qid = lambda q: f"{q[0]}#{q[1]}"
    pilot = {"dev": [qid(q) for q in qs[:1000]], "test": [qid(q) for q in qs[1000:]]}

    split = json.loads((ROOT / "results" / "naacl" / "context_split.json").read_text(encoding="utf-8"))
    dep = json.loads((ROOT / "results" / "naacl" / "context_96.json").read_text(encoding="utf-8"))["records"]
    dep_test = sorted({r["qid"] for r in dep["query"]})
    dev_q = sorted(f"{v}#{i}" for v in split["dev"] for i in range(len(v1[v]["sentences"])))
    assert all(q.split("#")[0] in set(split["test"]) for q in dep_test)

    out = {
        "format": "<ActivityNet Captions video id>#<0-based sentence index in val_1>",
        "human_index_experiment": {"index": "val_2 (4,885 videos)", **pilot,
                                   "note": "dev selects lambda/mu (and tau); test is reported"},
        "deployed_system": {"indexed_videos": sorted(split["dev"] + split["test"]),
                            "dev_videos": split["dev"], "test_videos": split["test"],
                            "dev": dev_q, "test": dep_test,
                            "note": "dev used only to check the hand-set constants; test is reported"},
    }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"pilot dev {len(pilot['dev'])} test {len(pilot['test'])} | deployed dev {len(dev_q)} test {len(dep_test)} "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
