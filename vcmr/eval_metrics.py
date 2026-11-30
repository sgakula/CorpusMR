"""Rank-based VCMR metrics.

Each result is {"video_id", "gt_start", "gt_end", "predictions": [{"video_id", "start_sec", "end_sec"}, ...]}
with predictions in the order the system ranked them.

R@K, IoU=t  : a prediction among the top K has the correct video AND temporal IoU >= t.
VR@K        : the correct video appears among the top K predictions.
mIoU        : IoU of the rank-1 prediction (0 when its video is wrong or there is no prediction).
Loc@t       : localization GIVEN the video. The moment the system itself ranks first inside the ground-truth
              video (r["loc_pred"]; None when that video is not in its candidate pool) has IoU >= t. This is a
              separate, clearly labelled metric: it measures within-video choice, never cross-video ranking,
              so it must not be reported as R@1.

Earlier versions of our benchmark script filtered predictions to the ground-truth video before taking
"rank 1", which counted a correct moment at any rank as R@1. This module never filters by the answer.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict


def iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    a_start, a_end = min(a_start, a_end), max(a_start, a_end)
    b_start, b_end = min(b_start, b_end), max(b_start, b_end)
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def _pred_iou(p: dict, r: dict) -> float:
    if p["video_id"] != r["video_id"]:
        return 0.0
    return iou(p["start_sec"], p["end_sec"], r["gt_start"], r["gt_end"])


def hit_at_k(r: dict, k: int, thresh: float) -> bool:
    return any(_pred_iou(p, r) >= thresh for p in r.get("predictions", [])[:k])


def video_hit_at_k(r: dict, k: int) -> bool:
    return any(p["video_id"] == r["video_id"] for p in r.get("predictions", [])[:k])


def rank1_iou(r: dict) -> float:
    preds = r.get("predictions", [])
    return _pred_iou(preds[0], r) if preds else 0.0


def loc_hit(r: dict, thresh: float) -> bool:
    p = r.get("loc_pred")
    return bool(p) and iou(p["start_sec"], p["end_sec"], r["gt_start"], r["gt_end"]) >= thresh


def first_in_video(items: list, video_id: str):
    """First item (dict or object with .video_id) of a ranked list that belongs to video_id, else None."""
    for it in items:
        if (it["video_id"] if isinstance(it, dict) else it.video_id) == video_id:
            return it
    return None


def failure_type(r: dict, thresh: float = 0.5) -> str:
    """Classify the rank-1 outcome: correct / wrong_video / wrong_boundary / no_prediction."""
    preds = r.get("predictions", [])
    if not preds:
        return "no_prediction"
    if preds[0]["video_id"] != r["video_id"]:
        return "wrong_video"
    return "correct" if rank1_iou(r) >= thresh else "wrong_boundary"


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def clustered_bootstrap(values: list[float], groups: list[str], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, resampling whole videos (queries on one video are not independent)."""
    by_group: dict[str, list[float]] = defaultdict(list)
    for v, g in zip(values, groups):
        by_group[g].append(v)
    keys = list(by_group)
    if not keys:
        return (0.0, 0.0)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        tot = cnt = 0.0
        for _ in keys:
            vals = by_group[keys[rng.randrange(len(keys))]]
            tot += sum(vals)
            cnt += len(vals)
        stats.append(tot / cnt)
    stats.sort()
    # Linear-interpolated 2.5th / 97.5th percentiles (same rule as numpy.percentile).
    def pctl(q: float) -> float:
        x = q * (len(stats) - 1)
        i = int(x)
        return stats[i] + (stats[min(i + 1, len(stats) - 1)] - stats[i]) * (x - i)
    return (pctl(0.025), pctl(0.975))


def compute_metrics(results: list[dict], iou_thresholds=(0.3, 0.5, 0.7), ks=(1, 5, 10),
                    loc_thresholds=(0.3, 0.5)) -> dict:
    n = len(results)
    if n == 0:
        return {"total_queries": 0}
    groups = [r["video_id"] for r in results]
    m: dict = {"total_queries": n, "null_results": sum(1 for r in results if not r.get("predictions"))}

    for k in ks:
        hits = [float(video_hit_at_k(r, k)) for r in results]
        m[f"VR@{k}"] = _summary(hits, groups)
    for t in iou_thresholds:
        for k in ks:
            hits = [float(hit_at_k(r, k, t)) for r in results]
            m[f"R@{k}_IoU={t}"] = _summary(hits, groups)
    m["mIoU"] = _summary([rank1_iou(r) for r in results], groups, binary=False)
    if any("loc_pred" in r for r in results):
        for t in loc_thresholds:
            m[f"Loc@{t}"] = _summary([float(loc_hit(r, t)) for r in results], groups)
        m["loc_gt_video_in_pool"] = _summary([float(bool(r.get("loc_pred"))) for r in results], groups)

    counts: dict[str, int] = defaultdict(int)
    for r in results:
        counts[failure_type(r, 0.5)] += 1
    m["rank1_outcome_IoU=0.5"] = {k: {"count": v, "pct": round(100 * v / n, 2)} for k, v in sorted(counts.items())}
    return m


def _summary(values: list[float], groups: list[str], binary: bool = True) -> dict:
    n = len(values)
    mean = sum(values) / n
    out = {"value": round(100 * mean, 2), "n": n}
    if binary:
        hits = int(round(sum(values)))
        lo, hi = wilson(hits, n)
        out["count"] = hits
        out["wilson95"] = [round(100 * lo, 2), round(100 * hi, 2)]
    lo, hi = clustered_bootstrap(values, groups)
    out["video_bootstrap95"] = [round(100 * lo, 2), round(100 * hi, 2)]
    return out
