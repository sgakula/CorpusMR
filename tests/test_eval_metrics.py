from vcmr.eval_metrics import compute_metrics, failure_type, hit_at_k, video_hit_at_k


def _res(preds, vid="gt", s=10.0, e=20.0):
    return {"video_id": vid, "gt_start": s, "gt_end": e,
            "predictions": [{"video_id": v, "start_sec": a, "end_sec": b} for v, a, b in preds]}


def test_correct_moment_at_rank_4_is_not_r1():
    # The old benchmark filtered to the ground-truth video first and scored this as R@1 = 100.
    r = _res([("x", 0, 5), ("y", 0, 5), ("z", 0, 5), ("gt", 10, 20)])
    assert not hit_at_k(r, 1, 0.5)
    assert hit_at_k(r, 5, 0.5)
    assert not video_hit_at_k(r, 1)
    m = compute_metrics([r])
    assert m["R@1_IoU=0.5"]["value"] == 0.0
    assert m["R@5_IoU=0.5"]["value"] == 100.0
    assert m["mIoU"]["value"] == 0.0


def test_rank1_right_video_wrong_boundary():
    r = _res([("gt", 30, 40)])
    assert failure_type(r) == "wrong_boundary"
    assert compute_metrics([r])["VR@1"]["value"] == 100.0


def test_rank1_exact_and_no_prediction():
    assert failure_type(_res([("gt", 10, 20)])) == "correct"
    assert failure_type(_res([])) == "no_prediction"
    m = compute_metrics([_res([("gt", 10, 20)]), _res([])])
    assert m["R@1_IoU=0.7"]["value"] == 50.0
    assert m["null_results"] == 1
    assert m["rank1_outcome_IoU=0.5"]["correct"]["count"] == 1
