"""Write the paper's deployed-system tables and text macros from the result files (no hand-typed numbers).

Main system (expanding boundaries, the default):
  results/naacl/context_96_expand.json (+ _analysis.json)        Table tab:deployed, latency, ask rule, health
Answer sources and question types (tightening-only boundaries, the runs made before expansion was the default):
  results/naacl/context_96_pooled.json         same-annotator answers, 2 runs pooled
  results/naacl/context_96_val2_pooled.json    second-annotator answers, 2 runs pooled
  results/naacl/context_96_keywords.json       three-keyword answers
  results/naacl/context_96_detail.json         detail question vs temporal question (129 queries)
Writes paper/naacl2027/tab_deployed.tex, tab_answers.tex, tab_latency.tex, res_deployed.tex.
Missing inputs produce red [TBD] placeholders.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper" / "naacl2027"  # generated LaTeX tables/macros go here
PAPER.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results" / "naacl"
TBD = r"\tbd{}"
K_TAU = 0.2  # ask threshold for the 1,000-video index: 25.0% asked on its dev slice


def load(name, key=None):
    p = RES / name
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get(key) if key else d


def f1(x):
    return TBD if x is None else f"{x:.1f}"


def sgn(x):
    s = f"{x:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s


def ci(d, key):
    if not d or key not in d:
        return TBD
    mean, (lo, hi) = d[key]
    return f"{sgn(mean)} \\mbox{{[{sgn(lo)}, {sgn(hi)}]}}"  # no line break inside the interval


def val(conds, c, k):
    m = (conds or {}).get(c)
    return m[k]["value"] if m and k in m else None


def ask_macros(ap):
    d, k = ap.get("context_96_expand", {}), ap.get("context_1k_expand", {})
    g = lambda x, *ks: (lambda v: TBD if v is None else v)(__import__("functools").reduce(lambda o, kk: (o or {}).get(kk), ks, x))
    return {"APHelpsDep": g(d, "R@1_IoU=0.5", "answer_helps"), "APHurtsDep": g(d, "R@1_IoU=0.5", "answer_hurts"),
            "APHelpsK": g(k, "R@1_IoU=0.5", "answer_helps"), "APHurtsK": g(k, "R@1_IoU=0.5", "answer_hurts"),
            "APAskedHelpsK": g(k, "asked_25pct", "helps"), "APAskedNK": g(k, "asked_25pct", "n"),
            "APNotAskedHelpsK": g(k, "not_asked", "helps"), "APNotAskedNK": g(k, "not_asked", "n")}


def fixed_pool(name, tag):
    """Macros + appendix table rows for the fixed-pool control (scripts/eval_fixed_pool.py)."""
    r = load(name, "report") or {}
    C, D = r.get("conditions", {}), r.get("paired_differences_pp", {})
    M = {f"FP{tag}{nm}Rone": f1(val(C, c, "R@1_IoU=0.5")) for nm, c in
         (("Query", "pool_query"), ("Append", "pool_append"), ("Side", "pool_side"), ("Timeline", "pool_timeline"),
          ("Shuffled", "pool_shuffled"), ("Reversed", "pool_reversed"))}
    for nm, b in (("Append", "pool_append"), ("Side", "pool_side"), ("Shuffled", "pool_shuffled"), ("Reversed", "pool_reversed"),
                  ("Query", "pool_query")):
        M[f"FP{tag}Timeline{nm}RCI"] = ci(D.get(f"pool_timeline-{b}"), "R@1_IoU=0.5")
        M[f"FP{tag}Timeline{nm}LocThreeCI"] = ci(D.get(f"pool_timeline-{b}"), "Loc@0.3")
    cr = r.get("candidate_recall", {})
    M[f"FP{tag}VideoRecall"] = f1(cr.get("video_in_pool"))
    M[f"FP{tag}EventRecall"] = f1(cr.get("event_iou50_in_pool"))
    rows = [(lab, [f1(val(C, c, k)) for k in ("VR@1", "R@1_IoU=0.5", "Loc@0.3")]) for lab, c in
            (("Query only", "pool_query"), ("Append", "pool_append"), ("Side indicator", "pool_side"),
             ("Timeline", "pool_timeline"), ("Shuffled answer", "pool_shuffled"), ("Reversed side", "pool_reversed"))]
    return M, rows, r


def main():
    rep = load("context_96_expand.json", "report") or {}
    ana = load("context_96_expand_analysis.json") or {}
    conds = rep.get("conditions", {})
    diffs = rep.get("paired_differences_pp", {})
    pool = load("context_96_pooled.json") or {}
    pool2 = load("context_96_val2_pooled.json") or {}
    kw = load("context_96_keywords.json", "report") or {}
    det = load("context_96_detail.json", "report") or {}
    n = rep.get("n_queries", TBD)
    nv = rep.get("n_videos", TBD)
    nqv = rep.get("n_query_videos", TBD)
    # 1,000-video index: the same test queries with 904 distractor videos added (context_1k_expand)
    rk = load("context_1k_expand.json", "report") or {}
    ck, dk = rk.get("conditions", {}), rk.get("paired_differences_pp", {})
    ak = load("context_1k_expand_analysis.json") or {}
    M_k = f"{rk['n_videos']:,}" if rk else TBD

    # ---- Table: main deployed system ----
    rows = [("Query only", "query"), ("Append", "append"), ("Append + side", "append_qloc_rel"),
            ("Timeline", "timeline"), ("Hybrid", "hybrid")]
    keys = ("VR@1", "VR@5", "R@1_IoU=0.5", "R@5_IoU=0.5", "Loc@0.3")
    # Charades-STA (second dataset): its own 1,334-video collection, run_charades_queue.sh
    rc = load("context_charades_all.json", "report") or {}
    cc, dch = rc.get("conditions", {}), rc.get("paired_differences_pp", {})
    rcr = (load("context_charades_all.json") or {}).get("records")
    # ActivityNet columns come from the 1,000-video index (context_1k_expand); the 96-video run is cited in the text only.
    s5 = ak.get("start_within_5s_R@1", {})
    ckeys = ("VR@1", "VR@5", "R@1_IoU=0.5", "R@5_IoU=0.5")
    best = {k: max((val(ck, c, k) for _, c in rows if val(ck, c, k) is not None), default=None) for k in keys}
    best5 = max(s5.values(), default=None)
    bestc = {k: max((val(cc, c, k) for _, c in rows if val(cc, c, k) is not None), default=None) for k in ckeys}
    bold = lambda x, b: TBD if x is None else (rf"\textbf{{{x:.1f}}}" if x == b else f"{x:.1f}")
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{lcccccc|cccc}", r"\toprule",
         rf" & \multicolumn{{6}}{{c|}}{{ActivityNet Captions, {M_k} videos}} & \multicolumn{{4}}{{c}}{{Charades-STA, {rc.get('n_videos', 0):,} videos}} \\",
         r" & VR@1 & VR@5 & R@1/.5 & R@5/.5 & Loc/.3 & Start@5s & VR@1 & VR@5 & R@1/.5 & R@5/.5 \\", r"\midrule"]
    for label, c in rows:
        cells = [bold(val(ck, c, k), best[k]) for k in keys] + [bold(s5.get(c), best5)]
        cells += [("--" if c == "hybrid" and val(cc, c, k) is None else bold(val(cc, c, k), bestc[k])) for k in ckeys]
        L.append(f"{label} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", rf"\textit{{Timeline, whole video}} & -- & -- & {f1(ak.get('whole_video_R@1_IoU=0.5', {}).get('timeline'))} & -- & -- & -- & -- & -- & -- & -- \\",
          r"\bottomrule", r"\end{tabular}}",
          rf"\caption{{Deployed CorpusMR, one run per dataset. ActivityNet Captions: {rk.get('n_queries', 0)} test queries on {nqv} videos, "
          rf"same-annotator answers, searching all {M_k} videos (automatic captions). Charades-STA: every test query with a non-overlapping "
          rf"neighbouring moment as the answer ({rc.get('n_queries', 0):,}), 10\,s events. Each condition reranks at most 20 candidates from "
          rf"its own retrieval. R@5 and VR@5 count the first five results. Whole video: Timeline's first video returned in full (R@1/.5). Best value in bold.}}",
          r"\label{tab:deployed}", r"\end{table}"]
    (PAPER / "tab_deployed.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- Table: answer sources and question types, 1,000-video index, deployed (expanding) boundaries ----
    a_same = rk
    a_v2 = load("context_1k_val2.json", "report") or {}
    a_kw = load("context_1k_keywords.json", "report") or {}
    a_det = load("context_1k_detail.json", "report") or {}
    def arow(label, r):
        c, d = r.get("conditions", {}), r.get("paired_differences_pp", {})
        g = lambda x: f1(val(c, x, "R@1_IoU=0.5"))
        return (f"{label} ({r.get('n_queries', TBD)}) & {g('query')} & {g('append')} & {g('append_qloc_rel')} & {g('timeline')} & "
                f"{ci(d.get('timeline-query'), 'R@1_IoU=0.5')} & {ci(d.get('timeline-append_qloc_rel'), 'R@1_IoU=0.5')} \\\\")
    dc2, dd2 = a_det.get("conditions", {}), a_det.get("paired_differences_pp", {})
    # macros for the text (Kw*, Det*) now come from the 1,000-video runs
    kc, kd = a_kw.get("conditions", {}), a_kw.get("paired_differences_pp", {}).get("timeline-append_qloc_rel", {})
    dc, dd = dc2, dd2
    T = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Answer (queries) & Query & Append & +side & Timeline & Timeline $-$ query & Timeline $-$ +side \\", r"\midrule",
         arow("Same annotator", a_same), arow("Second annotator", a_v2), arow("3 rarest words", a_kw),
         r"\midrule",
         rf"\multicolumn{{7}}{{l}}{{\emph{{Which question to ask ({a_det.get('n_queries', TBD)} queries)}}}} \\",
         r" & \multicolumn{2}{c}{R@1/.5} & \multicolumn{2}{c}{Loc/.3} & \multicolumn{2}{c}{vs.\ detail (R@1/.5)} \\",
         f"Detail (appended) & \\multicolumn{{2}}{{c}}{{{f1(val(dc2, 'detail', 'R@1_IoU=0.5'))}}} & "
         f"\\multicolumn{{2}}{{c}}{{{f1(val(dc2, 'detail', 'Loc@0.3'))}}} & \\multicolumn{{2}}{{c}}{{--}} \\\\",
         f"Temporal (Timeline) & \\multicolumn{{2}}{{c}}{{{f1(val(dc2, 'timeline', 'R@1_IoU=0.5'))}}} & "
         f"\\multicolumn{{2}}{{c}}{{{f1(val(dc2, 'timeline', 'Loc@0.3'))}}} & \\multicolumn{{2}}{{c}}{{{ci(dd2.get('timeline-detail'), 'R@1_IoU=0.5')}}} \\\\",
         f"Detail + temporal & \\multicolumn{{2}}{{c}}{{{f1(val(dc2, 'detail_timeline', 'R@1_IoU=0.5'))}}} & "
         f"\\multicolumn{{2}}{{c}}{{{f1(val(dc2, 'detail_timeline', 'Loc@0.3'))}}} & \\multicolumn{{2}}{{c}}{{{ci(dd2.get('detail_timeline-detail'), 'R@1_IoU=0.5')}}} \\\\",
         r"\bottomrule", r"\end{tabular}}",
         r"\caption{Other answers and questions, deployed system on the 1,000-video ActivityNet index, one run each: R@1/.5 for "
         r"other answer sources (top) and for the content-style question ``describe the moment in more detail'' (bottom; "
         r"answered with the second annotator's description of the same moment). Differences in points with 95\% "
         r"video-clustered CIs.}",
         r"\label{tab:answers}", r"\end{table}"]
    (PAPER / "tab_answers.tex").write_text("\n".join(T) + "\n", encoding="utf-8")

    # ---- Appendix: tightening-only boundaries (first full run) ----
    v3 = load("context_96_v3.json", "report") or {}
    a3 = load("context_96_v3_analysis.json") or {}
    c3 = v3.get("conditions", {})
    rows3 = [("Query only", "query"), ("Append", "append"), ("Append + side", "append_qloc_rel"),
             ("LLM-merged query", "fuse"), ("Timeline", "timeline")]
    k3 = ("VR@1", "R@1_IoU=0.5", "mIoU", "Loc@0.3")
    w3 = a3.get("whole_video_R@1_IoU=0.5", {})
    L = [r"\begin{table}[h]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{lccccc}", r"\toprule", r" & VR@1 & R@1/.5 & mIoU & Loc/.3 & R@1/.5, whole video \\", r"\midrule"]
    for label, c in rows3:
        L.append(f"{label} & " + " & ".join(f1(val(c3, c, k)) for k in k3) + f" & {f1(w3.get(c))} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}",
          rf"\caption{{First deployed run ({v3.get('n_queries', TBD)} test queries, same-annotator answers) with boundary "
          rf"tightening only. Last column: each condition's first video returned in full, which beats every condition's own "
          rf"boundaries. Median prediction {a3.get('pred_len_sec_median', {}).get('timeline', 0):.0f}\,s vs.\ annotated "
          rf"{a3.get('gt_len_sec_median', 0):.0f}\,s; only {f1(a3.get('oracle_best_event_IoU>=0.5'))}\% of queries have any indexed "
          rf"event with IoU$\geq$0.5. LLM-merged: Gemini rewrites query and answer into one query.}}",
          r"\label{tab:tight}", r"\end{table}"]
    (PAPER / "tab_tight.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- Scaling sentence (Qdrant server as in the Docker package; embedded Qdrant for contrast) ----
    sc = load("scale_latency_server.json") or {}
    emb = {r["videos"]: r for r in (load("scale_latency.json") or {}).get("rows", [])}
    rowsS = {r["videos"]: r for r in sc.get("rows", [])}
    if rowsS:
        lo, hi = rowsS[min(rowsS)], rowsS[max(rowsS)]
        e = emb.get(hi["videos"])
        scale = (f"To check scaling, we index the human-written \\texttt{{val\\_2}} descriptions of {lo['videos']:,} to "
                 f"{hi['videos']:,} videos ({hi['events']:,} events) in the Qdrant server of the Docker package: the search "
                 f"stages that do not call Gemini take {lo['latency_ms']['answer']['p50'] / 1000:.2f}\\,s and "
                 f"{hi['latency_ms']['answer']['p50'] / 1000:.2f}\\,s (median, with an answer). The embedded Qdrant mode "
                 f"scans every point and is meant for small collections"
                 + (f" ({e['latency_ms']['answer']['p50'] / 1000:.1f}\\,s at {hi['videos']:,} videos)." if e else "."))
    else:
        scale = TBD

    fp96, rows96, r96 = fixed_pool("fixed_pool_96.json", "")
    fpk, rowsk, rk1 = fixed_pool("fixed_pool_1k.json", "K")

    # ---- Macros ----
    def outcome(c, k):
        o = conds.get(c, {}).get("rank1_outcome_IoU=0.5", {})
        return f"{o[k]['pct']:.1f}" if k in o else TBD
    curve = rep.get("ask_curve", [])
    pick = next((p for p in curve if p["threshold"] == 0.5), None)  # tau = 0.5, chosen on the dev slice
    a30 = next((p for p in ana.get("ask_curve", []) if round(p["ask_rate"], 2) == 0.3), None)
    lat = rep.get("latency_ms_by_stage", {})
    sh = rep.get("stage_health", {})
    # latency: separate run of the same 253 test queries with the index on Qdrant Cloud (as hosted), scripts/eval_context.py
    rlat = load("latency_1k_cloud.json", "report") or {}
    latk, shk = rlat.get("latency_ms_by_stage", {}) or rk.get("latency_ms_by_stage", {}), rk.get("stage_health", {})
    totk = lambda c, q: f1(latk[c]["total"][q] / 1000) if latk.get(c, {}).get("total") else TBD
    tot = lambda c, q: f1(lat[c]["total"][q] / 1000) if lat.get(c, {}).get("total") else TBD
    sp = ana.get("shared_pool", {}).get("ci_timeline_minus", {})
    st5 = ana.get("start_within_5s_ci_timeline_minus", {})
    rng = lambda x: f"\\mbox{{[{sgn(x[0])}, {sgn(x[1])}]}}" if x else TBD
    pd = pool.get("pooled_diffs_pp", {})
    pd2 = pool2.get("pooled_diffs_pp", {})
    pr = pool.get("per_run", {})
    M = {
        "DepN": n, "DepVideos": nv, "DepQueryVideos": nqv, "DepValN": pool2.get("n_queries", TBD),
        "DepDetailN": det.get("n_queries", TBD),
        **{f"Dep{nm}Rone": f1(val(conds, c, "R@1_IoU=0.5")) for nm, c in
           (("Query", "query"), ("Append", "append"), ("Side", "append_qloc_rel"), ("Timeline", "timeline"), ("Hybrid", "hybrid"))},
        **{f"Dep{nm}VR": f1(val(conds, c, "VR@1")) for nm, c in
           (("Query", "query"), ("Append", "append"), ("Timeline", "timeline"))},
        "DepTimelineQueryRCI": ci(diffs.get("timeline-query"), "R@1_IoU=0.5"),
        "DepTimelineAppendRCI": ci(diffs.get("timeline-append"), "R@1_IoU=0.5"),
        "DepTimelineAppendVRCI": ci(diffs.get("timeline-append"), "VR@1"),
        "DepTimelineAppendLocCI": ci(diffs.get("timeline-append"), "Loc@0.5"),
        "DepTimelineSideRCI": ci(diffs.get("timeline-append_qloc_rel"), "R@1_IoU=0.5"),
        "DepTimelineSideLocThreeCI": ci(diffs.get("timeline-append_qloc_rel"), "Loc@0.3"),
        "DepTimelineHybridRCI": ci(diffs.get("timeline-hybrid"), "R@1_IoU=0.5"),
        "DepSideQueryRCI": ci(diffs.get("append_qloc_rel-query"), "R@1_IoU=0.5"),
        "DepStartSideCI": rng(st5.get("append_qloc_rel")), "DepStartAppendCI": rng(st5.get("append")),
        "DepSharedN": ana.get("shared_pool", {}).get("n", TBD),
        "DepSharedSideLocThreeCI": rng(sp.get("append_qloc_rel", {}).get("Loc@0.3")),
        "DepQueryWrongBoundary": outcome("query", "wrong_boundary"),
        "DepAppendWrongBoundary": outcome("append", "wrong_boundary"),
        "DepWholeTimeline": f1(ana.get("whole_video_R@1_IoU=0.5", {}).get("timeline")),
        "DepWholeAppend": f1(ana.get("whole_video_R@1_IoU=0.5", {}).get("append")),
        "DepOracleEvent": f1(ana.get("oracle_best_event_IoU>=0.5")),
        "DepGtLen": f"{ana['gt_len_sec_median']:.0f}" if ana else TBD,
        "DepPredLen": f"{ana['pred_len_sec_median']['timeline']:.0f}" if ana else TBD,
        "DepAskRate": f1(pick["ask_rate"]) if pick else TBD,
        "DepAskRone": f1(pick["R@1_IoU=0.5"]) if pick else TBD,
        "DepAskLeastThirty": f1(a30["least_confident"]) if a30 else TBD,
        "DepAskRandomThirty": f1(a30["random_expected"]) if a30 else TBD,
        "DepAskGapThirtyCI": rng(a30["gap_ci_pp"]) if a30 else TBD,
        "DepLatQuery": tot("query", "p50"), "DepLatTimeline": tot("timeline", "p50"), "DepLatTimelineP": tot("timeline", "p95"),
        "DepHealthIntent": sh.get("intent", {}).get("calls", TBD),
        "DepHealthGround": f"{sh.get('ground_expand', {}).get('calls', 0):,}",
        "DepHealthGroundFb": sh.get("ground_expand", {}).get("fallback", 0),
        "DepHealthRewrite": sh.get("rewrite", {}).get("calls", TBD),
        "DepHealthRewriteEmpty": sh.get("rewrite", {}).get("empty", 0),
        # tightening-only runs
        "TightSameSideRCI": ci(pd.get("timeline-append_qloc_rel"), "R@1_IoU=0.5"),
        "TightSameSideLocThreeCI": ci(pd.get("timeline-append_qloc_rel"), "Loc@0.3"),
        "TightSameAppendVRCI": ci(pd.get("timeline-append"), "VR@1"),
        "TightValSideRCI": ci(pd2.get("timeline-append_qloc_rel"), "R@1_IoU=0.5"),
        "TightRunOneT": f1((pr.get("timeline") or [{}])[0].get("R@1_IoU=0.5")),
        "TightRunTwoT": f1((pr.get("timeline") or [{}])[-1].get("R@1_IoU=0.5")),
        "TightRunOneA": f1((pr.get("append") or [{}])[0].get("R@1_IoU=0.5")),
        "TightRunTwoA": f1((pr.get("append") or [{}])[-1].get("R@1_IoU=0.5")),
        "KwTimelineRone": f1(val(kc, "timeline", "R@1_IoU=0.5")),
        "KwSideLocThreeCI": ci(kd, "Loc@0.3"),
        "DetTimelineDetailCI": ci(dd.get("timeline-detail"), "R@1_IoU=0.5"),
        "DetBothDetailCI": ci(dd.get("detail_timeline-detail"), "R@1_IoU=0.5"),
        "DetBothQueryCI": ci(dd.get("detail_timeline-query"), "R@1_IoU=0.5"),
        "DetDetailRone": f1(val(dc, "detail", "R@1_IoU=0.5")), "DetTimelineRone": f1(val(dc, "timeline", "R@1_IoU=0.5")),
        "DetBothRone": f1(val(dc, "detail_timeline", "R@1_IoU=0.5")), "DetQueryRone": f1(val(dc, "query", "R@1_IoU=0.5")),
        "ScaleSentence": scale,
        # ask policy (scripts/ask_policy.py): help/hurt counts of the answer, R@1/.5
        **ask_macros(load("ask_policy.json") or {}),
        **fp96, **fpk,
        "KVideos": f"{rk['n_videos']:,}" if rk else TBD, "KDistractors": f"{rk['n_videos'] - nv:,}" if rk and isinstance(nv, int) else TBD,
        **{f"K{nm}Rone": f1(val(ck, c, "R@1_IoU=0.5")) for nm, c in
           (("Query", "query"), ("Append", "append"), ("Side", "append_qloc_rel"), ("Timeline", "timeline"), ("Hybrid", "hybrid"))},
        **{f"K{nm}VR": f1(val(ck, c, "VR@1")) for nm, c in (("Query", "query"), ("Append", "append"), ("Timeline", "timeline"))},
        "KTimelineQueryRCI": ci(dk.get("timeline-query"), "R@1_IoU=0.5"),
        "KTimelineAppendRCI": ci(dk.get("timeline-append"), "R@1_IoU=0.5"),
        "KTimelineSideRCI": ci(dk.get("timeline-append_qloc_rel"), "R@1_IoU=0.5"),
        "CVideos": f"{rc['n_videos']:,}" if rc else TBD, "CN": rc.get("n_queries", TBD),
        **{f"C{nm}Rone": f1(val(cc, c, "R@1_IoU=0.5")) for nm, c in
           (("Query", "query"), ("Append", "append"), ("Side", "append_qloc_rel"), ("Timeline", "timeline"))},
        **{f"C{nm}VR": f1(val(cc, c, "VR@1")) for nm, c in (("Query", "query"), ("Append", "append"), ("Timeline", "timeline"))},
        "CTimelineQueryRCI": ci(dch.get("timeline-query"), "R@1_IoU=0.5"),
        "CTimelineAppendRCI": ci(dch.get("timeline-append"), "R@1_IoU=0.5"),
        "CTimelineSideRCI": ci(dch.get("timeline-append_qloc_rel"), "R@1_IoU=0.5"),
        "CSideQueryRCI": ci(dch.get("append_qloc_rel-query"), "R@1_IoU=0.5"),
        "CAppendQueryRCI": ci(dch.get("append-query"), "R@1_IoU=0.5"),
        "CAppendQueryVRCI": ci(dch.get("append-query"), "VR@1"),
        "CTimelineQueryVRCI": ci(dch.get("timeline-query"), "VR@1"),
        "CTimelineQueryLocThreeCI": ci(dch.get("timeline-query"), "Loc@0.3"),
        "CTimelineAppendLocThreeCI": ci(dch.get("timeline-append"), "Loc@0.3"),
        "CInPoolQuery": f1(100 * sum(r["loc_source"] != "not_in_pool" for r in rcr["query"]) / len(rcr["query"])) if rcr else TBD,
        "CInPoolTimeline": f1(100 * sum(r["loc_source"] != "not_in_pool" for r in rcr["timeline"]) / len(rcr["timeline"])) if rcr else TBD,
        "CQueryLocThree": f1(val(cc, "query", "Loc@0.3")), "CTimelineLocThree": f1(val(cc, "timeline", "Loc@0.3")),
        "KWholeTimeline": f1(ak.get("whole_video_R@1_IoU=0.5", {}).get("timeline")),
        "KN": rk.get("n_queries", TBD), "KValN": a_v2.get("n_queries", TBD), "KDetailN": a_det.get("n_queries", TBD),
        "KQueryRfive": f1(val(ck, "query", "R@5_IoU=0.5")), "KTimelineRfive": f1(val(ck, "timeline", "R@5_IoU=0.5")),
        "KQueryVRfive": f1(val(ck, "query", "VR@5")), "KTimelineVRfive": f1(val(ck, "timeline", "VR@5")),
        "KTimelineQueryRfiveCI": ci(dk.get("timeline-query"), "R@5_IoU=0.5"),
        "KTimelineAppendRfiveCI": ci(dk.get("timeline-append"), "R@5_IoU=0.5"),
        "KTimelineSideRfiveCI": ci(dk.get("timeline-append_qloc_rel"), "R@5_IoU=0.5"),
        "CTimelineQueryRfiveCI": ci(dch.get("timeline-query"), "R@5_IoU=0.5"),
        "CTimelineAppendRfiveCI": ci(dch.get("timeline-append"), "R@5_IoU=0.5"),
        "KTimelineHybridRCI": ci(dk.get("timeline-hybrid"), "R@1_IoU=0.5"),
        "KTimelineSideLocThreeCI": ci(dk.get("timeline-append_qloc_rel"), "Loc@0.3"),
        "KTimelineAppendLocThreeCI": ci(dk.get("timeline-append"), "Loc@0.3"),
        "KTimelineQueryLocThreeCI": ci(dk.get("timeline-query"), "Loc@0.3"),
        "KSideQueryRCI": ci(dk.get("append_qloc_rel-query"), "R@1_IoU=0.5"),
        "KAppendQueryRCI": ci(dk.get("append-query"), "R@1_IoU=0.5"),
        "KAppendQueryVRCI": ci(dk.get("append-query"), "VR@1"),
        "KValTimelineQueryRCI": ci(a_v2.get("paired_differences_pp", {}).get("timeline-query"), "R@1_IoU=0.5"),
        "KValTimelineSideRCI": ci(a_v2.get("paired_differences_pp", {}).get("timeline-append_qloc_rel"), "R@1_IoU=0.5"),
        "KKwTimelineQueryRCI": ci(a_kw.get("paired_differences_pp", {}).get("timeline-query"), "R@1_IoU=0.5"),
        "KGtLen": f"{ak['gt_len_sec_median']:.0f}" if ak else TBD,
        **({"KAskLeastThirty": f1(k30["least_confident"]), "KAskRandomThirty": f1(k30["random_expected"]),
            "KAskGapThirtyCI": rng(k30["gap_ci_pp"])} if (k30 := next((p for p in ak.get("ask_curve", []) if round(p["ask_rate"], 2) == 0.3), None))
           else {"KAskLeastThirty": TBD, "KAskRandomThirty": TBD, "KAskGapThirtyCI": TBD}),
        "KLatQuery": totk("query", "p50"), "KLatTimeline": totk("timeline", "p50"), "KLatTimelineP": totk("timeline", "p95"),
        "KHealthIntent": shk.get("intent", {}).get("calls", TBD),
        "KHealthGround": f"{shk.get('ground_expand', {}).get('calls', 0):,}",
        "KHealthGroundFb": shk.get("ground_expand", {}).get("fallback", 0),
        "KHealthRewrite": shk.get("rewrite", {}).get("calls", TBD),
        "KHealthRewriteEmpty": shk.get("rewrite", {}).get("empty", 0),
        # tau for the 1,000-video index, set on its dev slice (dev_1k_expand) for a ~25% ask rate
        "KAskTau": f"{K_TAU}", "KAskDevRate": f1(next((p["ask_rate"] for p in (load("dev_1k_expand.json", "report") or {}).get("ask_curve", []) if p["threshold"] == K_TAU), None)),
        "KAskRate": f1(next((p["ask_rate"] for p in rk.get("ask_curve", []) if p["threshold"] == K_TAU), None)),
        "KAskRone": f1(next((p["R@1_IoU=0.5"] for p in rk.get("ask_curve", []) if p["threshold"] == K_TAU), None)),
        "DetDetailLocThree": f1(val(dc, "detail", "Loc@0.3")), "DetTimelineLocThree": f1(val(dc, "timeline", "Loc@0.3")),
    }
    (PAPER / "res_deployed.tex").write_text("% generated by scripts/make_paper_tables.py\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()), encoding="utf-8")

    # ---- Appendix: fixed-pool control ----
    if rk1:  # 1,000-video index only; the 96-video run (fixed_pool_96.json) is kept but not reported
        T = [r"\begin{table}[H]", r"\centering\small", r"\begin{tabular}{lccc}", r"\toprule",
             r"Ranking & VR@1 & R@1/.5 & Loc/.3 \\", r"\midrule"]
        for lab, b in rowsk:
            T.append(f"{lab} & " + " & ".join(b) + r" \\")
        T += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{Fixed-pool control on the {M_k}-video index: one candidate pool per query (Timeline's), ranked in each way; only the use of the "
              r"answer changes, and boundaries (query only) are shared. Side indicator: Timeline's formula with the neighbour "
              r"term replaced by 1/0 for ``has an event on the asked side''. Shuffled: another video's answer. Reversed: the "
              r"correct answer on the opposite side. 253 test queries; a separate run from Table~\ref{tab:deployed}, so the same "
              r"ranking can differ by about 2 points (Gemini boundaries are not deterministic).}", r"\label{tab:fixedpool}", r"\end{table}"]
        (PAPER / "tab_fixedpool.tex").write_text("\n".join(T) + "\n", encoding="utf-8")

    # ---- Latency ----
    stages = [("intent", "Query type (Gemini)"), ("retrieve", "Retrieve + fuse"), ("rerank_text", "Cross-encoder rerank"),
              ("hyde_rewrite", "HyDE rewrite (when weak)"), ("context", "Timeline matching"), ("ground", "Boundaries (Gemini)"),
              ("total", "Total")]

    def cell(c, s):
        d = latk.get(c, {}).get(s)
        return f"{d['p50'] / 1000:.1f} / {d['p95'] / 1000:.1f}" if d else "--"
    L = [r"\begin{table}[H]", r"\centering\small", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lcc}", r"\toprule",
         r"Stage & Query only & With answer \\", r"\midrule"]
    L += [f"{lab} & {cell('query', k)} & {cell('timeline', k)} \\\\" for k, lab in stages]
    L += [r"\bottomrule", r"\end{tabular}}",
          rf"\caption{{Latency per stage in seconds (median / 95th percentile) for the {rlat.get('n_queries', 0)} test queries on the {M_k}-video index as hosted: index on Qdrant Cloud, one NVIDIA T4 GPU, Gemini calls over the "
          r"network; stages that did not run for a query are not counted. The answer is a second turn of the same query, "
          r"so its query type is reused.}", r"\label{tab:latency}", r"\end{table}"]
    (PAPER / "tab_latency.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote tab_deployed.tex, tab_answers.tex, tab_latency.tex, res_deployed.tex")


if __name__ == "__main__":
    main()
