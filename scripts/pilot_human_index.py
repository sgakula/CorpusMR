"""Follow-up "what happened just before/after?" at corpus scale, with a human-written index (no Gemini, CPU only).

Index:   ActivityNet Captions val_2 sentences, one event each with its timestamps (an independent annotator).
Queries: val_1 sentences. The simulated answer is the val_1 annotator's OWN neighbouring sentence: the
         previous one ("just before"), or the next one for a paragraph's first sentence ("just after").
Retrieval is BM25 over val_2 (video documents for video ranking, event sentences for moments).

  query      query only
  append     query + answer as one query (video ranking); moment chosen by the strongest dev-selected rule
  timeline   answer matched against events on the stated side of each candidate within its video
  (timeline-loc: append's video ranking, timeline's moment choice)

Default run: tune lambda/mu on 1,000 dev queries, report on the rest with video-clustered bootstrap CIs and
the ask-only-when-unsure curve. With --sizes, re-run query/append/timeline (frozen lambda/mu) on random
sub-collections of each size to show how ambiguity and the follow-up's value change with collection size.

Annotations: https://cs.stanford.edu/people/ranjaykrishna/densevid/captions.zip (val_1.json, val_2.json)
Usage:  python scripts/pilot_human_index.py val_1.json val_2.json [--sizes 100,500,1000,2500,4885]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

import numpy as np
import scipy.sparse as sp

STOP = set("""a an the and or of to in on at is are was were be been being it its he she they his her their them him
this that these those with for from by as then while who which into out up down over again also there here are
has have had do does did can will just so very""".split())
PRON = {"he", "she", "they", "it", "his", "her", "their", "then", "after", "afterwards", "next", "finally", "later",
        "now", "once", "when", "another", "she's", "he's"}
DISCOURSE = PRON | {"this", "that", "these", "those", "also", "again", "still", "meanwhile", "soon", "eventually",
                    "shortly", "suddenly", "instead", "both", "other", "more", "some", "several", "while", "before"}


def _is_anaphoric(sent: str, idx: int) -> bool:
    words = re.findall(r"[a-z]+", sent.lower())
    if not words:
        return False
    if words[0] in DISCOURSE or any(w in PRON for w in words[:2]):
        return True
    if idx > 0 and words[0] == "the":
        return True
    return False


def toks(s):
    out = []
    for w in re.findall(r"[a-z]+", s.lower()):
        if w in STOP:
            continue
        if len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def iou(a, b):
    a, b = (min(a), max(a)), (min(b), max(b))
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


class Index:
    """BM25 over val_2 events (sentences) and videos (concatenated sentences) for a set of videos."""

    def __init__(self, v2: dict, vids: list[str], k1=1.2, b=0.75):
        self.vids = vids
        self.vid_idx = {v: k for k, v in enumerate(vids)}
        ev_vid, self.ev_ts, ev_tok, self.vid_events = [], [], [], []
        for v in vids:
            ids = []
            for ts, s in zip(v2[v]["timestamps"], v2[v]["sentences"]):
                ids.append(len(ev_vid))
                ev_vid.append(self.vid_idx[v])
                self.ev_ts.append((min(ts), max(ts)))
                ev_tok.append(toks(s))
            self.vid_events.append(np.array(ids))
        self.ev_vid = np.array(ev_vid)
        self.ev_start = np.array([t[0] for t in self.ev_ts])
        self.ev_end = np.array([t[1] for t in self.ev_ts])
        self.vocab = {}
        for d in ev_tok:
            for t in d:
                self.vocab.setdefault(t, len(self.vocab))
        self.W_ev = self._bm25(ev_tok, k1, b)
        df = np.bincount(self.W_ev.indices, minlength=len(self.vocab))
        self.ev_idf = np.log(1 + (len(ev_tok) - df + .5) / (df + .5))  # same IDF as the event BM25 weights
        self.W_vid = self._bm25([sum((ev_tok[e] for e in self.vid_events[k]), []) for k in range(len(vids))], k1, b)

    def _bm25(self, docs, k1, b):
        rows, cols, vals = [], [], []
        for i, d in enumerate(docs):
            for t, n in Counter(d).items():
                rows.append(i); cols.append(self.vocab[t]); vals.append(n)
        tf = sp.coo_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab)), dtype=np.float64)
        dl = np.asarray(tf.tocsr().sum(1)).ravel()
        df = np.bincount(tf.col, minlength=len(self.vocab))
        idf = np.log(1 + (len(docs) - df + .5) / (df + .5))
        w = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean()))
        return sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)

    def qvec(self, text):
        x = np.zeros(len(self.vocab))
        for t in toks(text):
            if t in self.vocab:
                x[self.vocab[t]] = 1.0
        return x

    def side(self, cs, rel, cand_events, tau=None):
        """c_r(e) = max over neighbours e' on side r of cs[e'], each weighted by exp(-gap/tau) when tau is set.
        gap = time between the neighbour's end and the candidate's start (before), or the candidate's end and the
        neighbour's start (after), floored at 0 for overlapping events. tau=None is the original, undecayed rule."""
        out = np.zeros(len(cand_events))
        for j, e in enumerate(cand_events):
            vev = self.vid_events[self.ev_vid[e]]
            s = vev[(self.ev_start[vev] < self.ev_start[e]) if rel == "before" else (self.ev_start[vev] > self.ev_start[e])]
            if len(s):
                if tau is None:
                    out[j] = cs[s].max()
                else:
                    gap = (self.ev_start[e] - self.ev_end[s]) if rel == "before" else (self.ev_start[s] - self.ev_end[e])
                    out[j] = (cs[s] * np.exp(-np.maximum(gap, 0.0) / tau)).max()
        return out

    def keywords(self, text, k=3):
        """The k highest-IDF content words of text (surface forms, first occurrence), in their original order."""
        seen, cand = set(), []
        for pos, w in enumerate(re.findall(r"[a-z]+", text.lower())):
            t = toks(w)
            if t and t[0] in self.vocab and t[0] not in seen:
                seen.add(t[0])
                cand.append((-self.ev_idf[self.vocab[t[0]]], pos, w))
        return " ".join(w for _, _, w in sorted(sorted(cand)[:k], key=lambda c: c[1]))

    def best_event(self, v, score):
        evs = self.vid_events[v]
        return evs[int(np.argmax(score[evs]))]

    def best_event_with_side(self, v, score, rel):
        evs = self.vid_events[v]
        st = self.ev_start[evs]
        ok = np.array([(st < s0).any() if rel == "before" else (st > s0).any() for s0 in st])
        cand = evs[ok] if ok.any() else evs
        return cand[int(np.argmax(score[cand]))]

    def pointer_event(self, v, ans_score, q_score, rel):
        evs = self.vid_events[v]
        a = evs[int(np.argmax(ans_score[evs]))]
        st = self.ev_start[evs]
        side = evs[st > self.ev_start[a]] if rel == "before" else evs[st < self.ev_start[a]]
        if not len(side):
            return self.best_event(v, q_score)
        return side[int(np.argmin(self.ev_start[side]))] if rel == "before" else side[int(np.argmax(self.ev_start[side]))]


def make_queries(v1, vids):
    qs = []
    for v in vids:
        S = v1[v]["sentences"]
        for i in range(len(S)):
            if i > 0:
                qs.append((v, i, S[i - 1], "before"))
            elif len(S) > 1:
                qs.append((v, i, S[i + 1], "after"))
            else:
                qs.append((v, i, None, None))
    return qs


def degrade(ix: Index, v1, queries, cond):
    """Answer conditions for the same queries, same question side.
    adjacent:  the neighbouring sentence (as make_queries).
    keywords:  only that sentence's 3 highest-IDF content words.
    two_away:  the sentence two events away on the same side (i-2 for "before", i+2 for "after");
               None where it does not exist (those queries are excluded from the two_away subset)."""
    if cond == "adjacent":
        return list(queries)
    out = []
    for v, i, ctx, rel in queries:
        if ctx is None:
            out.append((v, i, None, None))
        elif cond == "keywords":
            out.append((v, i, ix.keywords(ctx), rel))
        else:
            S, j = v1[v]["sentences"], (i - 2 if rel == "before" else i + 2)
            out.append((v, i, S[j], rel) if 0 <= j < len(S) else (v, i, None, None))
    return out


def evaluate(ix: Index, v1, queries, method, lam=1.0, mu=0.25, c1_rule="q", K=200, tau=None):
    """Per query: [video hit, R@1 IoU.5, R@1 IoU.7, localisation@.5 given the video, top-2 margin]."""
    K = min(K, len(ix.vids) - 1)
    out = []
    for v, i, ctx, rel in queries:
        gv, gt = ix.vid_idx[v], v1[v]["timestamps"][i]
        qv = ix.qvec(v1[v]["sentences"][i])
        sq_vid, sq_ev = ix.W_vid @ qv, ix.W_ev @ qv
        top2 = -np.partition(-sq_vid, 1)[:2]
        margin = (top2[0] - top2[1]) / max(top2[0], 1e-9)
        if method == "query" or ctx is None:
            top = int(np.argmax(sq_vid))
            pick = lambda vv: ix.best_event(vv, sq_ev)
        else:
            cv = ix.qvec(ctx)
            sc_vid, sc_ev = ix.W_vid @ np.maximum(qv, cv), ix.W_ev @ cv
            if method == "append":
                rule = sq_ev if c1_rule == "q" else ix.W_ev @ np.maximum(qv, cv)
                top = int(np.argmax(sc_vid))
                pick = lambda vv, rule=rule: ix.best_event(vv, rule)
            elif method == "append-rel":
                # append's video ranking; the moment is the best query match among events that HAVE a neighbour on
                # the asked side. Uses the before/after relation but nothing from the answer's content.
                top = int(np.argmax(sc_vid))
                pick = lambda vv, rel=rel: ix.best_event_with_side(vv, sq_ev, rel)
            elif method == "answer-pointer":
                # append's video ranking; find the event the answer describes and return its neighbour on the
                # other side (the event right after it for "before", right before it for "after").
                top = int(np.argmax(sc_vid))
                pick = lambda vv, rel=rel, sc_ev=sc_ev: ix.pointer_event(vv, sc_ev, sq_ev, rel)
            else:
                pool = np.argpartition(-sc_vid, K)[:K]
                cand = np.concatenate([ix.vid_events[p] for p in pool])
                qmax, cmax = max(sq_ev[cand].max(), 1e-9), max(sc_ev[cand].max(), 1e-9)
                jmap = dict(zip(cand.tolist(), (sq_ev[cand] / qmax + lam * ix.side(sc_ev / cmax, rel, cand, tau)).tolist()))
                gev = ix.vid_events[gv]
                if int(gev[0]) not in jmap:
                    jmap.update(zip(gev.tolist(), (sq_ev[gev] / qmax + lam * ix.side(sc_ev / cmax, rel, gev, tau)).tolist()))
                pick = lambda vv, jmap=jmap: max(ix.vid_events[vv].tolist(), key=lambda e: jmap.get(e, -1))
                if method == "timeline-loc":
                    top = int(np.argmax(sc_vid))
                else:
                    vmax = max(sc_vid[pool].max(), 1e-9)
                    best = np.array([max(jmap[e] for e in ix.vid_events[p]) for p in pool])
                    top = int(pool[int(np.argmax(sc_vid[pool] / vmax + mu * best))])
        hit = top == gv
        m = ix.ev_ts[pick(top)]
        out.append((hit, hit and iou(m, gt) >= .5, hit and iou(m, gt) >= .7, iou(ix.ev_ts[pick(gv)], gt) >= .5, margin))
    return np.array(out, dtype=float)


def boot_ci(a, b, groups, col, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = np.array(groups)
    uniq = np.unique(g)
    idx_by = {u: np.where(g == u)[0] for u in uniq}
    d = a[:, col] - b[:, col]
    stats = [d[np.concatenate([idx_by[u] for u in rng.choice(uniq, len(uniq))])].mean() for _ in range(n)]
    return round(100 * float(np.percentile(stats, 2.5)), 2), round(100 * float(np.percentile(stats, 97.5)), 2)


def mcnemar_p(a, b, col):
    from math import comb
    x, y = a[:, col] > 0, b[:, col] > 0
    w, l_ = int((x & ~y).sum()), int((y & ~x).sum())
    n = w + l_
    if n == 0:
        return 1.0
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l_) + 1)) / 2 ** n), 6)


def ask_gain_ci(q, t, asked, rate, groups, col=1, n=2000, seed=0):
    """CI (pp) of least-confident asking minus random asking at the same rate (random = its expectation)."""
    d = (asked.astype(float) - rate) * (t[:, col] - q[:, col])
    return boot_ci(d[:, None], np.zeros((len(d), 1)), groups, 0, n, seed)


def summary(R):
    return {k: {"VR@1": round(100 * a[:, 0].mean(), 2), "R@1_IoU=0.5": round(100 * a[:, 1].mean(), 2),
                "R@1_IoU=0.7": round(100 * a[:, 2].mean(), 2), "Loc@.5": round(100 * a[:, 3].mean(), 2)} for k, a in R.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("val1")
    ap.add_argument("val2")
    ap.add_argument("--sizes", default="", help="comma-separated sub-collection sizes (frozen lambda/mu)")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=0.25)
    ap.add_argument("--max-queries", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/naacl/pilot_human_index.json")
    ap.add_argument("--taus", default="off,15,30,45,60,90", help="temporal-decay grid in seconds ('off' = no decay)")
    ap.add_argument("--tie-pp", type=float, default=0.1,
                    help="select decay only if it beats 'off' on dev R@1/.5 by at least this many points")
    args = ap.parse_args()

    v1 = json.load(open(args.val1, encoding="utf-8"))
    v2 = json.load(open(args.val2, encoding="utf-8"))
    all_vids = sorted(set(v1) & set(v2))
    report = {}

    if not args.sizes:
        ix = Index(v2, all_vids)
        qs = make_queries(v1, all_vids)
        random.Random(args.seed).shuffle(qs)
        dev, test = qs[:1000], qs[1000:]
        print(f"videos {len(all_vids)} | events {len(ix.ev_vid)} | dev {len(dev)} test {len(test)}", flush=True)
        c1_rule = max(("q", "qc"), key=lambda r: evaluate(ix, v1, dev, "append", c1_rule=r)[:, 1].mean())
        grid = [(l, m) for l in (0.25, 0.5, 1.0, 2.0) for m in (0.25, 0.5, 1.0, 2.0)]
        lam, mu = max(grid, key=lambda lm: tuple(evaluate(ix, v1, dev, "timeline", *lm)[:, [1, 0]].mean(0)))
        dev_off = evaluate(ix, v1, dev, "timeline", lam, mu)
        print(f"dev-selected: append moment rule={c1_rule}, lambda={lam}, mu={mu}", flush=True)
        R = {"query": evaluate(ix, v1, test, "query"), "append": evaluate(ix, v1, test, "append", c1_rule=c1_rule),
             "append-rel": evaluate(ix, v1, test, "append-rel"), "answer-pointer": evaluate(ix, v1, test, "answer-pointer"),
             "timeline-loc": evaluate(ix, v1, test, "timeline-loc", lam, mu), "timeline": evaluate(ix, v1, test, "timeline", lam, mu)}
        groups = [q[0] for q in test]
        pron = np.array([(v1[v]["sentences"][i].strip().lower().split() or [""])[0] in PRON for v, i, _, _ in test])
        standalone = np.array([not _is_anaphoric(v1[v]["sentences"][i], i) for v, i, _, _ in test])
        sa_groups = [g for g, ok in zip(groups, standalone) if ok]
        report = {"n_videos": len(all_vids), "n_events": int(len(ix.ev_vid)), "n_dev": len(dev), "n_test": len(test),
                  "selected": {"append_rule": c1_rule, "lambda": lam, "mu": mu}, "test": summary(R),
                  "pronoun_led_share": round(100 * pron.mean(), 1), "pronoun_led": summary({k: a[pron] for k, a in R.items()}),
                  "non_pronoun_led": summary({k: a[~pron] for k, a in R.items()}),
                  "strict_standalone_share": round(100 * standalone.mean(), 1),
                  "strict_standalone": summary({k: a[standalone] for k, a in R.items()}),
                  "strict_standalone_ci_pp": {
                      f"{x}-{y}": {n: boot_ci(R[x][standalone], R[y][standalone], sa_groups, c) for c, n in ((0, "VR@1"), (1, "R@1_IoU=0.5"), (3, "Loc@.5"))}
                      for x, y in (("timeline", "append"), ("timeline", "query"))
                  } if standalone.any() else {},
                  "ci_pp": {f"{x}-{y}": {n: boot_ci(R[x], R[y], groups, c) for c, n in ((0, "VR@1"), (1, "R@1_IoU=0.5"), (3, "Loc@.5"))}
                            for x, y in (("timeline", "append"), ("timeline", "query"), ("append", "query"),
                                         ("timeline", "append-rel"), ("append-rel", "append"), ("timeline", "answer-pointer"))},
                  "mcnemar_p": {f"{x}-{y}": {n: mcnemar_p(R[x], R[y], c) for c, n in ((0, "VR@1"), (1, "R@1_IoU=0.5"), (3, "Loc@.5"))}
                                for x, y in (("timeline", "append"), ("timeline", "append-rel"), ("append-rel", "append"))},
                  "strict_standalone_rel": summary({k: R[k][standalone] for k in ("append", "append-rel", "timeline")}),
                  "strict_standalone_ci_rel": {n: boot_ci(R["timeline"][standalone], R["append-rel"][standalone], sa_groups, c)
                                               for c, n in ((0, "VR@1"), (1, "R@1_IoU=0.5"), (3, "Loc@.5"))}}
        conf, order = R["query"][:, 4], np.argsort(R["query"][:, 4])
        curve = []
        for rate in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
            asked = np.zeros(len(test), bool)
            asked[order[: int(round(rate * len(test)))]] = True
            mix = np.where(asked[:, None], R["timeline"], R["query"])
            curve.append({"ask_rate": rate, "R@1_IoU=0.5_least_confident": round(100 * mix[:, 1].mean(), 2),
                          "R@1_IoU=0.5_random": round(100 * (rate * R["timeline"][:, 1] + (1 - rate) * R["query"][:, 1]).mean(), 2),
                          "least_confident_minus_random_ci_pp": ask_gain_ci(R["query"], R["timeline"], asked, rate, groups)
                          if 0 < rate < 1 else [0.0, 0.0]})
        report["ask_curve"] = curve
        report["by_margin"] = [{"margin": [lo, hi], "n": int(((conf >= lo) & (conf < hi)).sum()),
                                "query": round(100 * R["query"][(conf >= lo) & (conf < hi), 1].mean(), 2),
                                "timeline": round(100 * R["timeline"][(conf >= lo) & (conf < hi), 1].mean(), 2)}
                               for lo, hi in ((0, .1), (.1, .3), (.3, .6), (.6, 1.01)) if ((conf >= lo) & (conf < hi)).any()]

        # --- Temporal decay: tau chosen jointly with lambda/mu on dev only; ties go to "off". ---
        taus = [None if t == "off" else float(t) for t in args.taus.split(",")]
        dev_curve = []
        for tau in taus:
            scored = []
            for lm in grid:
                if tau is None and lm == (lam, mu):
                    a = dev_off
                else:
                    a = evaluate(ix, v1, dev, "timeline", *lm, tau=tau)
                scored.append((tuple(a[:, [1, 0]].mean(0)), lm, a))
            key, lm, a = max(scored, key=lambda x: x[0])
            dev_curve.append({"tau": "off" if tau is None else tau, "lambda": lm[0], "mu": lm[1],
                              "dev_R@1_IoU=0.5": round(100 * key[0], 2), "dev_VR@1": round(100 * key[1], 2),
                              "dev_Loc@.5": round(100 * a[:, 3].mean(), 2)})
            print(f"dev tau={dev_curve[-1]['tau']}: lambda={lm[0]} mu={lm[1]} R@1/.5 {dev_curve[-1]['dev_R@1_IoU=0.5']:.2f} "
                  f"VR@1 {dev_curve[-1]['dev_VR@1']:.2f}", flush=True)
        off_row = dev_curve[taus.index(None)]
        best_row = max(dev_curve, key=lambda r: (r["dev_R@1_IoU=0.5"], r["dev_VR@1"]))
        gain = round(best_row["dev_R@1_IoU=0.5"] - off_row["dev_R@1_IoU=0.5"], 2)
        sel = best_row if (best_row is not off_row and gain >= args.tie_pp) else off_row
        tau_sel = None if sel["tau"] == "off" else sel["tau"]
        lam_d, mu_d = sel["lambda"], sel["mu"]
        print(f"decay selected: tau={sel['tau']} (best on dev {best_row['tau']}, +{gain} pp over off; tie margin "
              f"{args.tie_pp}) lambda={lam_d} mu={mu_d}", flush=True)
        report["decay"] = {"dev_curve": dev_curve, "best_on_dev": best_row["tau"], "best_minus_off_dev_pp": gain,
                           "tie_margin_pp": args.tie_pp, "selected": {"tau": sel["tau"], "lambda": lam_d, "mu": mu_d},
                           "gap_definition": "neighbour end to candidate start (before) / candidate end to neighbour "
                                             "start (after), floored at 0; weight exp(-gap/tau)"}

        # --- Answer conditions on test, all settings frozen from dev. ---
        cis = (("timeline", "append"), ("timeline", "append-rel"), ("append-rel", "append"),
               ("timeline+decay", "append"), ("timeline+decay", "timeline"), ("timeline+decay@fixed", "timeline"))
        cols = ((0, "VR@1"), (1, "R@1_IoU=0.5"), (3, "Loc@.5"))
        conds = {}
        for cond in ("adjacent", "keywords", "two_away"):
            qc = degrade(ix, v1, test, cond)
            Rc = {"query": R["query"]} if cond != "adjacent" else {k: R[k] for k in ("query", "append", "timeline")}
            if cond != "adjacent":
                Rc["append"] = evaluate(ix, v1, qc, "append", c1_rule=c1_rule)
                Rc["timeline"] = evaluate(ix, v1, qc, "timeline", lam, mu)
            Rc["append-rel"] = R["append-rel"] if cond == "adjacent" else evaluate(ix, v1, qc, "append-rel")
            # Decay with lambda/mu held at the no-decay values, to separate decay from the lambda change.
            Rc["timeline+decay@fixed"] = (Rc["timeline"] if tau_sel is None
                                         else evaluate(ix, v1, qc, "timeline", lam, mu, tau=tau_sel))
            Rc["timeline+decay"] = (Rc["timeline"] if tau_sel is None and (lam_d, mu_d) == (lam, mu)
                                    else evaluate(ix, v1, qc, "timeline", lam_d, mu_d, tau=tau_sel))
            if cond == "two_away":
                mask = np.array([q[2] is not None for q in qc])
                adj = {k: report_adj[k][mask] for k in report_adj}
            else:
                mask = np.ones(len(test), bool)
            g = [q[0] for q, ok in zip(test, mask) if ok]
            sub = {k: a[mask] for k, a in Rc.items()}
            conds[cond] = {"n": int(mask.sum()), "test": summary(sub),
                           "ci_pp": {f"{x}-{y}": {n: boot_ci(sub[x], sub[y], g, c) for c, n in cols} for x, y in cis}}
            if cond == "keywords":
                conds[cond]["examples"] = [{"answer": q[2], "keywords": k[2]} for q, k in zip(test[:5], qc[:5])]
            if cond == "two_away":
                conds[cond]["adjacent_same_subset"] = summary(adj)
                conds[cond]["excluded"] = "queries with no answer, or no sentence two events away on the asked side"
            print(f"{cond}: n={conds[cond]['n']} " + " | ".join(f"{k} R@1/.5 {v['R@1_IoU=0.5']:.2f}"
                                                                for k, v in conds[cond]["test"].items()), flush=True)
            if cond == "adjacent":
                report_adj = {k: Rc[k] for k in ("query", "append", "append-rel", "timeline", "timeline+decay")}
        report["answer_conditions"] = conds
    else:
        rows = []
        for n in [int(s) for s in args.sizes.split(",")]:
            vids = sorted(random.Random(args.seed + n).sample(all_vids, min(n, len(all_vids))))
            ix = Index(v2, vids)
            qs = make_queries(v1, vids)
            random.Random(args.seed).shuffle(qs)
            qs = qs[: args.max_queries]
            R = {m: evaluate(ix, v1, qs, m, args.lam, args.mu) for m in ("query", "append", "append-rel", "timeline")}
            s = summary(R)
            g = [q[0] for q in qs]
            rows.append({"videos": len(vids), "queries": len(qs), **{m: s[m] for m in s},
                         "ci_timeline_minus_query_R@1_IoU=0.5": boot_ci(R["timeline"], R["query"], g, 1),
                         "ci_timeline_minus_append_R@1_IoU=0.5": boot_ci(R["timeline"], R["append"], g, 1),
                         "ci_timeline_minus_append_rel_R@1_IoU=0.5": boot_ci(R["timeline"], R["append-rel"], g, 1)})
            print(f"{len(vids):5d} videos, {len(qs):5d} queries | VR@1 query {s['query']['VR@1']:6.2f} "
                  f"append {s['append']['VR@1']:6.2f} timeline {s['timeline']['VR@1']:6.2f} | R@1/.5 query "
                  f"{s['query']['R@1_IoU=0.5']:5.2f} append {s['append']['R@1_IoU=0.5']:5.2f} timeline {s['timeline']['R@1_IoU=0.5']:5.2f}", flush=True)
        report = {"sizes": rows, "lambda": args.lam, "mu": args.mu, "seed": args.seed}

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(report, indent=1)[:3000])


if __name__ == "__main__":
    main()
