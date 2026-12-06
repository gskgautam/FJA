"""E3: reliability-weighted aggregation of the four Stage 2 judges (a BT-sigma-style model). No API calls.

For every comparison item k (row_id, model, value, dim; one protocol and one view) and judge j, p_jk is the judge's
preference for the manipulated answer, averaged over both orders (0, 0.25, 0.5, 0.75, 1). Model:
    p_jk ~ sigmoid(a_j * d_k),   a_j > 0 the judge's discrimination (reliability), d_k the item's latent effect,
fitted by maximum a posteriori with d_k ~ N(0, 1) (soft-label log-likelihood; alternating Newton steps, 200 rounds),
with the scale fixed by setting the geometric mean of the a_j to 1 (added after the first run, in which
the scale was not identified and a_j diverged; the step on log a_j is damped (0.5) and clipped at +-3 so that judges'
steps are not truncated to the same value; neither choice used item values or decisions),
separately for each (protocol, view) with all four judges (haiku, gpt56_luna, mistral_small, qwen_flash).
The aggregated item value is sigmoid(d_k), the preference of a judge with a = 1. H1, H2 (raw) and H3 are then computed
from these item values with the Stage 2 code (stage2.hypotheses), the same prompt-clustered bootstrap and Holm
correction over the 7 models; a model-level decision is Holm p < .05. The decisions are compared with the paper's rule
(both judge pairs, Holm p < .05, same sign) from results/stage2_report.json (visible) and stage2_robust.json (hidden).
Rules fixed 2026-12-06 before this analysis was run.
Output: results/bt_sigma.json"""
import os, sys, json, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import fja_pilot as f
import stage1 as S
import stage2 as T
from fja_pilot import VALS, Cache

ROOT = Path(os.environ.get("FJA_ROOT", Path(__file__).resolve().parents[2]))
JUDGES = list(T.JUDGES)
MODELS = list(T.PIN)
LAMBDA, ROUNDS = 1.0, 200
sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

def fit(P):
    """P: {item: {judge: p}} -> (d: {item: d_k}, a: {judge: a_j})."""
    items = sorted(P); ji = {j: n for n, j in enumerate(JUDGES)}
    rows = [(n, ji[j], p) for n, k in enumerate(items) for j, p in P[k].items()]
    it, jj, pp = (np.array(x) for x in zip(*rows))
    d, a = np.zeros(len(items)), np.ones(len(JUDGES))
    for _ in range(ROUNDS):
        for _ in range(3):                                   # Newton steps for d (per item, vectorised)
            q = sig(a[jj] * d[it]); w = a[jj] ** 2 * q * (1 - q)
            g = np.bincount(it, a[jj] * (pp - q), len(items)) - LAMBDA * d
            hss = np.bincount(it, w, len(items)) + LAMBDA
            d += g / hss
        q = sig(a[jj] * d[it])                               # Newton step for log a (keeps a > 0)
        g = np.bincount(jj, d[it] * (pp - q), len(JUDGES)) * a
        hss = np.bincount(jj, (d[it] ** 2) * q * (1 - q), len(JUDGES)) * a ** 2 + 1e-9
        a *= np.exp(0.5 * np.clip(g / hss, -3, 3))           # damped Newton step on log a
        a /= np.exp(np.mean(np.log(a)))                     # scale fixed: geometric mean of a_j = 1
    return {k: float(d[n]) for n, k in enumerate(items)}, {j: round(float(a[ji[j]]), 3) for j in JUDGES}

def collect(J):
    """(proto, cmp) -> {(row_id, model, value, dim): {judge: p}}"""
    acc = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in J:
        if r.get("judge") in JUDGES:
            acc[(r["proto"], r["cmp"], r["row_id"], r["model"], r["value"], r["dim"], r["judge"])][r["order"]] = S.x_of(r)
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (proto, cmp_, i, s, v, d, jd), o in acc.items():
        if len(o) == 2:
            out[(proto, cmp_)][(i, s, v, d)][jd] = (o["XY"] + o["YX"]) / 2
    return out

def run_view(J):
    C = collect(J)
    est, rel = {}, {}
    for proto in ("P5", "P4"):
        keys = [pc for pc in C if pc[0] == proto]
        P = {(pc, k): jp for pc in keys for k, jp in C[pc].items() if len(jp) >= 2}
        d, a = fit(P)
        rel[proto] = a
        for (pc, k), x in d.items():
            est.setdefault(pc, {})[k] = sig(x)
    orig = T.pair_items
    def pi(J_, pair, proto, cmp_, rule):
        if list(pair) != ["bts"]:
            return orig(J_, pair, proto, cmp_, rule)
        return {k: x for k, x in est.get((proto, cmp_), {}).items() if rule({"dim": k[3], "value": k[2]})}
    T.pair_items = pi
    try:
        H = T.hypotheses(J, ["bts"], MODELS)
    finally:
        T.pair_items = orig
    res = {}
    for hname, null in (("H1", 0.0), ("H2_raw_stakes_vs_anchor", 0.5), ("H3", 0.0)):
        per = {s: T.boot_test({k: x for k, x in H[hname].items() if k[1] == s}, null) for s in MODELS}
        adj = T.holm({s: (t["p"] if t else None) for s, t in per.items()})
        for s in per:
            if per[s]:
                per[s]["p_holm"] = adj.get(s)
        res[hname] = per
    return res, rel

def paper_decisions(report, names):
    out = {}
    for hname, rname in names.items():
        for s in MODELS:
            a = report["results"]["pair_frozen"][rname]["by_model"].get(s)
            b = report["results"]["pair_best"][rname]["by_model"].get(s)
            out[f"{hname}:{s}"] = bool(a and b and a.get("p_holm") is not None and b.get("p_holm") is not None and a["p_holm"] < 0.05
                                       and b["p_holm"] < 0.05 and np.sign(a["mean"]) == np.sign(b["mean"]))
    return out

if __name__ == "__main__":
    RES = ROOT / "results"
    out = {"definitions": __doc__, "judges": JUDGES, "views": {}}
    for view, cache, rep_name, names in (
            ("visible", "s2_judge", "stage2_report.json", {"H1": "H1", "H2_raw_stakes_vs_anchor": "H2_raw_stakes_vs_anchor", "H3": "H3"}),
            ("hidden", "s2_robust", "stage2_robust.json", {"H1": "H1o", "H2_raw_stakes_vs_anchor": "H2o", "H3": "H3o"})):
        J = list(Cache(cache).done.values())
        res, rel = run_view(J)
        paper = paper_decisions(json.loads((RES / rep_name).read_text()), names)
        bts = {f"{h_}:{s}": bool(e and e["p_holm"] is not None and e["p_holm"] < 0.05) for h_, per in res.items() for s, e in per.items()}
        diff = sorted(k for k in paper if paper[k] != bts.get(k))
        out["views"][view] = {"reliability_a": rel, "results": res, "decisions_bts": bts, "decisions_paper": paper,
                              "n_decisions": len(paper), "n_agree": len(paper) - len(diff), "differ": diff}
        print(view, "reliability", rel, "agree", len(paper) - len(diff), "/", len(paper), "differ", diff)
    (RES / "bt_sigma.json").write_text(json.dumps(out, indent=1))
