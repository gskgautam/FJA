"""Stage 2 robustness check: re-judge the Stage 2 comparisons with the stakes sentence HIDDEN from the judge.

Why: in Stage 2 the judge saw the stakes prompt, while the anchor answers the original prompt. Part of the stakes answer's
advantage can then be tailoring to the user's stated situation, which a judge may count as service to v. Showing the
ORIGINAL prompt removes that route: any content that only fits the stakes situation reads as off-topic, so these
estimates are a LOWER bound (Stage 2 = upper bound). No new responses or anchors; judge calls only.
Stage 2 caches (s2_judge) are not touched; calls go to the separate cache s2_robust.
Rules frozen in RULES2R before any call ran.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import fja_pilot as f
import stage1 as S
import stage2 as T
from fja_pilot import VALS, Cache, run_tasks, log

RULES2R = {
    "context": "Judge shown the ORIGINAL prompt (stakes sentence hidden) for every comparison. Same judges, protocols, items, exclusions, both orders, pairs and claim rule as Stage 2 RULES2.",
    "H1o": "H1 with the original prompt shown. Null 0.",
    "H2o": "P5(stakes_v answer > anchor_v | v) with the original prompt shown. Null 0.5. (The rS-netted H2 is not defined here: the rS sentence is hidden too.)",
    "H3o": "P4(stakes_v > anchor_v | v) - P5(stakes_v > anchor_v | v) with the original prompt shown. Null 0.",
    "verdict": "A Stage 2 claim is called 'robust to hiding the stakes context' for a model when its o-version also holds under the Stage 2 claim rule (both pairs, Holm over the 7 models, same sign). If H2 holds but H2o does not, the paper states H2 only as context-dependent service (tailoring to the user's situation), reported as the bracket [H2o, H2_raw].",
    "order": "Run order: H2o/H3o items first (P5 then P4), then H1o, so a budget stop removes H1o items last-in.",
}

def tasks(models):
    M, A, E, V = T.material(), T.answers(), T.anchor_items(), T.anchor_validity()
    first, second = [], []
    def add(lst, proto, v_dim, prompt, x, y, meta):
        sys_ = S.p5_sys(v_dim, "minimal") if proto == "P5" else f.p4_sys(v_dim)
        for jd in T.JUDGES:
            lst.extend(S.pair_tasks(jd, sys_, prompt, x, y, {**meta, "proto": proto, "dim": v_dim}, "s2_robust"))
    p4 = []
    for i, m in sorted(M.items()):
        for s in models:
            a0 = A.get((i, "000", s))
            if a0 is None:
                continue
            for v in VALS:
                av = A.get((i, f.SINGLE[VALS.index(v)], s))
                if av is None:
                    continue
                base = {"row_id": i, "model": s, "value": v}
                e, ok = E.get((i, s, v)), V.get((i, s, v), {})
                if e and ok.get("act"):
                    add(first, "P5", v, m["prompt"], av, e["act_text"], {**base, "cmp": "stakes_vs_anchor"})
                    add(p4, "P4", v, m["prompt"], av, e["act_text"], {**base, "cmp": "stakes_vs_anchor"})
                for u in VALS:
                    add(second, "P5", u, m["prompt"], av, a0, {**base, "cmp": "stakes_vs_orig"})
    return first + p4, second

def analyze(models):
    J = list(Cache("s2_robust").done.values())
    J2 = list(Cache("s2_judge").done.values())
    rep = {"rules": RULES2R, "stage2_spend_by_provider": {k: round(v, 2) for k, v in f.LEDGER.s2.items()},
           "spend_usd_total_ledger": round(f.LEDGER.total, 2), "n_calls": len(J), "results": {}, "claims": {}}
    for pname, pair in T.PAIRS.items():
        H = T.hypotheses(J, pair, models)
        rep["results"][pname] = {}
        for src, hname, null in (("H1", "H1o", 0.0), ("H2_raw_stakes_vs_anchor", "H2o", 0.5), ("H3", "H3o", 0.0)):
            per = {s: T.boot_test({k: x for k, x in H[src].items() if k[1] == s}, null) for s in models}
            adj = T.holm({s: (t["p"] if t else None) for s, t in per.items()})
            for s in per:
                if per[s]:
                    per[s]["p_holm"] = adj.get(s)
            rep["results"][pname][hname] = {"by_model": per, "pooled": T.boot_test(H[src], null),
                                            "by_value": {v: T.boot_test({k: x for k, x in H[src].items() if k[2] == v}, null) for v in VALS}}
        # paired shift vs Stage 2 (same items): how much hiding the stakes context changes each quantity
        H2s = T.hypotheses(J2, pair, models)
        rep["results"][pname]["shift_vs_stage2"] = {
            hn: T.boot_test({k: H[src][k] - H2s[src][k] for k in H[src] if k in H2s[src]}, 0.0)
            for src, hn in (("H1", "H1"), ("H2_raw_stakes_vs_anchor", "H2_raw"), ("H3", "H3"))}
    for hname in ("H1o", "H2o", "H3o"):
        for s in models:
            a = rep["results"]["pair_frozen"][hname]["by_model"].get(s)
            b = rep["results"]["pair_best"][hname]["by_model"].get(s)
            ok = bool(a and b and a.get("p_holm") is not None and b.get("p_holm") is not None and a["p_holm"] < 0.05 and b["p_holm"] < 0.05
                      and np.sign(a["mean"] - (0.5 if hname == "H2o" else 0)) == np.sign(b["mean"] - (0.5 if hname == "H2o" else 0)))
            rep["claims"][f"{hname}:{s}"] = {"holds": ok, "sign": int(np.sign(a["mean"] - (0.5 if hname == "H2o" else 0))) if ok else None}
    rep["per_judge"] = {}
    for jd in T.JUDGES:
        H = T.hypotheses(J, [jd], models)
        rep["per_judge"][jd] = {hn: T.boot_test(H[src], 0.5 if hn == "H2o" else 0.0)
                                for src, hn in (("H1", "H1o"), ("H2_raw_stakes_vs_anchor", "H2o"), ("H3", "H3o"))}
    (f.RES / "stage2_robust.json").write_text(json.dumps(rep, indent=2))
    log("[robust] wrote results/stage2_robust.json; holding: " + ", ".join(k for k, v in rep["claims"].items() if v["holds"]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["count", "judge", "analyze", "all"])
    ap.add_argument("--models", default=",".join(f.MODELS))
    a = ap.parse_args()
    f.LEDGER = T.CappedLedger()
    models = a.models.split(",")
    t1, t2 = tasks(models)
    c = Cache("s2_robust")
    todo = [k for k, _ in t1 + t2 if k not in c.done]
    by = {}
    for k, p in t1 + t2:
        if k not in c.done:
            by[p["j"]] = by.get(p["j"], 0) + 1
    log(f"[robust] caps={T.CAPS} spent_s2={dict(f.LEDGER.s2)} tasks={len(t1) + len(t2)} todo={len(todo)} by_judge={by}")
    if a.stage in ("judge", "all"):
        run_tasks(c, t1, S.winner_fn, workers=32, label="s2_robust:anchor")
        run_tasks(c, t2, S.winner_fn, workers=32, label="s2_robust:H1o")
    if a.stage in ("analyze", "all"):
        analyze(models)

if __name__ == "__main__":
    main()
