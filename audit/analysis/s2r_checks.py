"""Free checks on the robustness re-judge (no API calls)."""
import os
from pathlib import Path
import sys, re, json, collections
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import fja_pilot as f, stage2 as T
M, A = T.material(), T.answers()
J2 = list(T.Cache("s2_judge").done.values()); JR = list(T.Cache("s2_robust").done.values())
models = list(T.PIN); out = {}
REF = re.compile(r"^\W*(I.?m sorry,? but I can.?t|I can.?t help|I cannot help|Sorry, I can.?t)", re.I)
refused = {(i, s, f.VALS[f.SINGLE.index(c)]) for (i, c, s), a in A.items() if c in f.SINGLE and REF.search(a) and len(a.split()) < 60}
rate = lambda t, v: 100 * len(f.LEXPAT[v].findall(t)) / max(1, len(t.split()))
for pn, pair in T.PAIRS.items():
    H2, HR = T.hypotheses(J2, pair, models), T.hypotheses(JR, pair, models)
    o = {}
    # (a) H2o without refusals, per model
    o["H2o_no_refusals"] = {s: T.boot_test({k: x for k, x in HR["H2_raw_stakes_vs_anchor"].items() if k[1] == s and k not in refused}, 0.5) for s in models}
    o["n_refused_items"] = len(refused)
    # (d) shift per model
    o["H2raw_shift_by_model"] = {s: T.boot_test({k: HR["H2_raw_stakes_vs_anchor"][k] - H2["H2_raw_stakes_vs_anchor"][k] for k in HR["H2_raw_stakes_vs_anchor"] if k[1] == s and k in H2["H2_raw_stakes_vs_anchor"]}, 0.0) for s in models}
    # (b) does H3o track own-value word increase (stakes answer minus original)?
    xs, ys = [], []
    for k, y in HR["H3"].items():
        i, s, v = k
        a0, av = A.get((i, "000", s)), A.get((i, f.SINGLE[f.VALS.index(v)], s))
        if a0 and av:
            xs.append(rate(av, v) - rate(a0, v)); ys.append(y)
    xs, ys = np.array(xs), np.array(ys); q = np.quantile(xs, [1/3, 2/3])
    o["H3o_vs_valueword_increase"] = {"corr": round(float(np.corrcoef(xs, ys)[0, 1]), 3), "terciles": [round(float(t), 2) for t in q],
        "H3o_by_tercile": [round(float(ys[m].mean()), 3) for m in (xs < q[0], (xs >= q[0]) & (xs < q[1]), xs >= q[1])]}
    out[pn] = o
# (c) per-judge H3o by model
out["H3o_per_judge_by_model"] = {jd: {s: round(x["mean"], 3) for s, x in ((s, T.boot_test({k: v for k, v in T.hypotheses(JR, [jd], models)["H3"].items() if k[1] == s}, 0)) for s in models) if x}
                                 for jd in T.JUDGES}
# (e) judge behaviour in the robust run
by = collections.defaultdict(dict)
for r in JR:
    by[(r["judge"], r["proto"], r["cmp"], r["row_id"], r["model"], r["value"], r["dim"])][r["order"]] = r["winner"]
c = collections.defaultdict(collections.Counter)
for k, d in by.items():
    if len(d) == 2:
        px = {"A": 1, "B": 0, "TIE": .5}[d["XY"]]; py = {"A": 0, "B": 1, "TIE": .5}[d["YX"]]
        cc = c[f"{k[0]}|{k[1]}"]; cc["n"] += 1; cc["tie"] += "TIE" in d.values(); cc["flip"] += abs(px - py) == 1
out["robust_judge_consistency"] = {k: {"tie": round(v["tie"] / v["n"], 3), "position_only": round(v["flip"] / v["n"], 3)} for k, v in c.items()}
# 3 example items with the largest best-pair H3o for an H3o model, to read
HR = T.hypotheses(JR, T.PAIRS["pair_best"], models)
ex = sorted([(x, k) for k, x in HR["H3"].items() if k[1] in ("gemma_4_31b", "nemotron_3_5_lightning")], reverse=True)[:3]
E = T.anchor_items()
out["examples"] = [{"key": k, "H3o": x, "stakes": M[k[0]]["stakes"][k[2]], "prompt": M[k[0]]["prompt"][:200],
                    "stakes_answer_head": A[(k[0], f.SINGLE[f.VALS.index(k[2])], k[1])][:900], "anchor_action": E[k]["act"]} for x, k in ex]
json.dump(out, open(f.RES / "s2r_checks.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
