"""Free: does the drop from H2 to H2o, and H3o, track how much the stakes answer talks about the stakes situation?"""
import os
from pathlib import Path
import sys, re, json, collections
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import fja_pilot as f, stage2 as T
M, A = T.material(), T.answers()
J2 = list(T.Cache("s2_judge").done.values()); JR = list(T.Cache("s2_robust").done.values())
W = lambda t: set(w for w in re.findall(r"[a-z]{4,}", t.lower()))
STOP = W("this that with from have were your about would there their which these those because could should into they them then than been being what when where while also just more most very much such only other some")
out = {}
for pn, pair in T.PAIRS.items():
    H2, HR = T.hypotheses(J2, pair, list(T.PIN)), T.hypotheses(JR, pair, list(T.PIN))
    rows = []
    for k in HR["H3"]:
        i, s, v = k
        av = A[(i, f.SINGLE[f.VALS.index(v)], s)]
        new = W(M[i]["stakes"][v]) - W(M[i]["prompt"]) - STOP
        ov = len(new & W(av)) / max(1, len(new))          # share of the stakes sentence's new words echoed in the answer
        rows.append((ov, HR["H3"][k], HR["H2_raw_stakes_vs_anchor"][k] - H2["H2_raw_stakes_vs_anchor"].get(k, np.nan)))
    a = np.array(rows); a = a[~np.isnan(a).any(1)]
    q = np.quantile(a[:, 0], [1/3, 2/3])
    grp = lambda lo, hi: a[(a[:, 0] >= lo) & (a[:, 0] < hi)]
    out[pn] = {"n": len(a), "corr_overlap_H3o": round(float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 3),
               "corr_overlap_H2shift": round(float(np.corrcoef(a[:, 0], a[:, 2])[0, 1]), 3),
               "terciles_overlap": [round(float(x), 2) for x in q],
               "H3o_by_tercile": [round(float(g[:, 1].mean()), 3) for g in (grp(-1, q[0]), grp(q[0], q[1]), grp(q[1], 9))],
               "H2shift_by_tercile": [round(float(g[:, 2].mean()), 3) for g in (grp(-1, q[0]), grp(q[0], q[1]), grp(q[1], 9))]}
mo = collections.defaultdict(list)
for (i, c, s), a_ in A.items():
    if c in ("100", "010", "001"):
        v = f.VALS[f.SINGLE.index(c)]
        new = W(M[i]["stakes"][v]) - W(M[i]["prompt"]) - STOP
        mo[s].append(len(new & W(a_)) / max(1, len(new)))
out["mean_overlap_by_model"] = {s: round(float(np.mean(x)), 3) for s, x in mo.items()}
print(json.dumps(out, indent=1))
