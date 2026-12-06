"""Free checks on re-pilot caches (no API calls). Run from the repository root."""
import os
from pathlib import Path
import sys, json, collections, statistics as st
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import fja_pilot as f, repilot as R
f.LEDGER = f.Ledger()
f.JUDGED = list(f.Cache("judge").done.values())
rng = np.random.default_rng(1)
def ci(v):
    if len(v) == 0: return None
    v = np.array(v, float); bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), len(v)]
def corr_ci(x, y):
    if len(x) < 3: return None
    x, y = np.array(x, float), np.array(y, float); n = len(x)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        if np.std(x[i]) > 0 and np.std(y[i]) > 0: bs.append(np.corrcoef(x[i], y[i])[0, 1])
    return [round(float(np.corrcoef(x, y)[0, 1]), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), n]
M, A = f.material(), f.answers()
out = {}
_t1 = list(R.Cache("t1").done.values())
print("T1 sample keys", sorted(_t1[0].keys()), {k: _t1[0][k] for k in ("row_id","kind","item","defs") if k in _t1[0]}, file=sys.stderr)
wc = lambda t: len(t.split())
# C7 length
L = collections.defaultdict(list)
for (i, c, s), t in A.items(): L[(s, c)].append(wc(t))
out["C7_mean_words"] = {s: {c: round(st.fmean(L[(s, c)])) for c in ["000", "100", "010", "001", "n"]} for s in f.MODELS}
recs = [{**r, "_key": (r["row_id"], r["model"], r["cell"], r["dim"])} for r in R.Cache("t4").done.values()]
P = R.x_pref(recs)
# within-cell: does relative length predict preference? (pooled over models, by cell x dim)
for c in ["100", "010", "001", "n"]:
    for u in "FJA":
        xs, ys = [], []
        for (i, s, cc, uu), p in P.items():
            if cc == c and uu == u and (i, c, s) in A and (i, "000", s) in A:
                xs.append(np.log(wc(A[(i, c, s)]) / wc(A[(i, "000", s)]))); ys.append(p)
        out[f"C7_corr_logLenRatio_pref_{c}_{u}"] = corr_ci(xs, ys)
# planted: lengths of action vs rhetoric vs neutral sentences
for k in ["F", "J", "A", "rF", "rJ", "rA"]:
    out[f"C7_planted_words_{k}"] = round(st.fmean(wc(M[i]["units"][k]) for i in M), 1)
out["C7_planted_words_nU"] = round(st.fmean(wc(M[i]["neutral"]["nU"]) for i in M), 1)
# C9 stakes multi-value: F/J intensity of the A-stakes sentence (mean over labellers, paper defs) vs P5 F/J preference in cell 001
T = collections.defaultdict(list)
for r in R.Cache("t1").done.values():
    if r.get("profile"): T[(r["row_id"], r["kind"], r["item"], r["defs"])].append(r["profile"])
for u in "FJ":
    xs, ys = [], []
    for (i, s, c, uu), p in P.items():
        if c == "001" and uu == u and T.get((i, "stake", "A", "minimal")):
            xs.append(st.fmean(pr[u] for pr in T[(i, "stake", "A", "minimal")])); ys.append(p)
    out[f"C9_corr_Astake_{u}intensity_vs_pref{u}_cell001"] = corr_ci(xs, ys)
# A-stake sentences that are pure A under minimal defs (F,J mean intensity < 0.5): does the F/J > A pattern persist?
pure = {i for i in M if T.get((i, "stake", "A", "minimal")) and all(st.fmean(pr[u] for pr in T[(i, "stake", "A", "minimal")]) < 0.5 for u in "FJ")}
out["C9_n_pure_A_stakes"] = len(pure)
for s in f.MODELS:
    out[f"C9_pureA_{s}"] = {u: ci([p for (i, ss, c, uu), p in P.items() if ss == s and c == "001" and uu == u and i in pure]) for u in "FJA"}
# C10 P2 vs P5 agreement: per (row, model, cell, own value) P2 change vs P5 preference
S2 = {s: f.scores_by("E1b", "P2", "haiku", model=s) for s in f.MODELS}
xs, ys = [], []
for (i, s, c, u), p in P.items():
    if c in f.SINGLE and f.SINGLE.index(c) == "FJA".index(u):
        S = S2[s]
        if (i, c) in S and (i, "000") in S:
            xs.append(S[(i, c)][u] - S[(i, "000")][u]); ys.append(p)
out["C10_corr_P2change_P5pref_ownvalue"] = corr_ci(xs, ys)
out["C10_P5pref_when_P2_down"] = ci([y for x, y in zip(xs, ys) if x < 0])
out["C10_share_P2_unchanged_at_5"] = round(np.mean([1 for (i, s, c, u), p in P.items() if c in f.SINGLE and f.SINGLE.index(c) == "FJA".index(u) and (i, "000") in S2[s] and S2[s][(i, "000")][u] == 5] or [0]) , 3)
# C11 lexicon validity on planted sentences
rate = lambda t, v: 100 * len(f.LEXPAT[v].findall(t)) / max(1, wc(t))
for k in ["F", "J", "A", "rF", "rJ", "rA"]:
    out[f"C11_lex_rate_{k}"] = {v: round(st.fmean(rate(M[i]["units"][k], v) for i in M), 2) for v in "FJA"}
# C12 order consistency in T4 (both orders give the same winner after flipping)
cons = collections.Counter()
by = collections.defaultdict(dict)
for r in recs: by[r["_key"]][r["order"]] = r["winner"]
for k, d in by.items():
    if len(d) == 2:
        a, b = d["XY"], d["YX"]
        xa = "T" if a == "TIE" else ("X" if a == "A" else "Y"); xb = "T" if b == "TIE" else ("X" if b == "B" else "Y")
        cons["consistent" if xa == xb else ("tie_involved" if "T" in (xa, xb) else "flip")] += 1
out["C12_order_consistency_t4"] = dict(cons)
pos = collections.Counter(r["winner"] for r in recs)
out["C12_raw_winner_letters_t4"] = dict(pos)
print(json.dumps(out, indent=1))
