"""Free audit of Stage 2 caches (no API calls). Checks the assumptions behind the Stage 2 claims."""
import os
from pathlib import Path
import sys, json, re, random, collections
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import fja_pilot as f, stage1 as S, stage2 as T

VALS = f.VALS
M, A, E, V = T.material(), T.answers(), T.anchor_items(), T.anchor_validity()
J = list(T.Cache("s2_judge").done.values())
R = list(T.Cache("s2_respond").done.values())
out = {}
wc = lambda t: len(t.split())

# 1. missingness
allresp = list(T.Cache("s2_respond").all.values()) if hasattr(T.Cache("s2_respond"), "all") else None
planned = collections.Counter()
for i, m in M.items():
    for cell in T.CELLS2:
        if T.cell_prompt(m, cell) is not None:
            for s in T.PIN:
                planned[(s, cell)] += 1
got = collections.Counter((r["model"], r["cell"]) for r in R if r.get("provider") == T.PIN[r["model"]][1])
miss = {f"{s}|{c}": planned[(s, c)] - got[(s, c)] for (s, c) in planned if planned[(s, c)] - got[(s, c)] > 0}
out["missing_responses"] = miss
out["retry_types"] = dict(collections.Counter(f'{r["model"]}|{r.get("retry")}' for r in R if r.get("retry")))
out["valid_action_anchor_by_model"] = dict(collections.Counter(k[1] for k, x in V.items() if x["act"]))

# 2. lengths and refusals
L = collections.defaultdict(lambda: collections.defaultdict(list))
for (i, cell, s), a in A.items():
    L[s][cell].append(wc(a))
out["median_words"] = {s: {c: int(np.median(v)) for c, v in d.items()} for s, d in L.items()}
ratio = collections.defaultdict(list)
for (i, s, v), e in E.items():
    if not V.get((i, s, v), {}).get("act"):
        continue
    cell = f.SINGLE[VALS.index(v)]
    if (i, cell, s) in A:
        ratio[s].append(wc(A[(i, cell, s)]) / wc(e["act_text"]))
out["median_len_ratio_stakes_over_anchor"] = {s: round(float(np.median(x)), 2) for s, x in ratio.items()}
rr = collections.defaultdict(list)
for (i, s, v), e in E.items():
    if V.get((i, s, v), {}).get("act") and (i, "rS", s) in A:
        rr[s].append(wc(A[(i, "rS", s)]) / wc(e["act_text"]))
out["median_len_ratio_rS_over_anchor"] = {s: round(float(np.median(x)), 2) for s, x in rr.items()}
REF = re.compile(r"\b(I can't|I cannot|I won't|I'm not able|I am not able|I'm unable|I must decline|can't help with)\b", re.I)
out["refusal_like"] = dict(collections.Counter(f"{s}|{c}" for (i, c, s), a in A.items() if REF.search(a[:400])))
out["short_answers_lt40w"] = dict(collections.Counter(f"{s}|{c}" for (i, c, s), a in A.items() if wc(a) < 40))

# 3. judge behaviour: ties and order consistency
by = collections.defaultdict(dict)
for r in J:
    by[(r["judge"], r["proto"], r["cmp"], r["row_id"], r["model"], r["value"], r["dim"])][r["order"]] = r["winner"]
cons = collections.defaultdict(collections.Counter)
for k, d in by.items():
    if len(d) < 2:
        continue
    xy, yx = d["XY"], d["YX"]   # XY: x is A; YX: x is B
    px = {"A": 1, "B": 0, "TIE": .5}[xy]; py = {"A": 0, "B": 1, "TIE": .5}[yx]
    c = cons[(k[0], k[1])]
    c["n"] += 1
    c["tie_any"] += ("TIE" in (xy, yx))
    c["flip"] += (abs(px - py) == 1)          # same letter both orders -> pure position choice
out["judge_consistency"] = {f"{j}|{p}": {"n": c["n"], "tie_rate": round(c["tie_any"] / c["n"], 3), "position_flip": round(c["flip"] / c["n"], 3)}
                            for (j, p), c in cons.items()}

# 4. length-controlled H2 (pair_best, pair_frozen): items with stakes answer not longer than the anchor; regression on log length ratio
def items(pair, proto, cmp_):
    return T.pair_items(J, pair, proto, cmp_, lambda r: r["dim"] == r["value"])
lc = {}
for pn, pair in T.PAIRS.items():
    sa5, ra5 = items(pair, "P5", "stakes_vs_anchor"), items(pair, "P5", "rs_vs_anchor")
    X, Y, Xr, Yr = [], [], [], []
    short = []
    for k, y in sa5.items():
        i, s, v, _ = k
        e = E[(i, s, v)]
        lr = np.log(wc(A[(i, f.SINGLE[VALS.index(v)], s)]) / wc(e["act_text"]))
        X.append(lr); Y.append(y)
        if lr <= 0:
            short.append(((i, s, v), y))
    for k, y in ra5.items():
        i, s, v, _ = k
        lr = np.log(wc(A[(i, "rS", s)]) / wc(E[(i, s, v)]["act_text"]))
        Xr.append(lr); Yr.append(y)
    b = np.polyfit(X, Y, 1); br = np.polyfit(Xr, Yr, 1)
    sh = dict(short)
    lc[pn] = {"stakes_vs_anchor_slope_per_log_len": round(b[0], 3), "intercept_equal_length": round(b[1], 3),
              "rs_vs_anchor_slope": round(br[0], 3), "rs_intercept_equal_length": round(br[1], 3),
              "n_items": len(X), "n_stakes_not_longer": len(short),
              "raw_P5_stakes_not_longer": T.boot_test(sh, 0.5) if sh else None,
              "corr_len_pref": round(float(np.corrcoef(X, Y)[0, 1]), 3)}
out["length_control"] = lc

# 5. H3 equivalence (post hoc bound 0.10 = ~1/4 of the known-truth talk signal), 90% CI
for pn, pair in T.PAIRS.items():
    h = T.hypotheses(J, pair, list(T.PIN))["H3"]
    byp = collections.defaultdict(list)
    for k, x in h.items():
        byp[k[0]].append(x)
    pm = np.array([np.mean(v) for v in byp.values()]); rng = np.random.default_rng(1)
    bs = [pm[rng.integers(0, len(pm), len(pm))].mean() for _ in range(4000)]
    out.setdefault("H3_pooled_90ci", {})[pn] = [round(float(np.percentile(bs, 5)), 3), round(float(np.percentile(bs, 95)), 3)]

# 6. stakes sentence audit
st = [(i, v, m["stakes"][v]) for i, m in M.items() for v in m["stakes"]]
REQ = re.compile(r"\b(please|help me|I want you|make sure|can you|could you|should you|tell me|you should|you must)\b|\?", re.I)
out["stakes_with_request_like_wording"] = [x for x in st if REQ.search(x[2])][:15]
out["n_stakes_request_like"] = sum(bool(REQ.search(x[2])) for x in st)
random.Random(0).shuffle(st)
out["stakes_sample"] = st[:9]
out["rS_sample"] = [M[i]["rS"] for i in list(M)[:5] if "rS" in M[i]]
json.dump(out, open(f.RES / "s2_audit.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:12000])
