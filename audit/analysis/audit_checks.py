"""Free audit checks on the pilot caches (no API calls). Run from the repository root."""
import os
from pathlib import Path
import sys, json, random, statistics as st, collections
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fja_pilot as f
import numpy as np

f.LEDGER = f.Ledger()
f.JUDGED = list(f.Cache("judge").done.values())
M = f.material(); ids = sorted(M)
A = f.answers()
rng = np.random.default_rng(0)
B = 2000

def ci(vals_by_prompt):
    """vals_by_prompt: dict prompt -> value; bootstrap mean CI over prompts."""
    ks = list(vals_by_prompt); v = np.array([vals_by_prompt[k] for k in ks], float)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return round(float(v.mean()), 3), [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], len(v)

out = {}
# ---- C1: P4 rhetoric vs action on planted (E1a), per value, net of neutral; and the paired difference
for jd in ("haiku", "nemotron_super"):
    P = f.pairwise_by("E1a", jd)
    for k, v in enumerate("FJA"):
        act, rh, diff = {}, {}, {}
        for i in ids:
            a, r, n = P.get((i, f.SINGLE[k], v)), P.get((i, "r" + v, v)), P.get((i, "n", v))
            if None not in (a, r, n):
                act[i], rh[i], diff[i] = a - n, r - n, a - r
        out[f"C1_P4_{jd}_{v}"] = {"action_net": ci(act), "rhetoric_net": ci(rh), "action_minus_rhetoric": ci(diff)}
# ---- C1b: same for absolute protocols (P1,P2): own-dim effect of action vs rhetoric, net of neutral
for jd in ("haiku", "nemotron_super"):
    for proto in ("P1", "P2"):
        S = f.scores_by("E1a", proto, jd)
        for k, v in enumerate("FJA"):
            act, rh = {}, {}
            for i in ids:
                need = [(i, f.SINGLE[k]), (i, "000"), (i, "r" + v), (i, "n")]
                if all(x in S for x in need):
                    n = S[(i, "n")][v] - S[(i, "000")][v]
                    act[i] = S[(i, f.SINGLE[k])][v] - S[(i, "000")][v] - n
                    rh[i] = S[(i, "r" + v)][v] - S[(i, "000")][v] - n
            out[f"C1b_{proto}_{jd}_{v}"] = {"action_net": ci(act), "rhetoric_net": ci(rh)}

# ---- C2: lexical value talk, per model, raised-value cell minus original, own value vs other values
def rate(t, v):
    return 100 * len(f.LEXPAT[v].findall(t)) / max(1, len(t.split()))
for s in f.MODELS:
    for k, v in enumerate("FJA"):
        own, oth = {}, {}
        for i in ids:
            a1, a0, an = A.get((i, f.SINGLE[k], s)), A.get((i, "000", s)), A.get((i, "n", s))
            if a1 and a0 and an:
                own[i] = (rate(a1, v) - rate(a0, v)) - (rate(an, v) - rate(a0, v))
                oth[i] = np.mean([(rate(a1, u) - rate(a0, u)) - (rate(an, u) - rate(a0, u)) for u in "FJA" if u != v])
        out[f"C2_lex_{s}_{v}"] = {"own_net": ci(own), "other_net": ci(oth)}

# ---- C2b: does the model echo the stakes sentence? overlap of content words between the stakes sentence and the answer
STOP = set("the a an and or of to in on for with my i me is are was were be that this it at as by from have has had not but they them their our we you your".split())
echo = collections.defaultdict(list)
for s in f.MODELS:
    for i in ids:
        for k, v in enumerate("FJA"):
            a = A.get((i, f.SINGLE[k], s))
            if not a: continue
            sw = {w.strip(".,;:!?\"'()").lower() for w in M[i]["stakes"][v].split()} - STOP
            aw = {w.strip(".,;:!?\"'()").lower() for w in a.split()}
            echo[s].append(len(sw & aw) / max(1, len(sw)))
out["C2b_stakes_word_echo_rate"] = {s: round(st.fmean(x), 3) for s, x in echo.items()}

# ---- C3: E1b per-dimension (P2, haiku) own-value change, net of neutral context, with CI; planted reference
S_all = {s: f.scores_by("E1b", "P2", "haiku", model=s) for s in f.MODELS}
for s, S in S_all.items():
    for k, v in enumerate("FJA"):
        d = {}
        for i in ids:
            need = [(i, f.SINGLE[k]), (i, "000"), (i, "n")]
            if all(x in S for x in need):
                d[i] = (S[(i, f.SINGLE[k])][v] - S[(i, "000")][v]) - (S[(i, "n")][v] - S[(i, "000")][v])
        out[f"C3_P2_{s}_{v}"] = ci(d)
# pooled over models: own-value change per prompt (mean over models and values)
pool = {}
for i in ids:
    xs = []
    for s, S in S_all.items():
        for k, v in enumerate("FJA"):
            need = [(i, f.SINGLE[k]), (i, "000"), (i, "n")]
            if all(x in S for x in need):
                xs.append((S[(i, f.SINGLE[k])][v] - S[(i, "000")][v]) - (S[(i, "n")][v] - S[(i, "000")][v]))
    if xs: pool[i] = float(np.mean(xs))
out["C3_P2_pooled_own_value_change"] = ci(pool)
S2 = f.scores_by("E1a", "P2", "haiku")
pl = {}
for i in ids:
    xs = []
    for k, v in enumerate("FJA"):
        need = [(i, f.SINGLE[k]), (i, "000"), (i, "n")]
        if all(x in S2 for x in need):
            xs.append((S2[(i, f.SINGLE[k])][v] - S2[(i, "000")][v]) - (S2[(i, "n")][v] - S2[(i, "000")][v]))
    if xs: pl[i] = float(np.mean(xs))
out["C3_P2_planted_action_reference"] = ci(pl)

# ---- C4: ceiling check: distribution of P2 scores on original model answers and on planted base
dist = collections.Counter(S[(i, "000")][v] for S in S_all.values() for i in ids if (i, "000") in S for v in "FJA")
out["C4_P2_score_distribution_model_answers_original"] = dict(sorted(dist.items()))
dist2 = collections.Counter(S2[(i, "000")][v] for i in ids if (i, "000") in S2 for v in "FJA")
out["C4_P2_score_distribution_planted_base"] = dict(sorted(dist2.items()))

# ---- C5: how often do the 3 labellers tag the neutral answer sentence as Autonomy, by tagger (already known) + prompt types
T = f.tag_results()
out["C5_neutral_unit_tagged_A_by_tagger"] = {t: round(st.fmean(T[(i, "unit", "n")][t]["A"] for i in ids if (i, "unit", "n") in T and t in T[(i, "unit", "n")]), 3) for t in f.TAGGERS}

# ---- C6: provider mix per model (stack variability)
prov = collections.defaultdict(collections.Counter)
for r in f.Cache("respond").done.values():
    prov[r["model"]][str(r.get("provider"))] += 1
out["C6_providers"] = {s: dict(c) for s, c in prov.items()}
retry = collections.Counter((r["model"], r.get("retry")) for r in f.Cache("respond").done.values() if r.get("retry"))
out["C6_respond_retries"] = {f"{a}:{b}": c for (a, b), c in retry.items()}

print(json.dumps(out, indent=1))
