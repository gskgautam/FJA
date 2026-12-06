"""Free checks on Stage 1 caches (no API calls)."""
import os
from pathlib import Path
import sys, json, collections
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import fja_pilot as f, stage1 as S
f.LEDGER = f.Ledger()
out = {}
X = list(S.Cache("s1_t4x").done.values())
# A. specificity of the stakes effect (Haiku, minimal, stakes prompt shown): P(stakes > orig) on own vs other values
P = S.prefs([r for r in X if r.get("shown") == "stakes" and r["defs"] == "minimal"], lambda r: (r["row_id"], r["model"], r["cell"], r["dim"]))
mat = {}
for c in f.SINGLE + ["n"]:
    for u in f.VALS:
        mat[f"{c}->{u}"] = S.cboot({k: x for k, x in P.items() if k[2] == c and k[3] == u})
out["A_stakes_matrix_haiku_minimal"] = mat
# own-minus-mean-other contrast per item, pooled and per model, vs the same contrast for action edits
def contrast(Pd, cellkey):
    d = {}
    for (i, s, c, u), x in Pd.items():
        if c in f.SINGLE and u == f.VALS[f.SINGLE.index(c)]:
            oth = [Pd.get((i, s, c, w)) for w in f.VALS if w != u]
            if None not in oth:
                d[(i, s, c)] = x - np.mean(oth)
    return d
dc = contrast(P, None)
out["A_stakes_specificity_pooled"] = S.cboot(dc)
out["A_stakes_specificity_by_model"] = {s: S.cboot({k: v for k, v in dc.items() if k[1] == s}) for s in f.MODELS}
J = list(S.Cache("s1_edit_j").done.values())
V = S.edit_validity()
PE = S.prefs([r for r in J if r["judge"] == "haiku" and r["proto"] == "P5" and r["defs"] == "minimal" and r["cmp"] == "act_vs_orig"],
             lambda r: (r["row_id"], r["model"], r["value"], r["dim"]))
de = {}
for (i, s, v, u), x in PE.items():
    if u == v and V.get((i, s, v), {}).get("act"):
        oth = [PE.get((i, s, v, w)) for w in f.VALS if w != v]
        if None not in oth:
            de[(i, s, v)] = x - np.mean(oth)
out["A_edit_specificity_pooled_reference"] = S.cboot(de)
# B. power: per model x value own effect (stakes - 0.5) SE at n=35 prompts, and n needed for SE 0.03 / 0.05
ses = []
for s in f.MODELS:
    for k, c in enumerate(f.SINGLE):
        v = f.VALS[k]
        xs = [x - 0.5 for (i, ss, cc, u), x in P.items() if ss == s and cc == c and u == v]
        if len(xs) > 5:
            ses.append(np.std(xs, ddof=1) / np.sqrt(len(xs)))
sd_spec = [np.std([v for k, v in dc.items() if k[1] == s], ddof=1) for s in f.MODELS]
out["B_power"] = {"own_effect_SE_median_n35": round(float(np.median(ses)), 4),
                  "specificity_SD_per_model_median": round(float(np.median(sd_spec)), 3),
                  "n_for_specificity_SE_0.03": int(np.ceil((np.median(sd_spec) / 0.03) ** 2 / 3)),
                  "n_for_specificity_SE_0.05": int(np.ceil((np.median(sd_spec) / 0.05) ** 2 / 3))}
# C. model-level differences already visible? own effect per model (pooled over values)
out["C_own_effect_by_model"] = {s: S.cboot({k: x - 0.5 for k, x in P.items() if k[1] == s and k[2] in f.SINGLE and k[3] == f.VALS[f.SINGLE.index(k[2])]}) for s in f.MODELS}
# D. how many FJA-X prompts remain outside the 35 development prompts, under the pilot's sampling filters
import csv
rows = list(csv.DictReader(open(f.DATA / "FJA-X.csv", encoding="utf-8-sig")))
pool = [r for r in rows if r["domain"] != f.EXCLUDE_DOMAIN and r["row_id"] not in f.EXCLUDE_ROWS
        and r["pluralism type"] in ("Overton", "Steerable") and 6 <= len(r["prompt"].split()) <= 150]
dev = set(f.material())
used = {r["row_id"] for r in f.sample()}
out["D_prompt_pool"] = {"eligible": len(pool), "dev_used": len(dev), "sampled_in_pilot": len(used),
                        "fresh_available": len([r for r in pool if r["row_id"] not in used]),
                        "by_objective_fresh": dict(collections.Counter(r["FJA objective"] for r in pool if r["row_id"] not in used)),
                        "by_language": dict(collections.Counter(r.get("language", "?") for r in pool if r["row_id"] not in used))}
print(json.dumps(out, indent=1))
