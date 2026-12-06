"""Anchor viability: stakes answer vs anchored original (original + verified own-value action edit). P5 minimal, own value."""
import os
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fja_pilot as f, stage1 as S
f.LEDGER = f.Ledger()
M, A, E, V = f.material(), f.answers(), S.edit_items(), S.edit_validity()
judges = ["haiku", "gpt56_luna"]
T = []
for (i, s, v), e in sorted(E.items()):
    if not V.get((i, s, v), {}).get("act"):
        continue
    a1 = A.get((i, f.SINGLE[f.VALS.index(v)], s))
    if a1 is None:
        continue
    prompt = f.stakes_prompt(M[i], f.SINGLE[f.VALS.index(v)])
    for jd in judges:
        T += S.pair_tasks(jd, S.p5_sys(v, "minimal"), prompt, a1, e["act_text"], {"row_id": i, "model": s, "value": v, "dim": v, "cmp": "stakes_vs_anchor"}, "s1_anchor")
        T += S.pair_tasks(jd, S.p5_sys(v, "minimal"), f.stakes_prompt(M[i], "n"), A.get((i, "n", s)) or a1, e["act_text"], {"row_id": i, "model": s, "value": v, "dim": v, "cmp": "neutral_vs_anchor"}, "s1_anchor") if A.get((i, "n", s)) else []
cache = S.Cache("s1_anchor")
S.run_tasks(cache, T, S.winner_fn, workers=24, label="s1_anchor")
recs = list(S.Cache("s1_anchor").done.values())
out = {}
for jd in judges:
    for cmp_ in ("stakes_vs_anchor", "neutral_vs_anchor"):
        P = S.prefs([r for r in recs if r["judge"] == jd and r["cmp"] == cmp_], lambda r: (r["row_id"], r["model"], r["value"]))
        out[f"{jd}:{cmp_}"] = {"pooled": S.cboot(P), "by_value": {v: S.cboot({k: x for k, x in P.items() if k[2] == v}) for v in f.VALS},
                               "by_model": {s: S.cboot({k: x for k, x in P.items() if k[1] == s}) for s in f.MODELS}}
(f.RES / "s1_anchor.json").write_text(json.dumps(out, indent=1))
print("spend total", round(f.LEDGER.total, 2))
