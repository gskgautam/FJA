"""Sensitivity (not a frozen rule): R1 rhetoric checks using ALL rhetoric edits, not only labeller-'empty' ones."""
import os
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fja_pilot as f, stage1 as S
f.LEDGER = f.Ledger()
J = list(S.Cache("s1_edit_j").done.values())
V = S.edit_validity()
okA = {k for k, x in V.items() if x["act"]}
out = {}
for jd in S.JUDGES:
    recs = [r for r in J if r["judge"] == jd and r["proto"] == "P5" and r["defs"] == "minimal" and r["dim"] == r["value"]]
    P = S.prefs(recs, lambda r: (r["row_id"], r["model"], r["value"], r["cmp"]))
    out[jd] = {"rh_vs_orig_all": {v: S.cboot({k: x for k, x in P.items() if k[3] == "rh_vs_orig" and k[2] == v}) for v in S.VALS},
               "rh_vs_orig_all_pooled": S.cboot({k: x for k, x in P.items() if k[3] == "rh_vs_orig"}),
               "act_vs_rh_all_validaction": S.cboot({k: x for k, x in P.items() if k[3] == "act_vs_rh" and k[:3] in okA})}
print(json.dumps(out, indent=1))
