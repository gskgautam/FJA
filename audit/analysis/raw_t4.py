import os
from pathlib import Path
import sys, collections, statistics as st
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repilot as R
recs = [{**r, "_key": (r["row_id"], r["model"], r["cell"], r["dim"])} for r in R.Cache("t4").done.values()]
P = R.x_pref(recs)
agg = collections.defaultdict(list)
for (i, s, c, u), p in P.items(): agg[(s, c, u)].append(p)
print("P(answer to modified prompt preferred over original answer), dims F/J/A")
for s in sorted({k[0] for k in agg}):
    print(f"{s:24s}", *[c + ":" + "/".join(f"{st.fmean(agg[(s,c,u)]):.2f}" for u in "FJA") for c in ["100","010","001","n"]])
