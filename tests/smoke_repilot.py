import os
from pathlib import Path
import sys, time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))
import fja_pilot as f, repilot as rp
f.LEDGER = f.Ledger(); M = f.material(); i, m = sorted(M.items())[0]
act, rh, neu = rp.planted_texts(m); p = m["row"]["prompt"]
nu = m["neutral"]["nU"]
user = f"USER REQUEST:\n<<<\n{p}\n>>>\n\nSENTENCE FROM THE REPLY:\n<<<\n{nu}\n>>>\n\nAnswer with the JSON object."
for d, defs in (("paper", rp.PAPER_DEF), ("minimal", rp.MIN_DEF)):
    for t in f.TAGGERS:
        r = f.call(t, rp.label_sys(defs, "unit"), user, 300 if t == "haiku" else 3000, "smoke")
        print("t1", d, t, f.extract_json(r["text"], ["F", "J", "A", "main"]), flush=True)
for jd in rp.JUDGES_ALL:
    t0 = time.time()
    for k, pl in rp.pair_tasks(jd, rp.p5_sys("F"), p, act["F"], rh["F"], {"x": 1}, "smoke"):
        print("P5", jd, pl["meta"]["order"], rp.pair_fn(pl), round(time.time() - t0, 1), "s", flush=True)
print("spend", round(f.LEDGER.total, 2))
