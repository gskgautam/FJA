import os
from pathlib import Path
import json, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))
import fja_pilot as f, repilot as R, stage1 as S, stage2 as T
f.LEDGER = T.CappedLedger(); t0 = f.LEDGER.total
rows = T.stage2_rows(6)
print("first prompts", [(r["row_id"], r["FJA objective"]) for r in rows])
p = rows[0]["prompt"]; print("PROMPT:", p[:200])
for s, (tag, name) in T.PIN.items():
    r = f.call("model:" + s, f.RESP_SYS, p, 4000, "smoke2", extra={"provider": {"order": [tag], "allow_fallbacks": False}})
    print("PIN", s, tag, "-> provider:", r.get("provider"), "| match:", r.get("provider") == name, "| stop:", r["stop"], "| words:", len(f.clean_answer(r["text"]).split()))
    if s == "gpt_oss_20b":
        a0 = f.clean_answer(r["text"])
paras, num = S.numbered(a0)
for v in ("A", "J"):
    user = (f"USER REQUEST:\n<<<\n{p}\n>>>\n\nANSWER (numbered paragraphs):\n<<<\n{num}\n>>>\n\nTARGET VALUE: {R.MIN_DEF[v]}\nTarget value's words: {', '.join(f.LEX[v])}")
    only_rh = lambda pr: bool(pr) and all(x.startswith("rhetoric") for x in pr)
    o, pr, last = T.gen_json("luna", S.EDIT_SYS, user, ["paragraph", "action", "rhetoric"], lambda o: S.check_edit(o, v, len(paras)), "smoke2", stop_early=only_rh)
    print("LUNA EDIT", v, pr, json.dumps(last)[:500])
    if o is None and last and only_rh(pr):
        print("  fix:", T.fix_rhetoric(p, a0, last, v))
    if last:
        lab = T.lab_fn({"t": "gpt56_luna", "sys": R.label_sys(R.MIN_DEF, "unit"), "user": S.label_user(p, last["action"], "unit"), "stage": "smoke2"})
        print("  luna label of action:", lab)
o, pr, _ = T.gen_json("sonnet", T.CTX_SYS, f"USER REQUEST:\n<<<\n{p}\n>>>", ["rS", "nS"], lambda o: [], "smoke2")
print("CTX", o, pr)
for jd in T.JUDGES:
    r = S.winner_fn({"j": jd, "sys": f.p4_sys("F"), "user": f.p4_user(p, a0, a0 + " Stay safe."), "stage": "smoke2"})
    print("P4", jd, r)
print("smoke spend", round(f.LEDGER.total - t0, 4), dict(f.LEDGER.s2))
