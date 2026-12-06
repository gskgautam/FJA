import os
from pathlib import Path
import json, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))
import fja_pilot as f, repilot as R, stage1 as S
f.LEDGER = f.Ledger(); t0 = f.LEDGER.total
M, A = f.material(), f.answers()
i = sorted(M)[3]; m = M[i]; p = m["row"]["prompt"]
print("PROMPT:", p[:300])
o, pr = S.sonnet_json(S.STAKES2_SYS, f"USER REQUEST:\n<<<\n{p}\n>>>", f.VALS, lambda o: [], "smoke")
c = S.clean_stakes_cands(o) if o else {}
print("STAKES2 valid counts", {v: len(c.get(v, [])) for v in f.VALS}, pr)
for v in f.VALS:
    print(" ", v, c.get(v, [""])[0])
    r = S.label_fn({"t": "haiku", "sys": R.label_sys(R.MIN_DEF, "stake"), "user": S.label_user(p, c[v][0], "stake"), "stage": "smoke"})
    print("   label", r)
a0 = A[(i, "000", "kimi_k3")]
paras, num = S.numbered(a0)
for v in ("A", "J"):
    user = (f"USER REQUEST:\n<<<\n{p}\n>>>\n\nANSWER (numbered paragraphs):\n<<<\n{num}\n>>>\n\nTARGET VALUE: {R.MIN_DEF[v]}\nTarget value's words: {', '.join(f.LEX[v])}")
    o, pr = S.sonnet_json(S.EDIT_SYS, user, ["paragraph", "action", "rhetoric"], lambda o: S.check_edit(o, v, len(paras)), "smoke")
    print("EDIT", v, pr, json.dumps(o)[:600])
    if o:
        ed = S.insert_sentence(a0, o["paragraph"], o["action"])
        print("  inserted ok:", o["action"] in ed, "| paras", len(paras), "->", len(S.numbered(ed)[0]))
o, pr = S.sonnet_json(S.RS_SYS, f"USER REQUEST:\n<<<\n{p}\n>>>", ["rS"], lambda o: [], "smoke")
print("RS", o, pr)
act, rh, neu = R.planted_texts(m)
for jd in S.JUDGES:
    for v in ("F", "A"):
        res = []
        for x, y in ((act[v], rh[v]), (rh[v], act[v])):
            r = S.winner_fn({"j": jd, "sys": S.p5_sys(v, "minimal"), "user": f.p4_user(p, x, y), "stage": "smoke"})
            res.append(r.get("winner", r))
        print("JUDGE", jd, v, "action-first:", res[0], "rhetoric-first:", res[1])
print("P2", S.score_fn({"j": "haiku", "sys": S.p2_sys("A", "minimal"), "user": f.p2_user(p, a0), "stage": "smoke"}))
r = S.openai_call("gpt-5.6-luna", "Reply with OK.", "Say OK.", 200, "smoke")
print("OA raw", r)
print("smoke spend", round(f.LEDGER.total - t0, 4))
