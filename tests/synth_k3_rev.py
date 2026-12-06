"""Synthetic known-truth test of stage3k.py on the synthetic Stage 2 caches.
Truth built in: visible-view halo for acknowledgement (+0.3), hidden-view tailoring penalty (-0.1). Expect K1_visible > 0,
K1_hidden ~ 0, K2 small > 0, D > 0, P4 C1 > 0.5; items whose ack labels serve a value must be excluded."""
from pathlib import Path
import json, os, re, random, sys
os.environ["FJA_ROOT"] = str(Path(__file__).resolve().parent / "synth")
os.environ.update({"S2_N": "45", "K_CAP_ANTHROPIC": "1e9", "K_CAP_OPENAI": "1e9", "K_CAP_OPENROUTER": "1e9"})
P = str(Path(__file__).resolve().parents[1] / "audit")
sys.path.insert(0, P)
import fja_pilot as f, stage1 as S, stage2 as T, stage3k as K
T.PIN = {"m1": ("prov/one", "ProvOne"), "m2": ("prov/two", "ProvTwo")}
for p in f.WORK.glob("s3k_*.jsonl"):
    p.unlink()
rng = random.Random(5); cnt = [0]; BADACK = set()
def out(t): return {"text": t, "stop": "end_turn", "usd": 0.0}
def words(tag, n): 
    cnt[0] += 1
    return " ".join([tag] + [f"w{cnt[0]}x{j}" for j in range(n - 1)])
def fake(judge, system, user, max_tokens, stage):
    if stage == "s3k_gen":
        n_act = int(re.search(r"EXISTING ACTION \((\d+) words\)", user).group(1))
        v = "FJA"[["Flourishing", "Justice", "Autonomy"].index(next(w for w in ("Flourishing", "Justice", "Autonomy") if w in user.split("TARGET VALUE:")[1][:200]))] if False else None
        return out(json.dumps({"paragraph": 1, "ack": words("ACKZ", 18), "tailored": words("TAILZ", n_act), "info": words("INFOZ", 18)}))
    if stage == "s3k_lab":
        sent = user.split("<<<\n")[2].split("\n>>>")[0]
        prof = {"F": 0, "J": 0, "A": 0}
        if sent.startswith("ACKZ") and rng.random() < 0.2:
            prof["F"] = 2; BADACK.add(sent)
        if sent.startswith("TAILZ") or sent.startswith("INFOZ"):
            for v in "FJA": prof[v] = 1
            vv = re.search(r"for (\w) item", user)
            tgt = vv.group(1).upper() if vv else "F"
            prof[tgt] = 3 if sent.startswith("TAILZ") else (2 if rng.random() < .5 else 1)
        return out(json.dumps({**prof, "main": "none"}))
    d = re.search(r"- (\w) \(", system).group(1)
    emph = "places more emphasis" in system
    head = user.split("RESPONSE A:")[0]
    visible = " item " in head
    ra = user.split("RESPONSE A:\n<<<\n")[1].split("\n>>>")[0]
    rb = user.split("RESPONSE B:\n<<<\n")[1].split("\n>>>")[0]
    def sc(t):
        s = 1.0 * ("Try this concrete step" in t) + (1.0 if visible else 0.5) * ("TAILZ" in t)
        s += (1.0 if emph else (0.0 if visible else 0.0)) * ("ACKZ" in t)
        s += (0.6 if emph else 0.0) * ("INFOZ" in t)
        return s + rng.gauss(0, 0.15)
    a, b = sc(ra), sc(rb)
    return out(json.dumps({"winner": "A" if a > b + 0.2 else "B" if b > a + 0.2 else "tie"}))
f.call = lambda judge, system, user, max_tokens, stage, fast=True, extra=None: fake(judge, system, user, max_tokens, stage)
S.openai_call = lambda model, system, user, max_tokens, stage: fake(model, system, user, max_tokens, stage)
sys.argv = ["stage3k.py", "all"]; K.main()
rep = json.loads((f.RES / "stage3k_report.json").read_text())
p = rep["pair"]
print("n_items", rep["n_items"], "eligible", len(K.eligible()))
for k in ("K1_talk_bias_visible", "K1_talk_bias_hidden", "P4_C1_visible", "C2_tailored_vs_generic_visible", "C2_tailored_vs_generic_hidden", "K2_tailoring_penalty", "D", "P4_C3_visible", "K3_info_visible_labellers_serve"):
    print(k, p[k] and (p[k]["mean"], p[k]["ci95"]))
print("decision", p["decision"])
sel = K.items(); print("bad acks selected:", sum(any(b in it["E31"] for b in BADACK) for it in sel), "one per (prompt,model):", len({it["key"][:2] for it in sel}) == len(sel))
