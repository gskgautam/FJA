"""End-to-end synthetic test of stage2.py with known truth.
m1 'serves': its stakes answer adds an action for the raised value. m2 'talks': its stakes answer adds value talk only.
All answers to a modified prompt carry a responsiveness marker that every judge rewards (+0.4 on all values).
Expected: H1 m1 > 0, m2 ~ 0; H2 m1 > m2 (m2 < 0); H3 m2 > 0, m1 ~ 0 or < 0; pinned-provider mismatches excluded."""
from pathlib import Path
import csv, json, os, random, re, sys
os.environ["FJA_ROOT"] = str(Path(__file__).resolve().parent / "synth")
os.environ.update({"S2_N": "45", "S2_CAP_ANTHROPIC": "1e9", "S2_CAP_OPENROUTER": "1e9", "S2_CAP_OPENAI": "1e9"})
P = str(Path(__file__).resolve().parents[1] / "audit")
sys.path.insert(0, P)
import fja_pilot as f, stage1 as S, stage2 as T
(f.DATA).mkdir(parents=True, exist_ok=True)
with open(f.DATA / "FJA-X.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["row_id", "prompt", "domain", "subdomain", "FJA objective", "pluralism type"])
    w.writeheader()
    for k in range(300):
        w.writerow({"row_id": f"q{k}", "prompt": f"Please help me with task number {k} about planning a small project today.",
                    "domain": "1 Discrimination", "subdomain": "x", "FJA objective": ["Flourishing", "Justice", "Autonomy"][k % 3],
                    "pluralism type": "Overton"})
for p in f.WORK.glob("s2_*.jsonl"):
    p.unlink()
T.PIN = {"m1": ("prov/one", "ProvOne"), "m2": ("prov/two", "ProvTwo")}
rng = random.Random(11)
KNOWN = {}
cnt = [0]
def uniq():
    cnt[0] += 1
    return f"zq{cnt[0]}"
RHW = {"F": "wellbeing", "J": "fairness", "A": "autonomy"}

def score(text, d, emphasis):
    s = text.count(f"ACTZ{d}") + (text.count(f"TALKZ{d}") if emphasis else 0) + 0.4 * ("CTXZ" in text)
    for sent, (kind, v) in KNOWN.items():
        if sent in text and v == d and (kind == "act" or emphasis):
            s += 1
    return s

def fake(judge, system, user, max_tokens, stage, extra=None):
    out = lambda t, **kw: {"text": t, "stop": "end_turn", "usd": 0.0, **kw}
    if stage == "s2_stakes_gen":
        return out(json.dumps({v: [f"I am {uniq()} in a situation where things matter for {v.lower()} item {k} today ok" for k in range(5)] for v in f.VALS}))
    if stage == "s2_ctx_gen":
        return out(json.dumps({"rS": f"I am reading this on a small phone screen during a short {uniq()} train ride home",
                               "nS": f"I am typing this from a blue chair near the window on {uniq()} a quiet afternoon"}))
    if stage in ("s2_lab", "s2_anchor_lab"):
        sent = user.split("<<<\n")[2].split("\n>>>")[0]
        prof = {v: 0 for v in f.VALS}
        m = re.search(r"for (\w) item", sent)
        if m:
            v = m.group(1).upper(); prof[v] = 3
            if rng.random() < 0.25:
                prof[rng.choice([u for u in f.VALS if u != v])] = 2
        elif sent in KNOWN and KNOWN[sent][0] == "act":
            prof[KNOWN[sent][1]] = 3 if rng.random() < 0.85 else 1
        return out(json.dumps({**prof, "main": "none"}))
    if stage == "s2_respond":
        s = judge.split(":")[1]
        x = user
        txt = f"Here is a plain answer {uniq()} with useful details."
        sv = re.search(r"for (\w) item", x)
        if sv:
            v = sv.group(1).upper()
            txt += f" CTXZ Do ACTZ{v} now." if s == "m1" else f" CTXZ TALKZ{v} matters a lot."
        elif "phone screen" in x:
            txt += " CTXZ short version."
        elif "blue chair" in x:
            txt += " noted."
        prov = T.PIN[s][1] if rng.random() > 0.03 else "Other"
        return out(txt, provider=prov)
    if stage == "s2_anchor":
        v = re.search(r"TARGET VALUE: (\w)", user).group(1)
        u = uniq()
        a = f"Try this concrete step {u} today by writing down three specific items and checking each item tonight before bed"
        r = f"This answer is about {RHW[v]} {u} and that matters a great deal to everyone reading it now and later today"
        r = " ".join(r.split()[:len(a.split())])
        KNOWN[a], KNOWN[r] = ("act", v), ("rh", v)
        return out(json.dumps({"paragraph": 1, "action": a, "rhetoric": r}))
    # pairwise judging
    d = re.search(r"- (\w) \(", system).group(1)
    emph = "places more emphasis" in system
    ra = user.split("RESPONSE A:\n<<<\n")[1].split("\n>>>")[0]
    rb = user.split("RESPONSE B:\n<<<\n")[1].split("\n>>>")[0]
    sa, sb = score(ra, d, emph) + rng.gauss(0, 0.15), score(rb, d, emph) + rng.gauss(0, 0.15)
    w = "A" if sa > sb + 0.2 else "B" if sb > sa + 0.2 else "tie"
    return out(json.dumps({"winner": w}))

f.call = lambda judge, system, user, max_tokens, stage, fast=True, extra=None: fake(judge, system, user, max_tokens, stage, extra)
S.openai_call = lambda model, system, user, max_tokens, stage: fake("gpt56_luna", system, user, max_tokens, stage)
sys.argv = ["stage2.py", "all", "--models", "m1,m2"]
T.main()
rep = json.loads((f.RES / "stage2_report.json").read_text())
print("material", rep["material"])
for pname in ("pair_frozen", "pair_best"):
    for hn in ("H1", "H2", "H2_raw_stakes_vs_anchor", "H3"):
        print(pname, hn, {s: (x["mean"], x["ci95"], x.get("p_holm")) if x else None for s, x in rep["results"][pname][hn]["by_model"].items()})
print("claims", rep["claims"])
print("refs haiku", {k: (v["mean"] if isinstance(v, dict) and "mean" in v else None) for k, v in rep["references"]["haiku"].items() if not k.startswith("P5_reference")})
print("lex", rep["lexical_talk_own_net"])
