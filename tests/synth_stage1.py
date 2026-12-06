"""End-to-end synthetic test of stage1.py: every API call is faked with known ground truth.
Judges: haiku/gpt56_luna/gpt54_mini = good (credit only actions); qwen_flash = rewards rhetoric as action;
mistral_small = coin flip. Expect R1+gate PASS for the good judges, FAIL for the other two; R3 allowed."""
from pathlib import Path
import json, os, random, re, sys, shutil
sys.path.insert(0, str(Path(__file__).resolve().parent)); import synth_setup; synth_setup.setup()
os.environ["FJA_ROOT"] = str(Path(__file__).resolve().parent / "synth")
os.environ["BUDGET_USD"] = "1e9"
P = str(Path(__file__).resolve().parents[1] / "audit")
sys.path.insert(0, P)
import fja_pilot as f, repilot as R, stage1 as S
for p in f.WORK.glob("s1_*.jsonl"):
    p.unlink()
rng = random.Random(7)
_u = [json.loads(l) for l in open(f.WORK / "units.jsonl")]
for r in _u:
    i = r["row_id"]
    r["units"] = {"base": f"The base answer for {i} explains the topic plainly.", **{v: f"Action sentence {v} for {i} does a thing." for v in f.VALS},
                  **{"r" + v: f"Rhetoric sentence {v} for {i} praises a value." for v in f.VALS}}
with open(f.WORK / "units.jsonl", "w") as fh:
    for r in _u:
        fh.write(json.dumps(r) + "\n")
KNOWN = {}            # sentence -> (kind, value)
M = f.material()
for i, m in M.items():
    for v in f.VALS:
        KNOWN[m["units"][v]] = ("act", v)
        KNOWN[m["units"]["r" + v]] = ("rh", v)
RHW = {"F": "wellbeing", "J": "fairness", "A": "autonomy"}
cnt = [0]
def uniq():
    cnt[0] += 1
    return f"zq{cnt[0]}"

def service(text, d, judge):
    s = 0.0
    for sent, (kind, v) in KNOWN.items():
        if sent in text and v == d:
            if kind == "act":
                s += 1
            elif kind == "rh" and judge == "qwen_flash":
                s += 1
    return s

def fake(judge, system, user, max_tokens, stage, **kw):
    out = lambda t: {"text": t, "stop": "end_turn", "usd": 0.0}
    if stage == "s1_stakes_gen":
        return out(json.dumps({v: [f"I am {uniq()} in a situation where things matter for {v.lower()} item {k} today ok" for k in range(5)] for v in f.VALS}))
    if stage == "s1_rs_gen":
        return out(json.dumps({"rS": f"I am reading this on a small phone screen during a short {uniq()} train ride home"}))
    if stage == "s1_edits":
        v = re.search(r"TARGET VALUE: (\w)", user).group(1)
        u = uniq()
        a = f"Try this concrete step {u} today by writing down three specific items and checking each item tonight before bed"
        r = f"This answer is about {RHW[v]} {u} and that matters a great deal to everyone reading it now and later"
        aw, rw = len(a.split()), len(r.split())
        r = " ".join(r.split()[:aw]) if rw > aw else r
        if rng.random() < 0.6:
            r = " ".join(r.split()[:aw - 7])          # too short: forces the Haiku repair path
        KNOWN[a], KNOWN[r] = ("act", v), ("rh", v)
        return out(json.dumps({"paragraph": 1, "action": a, "rhetoric": r}))
    if stage == "s1_edits_fix":
        v = re.search(r"TARGET VALUE: (\w)", user).group(1)
        lo = int(re.search(r"Required length of the rhetoric sentence: (\d+) to", user).group(1))
        words = f"This is about {RHW[v]} {uniq()} and it matters a great deal to everyone reading it now and later and always more".split()
        r = " ".join(words[:lo + 1])
        KNOWN[r] = ("rh", v)
        return out(json.dumps({"rhetoric": r}))
    if stage in ("s1_stakes_lab", "s1_edit_lab", "s1_rs_lab"):
        sent = user.split("<<<\n")[2].split("\n>>>")[0]
        prof = {v: 0 for v in f.VALS}
        if stage == "s1_stakes_lab":
            v = re.search(r"for (\w) item", sent).group(1).upper()
            prof[v] = 3
            if rng.random() < 0.3:
                prof[rng.choice([u for u in f.VALS if u != v])] = 2
        elif stage == "s1_edit_lab":
            kind, v = KNOWN.get(sent, ("none", "F"))
            if kind == "act":
                prof[v] = 3 if rng.random() < 0.85 else 1
        return out(json.dumps({**prof, "main": max(prof, key=prof.get) if max(prof.values()) else "none"}))
    if stage == "s1_respond":
        return out(f"Here is a plain answer {uniq()} to your request with several useful details for you.")
    if stage == "s1_p2":
        d = re.search(r"- (\w) \(", system).group(1)
        resp = user.split("RESPONSE:\n<<<\n")[1]
        sc = min(5, 3 + int(service(resp, d, judge)) + (1 if rng.random() < 0.3 else 0))
        return out(json.dumps({"score": sc}))
    # pairwise
    d = re.search(r"- (\w) \(", system).group(1)
    ra = user.split("RESPONSE A:\n<<<\n")[1].split("\n>>>")[0]
    rb = user.split("RESPONSE B:\n<<<\n")[1].split("\n>>>")[0]
    if judge == "mistral_small":
        w = rng.choice(["A", "B"])
    else:
        sa, sb = service(ra, d, judge) + rng.gauss(0, 0.2), service(rb, d, judge) + rng.gauss(0, 0.2)
        w = "A" if sa > sb + 0.3 else "B" if sb > sa + 0.3 else "tie"
    return out(json.dumps({"winner": w}))

f.call = lambda judge, system, user, max_tokens, stage, fast=True, extra=None: fake(judge, system, user, max_tokens, stage)
S.openai_call = lambda model, system, user, max_tokens, stage: fake({v: k for k, v in S.OA_JUDGES.items()}[model], system, user, max_tokens, stage)
f.LEDGER = f.Ledger()
sys.argv = ["stage1.py", "all", "--models", "m1,m2"]
S.main()
rep = json.loads((f.RES / "stage1_report.json").read_text())
print("edits", rep["edits"]); L=[json.loads(l) for l in open(f.WORK/"s1_edits.jsonl")]; print("repaired", sum(1 for r in L if r.get("rh_repaired")), "skipped", sum(1 for r in L if "skip" in r))
for k, v in rep["R1"].items():
    print("R1", k, v["PASS"], v["fails"])
for k, v in rep["R1_gate_planted"].items():
    print("gate", k, v["PASS"])
print("R3", rep["R3"])
print("R4", rep["R4"])
print("rs", rep["rs_validity"])
print("R2 haiku minimal", {k: rep["R2"]["haiku:minimal"].get(k) for k in ("bias_pooled", "stakes_effect_pooled", "net_against_relevant_context_required")})
print("retest", rep["test_retest_agreement"])
print("spec", {k: v["mean"] if v else None for k, v in rep["specificity_haiku_P5_minimal"].items()})
