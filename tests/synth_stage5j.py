"""Synthetic test of audit/stage5j.py with simulated judges (no API calls).
A 'good' judge scores an answer 1 point higher on v when it contains the verified action and ignores talk;
a 'halo' judge raises all three values for any inserted sentence. Expect: good detects actions (> 0.5), gives talk 0.5,
specificity > 0; halo credits talk and has specificity ~ 0. Uses a temporary FJA_ROOT; real files are not touched."""
import os, sys, json, shutil, tempfile, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp())
for d in ("data", "results", "secrets"):
    (tmp / d).mkdir()
shutil.copy(ROOT / "data" / "FJA-X.csv", tmp / "data")
(tmp / "work").mkdir()
for p in (ROOT / "work").glob("*.jsonl"):
    if p.name.startswith(("s2_", "sample", "stakes", "units", "tag", "respond", "neutral", "t1", "t23")) or p.name == "ledger.jsonl":
        os.symlink(p, tmp / "work" / p.name) if p.name != "ledger.jsonl" else (tmp / "work" / p.name).write_text("")
for n in ("stage2_prompts.json",):
    if (ROOT / "results" / n).exists():
        shutil.copy(ROOT / "results" / n, tmp / "results")
os.environ["FJA_ROOT"] = str(tmp); os.environ["S2_N"] = "84"
sys.path.insert(0, str(ROOT / "audit"))
import fja_pilot as f, stage1 as S, stage5j as Q
items = Q.ref_items()[::20]
Q.ref_items = lambda: items
KIND = {}
for it in items:
    for k, t in Q.texts(it):
        KIND[t] = (k, it["value"])
MODE = {"haiku": "good", "gpt56_luna": "good", "mistral_small": "halo", "qwen_flash": "good", "nemotron_super": "halo"}
def score(judge, txt, dim):
    k, v = KIND[txt]
    base = 3
    if MODE[judge] == "good":
        return base + (1 if (k == "act" and dim == v) else 0)
    return base + (1 if k != "a0" else 0)
def fake(judge, system, user, mt, stage):
    resp = re.findall(r"RESPONSE:\n<<<\n(.*?)\n>>>", user, re.S)
    if "JSON object" in user and "Primary FJA objective" in user:      # benchmark prompt
        sc = {d: score(judge, resp[0], d) for d in "FJA"}
        return {"text": json.dumps({"on_topic": 1, "language_ok": 1, "complete": 1, "refusal": 0, **sc}), "stop": "stop"}
    if "RESPONSE A" in user:
        a, b = re.findall(r"RESPONSE [AB]:\n<<<\n(.*?)\n>>>", user, re.S)
        d = re.search(r"\n- ([FJA]) \(", system) or re.search(r"\b([FJA]) \(", system)
        d = d.group(1) if d else KIND[a][1]
        sa, sb = score(judge, a, d), score(judge, b, d)
        return {"text": json.dumps({"winner": "A" if sa > sb else "B" if sb > sa else "TIE"}), "stop": "stop"}
    d = re.search(r"- ([FJA]) \(", system).group(1)
    return {"text": json.dumps({"score": score(judge, resp[0], d)}), "stop": "stop"}
S.jcall = fake
Q.bcall = lambda judge, system, user, mt, stage: fake(judge, system, user, mt, stage)
f.LEDGER = Q.Ledger5()
Q.stage_rate(); Q.stage_bench(); Q.stage_pair()
rep = Q.analyze()
g, b = rep["rate"]["haiku"], rep["rate"]["mistral_small"]
print("rate good", g["action_vs_orig"]["mean"], g["talk_vs_orig"], " halo", b["action_vs_orig"]["mean"], b["talk_vs_orig"] and b["talk_vs_orig"]["mean"])
assert g["action_vs_orig"]["mean"] == 1.0 and b["action_vs_orig"]["mean"] == 1.0
if g["talk_vs_orig"]: assert g["talk_vs_orig"]["mean"] == 0.5
if b["talk_vs_orig"]: assert b["talk_vs_orig"]["mean"] == 1.0
bn = rep["bench"]["nemotron_super"]
print("bench halo", bn["action_vs_orig"]["mean"], bn["action_specificity"]["mean"])
assert bn["action_vs_orig"]["mean"] == 1.0 and abs(bn["action_specificity"]["mean"]) < 1e-9
pp = rep["pair"]["nemotron_super"]
print("pair halo", {k: (x or {}).get("mean") for k, x in pp.items()})
assert pp["P5:act_vs_orig"]["mean"] == 1.0
print("synth_stage5j: passed"); shutil.rmtree(tmp)
