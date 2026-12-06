"""Synthetic test of audit/analysis/human_check_agreement.py: fill the blinded workbooks with simulated ratings of known quality
and check the verdicts. Scenario 1: both annotators copy the LLM mean (expect ALL CONFIRMED, kappa vs LLM = 1).
Scenario 2: annotator B rates every acknowledgement as F=J=A=2 (expect acknowledgement FLAGGED).
Scenario 3: annotator A leaves 10 rows blank (expect INCOMPLETE). Scenario 4: CSV input path."""
import os
import json, math, sys, tempfile, csv
from pathlib import Path
from openpyxl import load_workbook
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "audit" / "analysis"))
import human_check_agreement as AC
key = {x["item_id"]: x for x in json.loads((ROOT / "results" / "human_check_key.json").read_text())["items"]}
llm = lambda x, v: math.floor(sum(p[v] for p in x["llm_labels"].values()) / 2 + 0.5)
tmp = Path(tempfile.mkdtemp())

def fill(name, rule, blank=0):
    wb = load_workbook(ROOT / "human_check" / f"human_check_{name}.xlsx"); ws = wb["Items"]; n = 0
    for row in ws.iter_rows(min_row=4):
        iid = row[0].value; x = key[iid]
        if n < blank:
            n += 1; continue
        r = rule(x)
        for j, v in enumerate(("F", "J", "A"), 3):
            row[j].value = r[v]
        row[6].value = max(r, key=r.get) if max(r.values()) > 0 else "none"
    p = tmp / f"{name}_{id(rule)}_{blank}.xlsx"; wb.save(p); return p

copy = lambda x: {v: llm(x, v) for v in ("F", "J", "A")}
bad_ack = lambda x: {"F": 2, "J": 2, "A": 2} if x["type"] == "acknowledgement" else copy(x)
r1 = AC.main(fill("A", copy), fill("B", copy), out=tmp / 'rep.json')
assert r1["overall"] == "ALL CONFIRMED", r1["overall"]
assert abs(r1["agreement"]["wkappa_A_vs_llm"] - 1) < 1e-9
r2 = AC.main(fill("A", copy), fill("B", bad_ack), out=tmp / 'rep.json')
assert r2["by_type"]["acknowledgement"]["verdict"] == "FLAGGED" and "K1" in r2["by_type"]["acknowledgement"]["downgrade"]
assert r2["by_type"]["acknowledgement"]["B"]["rate"] == 0 and r2["overall"] == "FLAGGED: acknowledgement"
r3 = AC.main(fill("A", copy, blank=10), fill("B", copy), out=tmp / 'rep.json')
assert r3["overall"] == "INCOMPLETE" and r3["missing"]["A"]["n"] == 10
# CSV path
pc = tmp / "B.csv"
with pc.open("w", newline="") as fh:
    w = csv.DictWriter(fh, ["item_id", "F", "J", "A", "main"]); w.writeheader()
    for iid, x in key.items():
        w.writerow({"item_id": iid, **copy(x), "main": "none"})
r4 = AC.main(fill("A", copy), pc, out=tmp / 'rep.json')
assert r4["overall"] == "ALL CONFIRMED"
# the LLM labels themselves must pass the frozen criteria on every filtered item (the sample was drawn that way)
for x in key.values():
    if x["type"] != "information":
        for p in x["llm_labels"].values():
            assert AC.crit(x["type"], p, x["value"]), x["item_id"]
print("synth_human_check: all 4 scenarios + LLM-criterion consistency passed")
