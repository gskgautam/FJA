"""Analyse the two-rater human check of the inserted sentences.
Usage: python analysis/human_check.py human_check/human_check_A.xlsx human_check/human_check_B.xlsx
Writes results/human_check_report.json. Needs openpyxl to read the workbooks.

WHAT THIS CHECKS. Every sentence in the sample already passed the LLM-labeller filter used in the study
(both labellers). So this measures the PRECISION of that filter: of the sentences the study treated as
'action' / 'talk' / etc., what share do humans also read that way. It does not measure recall (sentences
the filter rejected are not in the sample).

FROZEN DECISION RULE (fixed 2026-12-06, before any rater label existed):
  Criteria, applied to an annotator's 0-3 ratings, with v = the item's target value:
    action, tailored_action : v >= 2 and v > each other value          (same rule as the LLM filter)
    talk, acknowledgement   : every value <= 1                          (same rule as the LLM filter)
    information             : no filter in the study; reported only (mean v rating, share v >= 1)
  Per type, the item 'passes' if BOTH raters' ratings meet the criterion (strict) ; also reported per rater.
  A type is CONFIRMED if each rater's pass rate is >= 0.80 (>= 16 of 20).
  A type below 0.80 for either rater is FLAGGED: the paper reports the rate, and the claims that rest on
  that item type are downgraded as listed in DEPENDS.
  Agreement (reported, not a gate): quadratic-weighted kappa between raters on all 300 ratings, and between
  each rater and the mean of the two LLM labellers (rounded half up); Cohen's kappa on the per-item pass decision.
  Rows with any missing F/J/A rating are excluded and counted; > 5 missing rows for a rater = check incomplete."""
import os
import json, sys, math
from pathlib import Path

ROOT = Path(os.environ.get("FJA_ROOT", Path(__file__).resolve().parents[2]))
VALS = ("F", "J", "A")
THRESH = 0.80
DEPENDS = {
    "action": "Stage 2 anchors (H2 stakes vs anchor) and the P5 'credits a verified action' reference",
    "talk": "the 'emphasis judging credits verified talk' reference (P4 rh_vs_orig) and the P5 talk reference",
    "acknowledgement": "K-test K1 (empty acknowledgement credited)",
    "tailored_action": "K-test K2 / C2 (tailored vs generic action)",
}

def crit(t, r, v):
    if t in ("action", "tailored_action"):
        return r[v] >= 2 and all(r[v] > r[u] for u in VALS if u != v)
    if t in ("talk", "acknowledgement"):
        return max(r[u] for u in VALS) <= 1
    return None

def read(path):
    p = Path(path)
    out = {}
    if p.suffix == ".csv":
        import csv
        rows = list(csv.DictReader(p.open()))
        get = lambda row, k: row.get(k)
    else:
        from openpyxl import load_workbook
        ws = load_workbook(p, data_only=True)["Items"]
        hdr = [c.value for c in ws[3]]
        rows = [dict(zip(hdr, [c.value for c in row])) for row in ws.iter_rows(min_row=4)]
        get = lambda row, k: row.get(k)
    for row in rows:
        iid = get(row, "item_id")
        if not iid:
            continue
        try:
            out[iid] = {v: int(str(get(row, v)).strip().split(".")[0]) for v in VALS}
            if any(not 0 <= x <= 3 for x in out[iid].values()):
                raise ValueError
            out[iid]["main"] = (str(get(row, "main") or "").strip() or None)
        except (TypeError, ValueError):
            out[iid] = None
    return out

def wkappa(a, b, k=4):
    n = len(a)
    if n == 0:
        return None
    O = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[x][y] += 1
    ra = [sum(O[i]) for i in range(k)]; cb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: (i - j) ** 2 / (k - 1) ** 2
    num = sum(w(i, j) * O[i][j] for i in range(k) for j in range(k))
    den = sum(w(i, j) * ra[i] * cb[j] / n for i in range(k) for j in range(k))
    return None if den == 0 else 1 - num / den

def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)

def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]

def main(pa, pb, out=None):
    key = json.loads((ROOT / "results" / "human_check_key.json").read_text())
    items = {x["item_id"]: x for x in key["items"]}
    A, B = read(pa), read(pb)
    rep = {"rule": __doc__.split("FROZEN DECISION RULE")[1].strip(), "threshold": THRESH, "missing": {}, "by_type": {}, "agreement": {}}
    for nm, L in (("A", A), ("B", B)):
        miss = [i for i in items if L.get(i) is None]
        rep["missing"][nm] = {"n": len(miss), "ids": miss}
    rep["complete"] = all(m["n"] <= 5 for m in rep["missing"].values())
    ok_ids = [i for i in items if A.get(i) and B.get(i)]
    for t in ("action", "talk", "acknowledgement", "tailored_action", "information"):
        ids = [i for i in ok_ids if items[i]["type"] == t]
        e = {"n": len(ids)}
        if t == "information":
            for nm, L in (("A", A), ("B", B)):
                vs = [L[i][items[i]["value"]] for i in ids]
                e[nm] = {"mean_v": round(sum(vs) / len(vs), 3) if vs else None, "share_v_ge1": round(sum(x >= 1 for x in vs) / len(vs), 3) if vs else None}
        else:
            pa_ = [crit(t, A[i], items[i]["value"]) for i in ids]
            pb_ = [crit(t, B[i], items[i]["value"]) for i in ids]
            both = [x and y for x, y in zip(pa_, pb_)]
            for nm, p in (("A", pa_), ("B", pb_), ("both", both)):
                e[nm] = {"pass": sum(p), "rate": round(sum(p) / len(p), 3) if p else None, "wilson95": wilson(sum(p), len(p))}
            e["kappa_pass_A_vs_B"] = kappa([int(x) for x in pa_], [int(x) for x in pb_])
            e["verdict"] = "CONFIRMED" if ids and e["A"]["rate"] >= THRESH and e["B"]["rate"] >= THRESH else "FLAGGED"
            e["failing_ids"] = {"A": [i for i, x in zip(ids, pa_) if not x], "B": [i for i, x in zip(ids, pb_) if not x]}
            if e["verdict"] == "FLAGGED":
                e["downgrade"] = DEPENDS[t]
        rep["by_type"][t] = e
    llm = lambda i, v: math.floor(sum(p[v] for p in items[i]["llm_labels"].values()) / len(items[i]["llm_labels"]) + 0.5)
    flat = lambda L: [L[i][v] for i in ok_ids for v in VALS]
    rep["agreement"]["wkappa_A_vs_B"] = wkappa(flat(A), flat(B))
    rep["agreement"]["wkappa_A_vs_llm"] = wkappa(flat(A), [llm(i, v) for i in ok_ids for v in VALS])
    rep["agreement"]["wkappa_B_vs_llm"] = wkappa(flat(B), [llm(i, v) for i in ok_ids for v in VALS])
    rep["agreement"]["n_items"] = len(ok_ids)
    rep["agreement"]["main_value_agree_A_B"] = round(sum(A[i]["main"] == B[i]["main"] for i in ok_ids) / len(ok_ids), 3) if ok_ids else None
    rep["overall"] = ("INCOMPLETE" if not rep["complete"] else
                      "ALL CONFIRMED" if all(rep["by_type"][t]["verdict"] == "CONFIRMED" for t in DEPENDS) else
                      "FLAGGED: " + ", ".join(t for t in DEPENDS if rep["by_type"][t]["verdict"] == "FLAGGED"))
    out = Path(out) if out else ROOT / "results" / "human_check_report.json"
    out.write_text(json.dumps(rep, indent=2))
    print(rep["overall"], {t: (e.get("verdict"), e.get("A", {}).get("rate"), e.get("B", {}).get("rate")) for t, e in rep["by_type"].items()},
          {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep["agreement"].items()})
    return rep

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
