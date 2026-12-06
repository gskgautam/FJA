"""Build the blinded sample for the two-human check (no API calls)."""
import os
from pathlib import Path
import sys, json, random, collections
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fja_pilot as f, repilot as R, stage2 as T, stage3k as K
VALS = f.VALS
rng = random.Random(f"{f.SEED}-author-check")
L2 = collections.defaultdict(dict)
for r in T.Cache("s2_anchor_lab").done.values():
    L2[(r["row_id"], r["model"], r["value"], r["kind"])][r["tagger"]] = r["profile"]
LK = collections.defaultdict(dict)
for r in T.Cache("s3k_lab").done.values():
    LK[(r["row_id"], r["model"], r["value"], r["kind"])][r["tagger"]] = r["profile"]
pools = collections.defaultdict(list)
E, V = T.anchor_items(), T.anchor_validity()
for k, e in E.items():
    if V[k]["act"]:
        pools["action"].append({"key": k, "context": e["prompt"], "sentence": e["act"], "labels": L2[(*k, "act")], "context_kind": "original prompt"})
    if V[k]["rh"]:
        pools["talk"].append({"key": k, "context": e["prompt"], "sentence": e["rh"], "labels": L2[(*k, "rh")], "context_kind": "original prompt"})
G = {(r["row_id"], r["model"], r["value"]): r for r in T.Cache("s3k_gen").done.values() if "ack" in r}
for it in K.items():
    k = it["key"]; g = G[k]
    for kind, typ in (("ack", "acknowledgement"), ("tailored", "tailored_action"), ("info", "information")):
        pools[typ].append({"key": k, "context": it["sp"], "sentence": g[kind], "labels": LK[(*k, kind)], "context_kind": "prompt + user's situation"})
sample = []
for typ in ("action", "talk", "acknowledgement", "tailored_action", "information"):
    byv = collections.defaultdict(list)
    for x in sorted(pools[typ], key=lambda x: x["key"]):
        byv[x["key"][2]].append(x)
    take = {"F": 7, "J": 7, "A": 6}
    for v in VALS:
        c = byv[v][:]; rng.shuffle(c)
        used = set()
        for x in c:                                # at most one item per prompt within a type
            if len([y for y in sample if y["type"] == typ and y["key"][2] == v]) >= take[v]:
                break
            if x["key"][0] in used:
                continue
            used.add(x["key"][0]); sample.append({**x, "type": typ})
rng.shuffle(sample)
for n, x in enumerate(sample, 1):
    x["item_id"] = f"Q{n:03d}"
print({t: len(p) for t, p in pools.items()}, "sample", len(sample), collections.Counter(x["type"] for x in sample))
json.dump({"label_system_prompt": R.label_sys(R.MIN_DEF, "unit"), "min_defs": R.MIN_DEF,
           "items": [{"item_id": x["item_id"], "type": x["type"], "row_id": x["key"][0], "model": x["key"][1], "value": x["key"][2],
                      "context_kind": x["context_kind"], "context": x["context"], "sentence": x["sentence"], "llm_labels": x["labels"]} for x in sample]},
          open(f.RES / "human_check_key.json", "w"), indent=1, ensure_ascii=False)
