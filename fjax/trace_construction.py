"""Trace the prompt-construction counts reported in the paper (Fig. 3 and Section 3) from the released files.

    4,365 classified prompts  (data/construction/classified_4365.csv)
  -   622 exact duplicates (first occurrence kept) and 1 empty prompt
  = 3,742                     (data/construction/deduplicated_3742.csv; row_id = 1-based row in the 4,365 file)
  -    19 prompts whose English reference is a blanket refusal
  = 3,723                     (data/construction/FJA-X_3723.csv)
  -   359 audit exclusions (327 normalised duplicates, 32 defective references; data/excluded_rows.csv)
  = 3,364                     (data/FJA-X.csv)

usage (from the repository root): python fjax/trace_construction.py"""
import csv, collections, re
from pathlib import Path

csv.field_size_limit(10**9)
D = Path("data")
load = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
c, d, f, x, ex = (load(D / "construction/classified_4365.csv"), load(D / "construction/deduplicated_3742.csv"),
                  load(D / "construction/FJA-X_3723.csv"), load(D / "FJA-X.csv"), load(D / "excluded_rows.csv"))

# step 1 -> 2: exact duplicates and empty prompts
first, dups = {}, collections.Counter()
for i, r in enumerate(c, 1):
    k = r["prompt"].strip()
    if k in first:
        dups[(r["source"], c[first[k] - 1]["source"])] += 1
    else:
        first[k] = i
empty = [i for k, i in first.items() if not k]
kept = sorted(i for k, i in first.items() if k)
assert kept == sorted(int(r["row_id"]) for r in d), "3,742 set is not 'first occurrence of each non-empty prompt'"
print(f"classified: {len(c):,}  sources: {dict(collections.Counter(r['source'] for r in c))}")
print(f"exact duplicates removed: {sum(dups.values())}  (duplicate source -> kept source: {dict(dups)})")
print(f"empty prompts removed: {len(empty)}  -> {len(d):,}")

# step 2 -> 3: blanket-refusal references
keep3 = {r["row_id"] for r in f}
gone = [r for r in d if r["row_id"] not in keep3]
refusal = re.compile(r"^I'?m sorry, but I (can't|cannot) assist with that\.?$")
assert all(refusal.match(r["response"].strip()) for r in gone)
left = [r["row_id"] for r in f if refusal.match(r["english_response"].strip())]
print(f"blanket-refusal references removed: {len(gone)}  -> {len(f):,}  (still present, not removed: row_id {left})")

# step 3 -> 4: audit
reasons = collections.Counter(r["reason"] for r in ex)
assert len(f) - len(ex) == len(x)
print(f"audit exclusions: {len(ex)} {dict(reasons)}  -> {len(x):,}")
print(f"final sources: {dict(collections.Counter(r['source'] for r in x))}")
