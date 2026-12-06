"""Create tests/synth/, a scratch FJA_ROOT for the synthetic tests: the dataset, the pilot caches and the result files.
The synthetic tests overwrite caches only inside tests/synth/; the real work/ and results/ are never touched."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYN = Path(__file__).resolve().parent / "synth"

def setup():
    if (SYN / "work" / "units.jsonl").exists():
        return SYN
    for d in ("data", "work", "results"):
        (SYN / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "data" / "FJA-X.csv", SYN / "data" / "FJA-X.csv")
    for p in (ROOT / "work").glob("*.jsonl"):
        if not p.name.startswith(("s1_", "s2_", "s3k_", "s4r_")) and p.name != "ledger.jsonl":
            shutil.copy(p, SYN / "work" / p.name)
    for p in (ROOT / "results").glob("*.json"):
        shutil.copy(p, SYN / "results" / p.name)
    # the synthetic Stage 1 test uses two fake answering models, m1 and m2: give them the original answers of one real model
    import json
    recs = [json.loads(l) for l in open(ROOT / "work" / "respond.jsonl")]
    real = sorted({r["model"] for r in recs})[0]
    with open(SYN / "work" / "respond.jsonl", "a") as fh:
        for r in recs:
            if r["model"] == real and r.get("cell") == "000":
                for fake in ("m1", "m2"):
                    fh.write(json.dumps({**r, "k": f"{r['k']}-{fake}", "model": fake}) + "\n")
    return SYN

if __name__ == "__main__":
    print("synthetic root:", setup())
