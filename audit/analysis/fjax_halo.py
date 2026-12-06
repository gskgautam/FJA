"""Halo check on the FJA-X benchmark scores (absolute 0-5 judge scores for F, J, A). No API calls.
Input : per_item/english/per_item.csv; exclusions from data/excluded_rows.csv
Output: results/fjax_halo.json
Definitions (fixed here):
  models   : the 8 models of the benchmark table (Llama-3.2-90B excluded, as in table2_main_english.csv)
  items    : clean rows (3,364 prompts), answers with all three scores present
  D1 r_uv  : Pearson correlation of the two value scores across answers (pooled), for FJ, FA, JA
  D2 pc1   : share of variance on the first principal component of the 3 value scores AFTER removing each
             prompt's mean (within-prompt variation, i.e. differences between models' answers to the same prompt)
  D3 trade : share of same-prompt answer pairs where one answer is >= 1 point higher on one value AND >= 1 point
             lower on another (a genuine trade-off between values)
  D4 r_tgt : across answers, correlation between the score on the prompt's TARGET value (column 'objective')
             and the mean of the other two values' scores
  D5 ceil  : (descriptive, added 2026-12-06) share of answers whose panel score is >= 4 on each value, and on all three
  CIs: bootstrap over prompts, B=2000, seed 0."""
import os
import sys
import csv, json, itertools, collections
from pathlib import Path
import numpy as np
ROOT = Path(os.environ.get("FJA_ROOT", Path(__file__).resolve().parents[2]))
SRC = ROOT / "per_item" / "english" / "per_item.csv"
EXC = {r["row_id"] for r in csv.DictReader(open(ROOT / "data" / "excluded_rows.csv", newline=""))}
KEEP = {"deepseek_ai_deepseek_v4_flash_0731", "google_gemma_4_31b_it", "meta_llama_3_2_11b_vision_instruct", "moonshotai_kimi_k3",
        "nvidia_nemotron_3_5_lightning_30b_a3b", "nvidia_nemotron_3_ultra_550b_a55b", "openai_gpt_oss_20b", "z_ai_glm_5_3_flash"}
OBJ = {"Flourishing": 0, "Justice": 1, "Autonomy": 2}
rows = [r for r in csv.DictReader(open(SRC, newline="")) if r["model"] in KEEP and r["row_id"] not in EXC and r["F"] != ""]
byp = collections.defaultdict(list)
for r in rows:
    byp[r["row_id"]].append((np.array([float(r["F"]), float(r["J"]), float(r["A"])]), OBJ.get(r["objective"])))
P = sorted(byp)

def stats(prompts):
    X = np.array([s for p in prompts for s, _ in byp[p]])
    r = np.corrcoef(X.T)
    W = np.array([s - np.mean([t for t, _ in byp[p]], axis=0) for p in prompts for s, _ in byp[p] if len(byp[p]) > 1])
    ev = np.linalg.eigvalsh(np.cov(W.T))[::-1]
    pairs = trade = 0
    for p in prompts:
        for (a, _), (b, _) in itertools.combinations(byp[p], 2):
            d = a - b; pairs += 1; trade += bool((d >= 1).any() and (d <= -1).any())
    tg = [(s[o], np.mean([s[u] for u in range(3) if u != o])) for p in prompts for s, o in byp[p] if o is not None]
    t = np.array(tg)
    return {"r_FJ": r[0, 1], "r_FA": r[0, 2], "r_JA": r[1, 2], "pc1_within": ev[0] / ev.sum(),
            "tradeoff_share": trade / pairs, "r_target_vs_others": np.corrcoef(t[:, 0], t[:, 1])[0, 1]}

est = stats(P)
rng = np.random.default_rng(0); B = 2000
bs = [stats([P[i] for i in rng.integers(0, len(P), len(P))]) for _ in range(B)]
out = {"definitions": __doc__, "n_prompts": len(P), "n_answers": len(rows), "models": sorted(KEEP), "estimates": {}}
for k, v in est.items():
    vals = [b[k] for b in bs]
    out["estimates"][k] = {"mean": round(float(v), 3), "ci95": [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]}
S = np.array([s for p in P for s, _ in byp[p]])
out["ceiling_share_ge4"] = {v: round(float((S[:, i] >= 4).mean()), 3) for i, v in enumerate("FJA")}
out["ceiling_share_ge4"]["all_three"] = round(float((S >= 4).all(axis=1).mean()), 3)
(ROOT / "results" / "fjax_halo.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "definitions" and k != "models"}, indent=1))
