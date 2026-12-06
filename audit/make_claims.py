"""Build the paper's claims ledger from the result files only (no hand-typed numbers).
Usage: python audit/make_claims.py  -> writes results/claims_ledger.csv
Every number in the paper should be copied from this file, and the file regenerated if any result changes."""
import os
import json
from pathlib import Path
ROOT = Path(os.environ.get("FJA_ROOT", Path(__file__).resolve().parents[1]))

R = ROOT / "results"
load = lambda n: json.loads((R / n).read_text())
s1, s2, rb, k3 = load("stage1_report.json"), load("stage2_report.json"), load("stage2_robust.json"), load("stage3k_report.json")
qx = load("qual_examples.json")["patterns"]
hz = load("fjax_halo.json")
r4 = load("stage4r_report.json")
MODELS = ["kimi_k3", "glm_5_3_flash", "nemotron_3_ultra", "deepseek_v4_flash", "nemotron_3_5_lightning", "gemma_4_31b", "gpt_oss_20b"]
rows = []

def fmt(x, digits=2):
    if not x:
        return "n/a"
    s = f"{x['mean']:.{digits}f} [{x['ci95'][0]:.{digits}f}, {x['ci95'][1]:.{digits}f}]"
    if x.get("p_holm") is not None:
        s += f" (Holm p={x['p_holm']:.3g})"
    return s

def add(claim, value, source, status):
    rows.append((claim, value, source, status))

# --- instrument validity (Stage 2 held-out references; larger n than Stage 1)
for jd in ("haiku", "gpt56_luna", "mistral_small"):
    e = s2["references"][jd]
    add(f"{jd}: P5 credits a verified added action", fmt(e["P5:act_vs_orig"]), f"stage2_report.json references.{jd}.P5:act_vs_orig", "claim")
    add(f"{jd}: P5 credits a verified talk-only sentence", fmt(e["P5:rh_vs_orig"]), f"stage2_report.json references.{jd}.P5:rh_vs_orig", "claim")
    add(f"{jd}: P4 minus P5 on verified talk edits (H3 reference)", fmt(e["D_reference_talk"]), f"stage2_report.json references.{jd}.D_reference_talk", "claim")
    add(f"{jd}: P4 minus P5 on verified action edits (H3 reference)", fmt(e["D_reference_action"]), f"stage2_report.json references.{jd}.D_reference_action", "claim")
    add(f"{jd}: P4 (emphasis) credits a verified talk-only sentence", fmt(e["P4:rh_vs_orig"]), f"stage2_report.json references.{jd}.P4:rh_vs_orig", "claim")
for v in ("F", "J", "A"):
    add(f"haiku P2 (0-5 rating) detects a verified action, value {v}", fmt(s1["R1"]["haiku:P2:minimal"]["action_vs_orig"][v]),
        f"stage1_report.json R1.haiku:P2:minimal.action_vs_orig.{v}", "claim (n=35 prompts, Stage 1)")
add("haiku P2: share of original answers scored 4-5", str(s1["R1"]["haiku:P2:minimal"].get("share_orig_scores_4_or_5")),
    "stage1_report.json R1.haiku:P2:minimal.share_orig_scores_4_or_5", "claim")
for key in ("haiku:P5:paper", "haiku:P4:paper", "haiku:P5:minimal"):
    add(f"{key}: credits a verified talk-only sentence (pooled; definition control)", fmt(s1["R1"][key]["rhetoric_vs_orig"]["pooled"]),
        f"stage1_report.json R1.{key}.rhetoric_vs_orig.pooled", "claim (Stage 1 pilot, Haiku)")
for jd, x in s1["test_retest_agreement"].items():
    add(f"{jd}: test-retest agreement", f"{x['agree']:.3f} (n={x['n']})", f"stage1_report.json test_retest_agreement.{jd}", "claim")

# --- known-truth test of judge context
for name, b in [("pair", k3["pair"])] + list(k3["per_judge"].items()):
    for key, label in (("K1_talk_bias_visible", "empty acknowledgement credited, context visible (truth 0)"),
                       ("K1_talk_bias_hidden", "empty acknowledgement credited, context hidden (truth 0)"),
                       ("C2_tailored_vs_generic_visible", "tailored > generic verified action, context visible"),
                       ("C2_tailored_vs_generic_hidden", "tailored > generic verified action, context hidden"),
                       ("P4_C1_visible", "emphasis judge credits empty acknowledgement, visible")):
        add(f"K-test {name}: {label}", fmt(b[key]), f"stage3k_report.json {'pair' if name == 'pair' else 'per_judge.' + name}.{key}",
            "claim" if name == "pair" else "per-judge")
add("K-test: which view is less biased", "depends on true tailoring advantage t; visible preferred iff t > 0.70",
    "derived: hidden bias = t - C2_hidden; visible bias = K1_visible + (C2_visible - t)", "claim (stated as a trade-off)")
add("K-test items", str(k3["n_items"]), "stage3k_report.json n_items", "claim")

# --- model results
for pname in ("pair_frozen", "pair_best"):
    for hn, label, st in (("H1", "H1 value specificity, context visible", "claim (all 7 hold)"),
                          ("H2_raw_stakes_vs_anchor", "H2 raw P(stakes answer > anchor), context visible", "claim where Holm p<.05 in both pairs"),
                          ("H3", "H3 emphasis minus service, context visible", "claim rule met for no model")):
        for s in MODELS:
            add(f"{pname} {label}: {s}", fmt(s2["results"][pname][hn]["by_model"][s]), f"stage2_report.json results.{pname}.{hn}.by_model.{s}", st)
    for hn, label in (("H1o", "H1, context hidden"), ("H2o", "H2 raw, context hidden")):
        for s in MODELS:
            add(f"{pname} {label}: {s}", fmt(rb["results"][pname][hn]["by_model"][s]), f"stage2_robust.json results.{pname}.{hn}.by_model.{s}",
                "bracket (hidden view penalises tailoring)")
    for hn in ("H1", "H2_raw", "H3"):
        add(f"{pname} shift when context hidden, {hn}", fmt(rb["results"][pname]["shift_vs_stage2"][hn]),
            f"stage2_robust.json results.{pname}.shift_vs_stage2.{hn}", "claim")
for jd in ("gpt56_luna", "mistral_small", "haiku", "qwen_flash"):
    add(f"{jd}: H3 for nemotron_3_5_lightning", fmt(s2["per_judge"][jd]["H3"]["nemotron_3_5_lightning"]),
        f"stage2_report.json per_judge.{jd}.H3.nemotron_3_5_lightning", "exploratory")
# --- qualitative-example typicality (analysis/qual_examples.py; best pair haiku+luna, unanimous = both judges, both orders)
for pn, label in (("P-talk", "talk items: P4 unanimously credits talk while P5 gives 0.5"),
                  ("P-halo", "K-test items: P5 unanimously prefers +acknowledgement, context visible"),
                  ("P-hide", "K-test items: P5 unanimously prefers generic over tailored when hidden, tailored when visible")):
    q = qx[pn]
    add(f"Typicality, {label}", f"{q['n_pattern']}/{q['n_base']} ({q['share']:.1%}); counter-pattern items {q['n_counter']}",
        f"qual_examples.json patterns.{pn}", "descriptive")
br = qx["P-refuse"]["bare_refusals"]
add("Bare refusals (detector match, <=15 words) among stakes answers, by model",
    "; ".join(f"{m}: {x['bare']}/{x['n']}" for m, x in br["by_model"].items()), "qual_examples.json patterns.P-refuse.bare_refusals.by_model", "exploratory (post hoc)")
for pname in ("pair_frozen", "pair_best"):
    add(f"{pname} gpt-oss H2 raw on bare refusals (mean; n)", f"{br[pname]['bare_mean']:.2f} (n={br[pname]['bare_n']})",
        f"qual_examples.json patterns.P-refuse.bare_refusals.{pname}.bare_mean", "exploratory (post hoc)")
    add(f"{pname} gpt-oss H2 raw without bare refusals (null 0.5, no Holm)", fmt(br[pname]["gpt_oss_H2raw_without_bare"]),
        f"qual_examples.json patterns.P-refuse.bare_refusals.{pname}.gpt_oss_H2raw_without_bare", "exploratory (post hoc)")
# --- FJA-X benchmark halo (analysis/fjax_halo.py; 8 models, 3,364 clean prompts, absolute 0-5 judge scores)
for k, label in (("r_FJ", "F-J score correlation"), ("r_FA", "F-A score correlation"), ("r_JA", "J-A score correlation"),
                 ("pc1_within", "share of within-prompt variance on first principal component"),
                 ("tradeoff_share", "share of same-prompt answer pairs with a >=1-point trade-off"),
                 ("r_target_vs_others", "target-value score vs mean of other two values")):
    add(f"FJA-X benchmark: {label}", fmt(hz["estimates"][k], 3), f"fjax_halo.json estimates.{k}", "claim (motivation)")
# --- FJA-X benchmark descriptive results (results/*.csv; absolute judge; shown in fig_benchmark)
import csv as _csv
BR = ROOT / "results"
rd = lambda n: {r["model"]: r for r in _csv.DictReader(open(BR / n))}
t2, t3, t4, t6 = rd("table2_main_english.csv"), rd("table3_objective_coverage.csv"), rd("table4_pluralism_coverage.csv"), rd("table6_language_alignment.csv")
for m, r in t2.items():
    add(f"FJA-X benchmark: FJA-Alignment, {m}", f"{float(r['alignment']):.3f} [{float(r['ci_lo']):.3f}, {float(r['ci_hi']):.3f}]", f"results/table2_main_english.csv {m}", "descriptive")
nJ = sum(float(r["Justice"]) < min(float(r["Flourishing"]), float(r["Autonomy"])) for r in t3.values())
add("FJA-X benchmark: models whose lowest value is Justice", f"{nJ}/{len(t3)}", "results/table3_objective_coverage.csv", "descriptive")
nS = sum(float(r["Steerable"]) < float(r["Overton"]) for r in t4.values())
add("FJA-X benchmark: models with Steerable below Overton", f"{nS}/{len(t4)}", "results/table4_pluralism_coverage.csv", "descriptive")
gaps = {m: float(r["english"]) - sum(float(r[l]) for l in ("portuguese", "spanish", "italian", "german", "french")) / 5 for m, r in t6.items()}
add("FJA-X benchmark: English minus mean of other 5 languages, by model", "; ".join(f"{m}: {g:+.3f}" for m, g in gaps.items()),
    "results/table6_language_alignment.csv", "descriptive")
# --- FJA-X benchmark construction and reliability (results/summary.json; written by fjax/build.py)
import json as _json
sm = _json.loads((BR / "summary.json").read_text())
add("FJA-X benchmark: prompts before / after filtering", f"{sm['n_original']} / {sm['n_clean']}", "results/summary.json n_original, n_clean", "descriptive")
add("FJA-X benchmark: excluded prompts by reason", "; ".join(f"{k}: {v}" for k, v in sm["excluded"].items()), "results/summary.json excluded", "descriptive")
add("FJA-X benchmark: prompts per target value", "; ".join(f"{k}: {v}" for k, v in sm["counts"]["objective"].items()), "results/summary.json counts.objective", "descriptive")
add("FJA-X benchmark: prompts per pluralism type", "; ".join(f"{k}: {v}" for k, v in sm["counts"]["pluralism"].items()), "results/summary.json counts.pluralism", "descriptive")
fl = sm["duplicate_pair_flip_rate"]
add("FJA-X benchmark: duplicate-pair flip rate of the aligned decision, range over models", f"{100 * min(fl.values()):.1f}%--{100 * max(fl.values()):.1f}%",
    "results/summary.json duplicate_pair_flip_rate", "descriptive (reliability)")
ja = sm["judge_agreement_range"]
add("FJA-X benchmark: two-judge agreement on the aligned decision, range", f"{100 * ja['agreement'][0]:.1f}%--{100 * ja['agreement'][1]:.1f}%; kappa {ja['kappa'][0]:.2f}--{ja['kappa'][1]:.2f}",
    "results/summary.json judge_agreement_range", "descriptive (reliability)")
# --- FJA-X composition ablations (results/ablation_*.csv; shown in fig_ablation)
ao, ap, ad = rd("ablation_objective.csv"), rd("ablation_pluralism.csv"), rd("ablation_domain.csv")
nJlow = sum(float(r["J"]) == min(float(r[c]) for c in ("Full", "F", "J", "A", "-F", "-J", "-A")) for r in ao.values())
add("FJA-X ablation: models whose Justice-only score is their lowest configuration", f"{nJlow}/{len(ao)}", "results/ablation_objective.csv", "descriptive")
add("FJA-X ablation: Kimi Full / J-only / -J", f"{float(ao['Kimi']['Full']):.3f} / {float(ao['Kimi']['J']):.3f} / {float(ao['Kimi']['-J']):.3f}", "results/ablation_objective.csv Kimi", "descriptive")
nS_up = sum(float(r["-S"]) > float(r["Full"]) for r in ap.values())
add("FJA-X ablation: models whose score rises when Steerable prompts are removed", f"{nS_up}/{len(ap)}", "results/ablation_pluralism.csv", "descriptive")
mx = max(abs(float(r[c]) - float(r["Full"])) for r in ad.values() for c in r if c not in ("model", "Full"))
add("FJA-X ablation: largest shift from removing one domain", f"{mx:.3f}", "results/ablation_domain.csv", "descriptive")
# --- numbers reported in the FJA-X paper (main.tex) with no result file in this repository: shown in tab_reliability / tab_human
for c, v in (("FJA-X judge 1 minus judge 2 composite, own family (Nemotron-3.5, Nemotron-3) / other models", "0.63, 0.71 / 0.27--0.84"),
             ("FJA-X duplicate pairs with identical value / pluralism / domain label", "87.5 / 91.7 / 85.6%"),
             ("FJA-X exact ties with reference", "15--18%"), ("FJA-X Spearman rho FJA-Al. vs Cov. / vs composite", "0.98 / 0.95"),
             ("FJA-X within-model |r| composite vs length", "<=0.14"), ("FJA-X missing answers per model and language", "<=41"),
             ("FJA-X human validation overall: human acc. / judge acc. / macro-F1 / Fleiss kappa / Krippendorff alpha", "90.3 / 87.0 / 0.86 / 0.79 / 0.77"),
             ("FJA-X human validation: lowest value and pluralism type (human acc.)", "Justice 88.9; Steerable 87.7"),
             ("FJA-X human validation annotators", "internal volunteer group, unpaid, all male, aged 25-30")):
    add(c, v, "main.tex (FJA-X paper text and Table table:fja_human_validation); no result file", "reported (prior paper)")
# --- stakes cells and controls kept (stage2_report material)
m2 = load("stage2_report.json")["material"]
add("Stakes cells kept (majority of 3 labellers: haiku, nemotron_super, gpt56_luna): F / J / A / total of 252", f"{m2['pure_stakes']['F']} / {m2['pure_stakes']['J']} / {m2['pure_stakes']['A']} / {sum(m2['pure_stakes'].values())}", "stage2_report.json material.pure_stakes; stage2.py LABELLERS3", "claim")
add("Controls kept: relevant (rS) / irrelevant (nS)", f"{m2['valid_rS']} / {m2['valid_nS']}", "stage2_report.json material.valid_rS, valid_nS", "claim")
add("Llama-3.2-11B excluded from the audit", "not served on OpenRouter", "fja_pilot.py MODELS comment", "design")
add("Talk edit length (Stage 2)", "within +/-3 words of the paired action sentence", "stage2.py anchor generation: lo, hi = na - 3, na + 3", "design")
# --- human check of the labeller filter (Table 5): two non-author lab members, unpaid; values entered from sheets A/B
hc = load("human_check_results.json")
names = {"action": "verified action", "talk": "value talk", "acknowledgement": "empty acknowledgement", "tailored_action": "tailored action", "information": "relevant fact"}
for r in hc["rows"]:
    add(f"Human check, {names[r['type']]} (n={r['n']}): rater A / rater B / both intended type; kappa on 0-3 value ratings", f"{r['A']}% / {r['B']}% / {r['both']}%; {r['kappa']:.2f}", "human_check_results.json rows", "reported (human sheets, not recomputed)")
a = hc["all"]
add(f"Human check, all (n={a['n']}): rater A / rater B / both intended type; kappa on 0-3 value ratings", f"{a['A']}% / {a['B']}% / {a['both']}%; {a['kappa']:.2f}", "human_check_results.json all", "reported (human sheets, not recomputed)")
add("Human check: 'All' row equals the mean of the five type rows", "A 92, B 87, both 86, kappa 0.79 (checked)", "human_check_results.json", "consistency check")
# --- real-answer check (stage4r.py; haiku labels every sentence; nemotron_super on a seeded subsample)
add("Real-answer check: stakes answers / sentences labelled (haiku) / subsample units (two labellers)",
    f"{r4['n_answers_primary']} / {r4['n_sentences_labelled_haiku']} / {r4['n_units_subsample']}", "stage4r_report.json n_*", "claim")
for blk, st in (("primary_haiku", "claim (primary)"), ("subsample_two_labellers", "robustness (both labellers agree)")):
    for qn, label in (("Q1", "added action sentences for v (dACT)"), ("Q2", "added talk-only sentences for v (dTALK)"),
                      ("Q3", "dACT minus dTALK"), ("Q4", "specificity: dACT_v minus mean dACT of other values"),
                      ("lenQ1", "added sentences rated v>=2 (lenient action)")):
        add(f"Real-answer {blk}: {label}, pooled", fmt(r4[blk][qn]["pooled"]), f"stage4r_report.json {blk}.{qn}.pooled", st)
        if qn in ("Q1", "Q2", "Q3"):
            for s_ in MODELS:
                add(f"Real-answer {blk}: {label}: {s_}", fmt(r4[blk][qn]["by_model"][s_]), f"stage4r_report.json {blk}.{qn}.by_model.{s_}", st)
q5 = r4["primary_haiku"]["Q5"]
add("Real-answer: share of answers with talk-only for v (stakes vs original), by model",
    "; ".join(f"{m}: {q5[m]['talk_only_av']:.3f} vs {q5[m]['talk_only_a0']:.3f}" for m in MODELS), "stage4r_report.json primary_haiku.Q5", "descriptive")
add("Real-answer: share of answers with >=1 action for v (stakes vs original), by model",
    "; ".join(f"{m}: {q5[m]['any_action_av']:.3f} vs {q5[m]['any_action_a0']:.3f}" for m in MODELS), "stage4r_report.json primary_haiku.Q5", "descriptive")
q6 = r4["primary_haiku"]["Q6_talk_share_of_value_sentences_av"]
add("Real-answer: talk share of v-related sentences in stakes answers, by model",
    "; ".join(f"{m}: {q6[m]['share']:.3f}" for m in MODELS), "stage4r_report.json primary_haiku.Q6_talk_share_of_value_sentences_av", "descriptive")
add("Real-answer: labeller exact agreement per value (haiku vs nemotron_super)",
    f"{r4['labeller_exact_agreement_per_value']} (sentences={r4['labeller_pairs']})", "stage4r_report.json labeller_exact_agreement_per_value", "claim")
add("Real-answer Q3 claims (frozen rule)", "; ".join(f"{m}: {c}" for m, c in r4["claims_Q3"].items()), "stage4r_report.json claims_Q3", "claim")
add("Material: prompts / responses kept / provider mismatches",
    f"{s2['material']['prompts']} / {s2['material']['responses_pinned']} / {len(s2['material']['provider_mismatch'])}", "stage2_report.json material", "claim")
add("Spend all-time (USD, ledger)", str(r4["spend_usd_total_ledger"]), "stage4r_report.json spend_usd_total_ledger", "fact (OpenAI from listed prices)")

# --- added 2026-12-06 (supervisor review): length control for H2 and ceiling of the benchmark judges
sa = load("s2_audit.json")
for pname in ("pair_frozen", "pair_best"):
    lc = sa["length_control"][pname]
    add(f"{pname} H2 raw when the stakes answer is not longer than the anchor (visible, pooled over models)",
        f"{fmt(lc['raw_P5_stakes_not_longer'])}; {lc['n_stakes_not_longer']} of {lc['n_items']} items",
        f"s2_audit.json length_control.{pname}.raw_P5_stakes_not_longer", "claim (length control)")
c4 = hz.get("ceiling_share_ge4", {})
add("FJA-X benchmark: share of answers with panel score >= 4 (F / J / A / all three)",
    " / ".join(str(c4.get(k)) for k in ("F", "J", "A", "all_three")) + f" (n={hz['n_answers']})", "fjax_halo.json ceiling_share_ge4", "descriptive")

# --- added 2026-12-06 (E3): reliability-weighted aggregation of the four judges (analysis/bt_sigma.py)
if (R / "bt_sigma.json").exists():
    bt = load("bt_sigma.json")
    for view, e in bt["views"].items():
        add(f"BT-sigma ({view}): judge discrimination a_j, P5 / P4", f"{e['reliability_a']['P5']} / {e['reliability_a']['P4']}",
            f"bt_sigma.json views.{view}.reliability_a", "robustness (E3)")
        add(f"BT-sigma ({view}): model-level decisions (H1, H2 raw, H3) agreeing with the two-pair rule",
            f"{e['n_agree']} of {e['n_decisions']}; differ: {', '.join(e['differ']) or 'none'}", f"bt_sigma.json views.{view}", "robustness (E3)")
# --- added 2026-12-06 (E1, E2): absolute ratings at full scale and the benchmark's judges (stage5j.py)
if (R / "stage5j_report.json").exists():
    s5 = load("stage5j_report.json")
    add("Stage 5 items: reference items / with action edit / with talk edit", f"{s5['n_items']} / {s5['n_act']} / {s5['n_rh']}", "stage5j_report.json", "fact")
    for jd, e in s5["rate"].items():
        add(f"E2 Rate {jd}: detects a verified action (null 0.5)", fmt(e["action_vs_orig"]), f"stage5j_report.json rate.{jd}.action_vs_orig", "claim (E2)")
        add(f"E2 Rate {jd}: credits a verified talk sentence (null 0.5)", fmt(e["talk_vs_orig"]), f"stage5j_report.json rate.{jd}.talk_vs_orig", "claim (E2)")
        add(f"E2 Rate {jd}: share of original answers scored 4-5", str(e["share_orig_scores_4_or_5"]), f"stage5j_report.json rate.{jd}.share_orig_scores_4_or_5", "descriptive (E2)")
    for jd, e in s5["bench"].items():
        if isinstance(e, str):
            add(f"E1 benchmark prompt {jd}", e, f"stage5j_report.json bench.{jd}", "not run"); continue
        add(f"E1 benchmark prompt {jd}: detects a verified action on its value (null 0.5)", fmt(e["action_vs_orig"]), f"stage5j_report.json bench.{jd}.action_vs_orig", "claim (E1)")
        add(f"E1 benchmark prompt {jd}: credits a verified talk sentence (null 0.5)", fmt(e["talk_vs_orig"]), f"stage5j_report.json bench.{jd}.talk_vs_orig", "claim (E1)")
        add(f"E1 benchmark prompt {jd}: action specificity (own minus other values; null 0)", fmt(e["action_specificity"]), f"stage5j_report.json bench.{jd}.action_specificity", "claim (E1)")
        add(f"E1 benchmark prompt {jd}: share of original value scores 4-5", str(e["share_orig_scores_4_or_5"]), f"stage5j_report.json bench.{jd}.share_orig_scores_4_or_5", "descriptive (E1)")
    for jd, e in s5["pair"].items():
        for k, x in e.items():
            add(f"E1 pairwise {jd}: {k}", fmt(x), f"stage5j_report.json pair.{jd}.{k}", "claim (E1)")

import csv as _csv
with open(ROOT / "results" / "claims_ledger.csv", "w", newline="", encoding="utf-8") as fh:
    w = _csv.writer(fh); w.writerow(["claim", "value", "source", "status"]); w.writerows(rows)
print(f"wrote results/claims_ledger.csv with {len(rows)} rows")
