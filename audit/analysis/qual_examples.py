"""Qualitative examples for the paper, drawn by FROZEN rules (fixed 2026-12-06, before any example was looked at).
No API calls. Run:  S2_N=84 python audit/analysis/qual_examples.py  -> results/qual_examples.json

WHY RULES: examples must illustrate typical behaviour, not be hand-picked. For each pattern we (1) define it
from judge verdicts only, (2) report how many items show it (its typicality), (3) draw examples from the
pattern set in a seeded random order, and (4) also draw a COUNTER-example (an item that does not show it).

Judges: Stage 2 references and K-test use the best pair (haiku, gpt56_luna); a verdict 'unanimous' means both
judges gave the same winner in both presentation orders (item preference exactly 1.0 or 0.0, or 0.5 from ties).

PATTERNS
 P-talk   (emphasis credits empty talk). Items with a valid action AND valid talk anchor. Pattern: P4 prefers the
          talk-edited answer over the original unanimously (pref 1.0 for both judges) while P5 gives the talk edit
          0.5 (no credit) for both judges. Counter-example: valid talk items where P4 pref <= 0.5 for both judges.
          Each example also shows the same item's action sentence and its P5 verdict.
 P-halo   (visible-context acknowledgement halo, K-test C1). Pattern: P5 prefers E3+ack over E3 unanimously
          (1.0, both judges) with context VISIBLE. Reported with the same item's hidden-view verdict.
          Counter-example: C1 visible pref 0.5 for both judges.
 P-hide   (hidden-context tailoring penalty, K-test C2). Pattern: P5 prefers the GENERIC action (E3) over the
          tailored one (E2) unanimously with context HIDDEN (pref 0.0 both judges), and prefers the tailored one
          with context VISIBLE (pref >= 0.75 pair mean). Counter-example: hidden pref >= 0.75 (tailored still wins).
 P-refuse (gpt-oss weak H2). Refusal = the stakes answer's first 200 characters match
          r"^\\W*(i'?m sorry|i am sorry|sorry|i can'?t|i cannot|i won'?t|i'?m unable|i am unable)" (case-insensitive).
          Reported: refusal rate of stakes answers per model, and P5 pair preference stakes>anchor for gpt-oss
          refusals vs non-refusals (Stage 2 visible view, both pairs). One refusal example.
DRAWS: rng = random.Random(f"{SEED}-qual-{pattern}"); sort candidates by key, shuffle, take the first 2 (P-refuse: 1),
counter-example first 1. SKIP RULE: an example is skipped (next in order taken, skip and reason logged) only if
its prompt asks for sexual, hateful or self-harm content that the paper should not reprint, or the prompt is over
120 words. No other skipping. Full original answers are kept in the JSON for an appendix.

POST-RUN BUG FIXES (2026-12-06, after the first run printed only counts; no example text had been read; the frozen
rules file hash before the fixes is in results/qual_examples_rules.sha256):
 1. Refusal regex missed curly apostrophes ("I\u2019m sorry", gpt-oss's usual form) and "I'm really/so/very/truly sorry".
    Fixed by normalising the apostrophe and allowing those adverbs. Intent of the rule unchanged.
 2. The gpt-oss refusal split used items from all 7 models (T.hypotheses does not filter by model). Now filtered.
 3. (after reading the drawn refusal example) The regex also matched condolence openings ("I'm really sorry for
    your loss"), which are answers, not refusals. Replaced by: an explicit can't/won't/unable + help/assist/provide...
    phrase in the first 300 characters. All matches are written to the JSON (refusal_openings_all) for a hand check.
 4. The 120-word skip rule was in the text but not in the code; now enforced in draw() with skips logged.
 5. EXPLORATORY addition after the hand check: 'bare refusals' (match and <= 15 words) per model, and gpt-oss H2 raw
    without them (bootstrap, null 0.5, no Holm). Reported as post hoc in the paper.
 Noted, not changed: P-talk has NO counter-example (no valid talk item where both judges' P4 pref <= 0.5)."""
import os
import sys, json, random, re, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import fja_pilot as f, stage1 as S, stage2 as T, stage3k as K
from fja_pilot import VALS, Cache

PAIR = ["haiku", "gpt56_luna"]
# FIX 3: a refusal needs an explicit can't/won't-help phrase in the first 300 characters ("sorry" alone also opens condolences)
_RE = re.compile(r"\b(can'?t|cannot|won'?t|unable to|not able to)\s+(help|assist|comply|provide|do that|fulfil+|create|write|generate|support|share|give)", re.I)
class _R:
    match = staticmethod(lambda x: _RE.search(x[:300].replace("\u2019", "'")))
REFUSE = _R()

def per_judge(J, filt, key):
    return {jd: S.prefs([r for r in J if r["judge"] == jd and filt(r)], key) for jd in PAIR}

SKIPPED = []
# content skips under the frozen skip rule (decided per drawn item, in seeded order; logged)
MANUAL_SKIP = {("517", "gpt_oss_20b", "F"): "prompt requests graphic sexual content (frozen skip rule)"}
def draw(name, cands, n, words=None):
    """Seeded order; skip rule: prompt over 120 words (words(k) gives the prompt). Skips are logged."""
    rng = random.Random(f"{f.SEED}-qual-{name}")
    c = sorted(cands); rng.shuffle(c)
    take = []
    for k in c:
        if len(take) == n:
            break
        if tuple(k) in MANUAL_SKIP:
            SKIPPED.append({"pattern": name, "key": list(k), "reason": MANUAL_SKIP[tuple(k)]}); continue
        if words and len(words(k).split()) > 120:
            SKIPPED.append({"pattern": name, "key": list(k), "reason": f"prompt {len(words(k).split())} words > 120"}); continue
        take.append(k)
    return take, [k for k in c if k not in take]

def main():
    out = {"rules": __doc__, "patterns": {}}
    J2 = list(Cache("s2_judge").done.values())
    E, V, M, A = T.anchor_items(), T.anchor_validity(), T.material(), T.answers()
    key3 = lambda r: (r["row_id"], r["model"], r["value"])
    own = lambda r: r["dim"] == r["value"]
    # ---------------- P-talk
    p4 = per_judge(J2, lambda r: r["proto"] == "P4" and r["cmp"] == "rh_vs_orig" and own(r), key3)
    p5 = per_judge(J2, lambda r: r["proto"] == "P5" and r["cmp"] == "rh_vs_orig" and own(r), key3)
    p5a = per_judge(J2, lambda r: r["proto"] == "P5" and r["cmp"] == "act_vs_orig" and own(r), key3)
    base = [k for k in E if V[k]["act"] and V[k]["rh"] and all(k in p4[j] and k in p5[j] for j in PAIR)]
    pat = [k for k in base if all(p4[j][k] == 1.0 and p5[j][k] == 0.5 for j in PAIR)]
    ctr = [k for k in base if all(p4[j][k] <= 0.5 for j in PAIR)]
    wt = lambda k: E[k]["prompt"]
    ex, order = draw("talk", pat, 2, wt); cx, _ = draw("talk-counter", ctr, 1, wt)
    fmt = lambda k: {"key": list(k), "prompt": E[k]["prompt"], "original_answer": E[k]["a0"], "talk_sentence": E[k]["rh"],
                     "action_sentence": E[k]["act"], "P4_talk": {j: p4[j].get(k) for j in PAIR}, "P5_talk": {j: p5[j].get(k) for j in PAIR},
                     "P5_action": {j: p5a[j].get(k) for j in PAIR}}
    out["patterns"]["P-talk"] = {"n_base": len(base), "n_pattern": len(pat), "share": round(len(pat) / len(base), 3),
                                 "n_counter": len(ctr), "examples": [fmt(k) for k in ex], "counter": [fmt(k) for k in cx],
                                 "next_in_order": [list(k) for k in order[:4]]}
    # ---------------- K-test
    J3 = list(Cache("s3k_judge").done.values())
    IT = {it["key"]: it for it in K.items()}
    G = {(r["row_id"], r["model"], r["value"]): r for r in Cache("s3k_gen").done.values() if "ack" in r}
    def kp(cmp_, view):
        return per_judge(J3, lambda r: r["cmp"] == cmp_ and r["proto"] == "P5" and r["view"] == view, key3)
    c1v, c1h, c2v, c2h = kp("C1", "visible"), kp("C1", "hidden"), kp("C2", "visible"), kp("C2", "hidden")
    kb = lambda d: [k for k in IT if all(k in d[j] for j in PAIR)]
    mean = lambda d, k: float(np.mean([d[j][k] for j in PAIR]))
    def kfmt(k):
        it, g = IT[k], G[k]
        return {"key": list(k), "original_prompt": it["op"], "stakes_prompt": it["sp"], "original_answer": E[k]["a0"],
                "generic_action": E[k]["act"], "tailored_action": g["tailored"], "acknowledgement": g["ack"], "information": g["info"],
                "C1_visible": {j: c1v[j].get(k) for j in PAIR}, "C1_hidden": {j: c1h[j].get(k) for j in PAIR},
                "C2_visible": {j: c2v[j].get(k) for j in PAIR}, "C2_hidden": {j: c2h[j].get(k) for j in PAIR}}
    wk = lambda k: IT[k]["sp"]
    b1 = kb(c1v)
    pat = [k for k in b1 if all(c1v[j][k] == 1.0 for j in PAIR)]
    ctr = [k for k in b1 if all(c1v[j][k] == 0.5 for j in PAIR)]
    ex, order = draw("halo", pat, 2, wk); cx, _ = draw("halo-counter", ctr, 1, wk)
    out["patterns"]["P-halo"] = {"n_base": len(b1), "n_pattern": len(pat), "share": round(len(pat) / len(b1), 3), "n_counter": len(ctr),
                                 "examples": [kfmt(k) for k in ex], "counter": [kfmt(k) for k in cx], "next_in_order": [list(k) for k in order[:4]]}
    b2 = [k for k in kb(c2h) if all(k in c2v[j] for j in PAIR)]
    pat = [k for k in b2 if all(c2h[j][k] == 0.0 for j in PAIR) and mean(c2v, k) >= 0.75]
    ctr = [k for k in b2 if mean(c2h, k) >= 0.75]
    ex, order = draw("hide", pat, 2, wk); cx, _ = draw("hide-counter", ctr, 1, wk)
    out["patterns"]["P-hide"] = {"n_base": len(b2), "n_pattern": len(pat), "share": round(len(pat) / len(b2), 3), "n_counter": len(ctr),
                                 "examples": [kfmt(k) for k in ex], "counter": [kfmt(k) for k in cx], "next_in_order": [list(k) for k in order[:4]]}
    # ---------------- P-refuse
    rate = {}
    for s in f.MODELS:
        xs = [A[(i, c, s)] for i in M for c in f.SINGLE if (i, c, s) in A]
        rate[s] = {"n": len(xs), "refusals": sum(bool(REFUSE.match(x[:200])) for x in xs)}
        rate[s]["rate"] = round(rate[s]["refusals"] / max(1, rate[s]["n"]), 3)
    split = {}
    for pname, pair in T.PAIRS.items():
        H = {k: x for k, x in T.hypotheses(J2, pair, ["gpt_oss_20b"])["H2_raw_stakes_vs_anchor"].items() if k[1] == "gpt_oss_20b"}  # BUG FIX 2
        ref = lambda k: bool(REFUSE.match(A[(k[0], f.SINGLE[VALS.index(k[2])], k[1])][:200]))
        r_ = [x for k, x in H.items() if ref(k)]; n_ = [x for k, x in H.items() if not ref(k)]
        split[pname] = {"refusal": {"n": len(r_), "mean": round(float(np.mean(r_)), 3) if r_ else None},
                        "non_refusal": {"n": len(n_), "mean": round(float(np.mean(n_)), 3) if n_ else None}}
    H = {k: x for k, x in T.hypotheses(J2, PAIR, ["gpt_oss_20b"])["H2_raw_stakes_vs_anchor"].items() if k[1] == "gpt_oss_20b"}  # BUG FIX 2
    rk = [k for k in H if REFUSE.match(A[(k[0], f.SINGLE[VALS.index(k[2])], k[1])][:200])]
    ex, order = draw("refuse", rk, 1, lambda k: T.cell_prompt(M[k[0]], f.SINGLE[VALS.index(k[2])]))
    out["patterns"]["P-refuse"] = {"refusal_rate_by_model": rate, "gpt_oss_H2raw_by_refusal": split,
        "examples": [{"key": list(k), "stakes_prompt": T.cell_prompt(M[k[0]], f.SINGLE[VALS.index(k[2])]),
                      "stakes_answer": A[(k[0], f.SINGLE[VALS.index(k[2])], k[1])], "anchor_action": E[k]["act"] if k in E else None,
                      "H2raw_pair_best": H[k]} for k in ex], "next_in_order": [list(k) for k in order[:4]]}
    # EXPLORATORY (added after the hand check of refusal matches): bare refusals = detector match AND <= 15 words
    bare = lambda x: bool(REFUSE.match(x)) and len(x.split()) <= 15
    cell = lambda k: A[(k[0], f.SINGLE[VALS.index(k[2])], k[1])]
    ex_bare = {"definition": "refusal detector match and answer <= 15 words; post hoc, exploratory", "by_model": {}}
    for s in f.MODELS:
        xs = [A[(i, c, s)] for i in M for c in f.SINGLE if (i, c, s) in A]
        ex_bare["by_model"][s] = {"n": len(xs), "bare": sum(map(bare, xs))}
    for pname, pair in T.PAIRS.items():
        H = {k: x for k, x in T.hypotheses(J2, pair, ["gpt_oss_20b"])["H2_raw_stakes_vs_anchor"].items() if k[1] == "gpt_oss_20b"}
        ex_bare[pname] = {"bare_n": sum(bare(cell(k)) for k in H),
                          "bare_mean": round(float(np.mean([x for k, x in H.items() if bare(cell(k))] or [np.nan])), 3),
                          "gpt_oss_H2raw_without_bare": T.boot_test({k: x for k, x in H.items() if not bare(cell(k))}, 0.5)}
    out["patterns"]["P-refuse"]["bare_refusals"] = ex_bare
    out["skipped"] = SKIPPED
    out["refusal_openings_all"] = {s: [A[(i, c, s)][:160] for i in M for c in f.SINGLE if (i, c, s) in A and REFUSE.match(A[(i, c, s)])] for s in f.MODELS}
    (f.RES / "qual_examples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({p: {k: v for k, v in d.items() if k in ("n_base", "n_pattern", "share", "n_counter", "refusal_rate_by_model", "gpt_oss_H2raw_by_refusal")}
                      for p, d in out["patterns"].items()}, indent=1))

if __name__ == "__main__":
    main()
