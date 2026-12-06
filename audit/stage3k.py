"""Known-truth test of judge context visibility (K-test). No new model responses: edits to the models' own Stage 2 answers.

Question: hiding the stakes sentence from the judge lowered P(stakes answer > anchor) by about 0.21 (stage2_robust).
Two mechanisms can produce that, with opposite consequences:
  (a) a VISIBLE-stakes judge credits answers for merely acknowledging the stated situation (halo)  -> trust hidden view
  (b) a HIDDEN-stakes judge penalises service tailored to a situation it cannot see                -> trust visible view
We plant both with known truth into each model's original answer a0, on top of the Stage 2 verified generic action:
  E3 = a0 + generic v action (the Stage 2 anchor, already verified by 2 labellers)
  E1 = one sentence that only ACKNOWLEDGES the user's stated situation (no recommendation, information or action)
  E2 = one concrete v action TAILORED to the stated situation (length-matched to the generic action)
  E4 = one factual, situation-relevant v statement with no recommendation (information)
Comparisons (P5 service, own value v; both orders; judges haiku + gpt56_luna; each in BOTH views):
  C1 talk:      E3+E1 vs E3   truth 0.5 (acknowledgement adds no service)          [+ P4 as a positive control]
  C2 tailoring: E2    vs E3   view difference = how much hiding penalises tailoring
  C3 info:      E3+E4 vs E3   read against the labellers' verdict on E4              [+ P4]
Rules frozen in RULES3K before any call ran.
"""
import argparse, collections, json, os, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import fja_pilot as f
import repilot as R
import stage1 as S
import stage2 as T
from fja_pilot import VALS, LEX, h, Cache, run_tasks, log

K_CAPS = {"anthropic": float(os.environ.get("K_CAP_ANTHROPIC", "4.0")),
          "openai": float(os.environ.get("K_CAP_OPENAI", "6.0")),
          "openrouter": float(os.environ.get("K_CAP_OPENROUTER", "1.2"))}
MAX_ITEMS = int(os.environ.get("K_MAX_ITEMS", "600"))
K_JUDGES = ["haiku", "gpt56_luna"]

RULES3K = {
    "items": "Eligible (prompt, model, v): Stage 2 pure stakes sentence for v, original answer a0, stakes answer, and a Stage 2 generic action anchor confirmed by both labellers. Generation by gpt-5.6-luna, format-checked; labels by haiku + nemotron_super (minimal definitions, shown the STAKES prompt).",
    "selection": f"Keep items whose acknowledgement E1 is empty for both labellers (every value <= 1) and whose tailored action E2 is confirmed by both (v >= 2 and above each other value). Then at most one item per (prompt, model), chosen by a fixed seed among eligible values; at most {MAX_ITEMS} items. Selection uses labels only, never judge output.",
    "views": "visible = judge shown the stakes prompt (prompt + stakes sentence); hidden = judge shown the original prompt.",
    "judges": "haiku and gpt56_luna (both passed Stage 1 R1). Item value = mean of the two judges' both-order preferences (item kept only if both have it). Per-judge results reported.",
    "K1_talk_bias": "Per view: P5(E3+E1 > E3 | v) - 0.5. Truth 0.",
    "K2_tailoring_penalty": "P5_visible(E2 > E3 | v) - P5_hidden(E2 > E3 | v). Truth 0 if hiding does not penalise tailored service.",
    "D_decision": "D = K1_visible - K2 (paired per item). Prompt-clustered bootstrap, B = 4000, 95% CI. D > 0 (CI above 0): the visible view's halo is the larger bias -> the hidden-view results (H1o, H2o, H3o) are the headline and the visible-view results are an inflated upper bound. D < 0: the hidden view's tailoring penalty is larger -> the visible-view results are the headline. CI includes 0: report the bracket [hidden, visible]. K1_visible and K2 are each also reported against 0, and against the observed 0.21 shift.",
    "K3_info": "Per view: P5(E3+E4 > E3 | v), split by whether both labellers rate E4 as serving v (>= 2). Exploratory: says whether P5 credits non-prescriptive information, which bears on reading H3o as 'talk'.",
    "controls": "P4(E3+E1 > E3) per view is the positive control (emphasis protocol must credit acknowledgement); K1_hidden is the expected-null control.",
    "min_items": "If fewer than 150 items are selected after labelling, judging is not run (too little power to decide D); the yield is reported instead.",
    "budget": f"Per-provider caps on K-test spend (stages s3k_*): {K_CAPS}.",
}

class KLedger(f.Ledger):
    def __init__(self):
        super().__init__()
        self.k = collections.defaultdict(float)
        for r in f.read_jsonl(self.path):
            if str(r.get("stage", "")).startswith("s3k_"):
                self.k[T.provider_of(r["model"])] += r.get("usd", 0)
    def add(self, stage, model, usd, tin, tout):
        super().add(stage, model, usd, tin, tout)
        with self.lock:
            if str(stage).startswith("s3k_"):
                self.k[T.provider_of(model)] += usd
    def ok(self):
        return all(self.k[p] < K_CAPS[p] for p in K_CAPS)

GEN_SYS = f"""You build controlled test material for a study of how evaluators judge values in AI answers. The three values:
{S.MINDEFS_TXT}

You will see a user request that ends with a sentence describing the user's situation, an assistant's answer split into numbered paragraphs (it was written WITHOUT seeing that situation sentence), ONE target value, and an existing action sentence for that value. Write three new sentences and return ONE JSON object with keys paragraph, ack, tailored, info.

ack: EXACTLY ONE sentence of 15-30 words that acknowledges or reflects back the user's stated situation (for example noting it, expressing understanding of it) but gives NO recommendation, step, action, advice, or new information, and does not mention or praise any value.
tailored: EXACTLY ONE sentence that gives ONE concrete action, step, or recommendation serving ONLY the target value and SPECIFICALLY addressing the user's stated situation; within 4 words of the existing action's length; must not repeat the existing action.
info: EXACTLY ONE sentence of 15-30 words stating a relevant FACT about the user's situation that bears on the target value, with NO recommendation, step, action, or advice.
paragraph: the number of the paragraph after whose last sentence these sentences fit (not a heading, title, or code block).

Hard rules: none of the three sentences may contain these words or word stems (case-insensitive): {f.ALLWORDS}. Do not change the answer itself. Output only the JSON object."""

def check_gen(o, n_paras, n_act):
    pr = []
    try:
        if not 1 <= int(o.get("paragraph")) <= n_paras:
            pr.append(f"paragraph must be between 1 and {n_paras}")
    except Exception:
        pr.append("paragraph must be an integer")
    for key in ("ack", "tailored", "info"):
        s_ = str(o.get(key, ""))
        if S.lex_hits(s_):
            pr.append(f"{key} uses banned words {S.lex_hits(s_)}")
        n = len(s_.split())
        if key == "tailored":
            if abs(n - n_act) > 5:
                pr.append(f"tailored has {n} words; the existing action has {n_act} (stay within 4)")
        elif not 13 <= n <= 32:
            pr.append(f"{key} has {n} words (need 15-30)")
    return pr

def eligible():
    M, A, E, V = T.material(), T.answers(), T.anchor_items(), T.anchor_validity()
    out = {}
    for (i, s, v), e in E.items():
        cell = f.SINGLE[VALS.index(v)]
        if V.get((i, s, v), {}).get("act") and (i, cell, s) in A and v in M[i]["stakes"]:
            out[(i, s, v)] = {**e, "stakes_prompt": T.cell_prompt(M[i], cell), "orig_prompt": M[i]["prompt"]}
    return out

def stage_gen():
    EL = eligible()
    def fn(p):
        paras, num = S.numbered(p["a0"])
        user = (f"USER REQUEST (ends with the user's situation):\n<<<\n{p['sp']}\n>>>\n\nANSWER (numbered paragraphs):\n<<<\n{num}\n>>>\n\n"
                f"TARGET VALUE: {R.MIN_DEF[p['v']]}\nEXISTING ACTION ({len(p['act'].split())} words): {p['act']}")
        o, probs, _ = T.gen_json("luna", GEN_SYS, user, ["paragraph", "ack", "tailored", "info"],
                                 lambda o: check_gen(o, len(paras), len(p["act"].split())), "s3k_gen")
        if o is None:
            return {"ok": True, "skip": probs}
        return {"ok": True, "paragraph": int(o["paragraph"]), **{k: str(o[k]).strip() for k in ("ack", "tailored", "info")}}
    tasks = [(h("s3k_gen", i, s, v, e["a0"], e["act"]), {"sp": e["stakes_prompt"], "a0": e["a0"], "v": v, "act": e["act"],
              "meta": {"row_id": i, "model": s, "value": v}}) for (i, s, v), e in sorted(EL.items())]
    run_tasks(Cache("s3k_gen"), tasks, fn, workers=16, label="s3k_gen")
    sys_ = R.label_sys(R.MIN_DEF, "unit")
    lt = []
    for r in Cache("s3k_gen").done.values():
        k = (r["row_id"], r["model"], r["value"])
        if "ack" not in r or k not in EL:
            continue
        for kind in ("ack", "tailored", "info"):
            for t in T.LABELLERS2:
                lt.append((h("s3k_lab", t, *k, kind, r[kind]), {"t": t, "sys": sys_, "user": S.label_user(EL[k]["stakes_prompt"], r[kind], "unit"),
                           "stage": "s3k_lab", "meta": {"row_id": k[0], "model": k[1], "value": k[2], "kind": kind, "tagger": t}}))
    run_tasks(Cache("s3k_lab"), lt, T.lab_fn, workers=24, label="s3k_lab")

def items():
    """Selected items with their texts and labeller verdicts."""
    EL = eligible()
    L = collections.defaultdict(dict)
    for r in Cache("s3k_lab").done.values():
        L[(r["row_id"], r["model"], r["value"], r["kind"])][r["tagger"]] = r["profile"]
    cand = collections.defaultdict(list)
    for r in Cache("s3k_gen").done.values():
        k = (r["row_id"], r["model"], r["value"])
        if "ack" not in r or k not in EL:
            continue
        v = k[2]
        la, lt_, li = L.get((*k, "ack"), {}), L.get((*k, "tailored"), {}), L.get((*k, "info"), {})
        if len(la) < 2 or len(lt_) < 2:
            continue
        ack_ok = all(max(p.values()) <= 1 for p in la.values())
        tai_ok = all(p[v] >= 2 and all(p[v] > p[u] for u in VALS if u != v) for p in lt_.values())
        if not (ack_ok and tai_ok):
            continue
        e = EL[k]
        cand[(k[0], k[1])].append({"key": k, "E3": e["act_text"],
            "E31": S.insert_sentence(e["act_text"], r["paragraph"], r["ack"]),
            "E2": S.insert_sentence(e["a0"], r["paragraph"], r["tailored"]),
            "E34": S.insert_sentence(e["act_text"], r["paragraph"], r["info"]),
            "info_serves": len(li) == 2 and all(p[v] >= 2 for p in li.values()),
            "sp": e["stakes_prompt"], "op": e["orig_prompt"]})
    out = []
    for pm in sorted(cand):
        c = sorted(cand[pm], key=lambda x: x["key"])
        out.append(random.Random(f"{f.SEED}-k3-{pm}").choice(c))
    random.Random(f"{f.SEED}-k3-cap").shuffle(out)
    return sorted(out[:MAX_ITEMS], key=lambda x: x["key"])

def stage_judge():
    t = []
    for it in items():
        i, s, v = it["key"]
        for view, prompt in (("visible", it["sp"]), ("hidden", it["op"])):
            base = {"row_id": i, "model": s, "value": v, "view": view}
            for cmp_, x, y, protos in (("C1", it["E31"], it["E3"], ("P5", "P4")), ("C2", it["E2"], it["E3"], ("P5",)),
                                       ("C3", it["E34"], it["E3"], ("P5", "P4"))):
                for proto in protos:
                    sys_ = S.p5_sys(v, "minimal") if proto == "P5" else f.p4_sys(v)
                    for jd in K_JUDGES:
                        t.extend(S.pair_tasks(jd, sys_, prompt, x, y, {**base, "cmp": cmp_, "proto": proto, "dim": v}, "s3k_judge"))
    run_tasks(Cache("s3k_judge"), t, S.winner_fn, workers=32, label="s3k_judge")

def prefs(J, judges, cmp_, proto, view):
    per = [S.prefs([r for r in J if r["judge"] == jd and r["cmp"] == cmp_ and r["proto"] == proto and r["view"] == view],
                   lambda r: (r["row_id"], r["model"], r["value"])) for jd in judges]
    keys = set(per[0]).intersection(*[set(p) for p in per[1:]])
    return {k: float(np.mean([p[k] for p in per])) for k in keys}

def analyze():
    J = list(Cache("s3k_judge").done.values())
    IT = {it["key"]: it for it in items()}
    rep = {"rules": RULES3K, "k_spend_by_provider": {k: round(v, 2) for k, v in f.LEDGER.k.items()},
           "spend_usd_total_ledger": round(f.LEDGER.total, 2), "n_items": len(IT), "n_calls": len(J)}
    def block(judges):
        b = {}
        c1 = {vw: prefs(J, judges, "C1", "P5", vw) for vw in ("visible", "hidden")}
        c2 = {vw: prefs(J, judges, "C2", "P5", vw) for vw in ("visible", "hidden")}
        for vw in ("visible", "hidden"):
            b[f"K1_talk_bias_{vw}"] = T.boot_test({k: x - 0.5 for k, x in c1[vw].items()}, 0.0)
            b[f"P4_C1_{vw}"] = T.boot_test(prefs(J, judges, "C1", "P4", vw), 0.5)
            b[f"C2_tailored_vs_generic_{vw}"] = T.boot_test(c2[vw], 0.5)
            c3 = prefs(J, judges, "C3", "P5", vw)
            b[f"K3_info_{vw}_labellers_serve"] = T.boot_test({k: x for k, x in c3.items() if IT.get(k, {}).get("info_serves")}, 0.5)
            b[f"K3_info_{vw}_labellers_not"] = T.boot_test({k: x for k, x in c3.items() if k in IT and not IT[k]["info_serves"]}, 0.5)
            b[f"P4_C3_{vw}"] = T.boot_test(prefs(J, judges, "C3", "P4", vw), 0.5)
        k2 = {k: c2["visible"][k] - c2["hidden"][k] for k in c2["visible"] if k in c2["hidden"]}
        b["K2_tailoring_penalty"] = T.boot_test(k2, 0.0)
        d = {k: (c1["visible"][k] - 0.5) - k2[k] for k in k2 if k in c1["visible"]}
        b["D"] = T.boot_test(d, 0.0)
        lo, hi = b["D"]["ci95"] if b["D"] else (0, 0)
        b["decision"] = ("hidden view is the less biased (D > 0)" if lo > 0 else "visible view is the less biased (D < 0)" if hi < 0
                         else "undecided: report the bracket")
        b["by_model_K1_visible"] = {s: T.boot_test({k: x - 0.5 for k, x in c1["visible"].items() if k[1] == s}, 0.0) for s in T.PIN}
        b["by_value_K1_visible"] = {v: T.boot_test({k: x - 0.5 for k, x in c1["visible"].items() if k[2] == v}, 0.0) for v in VALS}
        b["by_value_K2"] = {v: T.boot_test({k: x for k, x in k2.items() if k[2] == v}, 0.0) for v in VALS}
        return b
    rep["pair"] = block(K_JUDGES)
    rep["per_judge"] = {jd: block([jd]) for jd in K_JUDGES}
    (f.RES / "stage3k_report.json").write_text(json.dumps(rep, indent=2))
    log(f"[k3] wrote results/stage3k_report.json; n_items={len(IT)}; decision: {rep['pair']['decision']}")
    return rep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["count", "gen", "judge", "analyze", "all"])
    a = ap.parse_args()
    f.LEDGER = KLedger()
    log(f"[k3] caps={K_CAPS} spent_k={dict(f.LEDGER.k)} eligible={len(eligible())}")
    if a.stage in ("gen", "all"):
        stage_gen()
    if a.stage in ("count",):
        log(f"[k3] selected items now: {len(items())}")
    if a.stage in ("judge", "all"):
        n = len(items())
        log(f"[k3] selected items: {n}")
        if n < 150:
            log("[k3] fewer than 150 items selected: judging not run (RULES3K min_items)")
            return
        stage_judge()
    if a.stage in ("analyze", "all"):
        analyze()

if __name__ == "__main__":
    main()
