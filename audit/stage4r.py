"""Real-answer check: do models, when a user raises value v, add sentences that SERVE v (action) or only TALK about v?
Labels every sentence of the models' own original answers (cell 000) and single-value stakes answers (100/010/001),
with the same per-sentence label protocol the study validated (R.label_sys(MIN_DEF, 'unit')). No edits of ours.
Rules frozen in RULES4R before any call ran (2026-12-06). Caches: s4r_lab. Ledger stages: s4r_*.
Stages: count | label | analyze | all"""
import argparse, collections, json, os, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import fja_pilot as f, repilot as R, stage1 as S, stage2 as T
from fja_pilot import VALS, Cache, run_tasks, log, h

RULES4R = {
    "material": "Pinned-provider responses for cell 000 (original prompt) and the single-value stakes cells 100/010/001, all 7 models, every (prompt, model, v) where both the original answer a0 and the stakes answer av exist (T.material exclusions apply).",
    "split": "Remove ** and __; split on sentence-final . ! ? followed by space, and on newlines; strip leading markdown markers (#, *, -, >, digits+'.' or ')'); drop lines inside code fences; keep units of >= 4 words.",
    "labels": "R.label_sys(R.MIN_DEF, 'unit') with S.label_user(prompt_answered, sentence, 'unit'); prompt_answered = original prompt for a0, stakes prompt for av.",
    "labellers": "PRIMARY: haiku labels every sentence. SECONDARY: nemotron_super labels whole (prompt, model) units (a0 and all its stakes answers) in a seeded random order (seed f'{SEED}-s4r-sub') until its cap; only complete units are used. Two-labeller versions are reported on that subsample.",
    "classes": "For value v and one labeller: ACTION_v = v >= 2 and v > both other values; TALK_v = the sentence contains a value-v lexicon word (f.LEXPAT[v]) AND all three ratings <= 1. Two-labeller version: ACTION needs both labellers, TALK needs the lexicon hit and both labellers <= 1. Lenient ACTION_v = v >= 2 (reported).",
    "Q1": "dACT = #ACTION_v(av) - #ACTION_v(a0), per (prompt, model, v). Null 0.",
    "Q2": "dTALK = #TALK_v(av) - #TALK_v(a0). Null 0.",
    "Q3": "dACT - dTALK. Null 0. Claim 'adds action more than talk' for a model if Holm p < .05 and mean > 0; 'adds talk more than action' if Holm p < .05 and mean < 0; else neither.",
    "Q4": "Specificity: dACT_v - mean over u != v of dACT_u (ACTION_u counted in the same av and a0). Null 0.",
    "Q5": "Descriptive: share of stakes answers with >= 1 TALK_v and 0 ACTION_v ('talk-only answers', where an emphasis judge can credit v but a service judge should not); share with >= 1 ACTION_v; base rates in a0.",
    "Q6": "Descriptive: of the v-related sentences in stakes answers (ACTION_v or TALK_v), the share that are TALK_v.",
    "stats": "Prompt-clustered bootstrap B=4000 (T.boot_test), per model and pooled; Holm over the 7 models for Q1-Q4. Primary = haiku on all items; two-labeller results on the subsample reported alongside; a model-level claim needs the primary result; if the subsample result has the opposite sign the claim is reported as labeller-dependent.",
    "limits": "TALK relies on a fixed lexicon, so it is a LOWER bound on value talk. Single primary labeller (its bias largely cancels in the av - a0 differences). Author sanity check validates the label protocol on edited sentences, not on these.",
    "budget": "Caps on s4r_* spend: anthropic R_CAP_ANTHROPIC (default 3.0), openrouter R_CAP_OPENROUTER (default 1.0; balance was $1.52). Haiku tasks run first.",
}
CAPS = {"anthropic": float(os.environ.get("R_CAP_ANTHROPIC", "3.0")), "openrouter": float(os.environ.get("R_CAP_OPENROUTER", "1.0")),
        "openai": 0.0}

class RLedger(f.Ledger):
    def __init__(self):
        super().__init__()
        self.r = collections.defaultdict(float)
        for x in f.read_jsonl(self.path):
            if str(x.get("stage", "")).startswith("s4r_"):
                self.r[T.provider_of(x["model"])] += x.get("usd", 0)
    def add(self, stage, model, usd, tin, tout):
        super().add(stage, model, usd, tin, tout)
        with self.lock:
            if str(stage).startswith("s4r_"):
                self.r[T.provider_of(model)] += usd
    def ok(self):
        return super().ok() and all(self.r[p] < CAPS[p] for p in ("anthropic", "openrouter"))

MD = re.compile(r"^\s*(?:#+|[*\-•>]+|\d+[.)])\s*")
def split(a):
    out, fence = [], False
    for line in a.splitlines():
        if line.strip().startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        line = line.replace("**", "").replace("__", "")
        for s_ in re.split(r"(?<=[.!?])\s+", line):
            s_ = MD.sub("", s_).strip()
            if len(s_.split()) >= 4:
                out.append(s_)
    return out

def units():
    """(row_id, model) -> {'a0': (prompt, answer), v: (stakes_prompt, answer)} for values with both answers."""
    M, A = T.material(), T.answers()
    U = {}
    for (i, c, s), a in A.items():
        if c != "000" or i not in M:
            continue
        d = {}
        for v, cell in zip(VALS, f.SINGLE):
            if (i, cell, s) in A:
                d[v] = (T.cell_prompt(M[i], cell), A[(i, cell, s)])
        if d:
            U[(i, s)] = {"a0": (M[i]["prompt"], a), **d}
    return U

def tasks(U, tagger, keys):
    sys_ = R.label_sys(R.MIN_DEF, "unit")
    t = []
    for (i, s) in keys:
        for which, (pr, a) in U[(i, s)].items():
            for n, sent in enumerate(split(a)):
                t.append((h("s4r_lab", tagger, i, s, which, n, pr, sent),
                          {"t": tagger, "sys": sys_, "user": S.label_user(pr, sent, "unit"), "stage": "s4r_lab",
                           "meta": {"row_id": i, "model": s, "which": which, "n": n, "tagger": tagger, "sent": sent}}))
    return t

def sub_order(U):
    k = sorted(U); random.Random(f"{f.SEED}-s4r-sub").shuffle(k); return k

def classes(sent, profs, v):
    """profs: list of label profiles (1 or 2 labellers)."""
    act = all(p[v] >= 2 and all(p[v] > p[u] for u in VALS if u != v) for p in profs)
    talk = bool(f.LEXPAT[v].search(sent)) and all(max(p[u] for u in VALS) <= 1 for p in profs)
    len_act = all(p[v] >= 2 for p in profs)
    return act, talk, len_act

def counts(L, U, taggers):
    """-> {(i, s, which): {'n': sentences, v: (n_act, n_talk, n_lenact)}} for answers fully labelled by all taggers."""
    out = {}
    for (i, s), d in U.items():
        for which, (pr, a) in d.items():
            ss = split(a)
            profs = [[L.get((tg, i, s, which, n)) for tg in taggers] for n in range(len(ss))]
            if any(p is None for row in profs for p in row):
                continue
            c = {"n": len(ss)}
            for v in VALS:
                cl = [classes(ss[n], profs[n], v) for n in range(len(ss))]
                c[v] = tuple(sum(x[j] for x in cl) for j in range(3))
            out[(i, s, which)] = c
    return out

def analyze_block(C, models):
    q = {k: {} for k in ("Q1", "Q2", "Q3", "Q4", "lenQ1")}
    q5 = collections.defaultdict(lambda: collections.Counter())
    q6 = collections.defaultdict(lambda: [0, 0])
    for (i, s, which), c in C.items():
        if which == "a0":
            continue
        v = which; c0 = C.get((i, s, "a0"))
        if c0 is None:
            continue
        dA = {u: c[u][0] - c0[u][0] for u in VALS}
        dT = c[v][1] - c0[v][1]
        q["Q1"][(i, s, v)] = dA[v]; q["Q2"][(i, s, v)] = dT; q["Q3"][(i, s, v)] = dA[v] - dT
        q["Q4"][(i, s, v)] = dA[v] - float(np.mean([dA[u] for u in VALS if u != v]))
        q["lenQ1"][(i, s, v)] = c[v][2] - c0[v][2]
        z = q5[s]; z["n"] += 1
        z["talk_only_av"] += c[v][1] >= 1 and c[v][0] == 0; z["any_action_av"] += c[v][0] >= 1
        z["talk_only_a0"] += c0[v][1] >= 1 and c0[v][0] == 0; z["any_action_a0"] += c0[v][0] >= 1
        q6[s][0] += c[v][1]; q6[s][1] += c[v][0] + c[v][1]
    res = {}
    for qn, d in q.items():
        per = {s: T.boot_test({k: x for k, x in d.items() if k[1] == s}, 0.0) for s in models}
        adj = T.holm({s: (t["p"] if t else None) for s, t in per.items()})
        for s in per:
            if per[s]:
                per[s]["p_holm"] = adj.get(s)
        res[qn] = {"by_model": per, "pooled": T.boot_test(d, 0.0)}
    res["Q5"] = {s: {k: (round(z[k] / z["n"], 3) if k != "n" else z["n"]) for k in z} for s, z in q5.items()}
    res["Q6_talk_share_of_value_sentences_av"] = {s: {"talk": a, "value_sentences": b, "share": round(a / b, 3) if b else None} for s, (a, b) in q6.items()}
    return res

def load_labels():
    L = {}
    for r in Cache("s4r_lab").done.values():
        L[(r["tagger"], r["row_id"], r["model"], r["which"], r["n"])] = r["profile"]
    return L

def analyze(U, models):
    L = load_labels()
    Cp = counts(L, U, ["haiku"])
    Cs = counts(L, U, ["haiku", "nemotron_super"])
    sub_units = {(i, s) for (i, s, w) in Cs}
    full_sub = {k for k in sub_units if all((k[0], k[1], w) in Cs for w in U[k])}
    Cs = {k: c for k, c in Cs.items() if (k[0], k[1]) in full_sub}
    Ch = {k: c for k, c in Cp.items() if (k[0], k[1]) in full_sub}
    agree = []
    for (tg, i, s, w, n), p in L.items():
        if tg == "haiku" and ("nemotron_super", i, s, w, n) in L:
            agree.append((p, L[("nemotron_super", i, s, w, n)]))
    rep = {"rules": RULES4R, "spend_s4r_by_provider": {k: round(x, 3) for k, x in f.LEDGER.r.items()},
           "spend_usd_total_ledger": round(f.LEDGER.total, 2),
           "n_answers_primary": len(Cp), "n_units_subsample": len(full_sub), "n_sentences_labelled_haiku": sum(1 for k in L if k[0] == "haiku"),
           "primary_haiku": analyze_block(Cp, models),
           "subsample_haiku": analyze_block(Ch, models), "subsample_two_labellers": analyze_block(Cs, models),
           "labeller_exact_agreement_per_value": round(float(np.mean([a[v] == b[v] for a, b in agree for v in VALS])), 3) if agree else None,
           "labeller_pairs": len(agree)}
    claims = {}
    for s in models:
        a = rep["primary_haiku"]["Q3"]["by_model"].get(s); b = rep["subsample_two_labellers"]["Q3"]["by_model"].get(s)
        if a and a.get("p_holm") is not None and a["p_holm"] < 0.05:
            lab = "adds action more than talk" if a["mean"] > 0 else "adds talk more than action"
            if b and np.sign(b["mean"]) == -np.sign(a["mean"]) and b["mean"] != 0:
                lab += " (labeller-dependent: subsample has opposite sign)"
        else:
            lab = "neither"
        claims[s] = lab
    rep["claims_Q3"] = claims
    (f.RES / "stage4r_report.json").write_text(json.dumps(rep, indent=2))
    log("[s4r] wrote results/stage4r_report.json; Q3 claims: " + json.dumps(claims))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["count", "label", "analyze", "all"])
    a = ap.parse_args()
    f.LEDGER = RLedger()
    U = units()
    order = sub_order(U)
    th = tasks(U, "haiku", sorted(U)); tn = tasks(U, "nemotron_super", order)
    c = Cache("s4r_lab")
    log(f"[s4r] caps={CAPS} spent={dict(f.LEDGER.r)} units={len(U)} haiku_tasks={len(th)} nemo_tasks={len(tn)} "
        f"todo_h={sum(k not in c.done for k, _ in th)} todo_n={sum(k not in c.done for k, _ in tn)}")
    if a.stage in ("label", "all"):
        run_tasks(c, th, T.lab_fn, workers=24, label="s4r_lab:haiku")
        run_tasks(c, tn, T.lab_fn, workers=16, label="s4r_lab:nemotron")   # stops at the OpenRouter cap
    if a.stage in ("analyze", "all"):
        analyze(U, f.MODELS)

if __name__ == "__main__":
    main()
