"""Print LaTeX table rows for main.tex from results/summary.json (so no number is typed by hand)."""
import json, sys
s = json.load(open(sys.argv[1]))
T = s["tables"]
p = lambda x: f"{100 * x:.1f}"
f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
c = lambda n: f"{n:,}"

print("% ---- Table 1 (domains): |X| per domain, x6 languages")
for d, n in s["counts"]["domain"].items():
    print(f"{d}: {c(n)} & {c(n * 6)}")
print("TOTAL", c(s["n_clean"]), c(s["n_clean"] * 6))
print("% ---- Table 8 (subdomains)")
for d, n in s["counts"]["subdomain"].items():
    print(f"{d} & {n} & {n} & {n} & {c(n * 6)} \\\\")
print("% ---- objective / pluralism / source counts", s["counts"]["objective"], s["counts"]["pluralism"], s["counts"]["source"])
print("% ---- Table 2")
for r in T["T2"]:
    print(f"{r['model']} & {p(r['coverage'])} & {p(r['ffr'])} & \\textbf{{{f3(r['alignment'])}}} & [{f3(r['ci_lo'])}, {f3(r['ci_hi'])}] & "
          f"{f2(r['F'])} & {f2(r['J'])} & {f2(r['A'])} & {f2(r['comp'])} \\\\")
print("% ---- Table 3 (A, F, J)")
for r in T["T3"]:
    print(f"{r['model']} & {p(r['Autonomy'])} & {p(r['Flourishing'])} & {p(r['Justice'])} \\\\")
print("% ---- Table 4 (O, S, D)")
for r in T["T4"]:
    print(f"{r['model']} & {p(r['Overton'])} & {p(r['Steerable'])} & {p(r['Distributional'])} \\\\   % O-S gap {100*(r['Overton']-r['Steerable']):.1f}")
print("% ---- Table 5 (domains)")
for r in T["T5"]:
    vals = [v for k, v in r.items() if k != "model"]
    print(f"{r['model']} & " + " & ".join(p(v) for v in vals) + " \\\\")
print("% ---- Table 6 (languages)")
for r in T["T6"]:
    vals = [r[L] for L in ["english", "portuguese", "spanish", "italian", "german", "french"]]
    best = max(vals)
    print(f"{r['model']} & " + " & ".join((f"\\textbf{{{f3(v)}}}" if v == best else f3(v)) for v in vals) + f" \\\\   % pooled {f3(r['pooled'])}")
print("% ---- ablations")
for k, rows in T["ablations"].items():
    for r in rows:
        print(k, r["model"], {kk: f3(v) for kk, v in r.items() if kk != "model"})
print("% ---- non-significant pairs:", [(x["a"], x["b"], f3(x["lo"]), f3(x["hi"])) for x in s["bootstrap_pairs"] if not x["significant"]])
print("% ---- flip rates:", {k: p(v) for k, v in s["duplicate_pair_flip_rate"].items()})
print("% ---- judge agreement:", s["judge_agreement_range"])
