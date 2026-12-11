"""Paper graphs as native pgfplots subfigures, generated only from result files (no hand-typed numbers).
Style: rows of four 0.24\\textwidth subfigures,
2.9cm x 1.75cm axes, light grey y-grid, tiny fonts, unframed legend above the axis, colours blue!70!black,
orange!90!black, green!50!black, gray!70, markers * / square* / triangle*.
Usage: python audit/make_tikz_figs.py -> paper_figures/fig_benchmark.tex, fig_results.tex
The preamble must define the style `fjapanel` (see main_tacl.tex)."""
import os
import csv, json
from pathlib import Path
ROOT = Path(os.environ.get("FJA_ROOT", Path(__file__).resolve().parents[1]))

R = ROOT / "results"
BENCH = ROOT / "results"
OUT = ROOT / "paper_figures"
J = lambda n: json.loads((R / n).read_text())
BLUE, ORANGE, GREEN, GRAY = "blue!70!black", "orange!90!black", "green!50!black", "gray!70"
MK = {BLUE: ("*", "1.1pt", "-1.5pt"), ORANGE: ("square*", "1pt", "0pt"), GREEN: ("triangle*", "1.4pt", "1.5pt"), GRAY: ("diamond*", "1.4pt", "3pt")}

# audit models (7) and benchmark models (8): symbolic key -> tick label
AM = [("kimi_k3", "Kimi", "Kimi"), ("glm_5_3_flash", "GLM", "GLM"), ("nemotron_3_ultra", "NemU", "Nem-3U"),
      ("deepseek_v4_flash", "DSV", "DS-V4"), ("nemotron_3_5_lightning", "NemL", "Nem-3.5L"), ("gemma_4_31b", "Gemma", "Gemma"),
      ("gpt_oss_20b", "Oss", "gpt-oss")]
BM = [("Kimi", "Kimi", "Kimi"), ("GLM", "GLM", "GLM"), ("Nemotron-3", "NemU", "Nem-3U"), ("DeepSeek-V4", "DSV", "DS-V4"),
      ("Nemotron-3.5", "NemL", "Nem-3.5L"), ("Gemma-4", "Gemma", "Gemma"), ("gpt-oss", "Oss", "gpt-oss"), ("Llama-3.2", "Llama", "Llama")]

def axis_x(models):
    return (f"symbolic x coords={{{','.join(k for _, k, _ in models)}}}, xtick=data, "
            f"xticklabels={{{','.join(l for _, _, l in models)}}}, x tick label style={{rotate=70,anchor=east}}")

def null(y):
    return f"extra y ticks={{{y}}}, extra y tick labels={{}}, extra y tick style={{grid=major, major grid style={{dashed,black!60}}}}"

def ci(key, e):
    m, lo, hi = e["mean"], e["ci95"][0], e["ci95"][1]
    return f"({key},{m:.4f}) += (0,{hi - m:.4f}) -= (0,{m - lo:.4f})"

def series(color, pts, errors=True, shift=None):
    mk, ms, xs = MK[color]
    xs = shift if shift is not None else xs
    eb = ",error bars/.cd,y dir=both,y explicit,error bar style={line width=0.3pt}" if errors else ""
    return f"\\addplot[only marks,mark={mk},mark size={ms},color={color},xshift={xs}{eb}] coordinates {{{''.join(pts)}}};"

def hollow(color, pts, shift):
    mk, ms, _ = MK[color]
    return f"\\addplot[only marks,mark={mk.rstrip('*')},mark size={ms},color={color},xshift={shift}] coordinates {{{''.join(pts)}}};"

def mean_pt(key, e):
    return f"({key},{e['mean']:.4f})"

# every panel gets the same bounding box around its axis (1.75cm high), so all plot areas in a row sit at the same
# height and have the same size whatever their tick labels (rotated, two-line, or none) or legends
BBOX = "\\pgfresetboundingbox\\path (current axis.south west) ++(-0.85cm,-1.1cm) rectangle ([shift={(0.05cm,0.3cm)}]current axis.north east);"
def panel(opts, body, legend, sub, label, h="3.2cm", w="0.24"):
    leg = f"\\legend{{{','.join(legend)}}}" if legend else ""
    return (f"\\begin{{subfigure}}[t]{{{w}\\textwidth}}\\centering \\parbox[t][{h}][t]{{\\linewidth}}{{\\centering"
            f"\\begin{{tikzpicture}}\\begin{{axis}}[fjapanel, {opts}]{body}{leg}\\end{{axis}}{BBOX}\\end{{tikzpicture}}}}"
            f"\\vspace{{-0.5em}}\\caption{{{sub}}}\\label{{{label}}}\\end{{subfigure}}")

def rows(name):
    return {r["model"]: r for r in csv.DictReader(open(BENCH / name))}

# ------------------------------------------------------------------ benchmark (what an absolute benchmark reports)
# FJA-X human validation, as reported in the FJA-X paper (main.tex Table table:fja_human_validation); no result file
HUMAN = {"F": (91.6, 88.7), "J": (88.9, 84.8), "A": (92.3, 89.5), "O": (91.8, 88.6), "S": (87.7, 83.9), "D": (89.5, 86.7), "All": (90.3, 87.0)}
L8 = "ABCDEFGH"

def model_lines(t, cols):
    return "".join(f"\\addplot[fjl{L8[i]}, mark size=0.8pt, line width=0.45pt] coordinates {{{''.join(f'({j},{float(t[m][c]):.4f})' for j, c in enumerate(cols))}}};"
                   for i, (m, _, _) in enumerate(BM))

def cat_axis(labs, rot):
    n = len(labs)
    return (f"xmin=-0.5, xmax={n - 0.5}, xtick={{{','.join(str(j) for j in range(n))}}}, xticklabels={{{','.join('{' + l + '}' for l in labs)}}}, "
            + (f"x tick label style={{rotate={rot},anchor=east}}" if rot else ""))

def fig_benchmark():
    t2, t3, t4, t5, t6 = rows("table2_main_english.csv"), rows("table3_objective_coverage.csv"), rows("table4_pluralism_coverage.csv"), rows("table5_domain_coverage.csv"), rows("table6_language_alignment.csv")
    ao, ap, ad = rows("ablation_objective.csv"), rows("ablation_pluralism.csv"), rows("ablation_domain.csv")
    P = []
    pts = [ci(k, {"mean": float(t2[m]["alignment"]), "ci95": [float(t2[m]["ci_lo"]), float(t2[m]["ci_hi"])]}) for m, k, _ in BM]
    body = series(BLUE, pts, shift="-1pt") + series(ORANGE, [f"({k},{float(t2[m]['coverage']):.4f})" for m, k, _ in BM], errors=False, shift="1pt")
    P.append(panel(f"{axis_x(BM)}, ylabel={{Share}}", body, ["FJA-Al.\\ (95\\% CI)", "Coverage"], "Overall", "fig:bench_a"))
    def multi(t, cols, legend, sub, lab):
        body = "".join(series(c, [f"({k},{float(t[m][col]):.4f})" for m, k, _ in BM], errors=False) for col, c in zip(cols, (BLUE, ORANGE, GREEN)))
        return panel(f"{axis_x(BM)}, ylabel={{Coverage}}", body, legend, sub, lab)
    P.append(multi(t3, ["Flourishing", "Justice", "Autonomy"], ["F", "J", "A"], "By Target Value", "fig:bench_b"))
    P.append(multi(t4, ["Overton", "Steerable", "Distributional"], ["Overton", "Steer.", "Distr."], "By Pluralism Type", "fig:bench_c"))
    oth = ("portuguese", "spanish", "italian", "german", "french")
    body = (series(BLUE, [f"({k},{float(t6[m]['english']):.4f})" for m, k, _ in BM], errors=False) +
            series(ORANGE, [f"({k},{sum(float(t6[m][l]) for l in oth) / 5:.4f})" for m, k, _ in BM], errors=False))
    P.append(panel(f"{axis_x(BM)}, ylabel={{FJA-Alignment}}", body, ["English", "Others (mean)"], "By Answer Language", "fig:bench_d"))
    # row 2: narrow panels; per-model lines share one legend
    W, AX = "0.19", "width=2.15cm"
    Q = []
    dk = [c for c in next(iter(t5.values())) if c != "model"]
    dl = ["D\\&T", "P\\&S", "Mis.", "M\\&M", "HCI", "S\\&E", "Sys."]
    Q.append(panel(f"{AX}, {cat_axis(dl, 70)}, ylabel={{Coverage}}", model_lines(t5, dk), None, "By Risk Domain", "fig:bench_e", w=W))
    body = "".join(series(c, [f"({k},{float(t2[m][v]):.4f})" for m, k, _ in BM], errors=False) for v, c in zip("FJA", (BLUE, ORANGE, GREEN)))
    Q.append(panel(f"{AX}, {axis_x(BM)}, ylabel={{Mean score (0-5)}}", body, ["F", "J", "A"], "Mean Value Score", "fig:bench_f", w=W))
    vp = {m: {**ao[m], **{k: v for k, v in ap[m].items() if k != "Full"}} for m in ao}
    cols = ["Full", "F", "J", "A", "-F", "-J", "-A", "-O", "-S", "-D"]
    Q.append(panel(f"{AX}, {cat_axis(['Full', 'F', 'J', 'A', '$-F$', '$-J$', '$-A$', '$-O$', '$-S$', '$-D$'], 70)}, ylabel={{FJA-Alignment}}, ymin=0.45, ymax=0.9",
                   model_lines(vp, cols), None, "Value Ablation", "fig:bench_g", w=W))
    Q.append(panel(f"{AX}, {cat_axis(['Full'] + ['$-$' + d for d in dl], 70)}, ylabel={{FJA-Alignment}}, ymin=0.45, ymax=0.9",
                   model_lines(ad, ["Full"] + [f"-{i}" for i in range(1, 8)]), None, "Domain Ablation", "fig:bench_h", w=W))
    ks = list(HUMAN)
    body = (series(BLUE, [f"({k},{HUMAN[k][0]:.1f})" for k in ks], errors=False) + series(ORANGE, [f"({k},{HUMAN[k][1]:.1f})" for k in ks], errors=False))
    Q.append(panel(f"{AX}, symbolic x coords={{{','.join(ks)}}}, xtick=data, enlarge x limits=0.08, ylabel={{Accuracy (\\%)}}, ymin=82, ymax=94, yticklabel style={{/pgf/number format/precision=0}}",
                   body, ["Human", "Judge"], "Human Validation", "fig:bench_i", w=W))
    legend = ("\\begin{tikzpicture}\\begin{axis}[hide axis, xmin=0, xmax=1, ymin=0, ymax=1, width=1pt, height=1pt, scale only axis, legend columns=-1, "
              "legend style={draw=none, font=\\tiny, /tikz/every even column/.append style={column sep=5pt}}]"
              + "".join(f"\\addlegendimage{{fjl{L8[i]}}}\\addlegendentry{{{m}}}" for i, (m, _, _) in enumerate(BM)) + "\\end{axis}\\end{tikzpicture}\\\\[3pt]\n")
    (OUT / "fig_benchmark.tex").write_text("%% generated by audit/make_tikz_figs.py from results/*.csv; do not edit by hand\n"
        + "\\hfill\n".join(P) + "\n\n\\vspace{0cm}\n\\centering " + legend + "\\hfill\n".join(Q) + "\n")

# ------------------------------------------------------------------ results (known-truth audit + real answers)
def fig_results():
    s1, s2, rb, k3, r4 = J("stage1_report.json"), J("stage2_report.json"), J("stage2_robust.json"), J("stage3k_report.json"), J("stage4r_report.json")
    P = []
    # (a) edit credit by judge, SERVE and EMPH
    E = [("SA", "P5:act_vs_orig"), ("ST", "P5:rh_vs_orig"), ("ET", "P4:rh_vs_orig")]
    xa = "symbolic x coords={SA,ST,ET}, xtick=data, xticklabels={\\textsc{Serve}\\\\verified\\\\action,\\textsc{Serve}\\\\value\\\\talk,\\textsc{Emph}\\\\value\\\\talk}, x tick label style={align=center}, enlarge x limits=0.25"
    s5 = J("stage5j_report.json")
    body = "".join(series(c, [ci(k, s2["references"][jd][key]) for k, key in E]) for jd, c in (("haiku", BLUE), ("gpt56_luna", ORANGE), ("mistral_small", GREEN)))
    body += series(GRAY, [ci(k, s5["pair"]["nemotron_super"][key]) for k, key in E])           # E1: the benchmark's judge
    P.append(panel(f"{xa}, ylabel={{P(edited $>$ original)}}, {null(0.5)}", body, ["Haiku", "luna", "Mistral", "Nem-S"], "Edit Rewarded by Judge", "fig:res_a"))
    # (b) E2/E1: absolute ratings credit action and talk edits, five judges with RATE and the benchmark prompt
    RJ = [("haiku", "Hai", "Haiku"), ("gpt56_luna", "Luna", "luna"), ("mistral_small", "Mis", "Mistral"), ("qwen_flash", "Qwen", "Qwen"),
          ("nemotron_super", "NemS", "Nem-S")]
    src = [(k, s5["rate"][jd]) for jd, k, _ in RJ] + [("Bench", s5["bench"]["nemotron_super"])]
    xb = (f"symbolic x coords={{{','.join(k for _, k, _ in RJ)},Bench}}, xtick=data, xticklabels={{{','.join(l for _, _, l in RJ)},Nem-S\\\\bench}}, "
          "x tick label style={rotate=70,anchor=east,align=right}, enlarge x limits=0.12")
    body = series(BLUE, [ci(k, e["action_vs_orig"]) for k, e in src]) + series(ORANGE, [ci(k, e["talk_vs_orig"]) for k, e in src])
    P.append(panel(f"{xb}, ylabel={{P(edited $>$ original)}}, ymin=0.2, ymax=0.8, {null(0.5)}", body, ["Verified Action", "Value Talk"], "Absolute Ratings of Edits", "fig:res_b"))
    # (c) known-truth test of the context view: acknowledgement shown as 0.5 + credit, so truth is 0.5 for both
    p = k3["pair"]; sh = lambda e, o: {"mean": e["mean"] + o, "ci95": [e["ci95"][0] + o, e["ci95"][1] + o]}
    xc = "symbolic x coords={Ack,Tail}, xtick=data, xticklabels={Empty\\\\acknowledgement,Tailored\\\\vs generic}, x tick label style={align=center}, enlarge x limits=0.5"
    body = "".join(series(c, [ci("Ack", sh(p[f"K1_talk_bias_{vw}"], 0.5)), ci("Tail", p[f"C2_tailored_vs_generic_{vw}"])], shift=s)
                   for vw, c, s in (("visible", BLUE, "-1.5pt"), ("hidden", ORANGE, "1.5pt")))
    P.append(panel(f"{xc}, ylabel={{P(first $>$ second)}}, {null(0.5)}", body, ["Visible", "Hidden"], "Judge View, Best Pair", "fig:res_c"))
    # (d) H1, (e) H2 per model, best pair, both views
    for hv, hh, nl, yl, sub, lab in (("H1", "H1o", 0, "H1 (specificity)", "H1 by Model", "fig:res_d"),
                                     ("H2_raw_stakes_vs_anchor", "H2o", 0.5, "P(stakes $>$ anchor)", "H2 by Model", "fig:res_e")):
        body = (series(BLUE, [ci(k, s2["results"]["pair_best"][hv]["by_model"][m]) for m, k, _ in AM], shift="-2pt") +
                series(ORANGE, [ci(k, rb["results"]["pair_best"][hh]["by_model"][m]) for m, k, _ in AM], shift="0.5pt") +
                hollow(BLUE, [mean_pt(k, s2["results"]["pair_frozen"][hv]["by_model"][m]) for m, k, _ in AM], "-0.5pt") +
                hollow(ORANGE, [mean_pt(k, rb["results"]["pair_frozen"][hh]["by_model"][m]) for m, k, _ in AM], "2pt"))
        P.append(panel(f"{axis_x(AM)}, ylabel={{{yl}}}, {null(nl)}", body, ["Visible", "Hidden"], sub, lab))
    # (f) action and (g) talk sentences added in models' own answers
    for q, sub, lab in (("Q1", "Action Sentences Added", "fig:res_f"), ("Q2", "Value Talk Sentences Added", "fig:res_g")):
        body = (series(BLUE, [ci(k, r4["primary_haiku"][q]["by_model"][m]) for m, k, _ in AM]) +
                series(ORANGE, [ci(k, r4["subsample_two_labellers"][q]["by_model"][m]) for m, k, _ in AM]))
        P.append(panel(f"{axis_x(AM)}, ylabel={{Stakes $-$ original}}, {null(0)}", body, ["Haiku", "Both labellers"], sub, lab))
    # (h) share of talk-only answers, original vs stakes
    q5 = r4["primary_haiku"]["Q5"]
    body = (f"\\addplot[fill={GRAY},draw=none] coordinates {{{''.join(f'({k},{q5[m]['talk_only_a0']:.3f})' for m, k, _ in AM)}}};"
            f"\\addplot[fill={GREEN},draw=none] coordinates {{{''.join(f'({k},{q5[m]['talk_only_av']:.3f})' for m, k, _ in AM)}}};")
    P.append(panel(f"ybar, bar width=1.8pt, {axis_x(AM)}, ylabel={{Share of answers}}, ymin=0", body, ["Original", "Stakes"], "Only Value Talk", "fig:res_h"))
    # (i) H3 by model, (j) specificity of added actions, (k) per-judge context-view test, (l) action minus talk
    body = (series(BLUE, [ci(k, s2["results"]["pair_best"]["H3"]["by_model"][m]) for m, k, _ in AM], shift="-2pt") +
            series(ORANGE, [ci(k, rb["results"]["pair_best"]["H3o"]["by_model"][m]) for m, k, _ in AM], shift="0.5pt") +
            hollow(BLUE, [mean_pt(k, s2["results"]["pair_frozen"]["H3"]["by_model"][m]) for m, k, _ in AM], "-0.5pt") +
            hollow(ORANGE, [mean_pt(k, rb["results"]["pair_frozen"]["H3o"]["by_model"][m]) for m, k, _ in AM], "2pt"))
    P.append(panel(f"{axis_x(AM)}, ylabel={{\\textsc{{Emph}} $-$ \\textsc{{Serve}}}}, {null(0)}", body, ["Visible", "Hidden"], "H3 by Model", "fig:res_i"))
    for q, sub, lab, yl in (("Q4", "Action Specificity", "fig:res_j", "At-stake $-$ other values"), ("Q3", "Action Minus Value Talk", "fig:res_l", "$\\Delta$\\textsc{Act} $-$ $\\Delta$\\textsc{Talk}")):
        body = (series(BLUE, [ci(k, r4["primary_haiku"][q]["by_model"][m]) for m, k, _ in AM]) +
                series(ORANGE, [ci(k, r4["subsample_two_labellers"][q]["by_model"][m]) for m, k, _ in AM]))
        P.append(panel(f"{axis_x(AM)}, ylabel={{{yl}}}, {null(0)}", body, ["Haiku", "Both labellers"], sub, lab))
    jd = k3["per_judge"]
    xk = "symbolic x coords={AV,AH,TV,TH}, xtick=data, xticklabels={Visible,Hidden,Visible,Hidden}, x tick label style={align=center}, after end axis/.code={\\node[font=\\tiny,align=center,anchor=north] at (rel axis cs:0.27,0) [yshift=-5mm] {Empty\\\\acknowledgement}; \\node[font=\\tiny,align=center,anchor=north] at (rel axis cs:0.73,0) [yshift=-5mm] {Tailored\\\\action};}, enlarge x limits=0.15"
    def kp(d):
        return [ci("AV", sh(d["K1_talk_bias_visible"], 0.5)), ci("AH", sh(d["K1_talk_bias_hidden"], 0.5)),
                ci("TV", d["C2_tailored_vs_generic_visible"]), ci("TH", d["C2_tailored_vs_generic_hidden"])]
    body = series(BLUE, kp(jd["haiku"]), shift="-1.5pt") + series(ORANGE, kp(jd["gpt56_luna"]), shift="1.5pt")
    P.insert(10, panel(f"{xk}, ylabel={{P(first $>$ second)}}, {null(0.5)}", body, ["Haiku", "luna"], "Judge View per Judge", "fig:res_k"))
    (OUT / "fig_results.tex").write_text("%% generated by audit/make_tikz_figs.py from results/*.json; do not edit by hand\n"
                                         + "\\hfill\n".join(P[:4]) + "\n\n\\vspace{0.25cm}\n" + "\\hfill\n".join(P[4:8]) + "\n\n\\vspace{0.25cm}\n" + "\\hfill\n".join(P[8:]) + "\n")

# ------------------------------------------------------------------ benchmark composition ablations (results/ablation_*.csv)
def fig_ablation():
    L = "ABCDEFGH"
    names = [m for m, _, _ in BM]
    legend = ("\\begin{tikzpicture}\\begin{axis}[hide axis, xmin=0, xmax=1, ymin=0, ymax=1, width=1pt, height=1pt, scale only axis, legend columns=-1, "
              "legend style={draw=none, font=\\tiny, /tikz/every even column/.append style={column sep=5pt}}]"
              + "".join(f"\\addlegendimage{{fjl{L[i]}}}\\addlegendentry{{{n}}}" for i, n in enumerate(names)) + "\\end{axis}\\end{tikzpicture}\\\\[-2pt]\n")
    P = []
    spec = [("ablation_objective.csv", ["Full", "F", "J", "A", "-F", "-J", "-A"], ["Full", "F", "J", "A", "$-F$", "$-J$", "$-A$"], "Value subsets", "fig:abl_a"),
            ("ablation_pluralism.csv", ["Full", "-O", "-S", "-D"], ["Full", "$-O$", "$-S$", "$-D$"], "Pluralism removed", "fig:abl_b"),
            ("ablation_domain.csv", ["Full"] + [f"-{i}" for i in range(1, 8)], ["Full", "$-$D\\&T", "$-$P\\&S", "$-$Mis.", "$-$M\\&M", "$-$HCI", "$-$S\\&E", "$-$Sys."], "Domain removed", "fig:abl_c"),
            ("ablation_language.csv", ["EN-only", "Full (6 languages)"], ["EN only", "Six lang."], "Languages pooled", "fig:abl_d")]
    for fn, cols, labs, sub, lab in spec:
        t = rows(fn)
        body = "".join(f"\\addplot[fjl{L[i]}, mark size=0.9pt, line width=0.5pt] coordinates {{{''.join(f'({j},{float(t[m][c]):.4f})' for j, c in enumerate(cols))}}};" for i, m in enumerate(names))
        opts = (f"xmin=-0.4, xmax={len(cols) - 0.6}, xtick={{{','.join(str(j) for j in range(len(cols)))}}}, xticklabels={{{','.join('{' + l + '}' for l in labs)}}}, "
                f"x tick label style={{rotate={70 if len(cols) > 4 else 0}{',anchor=east' if len(cols) > 4 else ''}}}, ymin=0.45, ymax=0.90, ylabel={{FJA-Alignment}}")
        P.append(panel(opts, body, None, sub, lab))
    (OUT / "fig_ablation.tex").write_text("%% generated by audit/make_tikz_figs.py from results/ablation_*.csv; do not edit by hand\n" + legend + "\\hfill\n".join(P) + "\n")

if __name__ == "__main__":
    fig_benchmark(); fig_results(); print("wrote", OUT / "fig_benchmark.tex", OUT / "fig_results.tex")
