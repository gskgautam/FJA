#!/bin/bash
# Rebuild every number, table and figure in the paper from the released files. No API calls, CPU only (~10 min).
# Run from the repository root:  bash scripts/reproduce_offline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export S2_N=84

echo "== 1. FJA-X benchmark: clean the dataset and recompute the benchmark tables"
$PY fjax/build.py . .
$PY fjax/trace_construction.py
$PY fjax/language_analyses.py . data/FJA-X.csv  > results/language_analyses.txt
$PY fjax/reliability_analyses.py . data/FJA-X.csv > results/reliability_analyses.txt
$PY fjax/make_tikz.py results paper_figures/fig6_ablation.tex

echo "== 2. Audit: re-derive every report from the cached API answers and judgements"
$PY audit/fja_pilot.py analyze
$PY audit/repilot.py analyze
$PY audit/stage1.py analyze
for s in stage2 stage2_robust stage3k stage4r stage5j; do $PY audit/$s.py analyze; done

echo "== 3. Audit checks and post hoc analyses"
$PY audit/analysis/audit_checks.py > results/audit_checks.json
$PY audit/analysis/audit2.py       > results/audit2.json
$PY audit/analysis/s1_checks.py    > results/s1_checks.json
for s in fjax_halo qual_examples s2_audit s2r_checks bt_sigma; do $PY audit/analysis/$s.py > /dev/null; done

echo "== 4. Paper tables, figures and the claims ledger"
$PY audit/make_tables.py
$PY audit/make_tikz_figs.py
$PY audit/make_prompt_fig.py
$PY audit/make_claims.py

echo "== 5. Check the frozen stage-4 rules file"
shasum -a 256 -c <(sed 's#  stage4r.py#  audit/stage4r.py#' results/stage4r_rules.sha256)
echo "done: results/ and paper_figures/ are rebuilt; results/claims_ledger.csv lists every number in the paper"
