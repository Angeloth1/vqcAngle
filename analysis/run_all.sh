#!/usr/bin/env bash
# Reproduce every table and log under tables/ from the stored result files. From the repository root:
#     bash analysis/run_all.sh
# Needs the NSL-KDD files KDDTrain+_20Percent.txt and KDDTest+.txt in data/ (see README).
# The experiments themselves (exp*.py; the 16-qubit fits take ~2.3 h each) are not re-run here: this script
# starts from results/. The scripts of the earlier Markdown draft (build_manuscript.py, page_estimate.py,
# audit_numbers.py, build_supplement.py, verify_refs.py, final_refs.py, write_verification_report.py) are kept
# for the record but are not part of this pipeline; the manuscript is now written in LaTeX.
set -euo pipefail
PY=.venv/bin/python
$PY verify_fastsim.py 2>&1 | grep -v -E "^No (interpret|gradient)" > /dev/null
$PY analysis/analyze_results.py > /dev/null
$PY analysis/extra_contrasts.py > tables/extra_contrasts_log.txt 2>&1
$PY analysis/notebook_recheck.py > /dev/null 2>&1               # stage 1: checkpoints, head-shot recomputation (~2 min)
$PY analysis/notebook_recheck.py --ladder-only > /dev/null 2>&1 # stage 2: angle-arm decomposition (~1.5 min)
$PY analysis/resources.py > /dev/null
$PY analysis/noise_estimate.py > /dev/null                      # first-order noise estimate, Table 4 (needs resources.csv)
$PY analysis/analyze_gapfill.py > /dev/null                     # exp5 / exp6 / exp3b statistics and reproduction checks
$PY analysis/circuit_vs_classical.py > /dev/null                # E4 circuits against logistic regression and the references
$PY analysis/reference_c_sensitivity.py > /dev/null           # the reference against the soft margin C (exp2b)
$PY analysis/pvalue_index.py > /dev/null                      # every p-value of the paper with its test (tables/pvalue_index.csv)
$PY analysis/r3_robustness.py > /dev/null                     # controls of the revision, Appendix A (tables/r3_*)
$PY analysis/r3_figure_data.py > /dev/null                    # reference values of Figures 3b-7 and Table 3
$PY analysis/novel_mechanism.py > /dev/null 2>&1                # out-of-distribution diagnostics (~1 min)
$PY analysis/novel_mechanism.py --nn > /dev/null 2>&1
$PY analysis/make_tables.py > /dev/null
echo "tables/ regenerated"
