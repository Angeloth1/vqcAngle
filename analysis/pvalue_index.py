"""
Index of every p-value reported in the paper, with its test (Reviewer 1, comment 5).

Reads the statistics tables written by analyze_results.py, analyze_gapfill.py and circuit_vs_classical.py and
collects, in the order of the paper, each reported p-value with the test that produced it and its degrees of
freedom. Writes tables/pvalue_index.csv (one row per p-value) and tables/pvalue_index_rows.tex (the body rows of
the appendix table, one row per statement, p-values in the order of the text).

    .venv/bin/python analysis/pvalue_index.py
All tests are two-sided. Paired: paired t-test over the five seeds (4 degrees of freedom). Welch: Welch's t-test
(Welch-Satterthwaite degrees of freedom). Spearman: rank correlation over 25 runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "tables"
rows = []


def add(section, statement, test, df, values, source):
    for label, p in values:
        rows.append(dict(section=section, statement=statement, test=test, df=df, label=label, p=float(p), source=source))


def fmt(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


# ---- 4.1 anchor against the published runs (Welch)
a = pd.read_csv(T / "anchor_vs_published.csv")
for src, stmt in (("Table A2", "Anchor against the published run on the same build"),
                  ("Table 3", "Anchor against the published main run")):
    g = a[a.source.str.contains(src, regex=False)]
    add("4.1", stmt, "Welch", f"{g.welch_df.min():.1f}--{g.welch_df.max():.1f}",
        [(f"{r.metric}", r.welch_p) for r in g.itertuples()], "anchor_vs_published.csv")

# ---- 4.2 separability (E2), angle-RY minus amplitude
e2 = pd.read_csv(T / "exp2_angle_minus_amplitude.csv")
g = e2[(e2.C == 1.0) & (e2.contrast == "angle_ry - amplitude") & (e2.metric == "separability_auc")].sort_values("N")
add("4.2", "Separability AUC, angle-RY minus amplitude ($N = 4, 8, 16$)", "Paired", "4",
    [(f"N={r.N}", r.paired_p) for r in g.itertuples()], "exp2_angle_minus_amplitude.csv")

# ---- 4.3 matched comparison (E4), angle minus amplitude, co-trained head
e5 = pd.read_csv(T / "exp5_angle_minus_amplitude.csv")
for metric, stmt in (("internal", "Internal accuracy, angle minus amplitude, co-trained head"),
                     ("novel_recall", "Novel recall, angle minus amplitude, co-trained head")):
    g = e5[(e5.readout == "head") & (e5.metric == metric) & (e5.n >= 2)].sort_values("N")
    add("4.3", stmt + f" ($N = {', '.join(str(n) for n in g.N)}$)", "Paired", "4",
        [(f"N={r.N}", r.p) for r in g.itertuples()], "exp5_angle_minus_amplitude.csv")

# ---- 4.3 circuits against logistic regression and against the reference (E4)
c = pd.read_csv(T / "exp5_circuit_vs_classical.csv")
for arm, metric, base, stmt in (
        ("angle", "internal", "logreg_x", "Internal accuracy, angle circuit (co-trained head) against logistic regression"),
        ("amplitude", "novel_recall", "logreg_xhat", "Novel recall, amplitude circuit (co-trained head) against logistic regression"),
        ("amplitude", "kddtest", "logreg_xhat", "KDDTest+ accuracy, amplitude circuit (co-trained head) against logistic regression")):
    g = c[(c.arm == arm) & (c.readout == "head") & (c.metric == metric) & (c.baseline == base) & (c.n >= 2)].sort_values("N")
    add("4.3", stmt + f" ($N = {', '.join(str(n) for n in g.N)}$)", "Paired", "4",
        [(f"N={r.N}", r.p) for r in g.itertuples()], "exp5_circuit_vs_classical.csv")

# ---- 4.3 depth and readout (E5)
d = pd.read_csv(T / "exp6_contrasts.csv")
g = d[d.contrast.str.contains(r"^reps=\d+: linear_cotrained - parity$", regex=True)]
add("4.3", "Internal accuracy, co-trained head minus qubit-0 parity at 1, 3, 5, 9, 17 repetitions", "Paired", "4",
    [(r.contrast.split(":")[0], r.p) for r in g.itertuples()], "exp6_contrasts.csv")
g = d[d.contrast.str.strip() == "cotrained reps=1 - parity reps=17"]
add("4.3", "Co-trained head with 8 parameters against parity with 72 parameters", "Paired", "4",
    [("reps 1 vs 17", r.p) for r in g.itertuples()], "exp6_contrasts.csv")
n = pd.read_csv(T / "exp6_contrasts_novel.csv")
g = n[~n.contrast.str.contains("Spearman")]
add("4.3", "Novel recall, each readout against qubit-0 parity at each depth (15 tests; smallest shown)", "Paired", "4",
    [("min", g.p.min())], "exp6_contrasts_novel.csv")
g = n[n.contrast.str.contains("Spearman")]
add("4.3", "Novel recall against depth, parity and co-trained head", "Spearman", "--",
    [(r.contrast.split(":")[0].strip(), r.p) for r in g.itertuples()], "exp6_contrasts_novel.csv")

# ---- 5.1 amplitude reference against the amplitude circuits (novel recall)
g = c[(c.arm == "amplitude") & (c.readout == "head") & (c.metric == "novel_recall") & (c.baseline == "kernel_amplitude C=1")].sort_values("N")
add("5.1", "Novel recall, amplitude circuit (co-trained head) against its reference ($C = 1$; $N = 4, 8, 16$)", "Paired", "4",
    [(f"N={r.N}", r.p) for r in g.itertuples()], "exp5_circuit_vs_classical.csv")

R = pd.DataFrame(rows)
R.to_csv(T / "pvalue_index.csv", index=False)
lines = []
for (sec, stmt, test, df), g in R.groupby(["section", "statement", "test", "df"], sort=False):
    lines.append(f"\t\t{sec} & {stmt} & {test} & {df} & {', '.join(fmt(p) for p in g.p)} \\\\")
(T / "pvalue_index_rows.tex").write_text("\n".join(lines) + "\n")
print(R.to_string(index=False))
