"""
Figure and table values of the revised manuscript that use the reference with C chosen by cross-validation.

Prints, as pgfplots coordinates (mean +- SD over five seeds), the reference values of Figures 3b, 5, 6 and 7 and
the reference rows of Table 3, with C chosen by five-fold cross-validation on the training records
(results/exp2b_c_sweep.csv, results/exp1b_reference_cv.csv).

    .venv/bin/python analysis/r3_figure_data.py      # -> tables/r3_figure_data.txt
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CS = pd.read_csv(ROOT / "results" / "exp2b_c_sweep.csv")
cv = CS[CS.cv_choice]
out = []


def coords(g, metric):
    s = g.groupby("N")[metric].agg(["mean", "std"])
    return " ".join(f"({N}, {r['mean']:.4f}) +- (0, {r['std']:.4f})" for N, r in s.iterrows())


for enc in ("amplitude", "angle_ry", "angle_phase"):
    out.append(f"Fig 3b  E2 reference (CV) {enc:11s}: " + coords(cv[(cv.setting == "E2") & (cv.encoding == enc)], "internal"))
for enc in ("amplitude", "angle_ry"):
    g = cv[(cv.setting == "E4") & (cv.encoding == enc)]
    out.append(f"Fig 5   E4 reference (CV) {enc:11s}: " + coords(g, "internal"))
    out.append(f"Fig 6   E4 reference (CV) novel {enc:5s}: " + coords(g, "novel_recall"))
    s = g.groupby("N")[["internal", "kddtest", "novel_recall"]].mean()
    out.append(f"Table 3 reference (CV) {enc}: internal " + " & ".join(f"{v:.3f}" for v in s.internal)
               + " | KDDTest+ " + " & ".join(f"{v:.3f}" for v in s.kddtest))
    out.append(f"        CV choices of C {enc}: " + "; ".join(f"N={N}: " + ", ".join(f"{c:g}" for c in sorted(x.C))
                                                         for N, x in g.groupby("N")))
g = cv[(cv.setting == "E4") & (cv.encoding == "amplitude") & (cv.N == 16)]
out.append(f"Fig 7   E4 amplitude reference N=16 (CV): {g.internal.mean():.4f}")
p = ROOT / "results" / "exp1b_reference_cv.csv"
if p.exists():
    e1 = pd.read_csv(p)
    r = e1[e1.cv_choice].iloc[0]
    out.append(f"Fig 4   E1 reference (CV): C = {r.C:g}, internal {r.internal:.4f}, KDDTest+ {r.kddtest:.4f}, novel {r.novel_recall:.4f}")
print("\n".join(out))
(ROOT / "tables" / "r3_figure_data.txt").write_text("\n".join(out) + "\n")
