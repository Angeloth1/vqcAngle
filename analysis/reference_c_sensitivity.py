"""
Sensitivity of the attainable reference to the SVM soft margin C (Reviewer 1, comment 2).

Reads  results/exp2b_c_sweep.csv   (exp2b_reference_c_sweep.py: 13 values of C, and C chosen by five-fold
                                    cross-validation on the 2,000 training records of each seed)
       tables/exp5_all_rows.csv     (analyze_gapfill.py: the trained circuits of E4)
Writes tables/reference_c_summary.csv   reference per setting, encoding and N at C = 1, C = 100 and the CV choice
       tables/reference_c_gaps.csv      reference minus circuit per N, arm and readout, at C = 1, C = 100 and CV,
                                        paired by seed (same 2,000 training records)
       tables/reference_c_log.txt

    .venv/bin/python analysis/reference_c_sensitivity.py
Differences are in accuracy points (x 100) of internal accuracy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from stats_utils import paired                                               # noqa: E402

T = ROOT / "tables"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


d = pd.read_csv(ROOT / "results" / "exp2b_c_sweep.csv")
cv = d[d.cv_choice]

say("=" * 100 + "\nAttainable reference against C (internal accuracy, mean over five seeds)\n" + "=" * 100)
rows = []
for (st, enc, N), g in d.groupby(["setting", "encoding", "N"]):
    c = cv[(cv.setting == st) & (cv.encoding == enc) & (cv.N == N)]
    r = dict(setting=st, encoding=enc, N=N,
             ref_C1=g[g.C == 1.0].internal.mean(), ref_C100=g[g.C == 100.0].internal.mean(),
             ref_cv=c.internal.mean(), ref_cv_sd=c.internal.std(ddof=1),
             cv_C=" ".join(f"{x:g}" for x in sorted(c.C)), n_cv_ge_100=int((c.C >= 100).sum()))
    r["cv_minus_C100_pts"] = 100 * (r["ref_cv"] - r["ref_C100"])
    r["cv_minus_C1_pts"] = 100 * (r["ref_cv"] - r["ref_C1"])
    rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(T / "reference_c_summary.csv", index=False)
say(S.round(4).to_string(index=False))
say(f"\nCV chooses C >= 100 in {int(S.n_cv_ge_100.sum())} of {len(cv)} cases")
x = S[~((S.encoding == "angle_ry") & (S.N == 4))].cv_minus_C100_pts.abs().max()
say(f"|CV - C=100| at most {x:.2f} points except angle-RY at N = 4 "
    f"({', '.join(f'{v:+.2f}' for v in S[(S.encoding == 'angle_ry') & (S.N == 4)].cv_minus_C100_pts)})")
say(f"CV - C=1 in E4: {', '.join(f'{r.encoding} N={r.N}: {r.cv_minus_C1_pts:+.2f}' for r in S[S.setting == 'E4'].itertuples())}")

say("\n" + "=" * 100 + "\nE4: reference minus trained circuit, points (positive = circuit below its reference)\n" + "=" * 100)
e = pd.read_csv(T / "exp5_all_rows.csv")
e4 = d[d.setting == "E4"]
rows = []
for N in (4, 8, 16):
    for arm, enc in (("amplitude", "amplitude"), ("angle", "angle_ry")):
        g = e4[(e4.N == N) & (e4.encoding == enc)]
        refs = {"C=1": g[g.C == 1.0].set_index("seed").internal,
                "C=100": g[g.C == 100.0].set_index("seed").internal,
                "CV": g[g.cv_choice].set_index("seed").internal}
        for ro in ("global", "frozen_head_after_global", "head"):
            c = e[(e.N == N) & (e.arm == arm) & (e.readout == ro)].set_index("seed").internal
            if c.empty:
                continue
            for name, rf in refs.items():
                common = sorted(set(c.index) & set(rf.index))
                a, b = rf.loc[common].to_numpy(), c.loc[common].to_numpy()
                if len(common) >= 2:
                    pr = paired(a, b)
                    rows.append(dict(N=N, arm=arm, readout=ro, reference=name, n=len(common), gap_pts=100 * pr["diff"],
                                     ci_lo=100 * pr["ci"][0], ci_hi=100 * pr["ci"][1], p=pr["p"]))
                else:
                    rows.append(dict(N=N, arm=arm, readout=ro, reference=name, n=len(common),
                                     gap_pts=100 * float(a[0] - b[0]), ci_lo=np.nan, ci_hi=np.nan, p=np.nan))
G = pd.DataFrame(rows)
G.to_csv(T / "reference_c_gaps.csv", index=False)
W = G.pivot_table(index=["N", "arm", "readout"], columns="reference", values="gap_pts")[["C=1", "C=100", "CV"]]
say(W.round(2).to_string())
for name in ("C=1", "C=100", "CV"):
    h = G[(G.reference == name) & (G.readout == "head")]
    p = G[(G.reference == name) & (G.readout == "global")]
    say(f"{name:5s}: global parity leaves {p.gap_pts.min():.1f} to {p.gap_pts.max():.1f} points, "
        f"co-trained head {h.gap_pts.min():.1f} to {h.gap_pts.max():.1f}")

(T / "reference_c_log.txt").write_text("\n".join(LOG) + "\n")
