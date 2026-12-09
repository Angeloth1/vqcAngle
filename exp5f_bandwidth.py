"""
EXPERIMENT 5f -- Sensitivity of the angle-encoded results to the angle scale s (the kernel bandwidth).

Why
Reviewer 3 (comment 4): s = 0.25 was chosen to reproduce the separability AUC of the control study, and the
out-of-distribution result (amplitude encoding recalls more novel attack records) may depend on it. This script
repeats the angle-RY arm of E4 for s in {0.25, 0.5, 1, 2, pi} (the grid of Section 3.1), on the records of E4:
  references  angle-RY fidelity-kernel SVM; for every s, C chosen by five-fold cross-validation on the 2,000
              training records (exp2b grid); and (s, C) chosen jointly by the same cross-validation
              (ties: smaller s, then smaller C). Test data are never used for a choice.
  circuits    angle-RY circuits of E4 at N = 4 and 8 (global parity and co-trained head, 400 COBYLA
              evaluations), at every s != 0.25 (s = 0.25 is results/exp5_matched.csv)
The amplitude arm does not depend on s.

    OMP_NUM_THREADS=2 .venv/bin/python exp5f_bandwidth.py --part refs --N 16
    OMP_NUM_THREADS=2 .venv/bin/python exp5f_bandwidth.py --part circuits --N 8
    .venv/bin/python exp5f_bandwidth.py --merge     # -> results/exp5f_bandwidth.csv
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import exp5_matched_sweep as E5                                 # noqa: E402
from exp2b_reference_c_sweep import C_GRID, choose, cv_scores   # noqa: E402
from qids.data import load_arrays, subsample                    # noqa: E402
from qids.fastsim import fidelity_kernel                        # noqa: E402
from novel_ref1 import novel_mask_ref1                          # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
S_GRID = [0.25, 0.5, 1.0, 2.0, float(np.pi)]
OUT_DIR = ROOT / "results" / "exp5f"


class ScaledAngleArm(E5.AngleArm):
    def __init__(self, N, s):
        super().__init__(N)
        self.s = s

    def inputs(self, X):
        return X * self.s


def metrics(pred, A, nov):
    return dict(internal=float((pred["te"] == A.yte).mean()), kddtest=float((pred["oo"] == A.yood).mean()),
                novel_recall=float((pred["oo"][nov] == 1).mean()))


def refs(N, seeds):
    A = load_arrays(n_components=N)
    nov = novel_mask_ref1()
    rows = []
    for seed in seeds:
        t0 = time.perf_counter()
        Xtr, ytr = subsample(A.Xtr, A.ytr, E5.M_TRAIN, seed)
        cvs = {}
        for s in S_GRID:
            Ktr = fidelity_kernel(Xtr * s, Xtr * s, "angle_ry")
            cv = cv_scores(Ktr, ytr, seed)
            C = choose(cv)
            cvs[s] = (cv[C], C)
            svm = SVC(kernel="precomputed", C=C).fit(Ktr, ytr)
            pred = {k: svm.predict(fidelity_kernel(X * s, Xtr * s, "angle_ry")) for k, X in (("te", A.Xte), ("oo", A.Xood))}
            rows.append(dict(part="refs", N=N, seed=seed, s=s, C=C, cv_acc=cv[C], **metrics(pred, A, nov)))
        best = max(v[0] for v in cvs.values())
        s_cv = min(s for s, v in cvs.items() if v[0] == best)
        for r in rows:
            if r["seed"] == seed and r["N"] == N:
                r["joint_cv_choice"] = (r["s"] == s_cv)
        print(f"  refs N={N} seed {seed}: joint CV picks s = {s_cv:g} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return rows


def circuits(N, seeds):
    A = load_arrays(n_components=N)
    nov = novel_mask_ref1()
    rows = []
    for seed in seeds:
        t0 = time.perf_counter()
        Xtr, ytr = subsample(A.Xtr, A.ytr, E5.M_TRAIN, seed)
        y = dict(tr=ytr, te=A.yte, oo=A.yood)
        for s in S_GRID[1:]:
            arm = ScaledAngleArm(N, s)
            Z = dict(tr=arm.inputs(Xtr), te=arm.inputs(A.Xte), oo=arm.inputs(A.Xood))
            for ro in ("global", "head"):
                f = E5.train(arm, Z["tr"], ytr, ro, seed, 400)
                R = {k: arm.readout(Z[k], f["theta"]) for k in Z}
                pred = {k: E5.predict(R[k], ro, f["head"]) for k in R}
                rows.append(dict(part="circuits", N=N, seed=seed, s=s, readout=ro, **E5.metrics(pred, y, nov),
                                 loss=f["loss"]))
        print(f"  circuits N={N} seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    return rows


def merge():
    df = pd.concat([pd.read_csv(p) for p in sorted(OUT_DIR.glob("*.csv"))])
    df.to_csv(ROOT / "results" / "exp5f_bandwidth.csv", index=False)
    r = df[df.part == "refs"]
    print(r.pivot_table(index=["N", "s"], values=["internal", "kddtest", "novel_recall", "C"]).round(4).to_string())
    print(r[r.joint_cv_choice == True].groupby("N").s.value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["refs", "circuits"])
    ap.add_argument("--N", type=int)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
    else:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        rows = refs(a.N, a.seeds) if a.part == "refs" else circuits(a.N, a.seeds)
        pd.DataFrame(rows).to_csv(OUT_DIR / f"{a.part}_N{a.N}.csv", index=False)
