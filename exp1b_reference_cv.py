"""
EXPERIMENT 1b -- The reference of E1 with the soft margin C chosen on the training records alone.

Why
Reviewer 3 (comment 1): on the records of E1 (amplitude encoding, N = 16, the full 20,153-record training
partition) the fidelity-kernel SVM reaches 0.970 with C = 1 and 0.984 with C = 100, so the gap of every E1
readout depends on C. This script selects C by five-fold stratified cross-validation on the 20,153 training
records (the internal partition, KDDTest+ and the novel records are never used for the choice; ties go to the
smaller C) over the 13 values of exp2b_reference_c_sweep.py, and scores the SVM refit with every C on all
records of E1. The rows with C = 1 and C = 100 must reproduce tables/reference_full_split.csv.

    .venv/bin/python exp1b_reference_cv.py          # -> results/exp1b_reference_cv.csv
Run with the default number of BLAS threads (see exp2b_reference_c_sweep.py). Peak memory about 7 GB.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from exp2b_reference_c_sweep import C_GRID, choose             # noqa: E402
from qids.data import load_arrays                               # noqa: E402
from qids.fastsim import l2_normalise                           # noqa: E402
from novel_ref1 import novel_mask_ref1                          # noqa: E402

OUT = ROOT / "results" / "exp1b_reference_cv.csv"


def kernel(A, B):
    K = A @ B.T
    np.square(K, out=K)
    return K


def main():
    A = load_arrays(n_components=16)
    nov = novel_mask_ref1()
    Ztr, Zte, Zoo = l2_normalise(A.Xtr), l2_normalise(A.Xte), l2_normalise(A.Xood)
    K = kernel(Ztr, Ztr)
    y = A.ytr

    t0 = time.perf_counter()
    acc = {C: [] for C in C_GRID}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for f, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        Ktt, Kvt = K[np.ix_(tr, tr)], K[np.ix_(va, tr)]
        for C in C_GRID:
            s = SVC(kernel="precomputed", C=C, cache_size=2000).fit(Ktt, y[tr])
            acc[C].append(float((s.predict(Kvt) == y[va]).mean()))
        del Ktt, Kvt
        print(f"  fold {f} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    cv = {C: float(np.mean(v)) for C, v in acc.items()}
    best = choose(cv)

    rows = []
    for C in C_GRID:
        t1 = time.perf_counter()
        svm = SVC(kernel="precomputed", C=C, cache_size=2000).fit(K, y)
        pred = {k: np.concatenate([svm.predict(kernel(Z[lo:lo + 4000], Ztr)) for lo in range(0, len(Z), 4000)])
                for k, Z in (("te", Zte), ("oo", Zoo))}
        rows.append(dict(N=16, encoding="amplitude", C=C, cv_acc=cv[C], cv_choice=(C == best),
                         n_sv=int(svm.n_support_.sum()), train_acc=float((svm.predict(K) == y).mean()),
                         internal=float((pred["te"] == A.yte).mean()),
                         kddtest=float((pred["oo"] == A.yood).mean()),
                         novel_recall=float((pred["oo"][nov] == 1).mean())))
        print(f"  C = {C:>9g}: cv {cv[C]:.4f}  internal {rows[-1]['internal']:.4f}  "
              f"({time.perf_counter() - t1:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"CV picks C = {best:g}; written to {OUT}")

    ref = pd.read_csv(ROOT / "tables" / "reference_full_split.csv")
    for C in (1.0, 100.0):
        a = df[df.C == C].iloc[0]
        b = ref[ref.C == C].iloc[0]
        d = max(abs(a[k] - b[k]) for k in ("internal", "kddtest", "novel_recall"))
        print(f"  C = {C:g} against tables/reference_full_split.csv: max |diff| {d:.2e}")


if __name__ == "__main__":
    main()
