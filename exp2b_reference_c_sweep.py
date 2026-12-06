"""
EXPERIMENT 2b -- How the attainable reference depends on the SVM soft margin C (paper: E2 and E4 references).

Why
The paper reports the fidelity-kernel SVM reference at two fixed values, C = 1 (scikit-learn default)
and C = 100 (close to the hard-margin limit), chosen before any result. Reviewer 1 (comment 2) asked how
C was chosen and how it affects the reference and the gap to the trained circuits. This script
  * sweeps C over 13 values from 1e-2 to 1e4 (half decades), scoring each on the experiment's own test records;
  * selects C by five-fold stratified cross-validation on the 2,000 training records alone (test data
    never used; ties go to the smaller C), and scores the SVM refit with that C.

Same records as the original experiments, by construction:
  E2  -- exp2_geometry_ceiling.py: 16 PCs, first N columns, 2,000 training records (seed) and 2,000
         internal test records (seed + 100); encodings amplitude, angle-RY, angle-phase.
  E4  -- exp5_matched_sweep.py: N PCs, the same 2,000 training records as the circuits of that seed;
         scored on the full internal partition, KDDTest+ and the 3,752 novel records; amplitude and angle-RY.
The C = 1 and C = 100 rows must reproduce results/exp2_geometry.csv, results/exp2_C100.csv and the
kernel rows of results/exp5_matched.csv exactly (checked by --check-repro after the runs).

Run with the default number of BLAS threads (12 on the machine used), as the original experiments were: the
amplitude kernel is a matrix product whose last-digit rounding depends on the thread count, and with one thread
up to 13 of the 22,544 KDDTest+ predictions of the amplitude references differ from the original files.

    .venv/bin/python exp2b_reference_c_sweep.py --setting E4 --N 16
    .venv/bin/python exp2b_reference_c_sweep.py --merge          # -> results/exp2b_c_sweep.csv
    .venv/bin/python exp2b_reference_c_sweep.py --check-repro    # C = 1, 100 against the original files
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from qids.data import angle_scale, load_arrays, subsample      # noqa: E402
from qids.fastsim import fidelity_kernel                       # noqa: E402
from novel_ref1 import novel_mask_ref1                         # noqa: E402

C_GRID = [float(c) for c in np.round(np.logspace(-2, 4, 13), 6)]
SEEDS = [0, 1, 2, 3, 4]
M = 2000
SCALE = 0.25                     # angle scale of exp2 and exp5
OUT_DIR = ROOT / "results" / "exp2b"
MERGED = ROOT / "results" / "exp2b_c_sweep.csv"


def cv_scores(K, y, seed):
    """Mean five-fold accuracy for every C, on the training kernel only."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    acc = {C: [] for C in C_GRID}
    for tr, va in skf.split(np.zeros(len(y)), y):
        for C in C_GRID:
            s = SVC(kernel="precomputed", C=C).fit(K[np.ix_(tr, tr)], y[tr])
            acc[C].append(float((s.predict(K[np.ix_(va, tr)]) == y[va]).mean()))
    return {C: float(np.mean(v)) for C, v in acc.items()}


def choose(cv):
    best = max(cv.values())
    return min(C for C, v in cv.items() if v == best)


def run_e2(N, seeds):
    A = load_arrays()                       # exp2: 16 PCs, first N columns used
    rows = []
    for seed in seeds:
        Xtr, ytr = subsample(A.Xtr, A.ytr, M, seed)
        Xte, yte = subsample(A.Xte, A.yte, M, seed + 100)
        Xa_tr, Xa_te = angle_scale(Xtr, Xte, mode="raw", scale=SCALE, seed=seed)
        for enc in ("amplitude", "angle_ry", "angle_phase"):
            Atr = Xtr[:, :N] if enc == "amplitude" else Xa_tr[:, :N]
            Ate = Xte[:, :N] if enc == "amplitude" else Xa_te[:, :N]
            Ktr, Kte = fidelity_kernel(Atr, Atr, enc), fidelity_kernel(Ate, Atr, enc)
            cv = cv_scores(Ktr, ytr, seed)
            for C in C_GRID:
                s = SVC(kernel="precomputed", C=C).fit(Ktr, ytr)
                rows.append(dict(setting="E2", N=N, seed=seed, encoding=enc, C=C, cv_acc=cv[C],
                                 internal=float(s.score(Kte, yte)), n_sv=int(s.n_support_.sum()),
                                 cv_choice=(C == choose(cv))))
            print(f"  E2 N={N} seed {seed} {enc}: CV picks C = {choose(cv):g}", flush=True)
    return rows


def run_e4(N, seeds, chunk=4000):
    A = load_arrays(n_components=N)         # exp5: N PCs
    nov = novel_mask_ref1()
    rows = []
    for seed in seeds:
        Xtr, ytr = subsample(A.Xtr, A.ytr, M, seed)
        for enc, f in (("amplitude", lambda X: X), ("angle_ry", lambda X: X * SCALE)):
            Ztr = f(Xtr)
            Ktr = fidelity_kernel(Ztr, Ztr, enc)
            cv = cv_scores(Ktr, ytr, seed)
            svms = {C: SVC(kernel="precomputed", C=C).fit(Ktr, ytr) for C in C_GRID}
            pred = {}
            for key, X in (("te", A.Xte), ("oo", A.Xood)):
                Z, parts = f(X), {C: [] for C in C_GRID}
                for lo in range(0, len(Z), chunk):
                    K = fidelity_kernel(Z[lo:lo + chunk], Ztr, enc)
                    for C, s in svms.items():
                        parts[C].append(s.predict(K))
                pred[key] = {C: np.concatenate(p) for C, p in parts.items()}
            for C, s in svms.items():
                rows.append(dict(setting="E4", N=N, seed=seed, encoding=enc, C=C, cv_acc=cv[C],
                                 internal=float((pred["te"][C] == A.yte).mean()),
                                 kddtest=float((pred["oo"][C] == A.yood).mean()),
                                 novel_recall=float((pred["oo"][C][nov] == A.yood[nov]).mean()),
                                 n_sv=int(s.n_support_.sum()), cv_choice=(C == choose(cv))))
            print(f"  E4 N={N} seed {seed} {enc}: CV picks C = {choose(cv):g}", flush=True)
    return rows


def check_repro():
    d = pd.read_csv(MERGED)
    worst = 0.0
    e2 = pd.concat([pd.read_csv(ROOT / "results" / "exp2_geometry.csv"), pd.read_csv(ROOT / "results" / "exp2_C100.csv")])
    for _, r in e2.iterrows():
        m = d[(d.setting == "E2") & (d.N == r.N) & (d.seed == r.seed) & (d.encoding == r.encoding) & (d.C == r.C)]
        worst = max(worst, abs(float(m.internal.iloc[0]) - r.kernel_svm_acc))
    e5 = pd.read_csv(ROOT / "results" / "exp5_matched.csv")
    e5 = e5[e5.arm.str.startswith("kernel_")]
    for _, r in e5.iterrows():
        enc, C = r.arm.replace("kernel_", ""), float(r.readout.split("=")[1])
        m = d[(d.setting == "E4") & (d.N == r.N) & (d.seed == r.seed) & (d.encoding == enc) & (d.C == C)]
        for k in ("internal", "kddtest", "novel_recall"):
            worst = max(worst, abs(float(m[k].iloc[0]) - r[k]))
    print(f"C = 1 and C = 100 against the original result files: max |diff| = {worst:.2e}")
    if worst > 1e-12:
        raise SystemExit("sweep does not reproduce the original references")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["E2", "E4"])
    ap.add_argument("--N", type=int, choices=[4, 8, 16])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--check-repro", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.merge:
        df = pd.concat([pd.read_csv(p) for p in sorted(OUT_DIR.glob("*.csv"))])
        df.to_csv(MERGED, index=False)
        print(f"{len(df)} rows -> {MERGED}")
    elif a.check_repro:
        check_repro()
    else:
        if a.setting is None or a.N is None:
            ap.error("--setting and --N are required")
        rows = (run_e2 if a.setting == "E2" else run_e4)(a.N, a.seeds)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"{a.setting}_N{a.N}" + ("" if a.seeds == SEEDS else "_s" + "-".join(map(str, a.seeds)))
        pd.DataFrame(rows).to_csv(OUT_DIR / f"{tag}.csv", index=False)
    print(f"({time.perf_counter() - t0:.0f}s)")
