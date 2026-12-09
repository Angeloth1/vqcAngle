"""
EXPERIMENT 6b -- Optimizer-budget sensitivity of the depth sweep (E5).

Why
Reviewer 3 (comment 2): the claim that the depth plateau of the control study is a readout plateau needs a check
that the parity circuits do not stop improving only because the COBYLA budget, max(150, 24 (reps + 1)), runs out.
This script repeats E5 (exp6_depth_readout.py: 2,000-record subsample, RealAmplitudes reverse-linear on 4 qubits,
reps in {1, 3, 5, 9, 17}, five seeds) with the budget multiplied by 2 and by 4, for the parity readout (with
best fixed and frozen linear head on its weights) and the co-trained linear head. Multiplier 1 is
results/exp6_depth_readout.csv.

    OMP_NUM_THREADS=2 .venv/bin/python exp6b_budget.py --mult 2     # -> results/exp6b/budget_x2.csv
    .venv/bin/python exp6b_budget.py --merge                         # -> results/exp6b_budget.csv
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from exp6_depth_readout import N_OUT, N_QUBITS, scores          # noqa: E402
from qids.data import load_arrays, subsample                    # noqa: E402
from qids.decoders import BestFixedDecoder, LinearDecoder, ParityDecoder   # noqa: E402
from qids.fastsim import amplitude_states, n_params             # noqa: E402
from qids.train import probs_for, train_cotrain_linear, train_fixed        # noqa: E402
from novel_ref1 import novel_mask_ref1                          # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
OUT_DIR = ROOT / "results" / "exp6b"


def run(mult, seeds, reps_grid):
    A = load_arrays()
    Ste, Soo = amplitude_states(A.Xte), amplitude_states(A.Xood)
    nov = novel_mask_ref1()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        t0 = time.perf_counter()
        Xtr, ytr = subsample(A.Xtr, A.ytr, 2000, seed)
        Str = amplitude_states(Xtr)
        for reps in reps_grid:
            it = mult * max(150, 6 * N_QUBITS * (reps + 1))
            base = dict(mult=mult, seed=seed, reps=reps, params=n_params(N_QUBITS, reps), maxiter=it)
            fit = train_fixed(Str, ytr, N_QUBITS, reps, ParityDecoder(N_OUT, 2), maxiter=it, seed=seed)
            Ptr, Pte, Poo = (probs_for(S, fit.theta, N_QUBITS, reps) for S in (Str, Ste, Soo))
            for name, dec in (("parity", ParityDecoder(N_OUT, 2)), ("best_fixed", BestFixedDecoder(N_OUT)),
                              ("linear_frozen", LinearDecoder(N_OUT))):
                dec.fit(Ptr, ytr)
                rows.append({**base, "readout": name,
                             **scores(dec.predict_proba, Ptr, ytr, Pte, A.yte, Poo, A.yood, nov),
                             "loss": fit.loss, "evals": fit.n_eval})
            cofit, head = train_cotrain_linear(Str, ytr, N_QUBITS, reps, maxiter=it, seed=seed)
            P2 = [probs_for(S, cofit.theta, N_QUBITS, reps) for S in (Str, Ste, Soo)]
            rows.append({**base, "readout": "linear_cotrained",
                         **scores(head.predict_proba, P2[0], ytr, P2[1], A.yte, P2[2], A.yood, nov),
                         "loss": cofit.loss, "evals": cofit.n_eval})
        pd.DataFrame(rows).to_csv(OUT_DIR / f"budget_x{mult}.csv", index=False)
        print(f"  x{mult} seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)


def merge():
    base = pd.read_csv(ROOT / "results" / "exp6_depth_readout.csv").assign(mult=1)
    df = pd.concat([base] + [pd.read_csv(p) for p in sorted(OUT_DIR.glob("budget_x*.csv"))])
    df.to_csv(ROOT / "results" / "exp6b_budget.csv", index=False)
    print(df.pivot_table(index=["readout", "reps"], columns="mult", values="internal").round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mult", type=int)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 3, 5, 9, 17])
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge() if a.merge else run(a.mult, a.seeds, a.reps)
