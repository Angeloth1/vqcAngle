"""
EXPERIMENT 5e -- Readout-size control for the matched comparison (E4).

Why
Reviewer 3 (comment 3) and Reviewer 4: E4 matches the circuit parameters (3N in both arms), but the linear head
reads the Pauli-Z strings with |S| <= 2 plus the global parity, so its size follows the qubit count: 3, 7, 11
features for amplitude encoding and 11, 37, 137 for angle encoding (N = 4, 8, 16). Including the head and its
intercept the models have 16/24, 32/62 and 60/186 parameters. This script trains the angle-encoded circuits of
E4 at N = 4 and 8 with heads restricted in size:
  matched   as many features as the amplitude head at the same N: Z on qubits 0..k-2 and the global parity
            (k = 3 at N = 4, k = 7 at N = 8), so head and total parameter counts equal those of amplitude
  single    the single-qubit strings Z_0..Z_{N-1} and the global parity (N + 1 features)
each co-trained (head refit at every evaluation) and frozen (head refit once on the weights of the global-parity
fit of exp5, results/exp5_thetas.json). Protocol, seeds, records and optimiser are those of exp5_matched_sweep.py.

    OMP_NUM_THREADS=2 .venv/bin/python exp5e_head_size.py      # -> results/exp5e_head_size.csv  (~10 min)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import exp5_matched_sweep as E5                                 # noqa: E402
from qids.data import load_arrays, subsample                    # noqa: E402
from novel_ref1 import novel_mask_ref1                          # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
OUT = ROOT / "results" / "exp5e_head_size.csv"
THETAS = json.loads((ROOT / "results" / "exp5_thetas.json").read_text())
K_AMP = {4: 3, 8: 7, 16: 11}


class RestrictedAngleArm(E5.AngleArm):
    def __init__(self, N, keep):
        super().__init__(N)
        self.keep = np.asarray(keep)


def keeps(N):
    full = (1 << N) - 1
    k = K_AMP[N]
    return {"matched": [1 << q for q in range(k - 1)] + [full],
            "single": [1 << q for q in range(N)] + [full]}


def main():
    nov = novel_mask_ref1()
    rows = []
    for N in (4, 8):
        A = load_arrays(n_components=N)
        for seed in range(5):
            t0 = time.perf_counter()
            Xtr, ytr = subsample(A.Xtr, A.ytr, E5.M_TRAIN, seed)
            y = dict(tr=ytr, te=A.yte, oo=A.yood)
            for name, keep in keeps(N).items():
                arm = RestrictedAngleArm(N, keep)
                E5.check_columns(arm)
                Z = dict(tr=arm.inputs(Xtr), te=arm.inputs(A.Xte), oo=arm.inputs(A.Xood))
                base = dict(N=N, seed=seed, arm="angle", head=name, n_features=len(keep),
                            params_total=arm.n_params + len(keep) + 1)
                f = E5.train(arm, Z["tr"], ytr, "head", seed, 400)
                R = {k: arm.readout(Z[k], f["theta"]) for k in Z}
                pred = {k: E5.predict(R[k], "head", f["head"]) for k in R}
                rows.append({**base, "readout": "head", **E5.metrics(pred, y, nov), "loss": f["loss"]})
                th = np.array(THETAS[f"N{N}_s{seed}_angle_global"]["theta"])
                R = {k: arm.readout(Z[k], th) for k in Z}
                h = LogisticRegression(C=1.0, max_iter=2000).fit(R["tr"], ytr)
                pred = {k: np.asarray(h.predict(R[k])).astype(int) for k in R}
                rows.append({**base, "readout": "frozen_head_after_global", **E5.metrics(pred, y, nov)})
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"  N={N} seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    print(df.pivot_table(index=["N", "readout"], columns="head", values="internal").round(4).to_string())


if __name__ == "__main__":
    main()
