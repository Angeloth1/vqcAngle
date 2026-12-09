"""
EXPERIMENT 1c -- Readout on fixed states against joint retraining, with a single-observable control (E1).

Why
Reviewer 3 (comment 2): in E1 the frozen linear head recovers 5.2 of the 11.4 points between qubit-0 parity
and the reference, the co-trained head 9.2. Co-training changes the circuit weights as well as the readout, so
its gain mixes the two; and part of any gain over parity may come only from the decision threshold. This script
adds, on the E1 protocol (amplitude encoding, N = 16, 4 qubits, RealAmplitudes reverse-linear, 5 reps, the full
20,153-record training partition, COBYLA 150 evaluations, five seeds):
  on the frozen parity-trained weights (same fit as exp1_readout.py; parity accuracy reproduced as a check)
    calibrated_q0      logistic regression on the single observable <Z_0> (a fitted threshold and slope)
    calibrated_global  logistic regression on the single observable <Z_0 Z_1 Z_2 Z_3>
  trained jointly
    cotrained_q0       weights trained against a logistic readout of <Z_0> alone, refit at every evaluation:
                       the joint retraining of the co-trained head with the readout restricted to one observable
The other E1 rows (parity, best fixed, frozen and co-trained linear head, MLP) are in results/exp1_readout.csv.

    .venv/bin/python exp1c_readout_controls.py          # -> results/exp1c_readout_controls.csv  (~5 min)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from qids.data import load_arrays                               # noqa: E402
from qids.decoders import ParityDecoder, cross_entropy           # noqa: E402
from qids.fastsim import amplitude_states                        # noqa: E402
from qids.train import init_theta, probs_for, train_fixed        # noqa: E402
from novel_ref1 import novel_mask_ref1                           # noqa: E402

N_QUBITS, REPS, N_OUT, MAXITER = 4, 5, 16, 150
B = np.arange(N_OUT)
Z0 = 1.0 - 2.0 * (B & 1)                                          # (-1)^{b_0}
ZG = 1.0 - 2.0 * (np.array([bin(b).count("1") for b in B]) % 2)  # (-1)^{popcount(b)}
OUT = ROOT / "results" / "exp1c_readout_controls.csv"


def row(seed, mode, readout, clf, F, y, nov):
    p = {k: clf.predict(F[k]) for k in F}
    return dict(seed=seed, mode=mode, readout=readout, train_acc=float((p["tr"] == y["tr"]).mean()),
                internal=float((p["te"] == y["te"]).mean()), kddtest=float((p["oo"] == y["oo"]).mean()),
                novel_recall=float((p["oo"][nov] == 1).mean()))


def main():
    A = load_arrays()
    nov = novel_mask_ref1()
    S = dict(tr=amplitude_states(A.Xtr), te=amplitude_states(A.Xte), oo=amplitude_states(A.Xood))
    y = dict(tr=A.ytr, te=A.yte, oo=A.yood)
    e1 = pd.read_csv(ROOT / "results" / "exp1_readout.csv")
    rows = []
    for seed in range(5):
        t0 = time.perf_counter()
        fit = train_fixed(S["tr"], y["tr"], N_QUBITS, REPS, ParityDecoder(N_OUT, 2), maxiter=MAXITER, seed=seed)
        P = {k: probs_for(S[k], fit.theta, N_QUBITS, REPS) for k in S}
        par = float((ParityDecoder(N_OUT, 2).predict_proba(P["te"]).argmax(1) == y["te"]).mean())
        stored = float(e1[(e1.seed == seed) & (e1["mode"] == "frozen_theta") & (e1.readout == "parity")].internal.iloc[0])
        for name, z in (("calibrated_q0", Z0), ("calibrated_global", ZG)):
            F = {k: (P[k] @ z)[:, None] for k in P}
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(F["tr"], y["tr"])
            rows.append({**row(seed, "frozen_theta", name, clf, F, y, nov),
                         "coef": float(clf.coef_[0, 0]), "intercept": float(clf.intercept_[0])})

        def obj(th):
            z = probs_for(S["tr"], th, N_QUBITS, REPS) @ Z0
            h = LogisticRegression(C=1.0, max_iter=300).fit(z[:, None], y["tr"])
            return cross_entropy(h.predict_proba(z[:, None]), y["tr"])

        res = minimize(obj, init_theta(N_QUBITS, REPS, seed), method="COBYLA", options={"maxiter": MAXITER})
        F = {k: (probs_for(S[k], res.x, N_QUBITS, REPS) @ Z0)[:, None] for k in S}
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(F["tr"], y["tr"])
        rows.append({**row(seed, "cotrained", "cotrained_q0", clf, F, y, nov), "loss": float(res.fun)})
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"  seed {seed}: parity {par:.4f} (stored {stored:.4f})  "
              + "  ".join(f"{r['readout']} {r['internal']:.4f}" for r in rows if r["seed"] == seed)
              + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    print(df.groupby(["mode", "readout"])[["internal", "kddtest", "novel_recall"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
