"""
EXPERIMENT 5c -- Record-level scores of every E4 model, for error rates and record-level comparisons.

Why
Reviewer 3 (comments 4, 6 and 7) asks for results that the stored accuracies cannot give: recall per attack
type, false-positive rates on the normal KDDTest+ traffic, recall at a common false-positive rate with the
threshold chosen on validation data, and a record-level comparison with a nearest-neighbour rule. All of these
need a continuous score per record. This script recomputes the scores of the models of E4 from their stored
weights; nothing is trained except the frozen heads (refit once, as in exp5) and the references.

Records, per N and seed (the protocol of exp5_matched_sweep.py):
  train   the 2,000-record stratified subsample of the seed (the circuits' training records)
  val     the other 18,153 records of the training partition: never used for training, used here only to
          choose decision thresholds
  te      the internal test partition (5,039)
  oo      KDDTest+ (22,544), with the 3,752 novel records of [1] (novel_ref1)
Models, scores (positive = attack):
  circuits  amplitude and angle arms, readouts q0 (not for the 16-qubit angle circuit), global parity
            (score -<Z_S>), frozen head after global parity (refit once) and co-trained head (stored weights)
            weights: results/exp5_thetas.json; 16-qubit angle circuit: notebook/ckpt (seed 0) and
            results/exp5b_angle16/ (seeds 1-4)
  kernels   fidelity-kernel SVM, amplitude and angle-RY, C = 1 and the C chosen by cross-validation
            (results/exp2b_c_sweep.csv); decision function
  logreg    logistic regression on x_hat and on x; decision function
  nn        label of the most similar training record under each fidelity kernel (1-nearest neighbour)
Check: the sign of every circuit score reproduces the stored predictions (internal accuracy of
tables/exp5_all_rows.csv); the differences are printed.

    .venv/bin/python exp5c_scores.py --N 16 --seeds 1     # one N, some seeds per process
Writes results/exp5c_scores/N{N}_s{seed}.npz (float32 scores). Runtime: N = 4, 8 a few minutes; N = 16 about
2 hours per seed with the five seeds and other jobs running at once (the 16-qubit angle circuit on 45,736 records,
twice); the times in results/logs/exp5c_scores_N16_s*.log include about 2.3 hours during which the runs were paused.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import exp5_matched_sweep as E5                                 # noqa: E402
from qids.data import load_arrays, subsample                    # noqa: E402
from qids.fastsim import fidelity_kernel, l2_normalise          # noqa: E402

OUT_DIR = ROOT / "results" / "exp5c_scores"
THETAS = json.loads((ROOT / "results" / "exp5_thetas.json").read_text())
CSWEEP = pd.read_csv(ROOT / "results" / "exp2b_c_sweep.csv")
ROWS = pd.read_csv(ROOT / "tables" / "exp5_all_rows.csv")


def subsample_idx(y, n=2000, seed=0):
    """Indices drawn by qids.data.subsample (same generator, same calls)."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        pool = np.flatnonzero(y == c)
        k = int(round(n * len(pool) / len(y)))
        idx.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    idx = np.concatenate(idx)
    rng.shuffle(idx)
    return idx


def fits(N, seed, arm):
    """Stored fits {readout: dict(theta, head)} of one arm."""
    out = {}
    if arm == "angle" and N == 16:
        if seed == 0:
            for ro, ck in (("global", "fit_n16_s0_parity"), ("head", "fit_n16_s0_head")):
                c = E5.load_ckpt(ck)
                out[ro] = dict(theta=np.array(c["theta"]), head=c.get("head"))
        else:
            for ro in ("global", "head"):
                c = json.loads((ROOT / "results" / "exp5b_angle16" / f"s{seed}_{ro}.json").read_text())
                out[ro] = dict(theta=np.array(c["theta"]), head=c.get("head"))
        return out
    for ro in ("q0", "global", "head"):
        c = THETAS[f"N{N}_s{seed}_{arm}_{ro}"]
        out[ro] = dict(theta=np.array(c["theta"]), head=c.get("head"))
    return out


def kernel_scores(Ztr, ytr, Zs, enc, Cs, chunk=4000):
    """Decision functions of the SVMs and the 1-NN label, for each set in Zs."""
    Ktr = fidelity_kernel(Ztr, Ztr, enc)
    svms = {C: SVC(kernel="precomputed", C=C).fit(Ktr, ytr) for C in Cs}
    out = {C: {} for C in Cs}
    nn = {}
    for key, Z in Zs.items():
        parts = {C: [] for C in Cs}
        nnp = []
        for lo in range(0, len(Z), chunk):
            K = fidelity_kernel(Z[lo:lo + chunk], Ztr, enc)
            for C, s in svms.items():
                parts[C].append(s.decision_function(K))
            nnp.append(ytr[K.argmax(axis=1)])
        for C in Cs:
            out[C][key] = np.concatenate(parts[C])
        nn[key] = np.concatenate(nnp)
    return out, nn


def run(N, seed):
    t0 = time.perf_counter()
    A = load_arrays(n_components=N)
    idx = subsample_idx(A.ytr, E5.M_TRAIN, seed)
    Xs, ys = subsample(A.Xtr, A.ytr, E5.M_TRAIN, seed)
    assert np.array_equal(A.Xtr[idx], Xs) and np.array_equal(A.ytr[idx], ys)
    val = np.setdiff1d(np.arange(len(A.ytr)), idx)
    X = dict(tr=A.Xtr[idx], val=A.Xtr[val], te=A.Xte, oo=A.Xood)
    y = dict(tr=A.ytr[idx], val=A.ytr[val], te=A.yte, oo=A.yood)
    S = {}                                                      # model -> set -> score
    check = []

    for arm in (E5.AmplitudeArm(N), E5.AngleArm(N)):
        Z = {k: arm.inputs(v) for k, v in X.items()}
        F = fits(N, seed, arm.name)
        for ro, f in F.items():
            R = {k: arm.readout(Z[k], f["theta"]) for k in Z}
            if ro == "q0":
                S[f"{arm.name}|q0"] = {k: -R[k][:, 0] for k in R}
            elif ro == "global":
                S[f"{arm.name}|global"] = {k: -R[k][:, -1] for k in R}
                h = LogisticRegression(C=1.0, max_iter=2000).fit(R["tr"], y["tr"])
                S[f"{arm.name}|frozen_head_after_global"] = {k: h.decision_function(R[k]) for k in R}
            else:
                coef, b0 = np.array(f["head"]["coef"]), np.array(f["head"]["intercept"])
                S[f"{arm.name}|head"] = {k: (R[k] @ coef.T + b0).ravel() for k in R}
        print(f"  N={N} seed {seed} {arm.name} done ({time.perf_counter() - t0:.0f}s)", flush=True)

    nn = {}
    for enc, f in (("amplitude", lambda v: v), ("angle_ry", lambda v: v * E5.SCALE)):
        c = CSWEEP[(CSWEEP.setting == "E4") & (CSWEEP.N == N) & (CSWEEP.seed == seed) &
                   (CSWEEP.encoding == enc) & CSWEEP.cv_choice]
        Ccv = float(c.C.iloc[0])
        Z = {k: f(v) for k, v in X.items()}
        sc, nn[enc] = kernel_scores(Z["tr"], y["tr"], {k: Z[k] for k in ("tr", "val", "te", "oo")}, enc,
                                    sorted({1.0, Ccv}))
        S[f"kernel_{enc}|C=1"] = sc[1.0]
        S[f"kernel_{enc}|CV"] = sc[Ccv]
    for name, f in (("logreg_xhat", l2_normalise), ("logreg_x", lambda v: v)):
        clf = LogisticRegression(max_iter=2000).fit(f(X["tr"]), y["tr"])
        S[f"{name}|-"] = {k: clf.decision_function(f(X[k])) for k in X}

    for model, s in S.items():                                  # signs against the stored accuracies
        arm, ro = model.split("|")
        stored = ROWS[(ROWS.N == N) & (ROWS.seed == seed) & (ROWS.arm == arm) & (ROWS.readout == ro)]
        if len(stored) == 1:
            acc = float(((s["te"] > 0).astype(int) == y["te"]).mean())
            check.append(f"{model}: internal {acc:.4f} vs stored {stored.internal.iloc[0]:.4f} "
                         f"(diff {acc - stored.internal.iloc[0]:+.4f})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {f"{m}|{k}": v.astype(np.float32) for m, s in S.items() for k, v in s.items()}
    arrays.update({f"y|{k}": v.astype(np.int8) for k, v in y.items()})
    arrays.update({f"nn_{enc}|{k}": v.astype(np.int8) for enc, d in nn.items() for k, v in d.items()})
    arrays["idx_train"], arrays["idx_val"] = idx.astype(np.int32), val.astype(np.int32)
    np.savez_compressed(OUT_DIR / f"N{N}_s{seed}.npz", **arrays)
    print(f"  N={N} seed {seed} written ({time.perf_counter() - t0:.0f}s)\n    " + "\n    ".join(check), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    for s in a.seeds:
        run(a.N, s)
