"""
EXPERIMENT 5d -- Sensitivity of E4 to how the supervised preprocessing is fitted.

Why
Reviewer 3 (comment 5): in qids/data.py the target encoder of the categorical fields is fitted on the 20,153
records of the training partition and then applied to the same records (fit + transform, so the cross-fitting
of scikit-learn's TargetEncoder.fit_transform is bypassed), and it uses the labels of all 20,153 records although
E2, E4 and E5 train on a 2,000-record subsample. The test sets are not affected (the encoder never sees their
labels), but the training representation is. This script re-runs E4 under three preprocessing variants:
  baseline  as in the paper: encoder, scaler and PCA fitted on the 20,153 training records, training records
            encoded in-sample (fit, then transform)
  crossfit  the same, but the training records are encoded out-of-fold (TargetEncoder.fit_transform, 5 folds);
            the scaler and PCA are fitted on these encodings; test records use the encoder fitted on all 20,153
  within    the whole supervised pipeline (target encoder with cross-fitting, scaler, PCA) is fitted on the 2,000
            training records of each seed alone, so 2,000 labels are the entire supervision
The 2,000 training records of a seed are the same records in every variant (same indices). The src_bytes band
is computed as in the paper (equal-frequency edges of the training file, without labels).

Models (E4 protocol of exp5_matched_sweep.py, 400 COBYLA evaluations): amplitude circuits at N = 4, 8, 16 and
angle circuits at N = 4, 8 (the 16-qubit angle circuit is not re-trained), each with global parity, the frozen
head after it, and the co-trained head; fidelity-kernel SVMs (amplitude, angle-RY) with C = 1 and with C chosen
by five-fold cross-validation on the 2,000 training records; logistic regression on x_hat and x.
The baseline variant must reproduce load_arrays() exactly (checked at start-up).

    OMP_NUM_THREADS=2 .venv/bin/python exp5d_preprocessing.py --variant crossfit
    .venv/bin/python exp5d_preprocessing.py --merge          # -> results/exp5d_preprocessing.csv
Runtime: about 30 minutes per variant.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import exp5_matched_sweep as E5                                 # noqa: E402
from exp2b_reference_c_sweep import C_GRID, choose, cv_scores   # noqa: E402
from exp5c_scores import subsample_idx                          # noqa: E402
from qids.data import CATEGORICAL, COLUMNS, _read, load_arrays  # noqa: E402
from qids.fastsim import fidelity_kernel, l2_normalise          # noqa: E402
from novel_ref1 import novel_mask_ref1                          # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
OUT_DIR = ROOT / "results" / "exp5d"
MERGED = ROOT / "results" / "exp5d_preprocessing.csv"
SPLIT_SEED = 42


def raw_parts(seed=SPLIT_SEED):
    """qids.data.load_arrays up to the target encoder, unchanged."""
    here = ROOT / "data"
    d = os.environ.get("QIDS_DATA") or (str(here) if here.is_dir() else ".")
    tr_raw = _read(os.path.join(d, "KDDTrain+_20Percent.txt"))
    te_raw = _read(os.path.join(d, "KDDTest+.txt"))
    codes, edges = pd.qcut(tr_raw["src_bytes"], 3, labels=False, duplicates="drop", retbins=True)
    names = ["low", "med", "high"][: len(edges) - 1]
    tr_raw["src_bytes_band"] = pd.Series(codes, index=tr_raw.index).map(dict(enumerate(names))).astype(str)
    edges[0], edges[-1] = -np.inf, np.inf
    te_raw["src_bytes_band"] = pd.cut(te_raw["src_bytes"], edges, labels=names).astype(str)
    strat = tr_raw["y"].astype(str) + "_" + tr_raw["src_bytes_band"]
    counts = strat.value_counts()
    rare = strat.isin(counts[counts < 2].index)
    idx = np.arange(len(tr_raw))
    tr_idx, te_idx = train_test_split(idx[~rare], test_size=0.2, random_state=seed, stratify=strat[~rare])
    tr_idx = np.concatenate([tr_idx, idx[rare]])
    feats = [c for c in COLUMNS if c not in ("label", "difficulty")] + ["src_bytes_band"]
    num = [c for c in feats if c not in CATEGORICAL]

    def frame(df, rows=None):
        x = df if rows is None else df.iloc[rows]
        return x[num].astype(float).to_numpy(), x[CATEGORICAL].astype(str).to_numpy()

    P = {}
    P["Ntr"], P["Ctr"] = frame(tr_raw, tr_idx)
    P["Nte"], P["Cte"] = frame(tr_raw, te_idx)
    P["Noo"], P["Coo"] = frame(te_raw)
    P["ytr"] = tr_raw["y"].to_numpy()[tr_idx]
    P["yte"] = tr_raw["y"].to_numpy()[te_idx]
    P["yoo"] = te_raw["y"].to_numpy()
    return P


def build(P, variant, N, idx):
    """Training records (the 2,000 of idx), internal test and KDDTest+ in N principal components."""
    Ntr, Ctr, ytr = P["Ntr"], P["Ctr"], P["ytr"]
    enc = TargetEncoder(smooth="auto", random_state=SPLIT_SEED)
    if variant == "baseline":
        enc.fit(Ctr, ytr)
        Etr = enc.transform(Ctr)
    elif variant == "crossfit":
        Etr = enc.fit_transform(Ctr, ytr)
    elif variant == "within":
        Ntr, Ctr, ytr = Ntr[idx], Ctr[idx], ytr[idx]
        Etr = enc.fit_transform(Ctr, ytr)
    else:
        raise ValueError(variant)
    Ftr = np.hstack([Ntr, Etr])
    scal = StandardScaler().fit(Ftr)
    pca = PCA(n_components=N, random_state=SPLIT_SEED).fit(scal.transform(Ftr))
    Xtr = pca.transform(scal.transform(Ftr))
    proj = lambda Nx, Cx: pca.transform(scal.transform(np.hstack([Nx, enc.transform(Cx)])))
    Xtr2 = Xtr if variant == "within" else Xtr[idx]
    return Xtr2, P["ytr"][idx], proj(P["Nte"], P["Cte"]), proj(P["Noo"], P["Coo"]), Xtr


def references(Xtr, ytr, ev, seed, nov, base):
    rows = []
    for arm, enc, f in (("kernel_amplitude", "amplitude", lambda X: X),
                        ("kernel_angle_ry", "angle_ry", lambda X: X * E5.SCALE)):
        Ztr = f(Xtr)
        Ktr = fidelity_kernel(Ztr, Ztr, enc)
        Ccv = choose(cv_scores(Ktr, ytr, seed))
        for name, C in (("C=1", 1.0), ("CV", Ccv)):
            s = SVC(kernel="precomputed", C=C).fit(Ktr, ytr)
            pred = {k: s.predict(fidelity_kernel(f(X), Ztr, enc)) for k, (X, _) in ev.items()}
            rows.append({**base, "arm": arm, "readout": name, "C": C, **scores(pred, ev, nov)})
    for arm, f in (("logreg_xhat", l2_normalise), ("logreg_x", lambda X: X)):
        clf = LogisticRegression(max_iter=2000).fit(f(Xtr), ytr)
        pred = {k: clf.predict(f(X)) for k, (X, _) in ev.items()}
        rows.append({**base, "arm": arm, "readout": "-", **scores(pred, ev, nov)})
    return rows


def scores(pred, ev, nov):
    return dict(internal=float((pred["te"] == ev["te"][1]).mean()),
                kddtest=float((pred["oo"] == ev["oo"][1]).mean()),
                novel_recall=float((pred["oo"][nov] == 1).mean()))


def run(variant, Ns, seeds):
    P = raw_parts()
    nov = novel_mask_ref1()
    if variant == "baseline":                                   # must equal load_arrays()
        A = load_arrays(n_components=16)
        X0 = build(P, "baseline", 16, np.arange(10))[4]
        assert np.allclose(X0, A.Xtr, atol=1e-12), "baseline does not reproduce load_arrays()"
        print("baseline reproduces load_arrays()", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for N in Ns:
        for seed in seeds:
            t0 = time.perf_counter()
            idx = subsample_idx(P["ytr"], E5.M_TRAIN, seed)
            Xtr, ytr, Xte, Xoo, _ = build(P, variant, N, idx)
            ev = dict(te=(Xte, P["yte"]), oo=(Xoo, P["yoo"]))
            base = dict(variant=variant, N=N, seed=seed)
            rows += references(Xtr, ytr, ev, seed, nov, base)
            arms = [E5.AmplitudeArm(N)] + ([E5.AngleArm(N)] if N < 16 else [])
            for arm in arms:
                Z = dict(tr=arm.inputs(Xtr), te=arm.inputs(Xte), oo=arm.inputs(Xoo))
                for ro in ("global", "head"):
                    f = E5.train(arm, Z["tr"], ytr, ro, seed, 400)
                    R = {k: arm.readout(Z[k], f["theta"]) for k in Z}
                    pred = {k: E5.predict(R[k], ro, f["head"]) for k in ("te", "oo")}
                    rows.append({**base, "arm": arm.name, "readout": ro, **scores(pred, ev, nov),
                                 "train_acc": float((E5.predict(R["tr"], ro, f["head"]) == ytr).mean())})
                    if ro == "global":
                        h = LogisticRegression(C=1.0, max_iter=2000).fit(R["tr"], ytr)
                        pred = {k: h.predict(R[k]) for k in ("te", "oo")}
                        rows.append({**base, "arm": arm.name, "readout": "frozen_head_after_global",
                                     **scores(pred, ev, nov)})
            pd.DataFrame(rows).to_csv(OUT_DIR / f"{variant}.csv", index=False)
            print(f"  {variant} N={N} seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)


def merge():
    df = pd.concat([pd.read_csv(p) for p in sorted(OUT_DIR.glob("*.csv"))])
    df.to_csv(MERGED, index=False)
    print(f"{len(df)} rows -> {MERGED}")
    print(df.pivot_table(index=["N", "arm", "readout"], columns="variant", values="internal").round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["baseline", "crossfit", "within"])
    ap.add_argument("--Ns", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
    else:
        run(a.variant, a.Ns, a.seeds)
