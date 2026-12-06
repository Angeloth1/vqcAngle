"""
EXPERIMENT 5b -- exp5 at N = 16, angle arm, for seeds 1-4 (paper: E4, 16-qubit angle circuit).

Why
exp5 trained the 16-qubit angle circuit for seed 0 only (in the notebook, ~2.3 h per fit), so the
paper's N = 16 angle numbers had no interval and Figure 5 had no error bar there (Reviewer 1,
comments 1 and 4). This script trains the same circuit for the remaining seeds.

Same protocol as exp5_matched_sweep.py, by construction: it imports that file's AngleArm, train(),
predict() and metrics(), so the objective, the optimiser (COBYLA, 400 evaluations), the 2,000-record
stratified subsample and the theta0 draw are the ones exp5 used. A seed therefore pairs with the
amplitude arm and the references of the same seed in results/exp5_matched.csv (same subsample, same
theta0 draw). Readouts: global parity (plus a frozen head refit once on its weights) and the
co-trained head. Qubit-0 parity is not trained, as in exp5 (light cone of the angle circuit).

One job = one (seed, readout) fit, so jobs can run in parallel, one per core:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python exp5b_angle16_seeds.py --seed 1 --readout head
Before the long runs, a cheap check that this path reproduces the notebook's seed-0 fits
(objective at the stored weights equals the stored loss; theta0 is the documented draw):
    .venv/bin/python exp5b_angle16_seeds.py --check
After the jobs, merge into results/exp5b_angle16_seeds.csv (rows in the format of exp5_angle16.csv);
if seed 0 was re-trained here, the merge also compares its weights with the notebook checkpoint:
    .venv/bin/python exp5b_angle16_seeds.py --merge

Runtime (Ryzen 5 3600): ~2.2-2.4 h per fit when it runs alone; with several fits in parallel each takes longer
(4.7-5.0 h with four at once, ~12.8 h with six; results/logs/exp5b_*.log).

Reproduction (run of 2026-12-05/06, one BLAS thread per process): the seed-0 retrain reproduces the notebook's
global-parity fit exactly (max |theta diff| 0). The co-trained head refits a logistic regression at every
objective evaluation; its last digits depend on the number of BLAS threads, so the COBYLA path diverges from the
notebook's (run with the default threads) and the retrained seed-0 head reaches 0.9625 internal accuracy against
0.9655, within the spread of seeds 1-4 (0.9603-0.9625). The paper keeps the notebook fit as seed 0
(analysis/e5_rows.py); the retrain is used only as this check (analyze_gapfill.py, tables/gapfill_log.txt).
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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import exp5_matched_sweep as E5                               # noqa: E402
from qids.data import load_arrays, subsample                  # noqa: E402
from novel_ref1 import novel_mask_ref1                        # noqa: E402

N = 16
OUT_DIR = ROOT / "results" / "exp5b_angle16"
MERGED = ROOT / "results" / "exp5b_angle16_seeds.csv"


def setup(seed):
    A = load_arrays(n_components=N)
    arm = E5.AngleArm(N)
    E5.check_columns(arm)
    Xtr, ytr = subsample(A.Xtr, A.ytr, E5.M_TRAIN, seed)
    Z = dict(tr=arm.inputs(Xtr), te=arm.inputs(A.Xte), oo=arm.inputs(A.Xood))
    y = dict(tr=ytr, te=A.yte, oo=A.yood)
    return arm, Z, y


def run_job(seed, readout, maxiter):
    nov = novel_mask_ref1()
    arm, Z, y = setup(seed)
    base = dict(N=N, seed=seed, arm=arm.name, source="exp5b", qubits=arm.qubits, params=arm.n_params,
                reps=arm.reps, n_features=len(arm.keep))
    print(f"[seed {seed} {readout}] training, maxiter {maxiter}", flush=True)
    f = E5.train(arm, Z["tr"], y["tr"], readout, seed, maxiter)
    R = {k: arm.readout(Z[k], f["theta"]) for k in Z}
    pred = {k: E5.predict(R[k], readout, f["head"]) for k in R}
    rows = [{**base, "readout": readout, **E5.metrics(pred, y, nov),
             "loss": f["loss"], "evals": f["evals"], "seconds": f["seconds"]}]
    if readout == "global":                                    # frozen weights, head refit once
        head = LogisticRegression(C=1.0, max_iter=2000).fit(R["tr"], y["tr"])
        pred = {k: np.asarray(head.predict(R[k])).astype(int) for k in R}
        rows.append({**base, "readout": "frozen_head_after_global", **E5.metrics(pred, y, nov)})
    rec = dict(theta=f["theta"].tolist(), loss=f["loss"], evals=f["evals"], seconds=f["seconds"],
               head=E5.head_record(f["head"]) if f["head"] is not None else None, rows=rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"s{seed}_{readout}.json").write_text(json.dumps(rec))
    print(f"[seed {seed} {readout}] done in {f['seconds'] / 3600:.2f} h, loss {f['loss']:.6f}, "
          f"internal {rows[0]['internal']:.4f}", flush=True)


def check():
    """Objective at the notebook's stored seed-0 weights must equal the stored loss."""
    arm, Z, y = setup(0)
    worst = 0.0
    for readout in ("global", "head"):
        ck = E5.load_ckpt(f"fit_n16_s0_{'parity' if readout == 'global' else 'head'}")
        th = np.array(ck["theta"])
        R = arm.readout(Z["tr"], th)
        if readout == "global":
            loss = E5.xent(E5.AF.probs_from_z(R[:, -1]), y["tr"])
        else:
            loss = E5.xent(LogisticRegression(C=1.0, max_iter=300).fit(R, y["tr"]).predict_proba(R), y["tr"])
        d = abs(loss - ck["loss"])
        worst = max(worst, d)
        print(f"  seed 0 {readout:6s}: loss at stored weights {loss:.10f}, stored {ck['loss']:.10f}, |diff| {d:.1e}")
    th0 = np.random.default_rng(0).uniform(-0.1, 0.1, arm.n_params)
    print(f"  theta0 (seed 0) first values {np.round(th0[:3], 6)}; n_params {arm.n_params}")
    if worst > 1e-9:
        raise SystemExit(f"path does not reproduce the notebook (|loss diff| {worst:.2e})")
    print("  OK: this path reproduces the notebook's seed-0 objective")


def merge():
    recs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT_DIR.glob("s*_*.json"))}
    rows = [r for rec in recs.values() for r in rec["rows"]]
    df = pd.DataFrame(rows).sort_values(["seed", "readout"])
    df.to_csv(MERGED, index=False)
    print(f"{len(recs)} fits -> {MERGED}")
    for readout, ck in (("global", "fit_n16_s0_parity"), ("head", "fit_n16_s0_head")):
        key = f"s0_{readout}"
        if key in recs:
            nb = E5.load_ckpt(ck)
            d = float(np.abs(np.array(recs[key]["theta"]) - np.array(nb["theta"])).max())
            print(f"  seed 0 {readout}: max |theta - notebook theta| = {d:.2e}, "
                  f"loss {recs[key]['loss']:.10f} vs {nb['loss']:.10f}")
    print(df.pivot_table(index="readout", columns="seed", values="internal").round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--readout", choices=["global", "head"])
    ap.add_argument("--maxiter", type=int, default=400)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.check:
        check()
    elif a.merge:
        merge()
    else:
        if a.seed is None or a.readout is None:
            ap.error("--seed and --readout are required for a training job")
        run_job(a.seed, a.readout, a.maxiter)
    print(f"({time.perf_counter() - t0:.0f}s)")
