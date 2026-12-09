"""
EXPERIMENT 7 -- Finite-shot readout with both readouts on the same records and shot budgets (paper: E6).

Why
Reviewer 3 (comment 8): in E6 (notebook/vqc_ceiling_and_shots.ipynb) the parity readout was sampled on 2,000
records with 20 draws per budget and the co-trained head on 500 records with 5 draws, so the two shot curves are
not comparable. This script reads the same seed-0 angle-encoded circuits of E6 (N = 8 and 16; weights in
notebook/ckpt) on the same 2,000 evaluation records (the notebook's internal-test subsample), with the same
budgets (10^2, 10^3, 10^4, 10^5 shots) and the same number of draws (20) for both readouts. In each draw every
record is measured `shots` times in the computational basis; the parity readout uses the sampled global parity,
the head uses every one of its |S| <= 2 strings and the global parity estimated from the same samples, with the
stored head weights. Reported per readout and budget: exact accuracy, mean sampled accuracy, the accuracy deficit
(exact minus sampled) with its SD over draws and a 95% interval (t over the 20 draws).

    .venv/bin/python exp7_shots_matched.py        # -> results/exp7_shots_matched.csv  (~20 min)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebook"))
import angle_fast_v2 as AF                                      # noqa: E402
from qids.data import load_arrays, subsample                    # noqa: E402

CK = ROOT / "notebook" / "ckpt"
CFG = dict(reps=2, angle_scale=0.25, m_train=2000, m_eval=2000, max_weight=2, seed=0)
SHOTS = [100, 1000, 10_000, 100_000]
DRAWS = 20
OUT = ROOT / "results" / "exp7_shots_matched.csv"


def ck(name):
    obj = np.load(CK / f"{name}.npz", allow_pickle=True)["obj"]
    return obj.item() if obj.ndim == 0 else list(obj)


def z_matrix(n, keep):
    b = np.arange(2 ** n)
    pc = np.array([bin(i).count("1") for i in range(2 ** n)], dtype=np.int8)
    return np.stack([1.0 - 2.0 * (pc[b & int(S)] % 2) for S in keep], axis=1)


def sampled_features(P, H, shots, rng):
    cdf = np.cumsum(P, axis=1)
    cdf /= cdf[:, -1:]
    out = np.empty((len(P), H.shape[1]))
    K = P.shape[1]
    for i in range(len(P)):
        b = np.searchsorted(cdf[i], rng.random(shots))
        np.minimum(b, K - 1, out=b)
        out[i] = np.bincount(b, minlength=K) @ H / shots
    return out


def main():
    rows = []
    for n in (8, 16):
        t0 = time.perf_counter()
        D = load_arrays(n_components=n)
        Xb, yb = subsample(D.Xte * CFG["angle_scale"], D.yte, CFG["m_eval"], CFG["seed"] + 100)
        keep, _ = AF.readout_index(n, CFG["max_weight"])
        H = z_matrix(n, keep)
        fp, fh = ck(f"fit_n{n}_s0_parity"), ck(f"fit_n{n}_s0_head")
        coef, b0 = np.array(fh["head"]["coef"]), np.array(fh["head"]["intercept"])
        readouts = {
            "global_parity": (np.array(fp["theta"]), lambda F: (F[:, -1] < 0).astype(int)),
            "cotrained_head": (np.array(fh["theta"]), lambda F: ((F @ coef.T + b0).ravel() > 0).astype(int)),
        }
        for name, (th, decide) in readouts.items():
            P = AF.forward_probs(Xb, th, CFG["reps"], max_bytes=4_000_000_000)
            Fx = P @ H
            assert np.allclose(Fx, AF.forward_readout(Xb, th, CFG["reps"], keep=keep), atol=1e-9)
            exact = float((decide(Fx) == yb).mean())
            for s in SHOTS:
                acc = []
                for r in range(DRAWS):
                    rng = np.random.default_rng([20261206, n, s, r])
                    acc.append(float((decide(sampled_features(P, H, s, rng)) == yb).mean()))
                d = 100 * (exact - np.array(acc))
                half = stats.t.ppf(0.975, DRAWS - 1) * d.std(ddof=1) / np.sqrt(DRAWS)
                rows.append(dict(n=n, readout=name, shots=s, draws=DRAWS, records=len(yb), exact=exact,
                                 sampled_mean=float(np.mean(acc)), deficit_pts=float(d.mean()),
                                 deficit_sd=float(d.std(ddof=1)), ci_lo=float(d.mean() - half),
                                 ci_hi=float(d.mean() + half)))
                print(f"  n={n} {name:15s} shots {s:>6d}: exact {exact:.4f}  sampled {np.mean(acc):.4f}  "
                      f"deficit {d.mean():+.2f} pts [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]  "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
            del P
            pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
