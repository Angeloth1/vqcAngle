"""
EXPERIMENT 5g -- Stronger classical baselines on the inputs of E4.

Why
Reviewer 4: the statement that the circuits show no quantum advantage rests on logistic regression and on the
kernel SVM; stronger classical models should be compared too. This script trains, on exactly the 2,000 training
records of each seed of E4 and on the same N principal components x:
  gboost  histogram gradient boosting (scikit-learn HistGradientBoostingClassifier)
  mlp     a multilayer perceptron (scikit-learn MLPClassifier, early stopping on a 10% split of the 2,000)
  rbf     an SVM with a Gaussian kernel on x
Hyperparameters are chosen by five-fold stratified cross-validation on the 2,000 training records alone (grids
below); test data are never used. Scored like E4: internal partition, KDDTest+, the 3,752 novel records.

    OMP_NUM_THREADS=2 .venv/bin/python exp5g_classical_baselines.py      # -> results/exp5g_classical_baselines.csv
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from qids.data import load_arrays, subsample                    # noqa: E402
from novel_ref1 import novel_mask_ref1                          # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
OUT = ROOT / "results" / "exp5g_classical_baselines.csv"


def models(seed):
    return {
        "gboost": (HistGradientBoostingClassifier(random_state=seed),
                   dict(learning_rate=[0.03, 0.1, 0.3], max_leaf_nodes=[7, 15, 31], l2_regularization=[0.0, 1.0])),
        "mlp": (MLPClassifier(max_iter=2000, early_stopping=True, random_state=seed),
                dict(hidden_layer_sizes=[(32,), (64, 64), (128, 128)], alpha=[1e-4, 1e-3, 1e-2])),
        "rbf": (SVC(kernel="rbf"), dict(C=[0.1, 1, 10, 100, 1000], gamma=["scale", 0.01, 0.1, 1.0])),
    }


def main():
    nov = novel_mask_ref1()
    rows = []
    for N in (4, 8, 16):
        A = load_arrays(n_components=N)
        for seed in range(5):
            t0 = time.perf_counter()
            Xtr, ytr = subsample(A.Xtr, A.ytr, 2000, seed)
            for name, (est, grid) in models(seed).items():
                gs = GridSearchCV(est, grid, cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=1).fit(Xtr, ytr)
                p_te, p_oo = gs.predict(A.Xte), gs.predict(A.Xood)
                rows.append(dict(N=N, seed=seed, arm=name, cv_acc=gs.best_score_, params=str(gs.best_params_),
                                 internal=float((p_te == A.yte).mean()), kddtest=float((p_oo == A.yood).mean()),
                                 novel_recall=float((p_oo[nov] == 1).mean())))
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"  N={N} seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    print(df.pivot_table(index="arm", columns="N", values=["internal", "kddtest", "novel_recall"]).round(4).to_string())


if __name__ == "__main__":
    main()
