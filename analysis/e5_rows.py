"""Rows of the 16-qubit angle circuit of E4: seed 0 from the notebook fits (results/exp5_angle16.csv) and seeds 1-4
from exp5b_angle16_seeds.py (results/exp5b_angle16_seeds.csv), which trains the same circuit with the same code path.
A seed-0 retrain in the exp5b file, if present, is used only as a reproduction check (analyze_gapfill.checks)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def angle16_rows(results: Path) -> pd.DataFrame:
    parts = [pd.read_csv(results / "exp5_angle16.csv")]
    extra = results / "exp5b_angle16_seeds.csv"
    if extra.exists():
        b = pd.read_csv(extra)
        parts.append(b[b.seed != 0])
    return pd.concat(parts, ignore_index=True)
