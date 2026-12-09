"""
First-order noise estimate of Section 5.3 and Table 4 of the paper (Reviewer 1, comment on hardware noise).

Model: every two-qubit gate fails independently and depolarizes the state, and every qubit is misread
independently, so an expectation <Z_S> reaches the readout multiplied by

    f = (1 - eps2)^g * (1 - 2 eps_r)^|S|

with g the two-qubit gates of the transpiled circuit, eps2 and eps_r the two-qubit and readout errors, and |S|
the number of qubits the observable reads (parity: all qubits; co-trained head: strings of at most two qubits).
Resolving a signal reduced by f to the same precision takes 1 / f^2 times the shots.

Reads  tables/resources.csv  (analysis/resources.py): two-qubit gates of the matched circuits at N = 16,
                             linear chain for the superconducting processors, all-to-all for the trapped-ion one
Writes tables/noise_estimate.csv and tables/noise_estimate_log.txt

    .venv/bin/python analysis/noise_estimate.py

Error rates, as published (no network access needed):
  IBM Heron, ibm_marrakesh: median two-qubit gate error 2.99e-3 and median readout error 1.45e-2 of one
      calibration snapshot, Chongder (2026), arXiv:2608.28535, Table 1 (Section 4.1).
  Google Willow: mean simultaneous CZ error 3.3e-3 and mean simultaneous measurement error 7.7e-3,
      Google Quantum AI, Willow spec sheet (2024); Acharya et al. (2024).
  Quantinuum Helios: typical two-qubit gate error 8e-4 and state-preparation-and-measurement error 5e-4,
      Quantinuum (2026).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "tables"
LOG = []

PROCESSORS = [  # name, two-qubit error, readout error, topology used for g
    ("IBM Heron", 2.99e-3, 1.45e-2, "linear chain"),
    ("Google Willow", 3.3e-3, 7.7e-3, "linear chain"),
    ("Quantinuum Helios", 8e-4, 5e-4, "all-to-all"),
]
N = 16
HEAD_S = 2  # longest Pauli-Z string the co-trained head reads


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


res = pd.read_csv(T / "resources.csv")
full = res[(res.N == N) & (res.part == "full circuit (prep + ansatz)")]


def circuit(topology, arm):
    r = full[(full.topology == topology) & (full.arm == arm)]
    assert len(r) == 1, (topology, arm)
    return int(r.cx_med.iloc[0]), int(r.qubits.iloc[0])


rows = []
for name, e2, er, topo in PROCESSORS:
    for label, arm in (("amplitude", "amplitude (matched)"), ("angle", "angle-RY")):
        g, q = circuit(topo, arm)
        gate = (1 - e2) ** g
        for readout, s in (("parity", q), ("head", HEAD_S)):
            f = gate * (1 - 2 * er) ** s
            rows.append(dict(processor=name, eps2=e2, eps_r=er, topology=topo, encoding=label, qubits=q,
                             two_qubit_gates=g, readout=readout, qubits_read=s, signal_fraction=f,
                             shot_factor=1 / f ** 2))
d = pd.DataFrame(rows)
d.to_csv(T / "noise_estimate.csv", index=False)

say(f"first-order noise model at N = {N}: f = (1 - eps2)^g (1 - 2 eps_r)^|S|; head |S| = {HEAD_S}")
say("\nTable 4 (fraction of the noiseless signal that reaches the readout):")
wide = d.pivot_table(index="processor", columns=["encoding", "readout"], values="signal_fraction", sort=False)
say(wide.round(2).to_string())
say("\nexact values:")
say(d[["processor", "encoding", "two_qubit_gates", "readout", "qubits_read", "signal_fraction",
       "shot_factor"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
heron = d[(d.processor == "IBM Heron") & (d.readout == "parity")].set_index("encoding").shot_factor
say(f"\nshots needed for the same precision on IBM Heron, parity readout (1 / f^2): "
    f"angle {heron['angle']:.2f}x, amplitude {heron['amplitude']:.2f}x")
helios = d[d.processor == "Quantinuum Helios"].signal_fraction
say(f"Quantinuum Helios: smallest fraction {helios.min():.4f} (text: 'more than 0.96' with either readout)")
(T / "noise_estimate_log.txt").write_text("\n".join(LOG) + "\n")
