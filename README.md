# vqcAngle

Code, result files and analysis scripts for the paper

> **Where Does a Variational Quantum Classifier Lose Accuracy? Angle Encoding, Readout and the Fidelity-Kernel Reference in Cyberattack Detection**
> A. Thomos and T. Andronikos, submitted to *Big Data and Cognitive Computing*.

Every number in the Results of the paper is produced by the scripts in `analysis/` from the stored files in
`results/`. The control study that this paper re-runs is at
[Angeloth1/Quantum-IDS-NSLKDD](https://github.com/Angeloth1/Quantum-IDS-NSLKDD).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The paper used Python 3.14 with the package versions pinned in `requirements.txt`.

**Data.** NSL-KDD is not redistributed here. Download `KDDTrain+_20Percent.txt` and `KDDTest+.txt` from the
[NSL-KDD page of the Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/nsl.html) and put them in
`data/` (or point the environment variable `QIDS_DATA` at the folder that holds them).

## Reproduce the tables

```bash
bash analysis/run_all.sh
```

This starts from `results/` and rewrites every table and log in `tables/` (about 10 minutes); it does not re-run
the experiments. `verify_fastsim.py` runs first: it checks the exact simulators against Qiskit and stops if
they disagree.

## Experiments

The paper numbers its experiments E1-E7; the scripts keep their original numbering.

| Paper | What it measures | Script | Result file(s) |
|---|---|---|---|
| E1 | every readout of one frozen anchor circuit (amplitude, N = 16, 20,153 records) | `exp1_readout.py`, `analysis/reference_full_split.py` | `results/exp1_readout.csv`, `tables/reference_full_split.csv` |
| E2 | separability and attainable reference of three encodings, N = 4, 8, 16 | `exp2_geometry_ceiling.py` (`--C 100` for the second soft margin) | `results/exp2_geometry.csv`, `results/exp2_C100.csv` |
| E3 | removing or restoring the norm, with a depth-matched control | `exp3_norm_restoration.py`, `exp3b_norm_depth_control.py` | `results/exp3_norm.csv`, `results/exp3_norm_v2.csv` |
| E4 | matched comparison of angle and amplitude encoding, three readouts | `exp5_matched_sweep.py`; 16-qubit angle circuit: notebook (seed 0) and `exp5b_angle16_seeds.py` (seeds 1-4) | `results/exp5_matched.csv`, `results/exp5_angle16.csv`, `results/exp5b_angle16_seeds.csv` |
| E5 | depth crossed with readout at the protocol of the control study | `exp6_depth_readout.py` | `results/exp6_depth_readout.csv` |
| E6 | finite-shot readout of the seed-0 angle circuits | `notebook/vqc_ceiling_and_shots.ipynb` (with `notebook/angle_fast_v2.py`), re-checked by `analysis/notebook_recheck.py` | `notebook/ckpt/*.npz` |
| E7 | transpiled gate counts and depth | `analysis/resources.py` | `tables/resources.csv` |
| E2/E4 references | the attainable reference against the SVM soft margin C, and C chosen by cross-validation | `exp2b_reference_c_sweep.py` | `results/exp2b_c_sweep.csv` |

`exp4_capacity.py` (random relabelling) belongs to an earlier version of the design and is not reported in the paper.

Runtimes on a Ryzen 5 3600: `exp5_matched_sweep.py` about 15 minutes; one 16-qubit angle fit about 2.3 hours when
it runs alone (`exp5b_angle16_seeds.py` runs one seed and readout per process, so several can run in parallel, but
each then takes longer: 4.7-5.0 hours with four at once and about 12.8 hours with six, see `results/logs/`);
`exp2b_reference_c_sweep.py` about 10 minutes with three processes. Each script's docstring gives its exact
command line and the checks it performs. The co-trained head of `exp5b_angle16_seeds.py` is sensitive to the same effect: a re-run with a different thread count follows a different optimizer path (seed 0: 0.9625 against 0.9655 internal accuracy; see the script's docstring). Run `exp2b_reference_c_sweep.py` with the default number of BLAS
threads: the amplitude kernel is a matrix product whose last-digit rounding depends on the thread count, and with
a single thread up to 13 of the 22,544 KDDTest+ predictions of the amplitude references differ.

## Layout

```
exp*.py            experiments (write results/)
qids/              data pipeline, exact simulators, training
notebook/          16-qubit angle fits and finite-shot study (E6), with checkpoints
results/           stored result files; results/logs/ holds the run logs
analysis/          statistics and tables (write tables/); run_all.sh runs them in order
tables/            generated tables and logs
verify_fastsim.py  correctness check of the simulators against Qiskit
```

The scripts `analysis/build_manuscript.py`, `page_estimate.py`, `audit_numbers.py`, `build_supplement.py`,
`verify_refs.py`, `final_refs.py` and `write_verification_report.py` belong to an earlier Markdown draft of the
paper and are kept for the record; they are not part of `run_all.sh`.
