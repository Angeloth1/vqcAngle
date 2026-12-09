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
| E2 | separability and empirical reference of three encodings, N = 4, 8, 16 | `exp2_geometry_ceiling.py` (`--C 100` for the second soft margin) | `results/exp2_geometry.csv`, `results/exp2_C100.csv` |
| E3 | removing or restoring the norm, with a depth-matched control | `exp3_norm_restoration.py`, `exp3b_norm_depth_control.py` | `results/exp3_norm.csv`, `results/exp3_norm_v2.csv` |
| E4 | matched comparison of angle and amplitude encoding, three readouts | `exp5_matched_sweep.py`; 16-qubit angle circuit: notebook (seed 0) and `exp5b_angle16_seeds.py` (seeds 1-4) | `results/exp5_matched.csv`, `results/exp5_angle16.csv`, `results/exp5b_angle16_seeds.csv` |
| E5 | depth crossed with readout at the protocol of the control study | `exp6_depth_readout.py` | `results/exp6_depth_readout.csv` |
| E6 | finite-shot readout of the seed-0 angle circuits | `notebook/vqc_ceiling_and_shots.ipynb` (with `notebook/angle_fast_v2.py`), re-checked by `analysis/notebook_recheck.py` | `notebook/ckpt/*.npz` |
| E7 | transpiled gate counts and depth | `analysis/resources.py` | `tables/resources.csv` |
| Table 4 | first-order noise estimate on three processors (published error rates, quoted with their sources in the script) | `analysis/noise_estimate.py` | `tables/noise_estimate.csv`, `tables/noise_estimate_log.txt` |
| E2/E4 references | the empirical reference against the SVM soft margin C, and C chosen by cross-validation (the primary reference of the paper) | `exp2b_reference_c_sweep.py` | `results/exp2b_c_sweep.csv` |

### Controls of the revision (Appendix A of the paper)

The paper uses the reference with C chosen by five-fold cross-validation on the training records as its primary
reference; C = 1 and C = 100 are a sensitivity analysis. Every analysis of the controls below is in
`analysis/r3_robustness.py` (writes `tables/r3_*.csv` and `tables/r3_robustness_log.txt`), and
`analysis/r3_figure_data.py` prints the reference values of Figures 3b to 7 and Table 3 (`tables/r3_figure_data.txt`).
Appendix A of the paper summarizes the controls in two tables (A1: the reference with three choices of C; A2: recall
per novel attack type); the full table of every control is the matching `tables/r3_*.csv`. Every p-value of the paper
is listed with its test in `tables/pvalue_index.csv` and, for the controls of the revision, in
`tables/r3_robustness_log.txt`.

| Paper | What it measures | Script | Result file(s) |
|---|---|---|---|
| E1 reference | reference of the anchor circuit with C chosen by cross-validation on the 20,153 records | `exp1b_reference_cv.py` | `results/exp1b_reference_cv.csv` |
| E1 controls | single-observable readouts on the frozen weights and a circuit co-trained for one observable | `exp1c_readout_controls.py` | `results/exp1c_readout_controls.csv` |
| E4 records | record-level scores of every E4 model (error rates, per-type recall, nearest-neighbor agreement) | `exp5c_scores.py` | `results/exp5c_scores/*.npz` |
| E4 preprocessing | E4 with the target encoder cross-fitted, and with the whole preprocessing fitted on the 2,000 records | `exp5d_preprocessing.py` (`--merge`) | `results/exp5d/*.csv`, `results/exp5d_preprocessing.csv` |
| E4 head size | angle-encoded circuits with heads of the size of the amplitude-encoded head | `exp5e_head_size.py` | `results/exp5e_head_size.csv` |
| E4 angle scale | angle references and circuits at s in {0.25, 0.5, 1, 2, pi}, and s chosen by cross-validation | `exp5f_bandwidth.py` (`--merge`) | `results/exp5f/*.csv`, `results/exp5f_bandwidth.csv` |
| E4 baselines | gradient boosting, MLP and Gaussian-kernel SVM on the inputs of E4 | `exp5g_classical_baselines.py` | `results/exp5g_classical_baselines.csv` |
| E5 budget | the depth sweep with twice and four times the COBYLA budget | `exp6b_budget.py` (`--merge`) | `results/exp6b/*.csv`, `results/exp6b_budget.csv` |
| E6 | finite shots with both readouts on the same records, budgets and draws (replaces the notebook comparison) | `exp7_shots_matched.py` | `results/exp7_shots_matched.csv` |

Runtimes on a Ryzen 5 3600, several running at once: about 10 minutes for `exp1b`, `exp1c`, `exp5e`, `exp5g`, `exp7`
and each budget of `exp6b`; about 30 minutes per variant of `exp5d`; `exp5c_scores.py` about 2 hours per seed at
N = 16 (it evaluates the 16-qubit angle circuit on all 45,736 records, twice; see its docstring); `exp5f_bandwidth.py --part circuits --N 8` about
25 minutes per seed. The logs are in `results/logs/`.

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
