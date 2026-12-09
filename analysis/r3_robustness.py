"""
Robustness analyses of revision round 1 (Reviewers 3 and 4), from the result files of the new experiments.

Reads (each part is skipped if its file is missing)
  results/exp1b_reference_cv.csv        E1 reference with C chosen by cross-validation
  results/exp1_readout.csv, results/exp1c_readout_controls.csv   E1 readouts and the single-observable controls
  results/exp2b_c_sweep.csv, tables/exp5_all_rows.csv            E4 references (CV) and circuits
  results/exp5e_head_size.csv           E4 readout-size control
  results/exp6b_budget.csv              E5 with 1x, 2x, 4x COBYLA budget
  results/exp5d_preprocessing.csv       E4 under three preprocessing variants
  results/exp5f_bandwidth.csv           angle scale s
  results/exp5c_scores/*.npz            record-level scores of E4 (error rates, per-type recall, 1-NN agreement)
  results/exp5g_classical_baselines.csv stronger classical baselines
  results/exp7_shots_matched.csv        finite shots, both readouts on the same records and budgets
Writes tables/r3_*.csv and tables/r3_robustness_log.txt.

    .venv/bin/python analysis/r3_robustness.py
Accuracy differences are in points (x 100). Paired: paired t-test over the five seeds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from stats_utils import paired                                               # noqa: E402

R, T = ROOT / "results", ROOT / "tables"
LOG = []
pd.set_option("display.width", 200)


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def head(title):
    say("\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100)


def pr(a, b):
    p = paired(a, b)
    return f"{100 * p['diff']:+.2f} [{100 * p['ci'][0]:+.2f}, {100 * p['ci'][1]:+.2f}] p={p['p']:.3g}"


E4 = pd.read_csv(T / "exp5_all_rows.csv")
CS = pd.read_csv(R / "exp2b_c_sweep.csv")


def e4(N, arm, ro, metric="internal"):
    return E4[(E4.N == N) & (E4.arm == arm) & (E4.readout == ro)].set_index("seed")[metric].sort_index()


def ref_cv(N, enc, metric="internal", setting="E4"):
    g = CS[(CS.setting == setting) & (CS.N == N) & (CS.encoding == enc) & CS.cv_choice]
    return g.set_index("seed")[metric].sort_index()


# ------------------------------------------------------------------------------------------- E1
if (R / "exp1b_reference_cv.csv").exists():
    head("E1: reference with C chosen by cross-validation on the 20,153 training records")
    d = pd.read_csv(R / "exp1b_reference_cv.csv")
    say(d[["C", "cv_acc", "internal", "kddtest", "novel_recall", "n_sv", "cv_choice"]].round(4).to_string(index=False))
    ref = {"CV": float(d[d.cv_choice].internal.iloc[0]), "C=1": float(d[d.C == 1].internal.iloc[0]),
           "C=100": float(d[d.C == 100].internal.iloc[0])}
    say(f"CV picks C = {float(d[d.cv_choice].C.iloc[0]):g}; references: " + ", ".join(f"{k} {v:.4f}" for k, v in ref.items()))
    e1 = pd.read_csv(R / "exp1_readout.csv")
    rows = [dict(readout=f"{m}/{r}", internal=g.internal.mean(), sd=g.internal.std()) for (m, r), g in e1.groupby(["mode", "readout"])]
    if (R / "exp1c_readout_controls.csv").exists():
        c = pd.read_csv(R / "exp1c_readout_controls.csv")
        rows += [dict(readout=f"{m}/{r}", internal=g.internal.mean(), sd=g.internal.std()) for (m, r), g in c.groupby(["mode", "readout"])]
    E1 = pd.DataFrame(rows)
    par = float(E1[E1.readout == "frozen_theta/parity"].internal.iloc[0])
    for k, v in ref.items():
        E1[f"gap_{k}"] = 100 * (v - E1.internal)
    E1["gain_over_parity"] = 100 * (E1.internal - par)
    E1["share_of_parity_gap_closed_CV"] = 100 * E1.gain_over_parity / (100 * (ref["CV"] - par))
    E1.to_csv(T / "r3_e1_readouts.csv", index=False)
    say(E1.round(4).to_string(index=False))

# ------------------------------------------------------------------------------------------- E4 gaps, CV
head("E4: distance of each circuit from its reference with C chosen by cross-validation (internal, points)")
rows = []
for N in (4, 8, 16):
    for arm, enc in (("amplitude", "amplitude"), ("angle", "angle_ry")):
        rf = ref_cv(N, enc)
        gg = None
        for ro in ("global", "frozen_head_after_global", "head"):
            c = e4(N, arm, ro)
            if c.empty:
                continue
            gap = 100 * (rf.loc[c.index] - c)
            if ro == "global":
                gg = gap.mean()
            rows.append(dict(N=N, arm=arm, readout=ro, ref_cv=rf.mean(), circuit=c.mean(), gap=gap.mean(),
                             gap_sd=gap.std(), closed_pct=(100 * (1 - gap.mean() / gg)) if ro != "global" else np.nan))
G = pd.DataFrame(rows)
G.to_csv(T / "r3_e4_gaps_cv.csv", index=False)
say(G.round(3).to_string(index=False))
for N in (4, 8, 16):
    say(f"N={N}: reference angle - amplitude (CV) {pr(ref_cv(N, 'angle_ry'), ref_cv(N, 'amplitude'))}; "
        f"head angle - amplitude {pr(e4(N, 'angle', 'head'), e4(N, 'amplitude', 'head'))}")
    say(f"      angle head - reference(CV) {pr(e4(N, 'angle', 'head'), ref_cv(N, 'angle_ry'))}; "
        f"amplitude head - reference(CV) {pr(e4(N, 'amplitude', 'head'), ref_cv(N, 'amplitude'))}")
    say(f"      KDDTest+ head angle - amplitude {pr(e4(N, 'angle', 'head', 'kddtest'), e4(N, 'amplitude', 'head', 'kddtest'))}; "
        f"novel {pr(e4(N, 'angle', 'head', 'novel_recall'), e4(N, 'amplitude', 'head', 'novel_recall'))}")
    say(f"      reference(CV) KDDTest+ angle {ref_cv(N, 'angle_ry', 'kddtest').mean():.4f} amplitude {ref_cv(N, 'amplitude', 'kddtest').mean():.4f}; "
        f"novel angle {ref_cv(N, 'angle_ry', 'novel_recall').mean():.4f} amplitude {ref_cv(N, 'amplitude', 'novel_recall').mean():.4f}")
# E2 references with CV
e2 = CS[(CS.setting == "E2") & CS.cv_choice].groupby(["N", "encoding"]).internal.agg(["mean", "std"])
say("\nE2 references with CV-chosen C (internal, 2,000 records):\n" + e2.round(4).to_string())

# ------------------------------------------------------------------------------------------- head size
if (R / "exp5e_head_size.csv").exists():
    head("E4 readout-size control: angle circuits with restricted heads (internal, KDDTest+, novel recall)")
    h = pd.read_csv(R / "exp5e_head_size.csv")
    say(h.groupby(["N", "readout", "head", "n_features", "params_total"])[["internal", "kddtest", "novel_recall"]].mean().round(4).to_string())
    rows = []
    for N in (4, 8):
        for ro in ("head", "frozen_head_after_global"):
            amp = e4(N, "amplitude", ro)
            full = e4(N, "angle", ro)
            for name in ("matched", "single"):
                a = h[(h.N == N) & (h.readout == ro) & (h["head"] == name)].set_index("seed").internal.sort_index()
                p = paired(a, amp)
                rows.append(dict(N=N, readout=ro, head=name, angle=a.mean(), amplitude=amp.mean(), angle_full=full.mean(),
                                 diff_pts=100 * p["diff"], ci_lo=100 * p["ci"][0], ci_hi=100 * p["ci"][1], p=p["p"]))
                say(f"N={N} {ro:26s} angle[{name:7s}] - amplitude {pr(a, amp)}   (angle full head - amplitude {pr(full, amp)})")
    pd.DataFrame(rows).to_csv(T / "r3_head_size.csv", index=False)

# ------------------------------------------------------------------------------------------- budget
if (R / "exp6b_budget.csv").exists():
    head("E5 with 1x, 2x and 4x the COBYLA budget (internal accuracy, mean over five seeds)")
    b = pd.read_csv(R / "exp6b_budget.csv")
    P = b.pivot_table(index=["readout", "reps"], columns="mult", values="internal").round(4)
    P.to_csv(T / "r3_budget.csv")
    say(P.to_string())
    for m in sorted(b.mult.unique()):
        g = b[b.mult == m]
        par = g[g.readout == "parity"].groupby("reps").internal.mean()
        co = g[g.readout == "linear_cotrained"].groupby("reps").internal.mean()
        say(f"x{m}: parity {par.min():.4f}-{par.max():.4f} (reps 9->17 {100 * (par[17] - par[9]):+.2f}); "
            f"co-trained {co.min():.4f}-{co.max():.4f}; co-trained reps1 - parity reps17 {100 * (co[1] - par[17]):+.2f}")
    for reps in (1, 5, 9, 17):
        a = b[(b.mult == 4) & (b.readout == "parity") & (b.reps == reps)].set_index("seed").internal.sort_index()
        c = b[(b.mult == 1) & (b.readout == "parity") & (b.reps == reps)].set_index("seed").internal.sort_index()
        say(f"parity reps {reps}: 4x - 1x budget {pr(a, c)}")

# ------------------------------------------------------------------------------------------- preprocessing
if (R / "exp5d_preprocessing.csv").exists():
    head("E4 under three preprocessing variants (mean over five seeds)")
    p = pd.read_csv(R / "exp5d_preprocessing.csv")
    p["model"] = p.arm + "|" + p.readout
    for metric in ("internal", "kddtest", "novel_recall"):
        P = p.pivot_table(index=["N", "model"], columns="variant", values=metric).round(4)
        say(f"\n{metric}:\n" + P.to_string())
        P.to_csv(T / f"r3_preprocessing_{metric}.csv")
    for v in ("baseline", "crossfit", "within"):
        for N in (4, 8):
            q = p[(p.variant == v) & (p.N == N)]
            a = q[q.model == "angle|head"].set_index("seed").sort_index()
            m = q[q.model == "amplitude|head"].set_index("seed").sort_index()
            ra = q[q.model == "kernel_angle_ry|CV"].set_index("seed").sort_index()
            ram = q[q.model == "kernel_amplitude|CV"].set_index("seed").sort_index()
            if len(a) == 5 and len(m) == 5:
                say(f"{v:8s} N={N}: head angle - amplitude internal {pr(a.internal, m.internal)}; novel {pr(a.novel_recall, m.novel_recall)}; "
                    f"gap to CV ref: angle {100 * (ra.internal - a.internal).mean():.2f} amplitude {100 * (ram.internal - m.internal).mean():.2f}")

# ------------------------------------------------------------------------------------------- bandwidth
if (R / "exp5f_bandwidth.csv").exists():
    head("Angle scale s: angle-RY references (C by CV per s) and circuits")
    f = pd.read_csv(R / "exp5f_bandwidth.csv")
    r = f[f.part == "refs"]
    P = r.groupby(["N", "s"])[["internal", "kddtest", "novel_recall", "cv_acc"]].mean().round(4)
    say(P.to_string())
    P.to_csv(T / "r3_bandwidth_refs.csv")
    say("joint CV choice of s (count over seeds):\n" + r[r.joint_cv_choice == True].groupby("N").s.value_counts().to_string())
    j = r[r.joint_cv_choice == True].groupby("N")[["internal", "kddtest", "novel_recall"]].mean()
    say("reference at the jointly chosen (s, C):\n" + j.round(4).to_string())
    for N in (4, 8, 16):
        am = ref_cv(N, "amplitude", "novel_recall")
        say(f"N={N}: amplitude reference (CV) novel recall {am.mean():.4f}; angle references by s: " +
            ", ".join(f"s={s:g} {g.novel_recall.mean():.3f}" for s, g in r[r.N == N].groupby("s")))
    c = f[f.part == "circuits"]
    if len(c):
        P = c.groupby(["N", "readout", "s"])[["internal", "kddtest", "novel_recall"]].mean().round(4)
        say(P.to_string())
        P.to_csv(T / "r3_bandwidth_circuits.csv")

# ------------------------------------------------------------------------------------------- record-level scores
SC = sorted((R / "exp5c_scores").glob("N*_s*.npz"))
if SC:
    head("Record-level error rates of E4 (KDDTest+): FPR on normal traffic, per-type novel recall, recall at a common FPR")
    from qids.data import _read
    import os
    d = os.environ.get("QIDS_DATA") or str(ROOT / "data")
    te = _read(os.path.join(d, "KDDTest+.txt"))
    trn = _read(os.path.join(d, "KDDTrain+_20Percent.txt"))
    novel = ((~te.attack.isin(set(trn.attack))) & (te.y == 1)).to_numpy()
    assert novel.sum() == 3752
    types = te.attack.to_numpy()
    nov_types = sorted(set(types[novel]))
    cnt = pd.Series(types[novel]).value_counts()
    say("novel types and counts: " + ", ".join(f"{t} {cnt[t]}" for t in cnt.index))
    pd.DataFrame(dict(type=cnt.index, count=cnt.values)).to_csv(T / "r3_novel_type_counts.csv", index=False)
    MODELS = ["amplitude|global", "amplitude|frozen_head_after_global", "amplitude|head", "angle|global",
              "angle|frozen_head_after_global", "angle|head", "kernel_amplitude|CV", "kernel_angle_ry|CV",
              "kernel_amplitude|C=1", "kernel_angle_ry|C=1", "logreg_xhat|-", "logreg_x|-"]
    rows, typerows, nnrows = [], [], []
    for path in SC:
        N, seed = int(path.stem.split("_")[0][1:]), int(path.stem.split("_s")[1])
        z = np.load(path)
        yv, yo = z["y|val"], z["y|oo"]
        normal_oo = yo == 0
        for m in MODELS:
            if f"{m}|oo" not in z:
                continue
            so, sv = z[f"{m}|oo"].astype(float), z[f"{m}|val"].astype(float)
            pred = so > 0
            r = dict(N=N, seed=seed, model=m, fpr=float(pred[normal_oo].mean()), attack_recall=float(pred[yo == 1].mean()),
                     novel_recall=float(pred[novel].mean()), known_recall=float(pred[(yo == 1) & ~novel].mean()),
                     macro_novel=float(np.mean([pred[novel & (types == t)].mean() for t in nov_types])),
                     val_fpr=float((sv[yv == 0] > 0).mean()))
            for target in (0.01, 0.05):
                thr = np.quantile(sv[yv == 0], 1 - target)          # threshold from validation normal traffic
                p2 = so > thr
                r[f"fpr_at{int(target * 100)}"] = float(p2[normal_oo].mean())
                r[f"novel_at{int(target * 100)}"] = float(p2[novel].mean())
                r[f"attack_at{int(target * 100)}"] = float(p2[yo == 1].mean())
            rows.append(r)
            for t in nov_types:
                typerows.append(dict(N=N, seed=seed, model=m, type=t, recall=float(pred[novel & (types == t)].mean())))
        for arm, enc in (("amplitude", "amplitude"), ("angle", "angle_ry")):
            nn = z[f"nn_{enc}|oo"][novel] == 1
            pred = z[f"{arm}|head|oo"][novel] > 0
            po, pe = (pred == nn).mean(), nn.mean() * pred.mean() + (1 - nn.mean()) * (1 - pred.mean())
            nnrows.append(dict(N=N, seed=seed, arm=arm, nn_attack_share=float(nn.mean()), recall=float(pred.mean()),
                               agreement=float(po), kappa=float((po - pe) / (1 - pe)),
                               recall_if_nn_attack=float(pred[nn].mean()), recall_if_nn_normal=float(pred[~nn].mean())))
    S = pd.DataFrame(rows)
    S.to_csv(T / "r3_error_rates.csv", index=False)
    cols = ["fpr", "attack_recall", "known_recall", "novel_recall", "macro_novel", "fpr_at1", "novel_at1", "attack_at1",
            "fpr_at5", "novel_at5", "attack_at5"]
    say(S.groupby(["N", "model"])[cols].mean().round(3).to_string())
    Ty = pd.DataFrame(typerows)
    Ty.to_csv(T / "r3_novel_per_type.csv", index=False)
    say("\nper-type novel recall, co-trained heads and CV references (mean over seeds):")
    say(Ty[Ty.model.isin(["amplitude|head", "angle|head", "kernel_amplitude|CV", "kernel_angle_ry|CV"])]
        .pivot_table(index="type", columns=["N", "model"], values="recall").round(2).to_string())
    NN = pd.DataFrame(nnrows)
    NN.to_csv(T / "r3_nn_agreement.csv", index=False)
    say("\n1-NN agreement on the novel records (co-trained heads):\n" + NN.groupby(["N", "arm"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    for N in sorted(S.N.unique()):
        for col in ("fpr", "novel_at5", "fpr_at5", "macro_novel"):
            a = S[(S.N == N) & (S.model == "angle|head")].set_index("seed")[col].sort_index()
            m = S[(S.N == N) & (S.model == "amplitude|head")].set_index("seed")[col].sort_index()
            if len(a) == len(m) and len(a) >= 2:
                say(f"N={N} head angle - amplitude {col}: {pr(a, m)}")

# ------------------------------------------------------------------------------------------- classical baselines
if (R / "exp5g_classical_baselines.csv").exists():
    head("Stronger classical baselines on the inputs of E4 (mean over five seeds)")
    g = pd.read_csv(R / "exp5g_classical_baselines.csv")
    P = g.pivot_table(index="arm", columns="N", values=["internal", "kddtest", "novel_recall"]).round(4)
    P.to_csv(T / "r3_classical_baselines.csv")
    say(P.to_string())
    for N in (4, 8, 16):
        a = e4(N, "angle", "head")
        for m in g.arm.unique():
            b = g[(g.N == N) & (g.arm == m)].set_index("seed").internal.sort_index()
            if len(b) == 5:
                say(f"N={N}: angle co-trained head - {m} {pr(a, b)}")

# ------------------------------------------------------------------------------------------- shots
if (R / "exp7_shots_matched.csv").exists():
    head("Finite shots, both readouts on the same 2,000 records, 20 draws per budget")
    s = pd.read_csv(R / "exp7_shots_matched.csv")
    say(s.round(4).to_string(index=False))
    s.to_csv(T / "r3_shots.csv", index=False)

# ------------------------------------------------------------------------------------------- tests quoted in the text
head("Further paired tests quoted in the revised manuscript")
for N in (4, 8, 16):
    say(f"E2 N={N}: reference (CV) angle-RY - amplitude {pr(ref_cv(N, 'angle_ry', setting='E2'), ref_cv(N, 'amplitude', setting='E2'))}; "
        f"angle-phase - amplitude {pr(ref_cv(N, 'angle_phase', setting='E2'), ref_cv(N, 'amplitude', setting='E2'))}")
for N in (4, 8, 16):
    adv_head = e4(N, "angle", "head") - e4(N, "amplitude", "head")
    adv_ref = ref_cv(N, "angle_ry") - ref_cv(N, "amplitude")
    say(f"E4 N={N}: trained advantage - reference advantage (CV) {pr(adv_head, adv_ref)}")
    say(f"E4 N={N}: novel recall, amplitude head - its reference (CV) {pr(e4(N, 'amplitude', 'head', 'novel_recall'), ref_cv(N, 'amplitude', 'novel_recall'))}; "
        f"angle head - its reference (CV) {pr(e4(N, 'angle', 'head', 'novel_recall'), ref_cv(N, 'angle_ry', 'novel_recall'))}")
    lr = e4(N, "logreg_x", "-")
    say(f"E4 N={N}: angle head - logistic regression on x {pr(e4(N, 'angle', 'head'), lr)}; "
        f"angle head - reference (CV) {pr(e4(N, 'angle', 'head'), ref_cv(N, 'angle_ry'))}")
    lrh = e4(N, "logreg_xhat", "-", "novel_recall")
    say(f"E4 N={N}: novel recall, amplitude reference (CV) - logistic regression on xhat {pr(ref_cv(N, 'amplitude', 'novel_recall'), lrh)}")
# novel recall of the two references at every C of the grid (E4)
say("\nE4 novel recall of the references at every C (mean over seeds), amplitude - angle-RY in points:")
r4 = CS[CS.setting == "E4"].groupby(["N", "C", "encoding"]).novel_recall.mean().unstack("encoding")
r4["amp_minus_angle"] = 100 * (r4["amplitude"] - r4["angle_ry"])
r4.round(4).to_csv(T / "r3_reference_novel_by_C.csv")
say(r4.round(3).to_string())
say("smallest amplitude - angle difference over C: " + ", ".join(
    f"N={N} {g.amp_minus_angle.min():+.1f}" for N, g in r4.groupby(level="N")))
if (R / "exp5g_classical_baselines.csv").exists():
    g = pd.read_csv(R / "exp5g_classical_baselines.csv")
    say("")
    for N in (4, 8, 16):
        for m in ("gboost", "mlp", "rbf"):
            b = g[(g.N == N) & (g.arm == m)].set_index("seed").sort_index()
            say(f"N={N}: amplitude head - {m}: novel {pr(e4(N, 'amplitude', 'head', 'novel_recall'), b.novel_recall)}; "
                f"KDDTest+ {pr(e4(N, 'amplitude', 'head', 'kddtest'), b.kddtest)}")
    for m in ("gboost", "mlp", "rbf"):
        say(f"{m} chosen hyperparameters: " + "; ".join(g[g.arm == m].params.value_counts().head(3).index))
if (R / "exp6b_budget.csv").exists():
    b = pd.read_csv(R / "exp6b_budget.csv")
    say("")
    for m in (1, 2, 4):
        q = b[b.mult == m]
        co1 = q[(q.readout == "linear_cotrained") & (q.reps == 1)].set_index("seed").internal.sort_index()
        p17 = q[(q.readout == "parity") & (q.reps == 17)].set_index("seed").internal.sort_index()
        say(f"x{m}: co-trained (reps 1) - parity (reps 17) {pr(co1, p17)}")
        ps = []
        for reps in (1, 3, 5, 9, 17):
            co = q[(q.readout == "linear_cotrained") & (q.reps == reps)].set_index("seed").internal.sort_index()
            pa = q[(q.readout == "parity") & (q.reps == reps)].set_index("seed").internal.sort_index()
            ps.append(f"reps {reps} {pr(co, pa)}")
        say(f"x{m}: co-trained - parity by depth: " + "; ".join(ps))
    for ro in ("linear_cotrained", "parity"):
        a = b[(b.mult == 4) & (b.readout == ro) & (b.reps == 17)].set_index("seed").internal.sort_index()
        c = b[(b.mult == 4) & (b.readout == ro) & (b.reps == 1)].set_index("seed").internal.sort_index()
        say(f"x4 {ro}: reps 17 - reps 1 {pr(a, c)}")

# ------------------------------------------------------------------------------------------- Appendix B, Table B1
head("Appendix B: references with C = 1, C = 100 and C by cross-validation, and the distances of the circuits")
rows = []
for setting, encs in (("E2", ("amplitude", "angle_ry", "angle_phase")), ("E4", ("amplitude", "angle_ry"))):
    for N in (4, 8, 16):
        for enc in encs:
            g = CS[(CS.setting == setting) & (CS.N == N) & (CS.encoding == enc)]
            r = dict(setting=setting, N=N, encoding=enc,
                     C1=g[np.isclose(g.C, 1)].internal.mean(), C100=g[np.isclose(g.C, 100)].internal.mean(),
                     CV=g[g.cv_choice].internal.mean(),
                     cv_C=", ".join(f"{c:g}" for c in sorted(g[g.cv_choice].C)))
            if setting == "E4":
                arm = "amplitude" if enc == "amplitude" else "angle"
                for ro, lab in (("global", "parity"), ("head", "head")):
                    c = e4(N, arm, ro)
                    for k, sel in (("C1", np.isclose(g.C, 1)), ("C100", np.isclose(g.C, 100)), ("CV", g.cv_choice.values)):
                        ref = g[sel].set_index("seed").internal.sort_index()
                        r[f"gap_{lab}_{k}"] = 100 * (ref.loc[c.index] - c).mean()
            rows.append(r)
B1 = pd.DataFrame(rows)
B1.to_csv(T / "r3_appB_references.csv", index=False)
say(B1.round(4).to_string(index=False))
if (R / "exp1b_reference_cv.csv").exists():
    d = pd.read_csv(R / "exp1b_reference_cv.csv")
    say("E1: " + ", ".join(f"C={c:g} {v:.4f}" for c, v in zip(d.C, d.internal)))
say("E4 CV - C=1 (points): " + ", ".join(f"{r.encoding} N={r.N} {100 * (r.CV - r.C1):+.2f}" for r in B1[B1.setting == "E4"].itertuples()))
say("E4 CV - C=100 (points): " + ", ".join(f"{r.encoding} N={r.N} {100 * (r.CV - r.C100):+.2f}" for r in B1[B1.setting == "E4"].itertuples()))

(T / "r3_robustness_log.txt").write_text("\n".join(LOG) + "\n")
