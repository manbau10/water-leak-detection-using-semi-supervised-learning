"""Stage 7. Objective 3: estimate the leak share and the number of leaking pipes of a new district,
with no labels from that district.

    python code/s7_prevalence.py

Learner: frozen PANNs + logistic regression on the known part (25% of training pipes), 20 draws,
7 development folds. Class-balanced training, so the training prior is 0.5.
Estimators of the target leak share (share of recordings that are leak):
    CC     classify and count: share of recordings with p > 0.5
    PCC    mean probability
    BBSE   adjusted count (CC - FPR) / (TPR - FPR), TPR and FPR from known pipes, cross-fitted by pipe
           (Lipton et al., 2018, binary case)
    EM     prior correction by EM (Saerens et al., 2002)
    EM-pipe  ours: EM posteriors averaged within each pipe, then each pipe called leak or not, and the
           share is the recording-weighted share of leaking pipes. Also gives the number of leaking pipes.
Warning signal: the gap |EM - BBSE| is compared with the actual error of EM, district by district.
Output: derived/s7_prevalence.csv, tables/s7_*.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import p3config as C
from guard import Guard, load_retained
from p3lib import active_standardise

warnings.filterwarnings("ignore")


def em_prior(p, src=0.5, iters=200):
    pi = src
    for _ in range(iters):
        a = p * pi / src
        q = a / (a + (1 - p) * (1 - pi) / (1 - src))
        pi_new = float(np.clip(q.mean(), 1e-4, 1 - 1e-4))
        if abs(pi_new - pi) < 1e-7:
            break
        pi = pi_new
    return pi, q


def main():
    M = load_retained()
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    dep = M["deployment"].values
    rows = []
    for fold in C.DEV_SITES:
        Z = np.load(os.path.join(C.DERIVED, "emb", f"emb_{fold.replace(' ', '')}.npy")).astype(np.float32)
        tr = np.where(M["site"].isin([s for s in C.DEV_SITES if s != fold]))[0]
        Zs = active_standardise(Z, tr)
        for draw in range(C.N_DRAWS):
            g = Guard(M, P, fold, C.KNOWN_SHARE, draw)
            kn, te = g.idx_known, g.idx_target
            yk = g.known_labels(kn)
            clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.05).fit(Zs[kn], yk)
            p = clf.predict_proba(Zs[te])[:, 1]
            # TPR / FPR on known pipes, cross-fitted by pipe
            cv = np.full(len(kn), np.nan)
            for a, b in GroupKFold(min(4, len(set(dep[kn])))).split(kn, groups=dep[kn]):
                if len(np.unique(yk[a])) < 2:
                    continue
                c2 = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.05).fit(Zs[kn[a]], yk[a])
                cv[b] = c2.predict_proba(Zs[kn[b]])[:, 1]
            ok = ~np.isnan(cv)
            tpr = float((cv[ok][yk[ok] == 1] > 0.5).mean())
            fpr = float((cv[ok][yk[ok] == 0] > 0.5).mean())
            cc = float((p > 0.5).mean())
            bbse = float(np.clip((cc - fpr) / max(tpr - fpr, 0.05), 0, 1))
            em, q = em_prior(p)
            T = pd.DataFrame(dict(dep=dep[te], q=q))
            pipe = T.groupby("dep")["q"].agg(["mean", "size"])
            pipe_leak = pipe["mean"] > 0.5
            em_pipe = float((pipe["size"] * pipe_leak).sum() / pipe["size"].sum())
            y_t = g.score_labels()                       # scoring only
            truth = float(y_t.mean())
            true_pipes = int(pd.Series(y_t).groupby(dep[te]).mean().gt(0.5).sum())
            rows.append(dict(fold=fold, draw=draw, truth=truth, CC=cc, PCC=float(p.mean()), BBSE=bbse,
                             EM=em, EM_pipe=em_pipe, gap=abs(em - bbse), tpr=tpr, fpr=fpr,
                             pipes=len(pipe), true_leak_pipes=true_pipes,
                             est_leak_pipes=int(pipe_leak.sum())))
        print(fold, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(C.DERIVED, "s7_prevalence.csv"), index=False)
    est = ["CC", "PCC", "BBSE", "EM", "EM_pipe"]
    E = R.groupby("fold")[["truth"] + est + ["gap", "true_leak_pipes", "est_leak_pipes", "pipes"]].mean().round(3)
    err = R.assign(**{e: (R[e] - R["truth"]).abs() for e in est}).groupby("fold")[est].mean()
    summ = pd.DataFrame({"mean_abs_error": err.mean(), "median_over_districts": err.median()}).round(3)
    pipes = R.assign(pipe_err=(R.est_leak_pipes - R.true_leak_pipes).abs(),
                     exact=(R.est_leak_pipes == R.true_leak_pipes))
    pipes = pipes.groupby("fold")[["true_leak_pipes", "est_leak_pipes", "pipe_err", "exact"]].mean().round(2)
    # warning signal: does the EM-BBSE gap rank districts by EM error?
    em_err = err["EM"]
    gap = R.groupby("fold")["gap"].mean()
    rho_w, p_w = spearmanr(gap, em_err)
    E.to_csv(os.path.join(C.TABLES, "s7_by_district.csv"))
    summ.to_csv(os.path.join(C.TABLES, "s7_error_summary.csv"))
    pipes.to_csv(os.path.join(C.TABLES, "s7_leaking_pipes.csv"))
    pd.set_option("display.width", 200)
    print(E.to_string())
    print(summ.to_string())
    print(pipes.to_string())
    print(f"warning signal: Spearman(gap, EM error) over 7 districts = {rho_w:.2f} (p {p_w:.3f})")
    print(pd.DataFrame({"gap": gap, "EM_error": em_err}).round(3).sort_values("gap").to_string())


if __name__ == "__main__":
    main()
