"""Stage 5. Objective 1: label cost counted in crew visits, and the effective sample size.

    python code/s5_label_budget.py

All arms use the same learner (frozen PANNs, logistic regression) and the 7 development folds.
    pipe       labels come as whole pipes (crew visits): the known part of each draw. Test on the
               held-out district. Shares 10 to 50%, 20 draws.
    record     the same number of labelled recordings, drawn one by one at random from all pipes of
               the training districts (how label budgets are counted in past studies). Test on the
               held-out district. A grid of recording counts is also run.
    randsplit  the protocol of past studies: recordings of all 7 districts split at random,
               20% test, a share of the rest labelled. Same pipes appear in training and test.
Effective sample size: n_eff = sum over pipes of n_d / (1 + (n_d - 1) rho), with rho the
recording-level within-pipe correlation of the fold (all labels, cross-fitted; theory check only).

Outputs: derived/s5_budget.csv (one row per arm, fold, size, draw), tables/s5_*.csv.
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import p3config as C
import dbstruct as S
from guard import Guard, load_retained
from p3lib import active_standardise

warnings.filterwarnings("ignore")
SHARES = (0.10, 0.20, 0.25, 0.30, 0.40, 0.50)
GRID = (16, 32, 64, 128, 256, 512)


def fit_auc(Zs, y, tr, te):
    if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
        return np.nan
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.05).fit(Zs[tr], y[tr])
    return roc_auc_score(y[te], clf.decision_function(Zs[te]))


def n_eff(dep, rho):
    n = pd.Series(dep).value_counts().values.astype(float)
    return float((n / (1 + (n - 1) * rho)).sum())


def rec_rho(M, Zs, y, tr):
    """Recording-level within-pipe correlation of cross-fitted scores (all training labels)."""
    sc = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, groups=M["deployment"].values[tr]):
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.05).fit(Zs[tr[a]], y[tr[a]])
        sc[b] = clf.decision_function(Zs[tr[b]])
    T = M.iloc[tr][["deployment"]].copy()
    T["s"], T["date"], T["site"], T["logger"] = sc, np.arange(len(tr)), M["site"].values[tr], M["logger"].values[tr]
    lab = dict(zip(T["deployment"], y[tr]))
    return S.components(T, lab)["rho"]           # each recording treated as its own unit


def main():
    M = load_retained()
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    y = (M["label"] == "leak").astype(int).values
    dep = M["deployment"].values
    rows, rhos = [], {}
    for fold in C.DEV_SITES:
        Z = np.load(os.path.join(C.DERIVED, "emb", f"emb_{fold.replace(' ', '')}.npy")).astype(np.float32)
        tr = np.where(M["site"].isin([s for s in C.DEV_SITES if s != fold]))[0]
        te = np.where(M["site"] == fold)[0]
        Zs = active_standardise(Z, tr)
        rho = rec_rho(M, Zs, y, tr)
        rhos[fold] = rho
        rng = np.random.default_rng([C.SEED, 5, int(fold[-1])])
        for share in SHARES:
            for draw in range(C.N_DRAWS):
                g = Guard(M, P, fold, share, draw)
                kn = g.idx_known
                rows.append(dict(arm="pipe", fold=fold, share=share, draw=draw, n=len(kn),
                                 pipes=len(set(dep[kn])), n_eff=n_eff(dep[kn], rho),
                                 auc=fit_auc(Zs, y, kn, te)))
                rk = rng.choice(tr, size=len(kn), replace=False)
                rows.append(dict(arm="record", fold=fold, share=share, draw=draw, n=len(rk),
                                 pipes=len(set(dep[rk])), n_eff=n_eff(dep[rk], rho),
                                 auc=fit_auc(Zs, y, rk, te)))
        for n in GRID:
            for draw in range(C.N_DRAWS):
                rk = rng.choice(tr, size=n, replace=False)
                rows.append(dict(arm="record_grid", fold=fold, share=np.nan, draw=draw, n=n,
                                 pipes=len(set(dep[rk])), n_eff=n_eff(dep[rk], rho),
                                 auc=fit_auc(Zs, y, rk, te)))
        print(fold, "rho_rec %.2f" % rho, flush=True)

    # random split of all development recordings (protocol of past studies)
    dv = np.where(M["site"].isin(C.DEV_SITES))[0]
    Zd = np.load(os.path.join(C.DERIVED, "emb", "emb_P.npy")).astype(np.float32)
    rng = np.random.default_rng([C.SEED, 55])
    for share in SHARES:
        for draw in range(C.N_DRAWS):
            perm = rng.permutation(dv)
            te = perm[: len(dv) // 5]
            pool = perm[len(dv) // 5:]
            lab = pool[: int(round(share * len(pool)))]
            Zs = active_standardise(Zd, pool)
            shared = len(set(dep[te]) & set(dep[lab])) / len(set(dep[te]))
            rows.append(dict(arm="randsplit", fold="all", share=share, draw=draw, n=len(lab),
                             pipes=len(set(dep[lab])), n_eff=np.nan, auc=fit_auc(Zs, y, lab, te),
                             test_pipes_also_in_training=shared))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(C.DERIVED, "s5_budget.csv"), index=False)
    pd.Series(rhos).to_csv(os.path.join(C.TABLES, "s5_rho_recording.csv"))

    # summaries: mean district AUC per share (Sites 1 to 6 have both classes)
    A = R[R.arm.isin(["pipe", "record"])].groupby(["arm", "share", "draw"]).agg(
        auc=("auc", "mean"), n=("n", "mean"), pipes=("pipes", "mean"), n_eff=("n_eff", "mean")).reset_index()
    T = A.groupby(["arm", "share"])[["n", "pipes", "n_eff", "auc"]].mean().unstack(0).round(3)
    RS = R[R.arm == "randsplit"].groupby("share")[["n", "auc", "test_pipes_also_in_training"]].mean().round(3)
    G = R[R.arm == "record_grid"].groupby(["n", "draw"]).agg(auc=("auc", "mean"), n_eff=("n_eff", "mean"),
                                                             pipes=("pipes", "mean")).groupby("n").mean().round(3)
    T.to_csv(os.path.join(C.TABLES, "s5_pipe_vs_record.csv"))
    RS.to_csv(os.path.join(C.TABLES, "s5_random_split.csv"))
    G.to_csv(os.path.join(C.TABLES, "s5_record_grid.csv"))
    pd.set_option("display.width", 200)
    print(T.to_string())
    print(RS.to_string())
    print(G.to_string())


if __name__ == "__main__":
    main()
