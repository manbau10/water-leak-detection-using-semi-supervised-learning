"""Stage 8. Objective 4: which pipe should the crew check next?

    python code/s8_acquisition.py

Simulation on the 7 development folds. The pipes of the six training districts are the pool a
utility can send a crew to. Each check reveals the label of one whole pipe (all its recordings).
The crew starts with 2 checked pipes (one leak, one not) and makes 14 more checks, one at a time.
After every check the model (frozen PANNs + logistic regression on the checked pipes) is refitted.

Strategies for the next check (a pipe's leak probability p_d is the mean over its recordings):
    random          any unchecked pipe
    loudest         highest p_d first (what crews do today: chase the strongest leak signal)
    rec_uncert      largest sum of recording entropies (uncertainty counted per recording)
    pipe_uncert     largest entropy of p_d (uncertainty counted per pipe, one check = one answer)
    diversity       pipe farthest from the checked pipes in embedding space
    index_l<l>      DB-FixMatch M4, dig-or-learn index a_d = p_d + l * H(p_d), l in {0.5, 1, 2}
Outputs per check: leaking pipes found so far, and the AUC on the held-out district.
Output: derived/s8_acquisition.csv, tables/s8_*.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import p3config as C
from guard import load_retained
from p3lib import active_standardise

warnings.filterwarnings("ignore")
START, CHECKS, SEEDS = 2, 16, 20
STRATS = ["random", "loudest", "rec_uncert", "pipe_uncert", "diversity",
          "index_l0.5", "index_l1", "index_l2"]


def H(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def main():
    M = load_retained()
    y = (M["label"] == "leak").astype(int).values
    dep = M["deployment"].values
    rows = []
    for fold in C.DEV_SITES:
        Z = np.load(os.path.join(C.DERIVED, "emb", f"emb_{fold.replace(' ', '')}.npy")).astype(np.float32)
        tr = np.where(M["site"].isin([s for s in C.DEV_SITES if s != fold]))[0]
        te = np.where(M["site"] == fold)[0]
        Zs = active_standardise(Z, tr)
        pipes = np.array(sorted(set(dep[tr])))
        rec_of = {d: tr[dep[tr] == d] for d in pipes}
        lab = {d: int(y[rec_of[d]].mean() > 0.5) for d in pipes}     # revealed only when checked
        cen = np.stack([Zs[rec_of[d]].mean(0) for d in pipes])
        nrec = np.array([len(rec_of[d]) for d in pipes])
        for seed in range(SEEDS):
            rng = np.random.default_rng([C.SEED, 8, int(fold[-1]), seed])
            leak = [i for i, d in enumerate(pipes) if lab[d]]
            nol = [i for i, d in enumerate(pipes) if not lab[d]]
            start = [int(rng.choice(leak)), int(rng.choice(nol))]
            for strat in STRATS:
                chosen = list(start)
                srng = np.random.default_rng([C.SEED, 88, int(fold[-1]), seed])
                for k in range(START, CHECKS + 1):
                    idx = np.concatenate([rec_of[pipes[i]] for i in chosen])
                    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.05)
                    clf.fit(Zs[idx], y[idx])
                    auc = roc_auc_score(y[te], clf.decision_function(Zs[te])) if len(set(y[te])) > 1 else np.nan
                    found = sum(lab[pipes[i]] for i in chosen)
                    rows.append(dict(fold=fold, seed=seed, strategy=strat, checks=k, leaks_found=found,
                                     auc=auc, recs_labelled=len(idx),
                                     mean_recs_per_checked_pipe=float(nrec[chosen].mean())))
                    if k == CHECKS:
                        break
                    rest = np.array([i for i in range(len(pipes)) if i not in chosen])
                    p_rec = clf.predict_proba(Zs[np.concatenate([rec_of[pipes[i]] for i in rest])])[:, 1]
                    cuts = np.cumsum([len(rec_of[pipes[i]]) for i in rest])[:-1]
                    pr = np.split(p_rec, cuts)
                    pd_ = np.array([v.mean() for v in pr])
                    if strat == "random":
                        nxt = srng.choice(rest)
                    elif strat == "loudest":
                        nxt = rest[np.argmax(pd_)]
                    elif strat == "rec_uncert":
                        nxt = rest[np.argmax([H(v).sum() for v in pr])]
                    elif strat == "pipe_uncert":
                        nxt = rest[np.argmax(H(pd_))]
                    elif strat == "diversity":
                        dmin = ((cen[rest][:, None, :] - cen[chosen][None, :, :]) ** 2).sum(-1).min(1)
                        nxt = rest[np.argmax(dmin)]
                    else:
                        lam = float(strat.split("_l")[1])
                        nxt = rest[np.argmax(pd_ + lam * H(pd_))]
                    chosen.append(int(nxt))
        print(fold, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(C.DERIVED, "s8_acquisition.csv"), index=False)
    total_leak = {f: None for f in C.DEV_SITES}
    # summaries at 8 and 16 checks
    S = (R[R.checks.isin([4, 8, 12, 16])]
         .groupby(["strategy", "checks"])
         .agg(leaks_found=("leaks_found", "mean"), auc=("auc", "mean"),
              recs_per_pipe=("mean_recs_per_checked_pipe", "mean")).unstack().round(3))
    S.to_csv(os.path.join(C.TABLES, "s8_by_checks.csv"))
    # area under the curves, per strategy (mean over folds and seeds)
    A = R.groupby(["strategy", "fold", "seed"]).agg(leaks=("leaks_found", "mean"), auc=("auc", "mean"))
    A = A.groupby("strategy").mean().round(3)
    A.to_csv(os.path.join(C.TABLES, "s8_area.csv"))
    pd.set_option("display.width", 220)
    print(S.to_string())
    print(A.to_string())


if __name__ == "__main__":
    main()
