"""Stage 3. Measure the deployment structure (rho, device and pipe parts, Delta, DEFF).

    python code/s3_structure.py

Two estimates per development fold:
    oracle   all labels of the six training districts, scores cross-fitted by deployment.
             Used only to check the theory, never by a method.
    known    the known part of each draw (25%), as DB-FixMatch sees it. Mean over 20 draws.
Scores are logits of a logistic regression on the fold's frozen embeddings.
Output: derived/s3_structure.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import p3config as C
import dbstruct as S
from guard import load_retained, Guard
from p3lib import active_standardise

warnings.filterwarnings("ignore")


def logit_lr(Z, y, tr, te, w=None):
    Zs = active_standardise(Z, tr)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.05)
    clf.fit(Zs[tr], y[tr], sample_weight=w)
    return clf.decision_function(Zs[te])


def main():
    M = load_retained()
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    y_all = (M["label"] == "leak").astype(int).values
    rows = []
    for fold in C.DEV_SITES:
        Z = np.load(os.path.join(C.DERIVED, "emb", f"emb_{fold.replace(' ', '')}.npy")).astype(np.float32)
        tr = np.where(M["site"].isin([s for s in C.DEV_SITES if s != fold]))[0]
        # oracle, cross-fitted by deployment
        sc = np.zeros(len(tr))
        for a, b in GroupKFold(5).split(tr, groups=M["deployment"].values[tr]):
            sc[b] = logit_lr(Z, y_all, tr[a], tr[b])
        Mt = M.iloc[tr]
        N = S.night_table(Mt, sc)
        lab = Mt.groupby("deployment")["label"].first().eq("leak").astype(int).to_dict()
        r = S.components(N, lab)
        r.update(fold=fold, est="oracle")
        rows.append(r)
        # known part, as a method sees it (scores cross-fitted within the known part)
        ks = []
        for draw in range(C.N_DRAWS):
            g = Guard(M, P, fold, C.KNOWN_SHARE, draw)
            kn = g.idx_known
            yk = np.zeros(len(y_all), int)
            yk[kn] = g.known_labels(kn)
            sc = np.zeros(len(kn))
            deps = M["deployment"].values[kn]
            nsplit = min(4, len(np.unique(deps)))
            for a, b in GroupKFold(nsplit).split(kn, groups=deps):
                if len(np.unique(yk[kn[a]])) < 2:
                    sc[b] = np.nan
                    continue
                sc[b] = logit_lr(Z, yk, kn[a], kn[b])
            ok = ~np.isnan(sc)
            Mk = M.iloc[kn[ok]]
            N = S.night_table(Mk, sc[ok])
            lab = dict(zip(Mk["deployment"], yk[kn[ok]]))
            ks.append(S.components(N, lab))
        r = pd.DataFrame(ks).mean(numeric_only=True).to_dict()
        r.update(fold=fold, est="known (mean of 20)")
        rows.append(r)
    R = pd.DataFrame(rows)
    R["delta"] = R["mu1"] - R["mu0"]
    R["dev_share_of_u"] = R["sa2"] / R["su2"]
    cols = ["fold", "est", "n_dep", "delta", "se2", "su2", "sa2", "sb2", "rho", "rho_dev",
            "dev_share_of_u", "m_w", "deff"]
    R[cols].to_csv(os.path.join(C.DERIVED, "s3_structure.csv"), index=False)
    pd.set_option("display.width", 200)
    print(R[cols].round(3).to_string(index=False))
    o = R[R.est == "oracle"]
    print("\noracle median: rho %.2f, device share of u %.2f, DEFF %.1f, m_w %.1f" %
          (o.rho.median(), o.dev_share_of_u.median(), o.deff.median(), o.m_w.median()))


if __name__ == "__main__":
    main()
