"""Stage 4b. Summarise Stage 4 (development folds).

    python code/s4b_summary.py [--share 0.25]

Per method, mean over 20 draws with the 2.5 and 97.5 percentiles across draws:
    auc_site     mean of district AUCs (Sites 1 to 6; Site 7 has no leak)
    auc_pooled   AUC of target scores pooled across the 7 folds
    auc_dep      deployment AUC, mean recording probability per deployment, pooled
    false_leak   share of recordings scored as leak (p > 0.5) in Sites 6 and 7
    pseudo       coverage, accuracy, leak precision and recall of pseudo-labels (unknown part)
Output: tables/s4_summary_<share>.csv and printed tables.
"""
import os
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import p3config as C
from guard import load_retained

warnings.filterwarnings("ignore")


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", type=float, default=C.KNOWN_SHARE)
    ap.add_argument("--stage", default="s4", help="s4 (frozen PANNs) or s9 (deep end to end)")
    a = ap.parse_args()
    tag = f"{a.share:.2f}"
    M = load_retained()
    P = pd.read_csv(os.path.join(C.DERIVED, a.stage, f"pred_{tag}.csv.gz"))
    P["y"] = (M["label"].values[P["row"]] == "leak").astype(int)
    P["dep"] = M["deployment"].values[P["row"]]
    P["p"] = 1 / (1 + np.exp(-P["score"]))
    rows = []
    for (meth, draw), g in P.groupby(["method", "draw"]):
        per = {f: auc(h.y, h.score) for f, h in g.groupby("fold")}
        d = g.groupby("dep").agg(y=("y", "first"), p=("p", "mean"))
        rows.append(dict(method=meth, draw=draw,
                         auc_site=np.nanmean(list(per.values())),
                         auc_pooled=auc(g.y, g.score), auc_dep=auc(d.y, d.p),
                         false_leak_S6=(g[g.fold == "Site 6"].query("y == 0").p > 0.5).mean(),
                         false_leak_S7=(g[g.fold == "Site 7"].p > 0.5).mean(),
                         **{f"auc_{f.replace(' ', '')}": v for f, v in per.items()}))
    R = pd.DataFrame(rows)
    Q = pd.read_csv(os.path.join(C.DERIVED, a.stage, f"pseudo_{tag}.csv"))
    Qm = Q.groupby("method")[["coverage", "acc", "leak_precision", "leak_recall"]].mean()

    def ci(x):
        return f"{x.mean():.3f} [{x.quantile(0.025):.3f}, {x.quantile(0.975):.3f}]"

    order = ["sup", "fixmatch", "essm", "essm_paper", "freematch", "meanteacher", "contrastive",
             "dbfm", "dbfm_fix", "dbfm_noM1", "dbfm_noM2", "dbfm_noM3", "fm_m1", "fm_m3raw", "ceiling"]
    order = [m for m in order if m in set(R.method)]
    S = R.groupby("method").agg({c: ci for c in ["auc_site", "auc_pooled", "auc_dep"]})
    S["false_leak_S6"] = R.groupby("method")["false_leak_S6"].mean().round(3)
    S["false_leak_S7"] = R.groupby("method")["false_leak_S7"].mean().round(3)
    S = S.join(Qm.round(3)).loc[order]
    per_site = R.groupby("method")[[c for c in R.columns if c.startswith("auc_Site")]].mean().round(3).loc[order]
    # paired difference against the supervised floor, per draw
    base = R[R.method == "sup"].set_index("draw")
    diff = {m: ci(R[R.method == m].set_index("draw")["auc_site"] - base["auc_site"]) for m in order}
    S["auc_site_minus_sup"] = pd.Series(diff)
    os.makedirs(C.TABLES, exist_ok=True)
    # paired test of the mean gain over supervised (bootstrap over draws, Wilcoxon)
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(0)
    tests = {}
    for m in order:
        d = (R[R.method == m].set_index("draw")["auc_site"] - base["auc_site"]).dropna()
        if m == "sup" or len(d) < 3:
            continue
        bs = [rng.choice(d.values, len(d)).mean() for _ in range(5000)]
        tests[m] = dict(mean_gain=d.mean(), lo=np.quantile(bs, 0.025), hi=np.quantile(bs, 0.975),
                        wins=int((d > 0).sum()), n=len(d), p=wilcoxon(d).pvalue if (d != 0).any() else 1.0)
    Tt = pd.DataFrame(tests).T.round(4)
    Tt.to_csv(os.path.join(C.TABLES, f"{a.stage}_gain_test_{tag}.csv"))
    S.to_csv(os.path.join(C.TABLES, f"{a.stage}_summary_{tag}.csv"))
    per_site.to_csv(os.path.join(C.TABLES, f"{a.stage}_per_site_{tag}.csv"))
    print(Tt.to_string())
    pd.set_option("display.width", 250)
    print(S.to_string())
    print()
    print(per_site.to_string())


if __name__ == "__main__":
    main()
