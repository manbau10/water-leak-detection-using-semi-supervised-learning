"""Stage 13. Uncertainty over districts and pipes, not only over labelling rounds.

    python code/s13_uncertainty.py [--stage s4|s9|all] [--B 2000]

The sample is small: 51 pipes, 17 leaking, 9 districts. A spread over random labelling rounds
alone hides that. Here every comparison is re-computed on hierarchical bootstrap samples:
    1. districts are drawn with replacement (the development districts with both classes),
    2. inside each drawn district, leaking pipes and non-leaking pipes are drawn with
       replacement (stratified, so the district AUC stays defined); a pipe brings all its
       recordings,
    3. labelling rounds (draws) are drawn with replacement.
For a method m and the reference (supervised), the statistic is the mean over drawn districts
and rounds of AUC_m - AUC_sup, computed on the same resampled recordings (paired).
Reported: mean gain, 95% interval, and the share of bootstrap samples with gain <= 0.

Also: the Objective 1 and Objective 4 claims with districts resampled, and the prospective
districts with their non-leaking pipes resampled (each has one leaking pipe, so this interval
covers pipe-to-pipe variation only, not district-to-district variation).
Outputs: tables/s13_*.csv
"""
import os
import argparse
import warnings

import numpy as np
import pandas as pd

import p3config as C
from guard import load_retained

warnings.filterwarnings("ignore")


def wauc(s, y, w):
    """Weighted AUC (Mann-Whitney with ties), weights = bootstrap multiplicities."""
    o = np.argsort(s, kind="mergesort")
    s, y, w = s[o], y[o], w[o]
    pos_w = w * (y == 1)
    neg_w = w * (y == 0)
    # cumulative negative weight strictly below each score, ties counted half
    uniq, start = np.unique(s, return_index=True)
    neg_c = np.concatenate([[0], np.cumsum(neg_w)])
    end = np.append(start[1:], len(s))
    below = neg_c[start]
    tie = neg_c[end] - neg_c[start]
    grp = np.repeat(np.arange(len(uniq)), end - start)
    num = (pos_w * (below[grp] + 0.5 * tie[grp])).sum()
    den = pos_w.sum() * neg_w.sum()
    return num / den if den > 0 else np.nan


class Bank:
    """Target scores of one stage, indexed by district, pipe, method and draw."""

    def __init__(self, P, M):
        self.y = (M["label"].values == "leak").astype(int)
        self.dep = M["deployment"].values
        P = P[P["fold"].isin([f"Site {i}" for i in range(1, 7)])]       # districts with both classes
        self.methods = sorted(P["method"].unique())
        self.draws = sorted(P["draw"].unique())
        self.d = {}
        for fold, g in P.groupby("fold"):
            rows = np.sort(g["row"].unique())
            pos = {r: i for i, r in enumerate(rows)}
            S = np.full((len(self.methods), len(self.draws), len(rows)), np.nan)
            mi = {m: i for i, m in enumerate(self.methods)}
            di = {d: i for i, d in enumerate(self.draws)}
            for (m, dr), h in g.groupby(["method", "draw"]):
                S[mi[m], di[dr], [pos[r] for r in h["row"]]] = h["score"].values
            pipes = pd.Series(self.dep[rows]).values
            pl = pd.Series(self.y[rows]).groupby(pipes).mean().gt(0.5)
            self.d[fold] = dict(rows=rows, S=S, pipes=pipes, y=self.y[rows],
                                leak=list(pl[pl].index), nol=list(pl[~pl].index))
        self.folds = sorted(self.d)

    def boot(self, pairs, B, seed=0):
        rng = np.random.default_rng(seed)
        mi = {m: i for i, m in enumerate(self.methods)}
        out = {p: np.zeros(B) for p in pairs}
        absv = {m: np.zeros(B) for m in self.methods}
        for b in range(B):
            fs = rng.choice(self.folds, len(self.folds))
            ds = rng.choice(len(self.draws), len(self.draws))
            acc = {m: [] for m in self.methods}
            for f in fs:
                D = self.d[f]
                pick = list(rng.choice(D["leak"], len(D["leak"]))) + list(rng.choice(D["nol"], len(D["nol"])))
                cnt = pd.Series(pick).value_counts()
                w = pd.Series(D["pipes"]).map(cnt).fillna(0).values
                keep = w > 0
                for m in self.methods:
                    v = [wauc(D["S"][mi[m], d][keep], D["y"][keep], w[keep]) for d in ds]
                    acc[m].append(np.nanmean(v))
            for m in self.methods:
                absv[m][b] = np.mean(acc[m])
            for (m, ref) in pairs:
                out[(m, ref)][b] = np.mean(np.array(acc[m]) - np.array(acc[ref]))
        rows = []
        for (m, ref), v in out.items():
            rows.append(dict(method=m, reference=ref, mean_gain=v.mean(), lo=np.quantile(v, 0.025),
                             hi=np.quantile(v, 0.975), p_gain_le_0=float((v <= 0).mean())))
        ab = pd.DataFrame({m: dict(auc=v.mean(), lo=np.quantile(v, 0.025), hi=np.quantile(v, 0.975))
                           for m, v in absv.items()}).T
        return pd.DataFrame(rows), ab


def stage_s4(M, B):
    res, absr = [], []
    for share in (0.10, 0.20, 0.25, 0.30, 0.40, 0.50):
        P = pd.read_csv(os.path.join(C.DERIVED, "s4", f"pred_{share:.2f}.csv.gz"))
        P = P[P["method"].isin(["sup", "fixmatch", "essm", "freematch", "meanteacher",
                                "dbfm_noM2", "fm_m3raw", "fm_m1", "dbfm", "ceiling"])]
        bank = Bank(P, M)
        pairs = [(m, "sup") for m in bank.methods if m != "sup"] + [("dbfm_noM2", "fixmatch"),
                                                                     ("dbfm_noM2", "essm")]
        r, a = bank.boot(pairs, B, seed=int(share * 100))
        r["share"], a["share"] = share, share
        res.append(r)
        absr.append(a.reset_index().rename(columns={"index": "method"}))
        print("s4", share, flush=True)
    R, A = pd.concat(res), pd.concat(absr)
    R.round(4).to_csv(os.path.join(C.TABLES, "s13_s4_gains.csv"), index=False)
    A.round(4).to_csv(os.path.join(C.TABLES, "s13_s4_auc.csv"), index=False)
    return R


def stage_s9(M, B):
    P = pd.read_csv(os.path.join(C.DERIVED, "s9", "pred_0.25.csv.gz"))
    P = P[P["method"] != "essm"]       # first ESSM copy: 5 draws only, superseded by essm_paper
    bank = Bank(P, M)
    pairs = [(m, "sup") for m in bank.methods if m != "sup"]
    if "dbfm_fix" in bank.methods:
        pairs += [("dbfm_fix", "dbfm"), ("dbfm_fix", "fixmatch")]
    # methods with fewer draws (the first ESSM copy) are compared on the draws they share
    R, A = bank.boot(pairs, B, seed=9)
    R.round(4).to_csv(os.path.join(C.TABLES, "s13_s9_gains.csv"), index=False)
    A.reset_index().rename(columns={"index": "method"}).round(4).to_csv(
        os.path.join(C.TABLES, "s13_s9_auc.csv"), index=False)
    print("s9 done", flush=True)
    return R


def district_boot(df, col_a, col_b, B, seed):
    """Mean over districts of (a - b), districts resampled; df has one row per district."""
    rng = np.random.default_rng(seed)
    d = (df[col_a] - df[col_b]).values
    bs = np.array([rng.choice(d, len(d)).mean() for _ in range(B)])
    return dict(mean=d.mean(), lo=np.quantile(bs, 0.025), hi=np.quantile(bs, 0.975),
                p_le_0=float((bs <= 0).mean()), districts=len(d))


def objectives_1_4(B):
    rows = []
    R0 = pd.read_csv(os.path.join(C.DERIVED, "s5_budget.csv"))
    R = R0[~R0.fold.isin(["Site 7", "all"])]
    for share in (0.10, 0.25, 0.50):
        g = R[(R.share == share) & R.arm.isin(["pipe", "record"])].groupby(["fold", "arm"])["auc"].mean().unstack()
        r = district_boot(g, "record", "pipe", B, 1)
        rows.append(dict(claim=f"O1: random recordings minus whole pipes, same count, {int(share*100)}%", **r))
        rs = R0[(R0.arm == "randsplit") & (R0.share == share)]["auc"].mean()
        g["randsplit"] = rs
        r = district_boot(g, "randsplit", "pipe", B, 2)
        rows.append(dict(claim=f"O1: random-split AUC minus new-district AUC, {int(share*100)}%", **r))
    A = pd.read_csv(os.path.join(C.DERIVED, "s8_acquisition.csv"))
    for k in (8, 16):
        g = A[A.checks == k].groupby(["fold", "strategy"])[["leaks_found", "auc"]].mean()
        for s in ("loudest", "index_l0.5", "pipe_uncert", "rec_uncert"):
            gl = g["leaks_found"].unstack()
            rows.append(dict(claim=f"O4: leaks found, {s} minus random, {k} checks",
                             **district_boot(gl, s, "random", B, 3)))
            ga = g["auc"].unstack().dropna()
            rows.append(dict(claim=f"O4: AUC, {s} minus random, {k} checks",
                             **district_boot(ga, s, "random", B, 4)))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(C.TABLES, "s13_objectives_1_4.csv"), index=False)
    print(T.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    M = load_retained()
    pd.set_option("display.width", 220)
    if a.stage in ("all", "o14"):
        objectives_1_4(a.B)
    if a.stage in ("all", "s4"):
        R = stage_s4(M, a.B)
        print(R.round(3).to_string(index=False))
    if a.stage in ("all", "s9"):
        R = stage_s9(M, a.B)
        print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
