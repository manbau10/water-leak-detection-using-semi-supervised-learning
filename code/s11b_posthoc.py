"""Stage 11b. Prospective districts: scores from the saved models, pipe-level uncertainty, and the
post-hoc runs of the two methods added after the prospective test.

    python code/s11b_posthoc.py [--train]

1. Scores of every saved Stage 11 model on Sites 8 and 9 are recomputed (no retraining) and
   saved to derived/s11/pred_target.csv.gz.
2. --train: the faithful ESSM (essm_paper) and the corrected DB-FixMatch (dbfm_fix) are trained on
   fold P with the pre-registered deep protocol (25%, draws 0-4, 1000 steps). They were defined
   after the prospective test, so their results are POST HOC and are labelled so. Models saved.
3. Pipe bootstrap: each new district has one leaking pipe, which is kept; the non-leaking pipes
   and the draws are resampled. The interval covers pipe-to-pipe variation inside these two
   districts only.
Outputs: derived/s11/pred_target.csv.gz, tables/s11b_*.csv
"""
import os
import glob
import argparse
import warnings

os.environ["P3_UNLOCK_PROSPECTIVE"] = "yes"

import numpy as np
import pandas as pd
import torch

import p3config as C
import dbstruct as S
import nets
import s4_ssl
import s9_deep
from guard import Guard, load_retained
from s13_uncertainty import wauc

warnings.filterwarnings("ignore")
OUT = os.path.join(C.DERIVED, "s11")


def recompute(M):
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    te = Guard(M, P, "P", C.KNOWN_SHARE, 0).idx_target
    rows = []
    Zw, _ = s4_ssl.load_fold(M, "P")
    for f in sorted(glob.glob(os.path.join(OUT, "models", "frozen_P_d*.pt"))):
        ck = torch.load(f, map_location=s4_ssl.DEV, weights_only=False)
        for m, sd in ck["heads"].items():
            head = torch.nn.Linear(Zw.shape[1], 1).to(s4_ssl.DEV)
            head.load_state_dict({k: v.to(s4_ssl.DEV) for k, v in sd.items()})
            with torch.no_grad():
                s = head(Zw[te]).squeeze(1).cpu().numpy()
            rows.append(pd.DataFrame(dict(stage="frozen", method=m, draw=ck["draw"], row=te, score=s,
                                          posthoc=False)))
    X0 = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    X = s9_deep.load_fold(M, X0, "P")
    for f in sorted(glob.glob(os.path.join(OUT, "models", "deep_*_P_d*.pt"))):
        ck = torch.load(f, map_location=s9_deep.DEV, weights_only=False)
        net = (nets.ESSMNet() if ck.get("arch") == "ESSMNet" else nets.ResNetSmall(width=ck["width"]))
        net = net.to(s9_deep.DEV)
        net.load_state_dict(ck["state_dict"])
        s = s9_deep.predict(net, X, te)
        rows.append(pd.DataFrame(dict(stage="deep", method=ck["method"], draw=ck["draw"], row=te, score=s,
                                      posthoc=bool(ck.get("posthoc", False)))))
    R = pd.concat(rows)
    R.to_csv(os.path.join(OUT, "pred_target.csv.gz"), index=False)
    return R


def train_posthoc(M):
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    X0 = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    X = s9_deep.load_fold(M, X0, "P")
    Zp = np.load(os.path.join(C.DERIVED, "emb", "emb_P.npy")).astype(np.float32)
    for draw in range(5):
        g = Guard(M, P, "P", C.KNOWN_SHARE, draw)
        rho_k = S.known_rho(M, Zp, g.idx_known, g.known_labels(g.idx_known))
        for meth in ("essm_paper", "dbfm_fix"):
            f = os.path.join(OUT, "models", f"deep_{meth}_P_d{draw}.pt")
            if os.path.exists(f):
                continue
            final, _, _, _, _ = s9_deep.run(meth, M, X, g, 1000, 1000 * draw + 11, rho_k, None)
            torch.save(dict(state_dict=final.state_dict(), width=s9_deep.WIDTH, method=meth, draw=draw,
                            fold="P", arch="ESSMNet" if meth == "essm_paper" else "ResNetSmall",
                            posthoc=True, norm_file="s11/norm_P.npz",
                            note="defined after the prospective test; not pre-registered"), f)
            print("post-hoc", meth, draw, flush=True)


def pipe_boot(M, R, B=2000, seed=11):
    y = (M["label"].values == "leak").astype(int)
    dep = M["deployment"].values
    site = M["site"].values
    rng = np.random.default_rng(seed)
    out = []
    for stage, g in R.groupby("stage"):
        meths = sorted(g["method"].unique())
        draws = sorted(g["draw"].unique())
        for st in C.PROSPECTIVE_SITES:
            h = g[site[g["row"].values] == st]
            rows = np.sort(h["row"].unique())
            pos = {r: i for i, r in enumerate(rows)}
            Sc = {}
            for (m, d), k in h.groupby(["method", "draw"]):
                v = np.full(len(rows), np.nan)
                v[[pos[r] for r in k["row"]]] = k["score"].values
                Sc[(m, d)] = v
            pipes = dep[rows]
            yl = y[rows]
            pl = pd.Series(yl).groupby(pipes).mean().gt(0.5)
            leak, nol = list(pl[pl].index), list(pl[~pl].index)
            stats = {m: [] for m in meths}
            for b in range(B):
                pick = leak + list(rng.choice(nol, len(nol)))
                w = pd.Series(pipes).map(pd.Series(pick).value_counts()).fillna(0).values
                k = w > 0
                ds = rng.choice(draws, len(draws))
                for m in meths:
                    vals = [wauc(Sc[(m, d)][k], yl[k], w[k]) for d in ds if (m, d) in Sc]
                    stats[m].append(np.mean(vals) if vals else np.nan)
            base = np.array(stats["sup"])
            for m in meths:
                v = np.array(stats[m])
                gain = v - base
                out.append(dict(stage=stage, site=st, method=m, auc=np.nanmean(v),
                                auc_lo=np.nanquantile(v, 0.025), auc_hi=np.nanquantile(v, 0.975),
                                gain=np.nanmean(gain), gain_lo=np.nanquantile(gain, 0.025),
                                gain_hi=np.nanquantile(gain, 0.975),
                                p_gain_le_0=float(np.nanmean(gain <= 0)),
                                posthoc=bool(g[g.method == m]["posthoc"].any())))
    T = pd.DataFrame(out)
    T.round(4).to_csv(os.path.join(C.TABLES, "s11b_pipe_bootstrap.csv"), index=False)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    M = load_retained()
    if a.train:
        train_posthoc(M)
    R = recompute(M)
    T = pipe_boot(M, R)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
