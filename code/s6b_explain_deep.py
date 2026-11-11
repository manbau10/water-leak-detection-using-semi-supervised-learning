"""Stage 6b. Objective 2 for the deep networks of Stage 9 (no retraining; saved models are loaded).

    python code/s6b_explain_deep.py [--share 0.25]

For every saved network (method x fold x draw), each of the 16 frequency bands of the held-out
district's log mel is hidden in turn (set to the training mean, i.e. 0 after scaling) and the mean
absolute change of the leak score is the band's importance. Alignment, stability and the link to
AUC are computed as in s6_explain.py.
Outputs: derived/s6b_*.csv, tables/s6b_*.csv
"""
import os
import glob
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import p3config as C
import nets
from guard import load_retained
from s6_explain import G, band_edges, band_energy, leak_cue, district_cue

warnings.filterwarnings("ignore")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def scores(model, X, batch=256):
    return np.concatenate([model(torch.from_numpy(X[i:i + batch]).to(DEV)).float().cpu().numpy()
                           for i in range(0, len(X), batch)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", type=float, default=C.KNOWN_SHARE)
    a = ap.parse_args()
    tag = f"{a.share:.2f}"
    M = load_retained()
    X0 = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    y = (M["label"] == "leak").astype(int).values
    site = M["site"].values
    E = band_energy(X0)
    rows, prof = [], []
    for fold in C.DEV_SITES:
        ft = fold.replace(" ", "")
        train_sites = [s for s in C.DEV_SITES if s != fold]
        Lg, _ = leak_cue(E, y, site, train_sites)
        Dg = district_cue(E, y, site, train_sites)
        nf = os.path.join(C.DERIVED, "s9", "norm", f"{ft}.npz")
        if not os.path.exists(nf):                   # fold not trained yet
            continue
        nz = np.load(nf)
        te = np.where(site == fold)[0]
        Xt = ((X0[te] - nz["mu"]) / nz["sd"]).astype(np.float32)
        Xo = []
        for g in range(G):
            x = Xt.copy()
            x[:, 4 * g:4 * g + 4, :] = 0.0
            Xo.append(x)
        for f in sorted(glob.glob(os.path.join(C.DERIVED, "s9", "models", tag, f"*_{ft}_d*.pt"))):
            ck = torch.load(f, map_location=DEV, weights_only=False)
            model = (nets.ESSMNet() if ck.get("arch") == "ESSMNet" else nets.ResNetSmall(width=ck["width"])).to(DEV).eval()
            model.load_state_dict(ck["state_dict"])
            s0 = scores(model, Xt)
            imp = np.array([np.abs(s0 - scores(model, x)).mean() for x in Xo])
            imp = imp / (imp.sum() + 1e-9)
            auc = roc_auc_score(y[te], s0) if len(np.unique(y[te])) > 1 else np.nan
            rows.append(dict(fold=fold, draw=ck["draw"], method=ck["method"], auc=auc,
                             leak_align=spearmanr(imp, np.abs(Lg)).correlation,
                             district_align=spearmanr(imp, Dg).correlation))
            prof.append(dict(fold=fold, draw=ck["draw"], method=ck["method"],
                             **{f"b{g}": imp[g] for g in range(G)}))
        print(fold, flush=True)
    R, P = pd.DataFrame(rows), pd.DataFrame(prof)
    R.to_csv(os.path.join(C.DERIVED, "s6b_alignment.csv"), index=False)
    P.to_csv(os.path.join(C.DERIVED, "s6b_importance.csv"), index=False)
    bcols = [f"b{g}" for g in range(G)]
    stab = {}
    for m, g in P.groupby("method"):
        pr = g.groupby("fold")[bcols].mean().values
        stab[m] = np.mean([spearmanr(pr[i], pr[j]).correlation
                           for i in range(len(pr)) for j in range(i + 1, len(pr))])
    S = R.groupby("method")[["auc", "leak_align", "district_align"]].mean()
    S["stability_across_districts"] = pd.Series(stab)
    S.round(3).to_csv(os.path.join(C.TABLES, "s6b_summary.csv"))
    imp = P.groupby("method")[bcols].mean()
    imp.columns = [f"{lo:.0f}-{hi:.0f} Hz" for lo, hi in band_edges()]
    imp.T.round(3).to_csv(os.path.join(C.TABLES, "s6b_importance_by_band.csv"))
    Rv = R.dropna(subset=["auc"]).copy()
    Rv["net"] = Rv["leak_align"] - Rv["district_align"]
    Rv["auc_c"] = Rv["auc"] - Rv.groupby("fold")["auc"].transform("mean")
    Rv["net_c"] = Rv["net"] - Rv.groupby("fold")["net"].transform("mean")
    pd.set_option("display.width", 220)
    print(S.round(3).to_string())
    print("link net vs AUC:", spearmanr(Rv["net"], Rv["auc"]))
    print("within-district link:", spearmanr(Rv["net_c"], Rv["auc_c"]))
    print(imp.T.round(3).to_string())


if __name__ == "__main__":
    main()
