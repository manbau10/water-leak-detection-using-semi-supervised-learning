"""Stage 6. Objective 2: what does each model listen to?

    python code/s6_explain.py

Frequency is split into 16 bands (4 mel bands each, 0 to 2,048 Hz).
Data side (training districts of each fold, labels used for description only):
    leak cue L_g      pooled within-district effect size (Cohen's d) of band energy, leak vs no leak
    district cue D_g  share of band-energy variance explained by the district, no-leak recordings only
Model side (frozen PANNs + head, methods trained with Stage 4 code, 25% known, 5 draws):
    importance I_g    mean absolute change of the leak score on the held-out district when band g
                      is hidden (set to the training mean)
Measures:
    leak alignment      Spearman(I, |L|)       does the model use the bands where leaks differ?
    district alignment  Spearman(I, D)         does it use the bands that identify a district?
    stability           mean Spearman between a method's importance profiles across folds
    link to accuracy    Spearman across (method, fold, draw) between alignment and held-out AUC
Per-district leak signatures (signed d per band) explain why one district fails.
Outputs: derived/s6_*.csv, tables/s6_*.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import p3config as C
import p3lib as L
import nets
import s4_ssl
from guard import Guard, load_retained

warnings.filterwarnings("ignore")
G = 16
METHODS = ["sup", "fixmatch", "essm", "meanteacher", "dbfm_noM2", "ceiling"]
DRAWS = 5


def band_edges():
    hz = L._mel_to_hz(np.linspace(L._hz_to_mel(C.FMIN), L._hz_to_mel(C.FMAX), C.N_MELS + 2))
    centres = hz[1:-1]
    return [(float(centres[4 * g]), float(centres[4 * g + 3])) for g in range(G)]


def band_energy(X):
    return X.reshape(len(X), G, 4, -1).mean(axis=(2, 3))


def cohen_d(a, b):
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / (s + 1e-9)


def leak_cue(E, y, site, sites):
    """Pooled within-district d per band, weighted by district size; and per-district signed d."""
    per = {}
    for s in sites:
        ix = site == s
        if len(np.unique(y[ix])) < 2:
            continue
        per[s] = np.array([cohen_d(E[ix & (y == 1), g], E[ix & (y == 0), g]) for g in range(G)])
    w = np.array([np.sum(site == s) for s in per])
    pooled = (np.stack(list(per.values())) * w[:, None]).sum(0) / w.sum()
    return pooled, per


def district_cue(E, y, site, sites):
    ix = np.isin(site, sites) & (y == 0)
    e, s = E[ix], site[ix]
    tot = e.var(0)
    between = sum((s == k).mean() * (e[s == k].mean(0) - e.mean(0)) ** 2 for k in np.unique(s))
    return between / (tot + 1e-9)


def main():
    M = load_retained()
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    X0 = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    y = (M["label"] == "leak").astype(int).values
    site = M["site"].values
    E_all = band_energy(X0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trunk = nets.load_panns().to(dev).eval()

    # data-side signatures over all development districts (description)
    pooled_all, per_site = leak_cue(E_all, y, site, C.DEV_SITES)
    sig = pd.DataFrame(per_site, index=[f"{a:.0f}-{b:.0f} Hz" for a, b in band_edges()])
    sig["pooled"] = pooled_all
    sig["district_cue"] = district_cue(E_all, y, site, C.DEV_SITES)
    sig.round(3).to_csv(os.path.join(C.TABLES, "s6_band_signatures.csv"))

    rows, profiles = [], []
    for fold in C.DEV_SITES:
        train_sites = [s for s in C.DEV_SITES if s != fold]
        tr = np.isin(site, train_sites)
        Lg, _ = leak_cue(E_all, y, site, train_sites)
        Dg = district_cue(E_all, y, site, train_sites)
        mu = X0[tr].mean(axis=(0, 2), keepdims=True)
        sd = X0[tr].std(axis=(0, 2), keepdims=True) + 1e-6
        te = np.where(site == fold)[0]
        Xt = (X0[te] - mu) / sd
        # embeddings of the held-out district with each band hidden
        Zt = nets.embed(trunk, Xt, dev)
        Zocc = []
        for g in range(G):
            Xo = Xt.copy()
            Xo[:, 4 * g:4 * g + 4, :] = 0.0
            Zocc.append(nets.embed(trunk, Xo, dev))
        # same transform as the heads (Stage 4 load_fold)
        Zw_np = np.load(os.path.join(C.DERIVED, "emb", f"emb_{fold.replace(' ', '')}.npy")).astype(np.float32)
        sdz = Zw_np[tr].std(0)
        keep = sdz > 1e-4
        muz = Zw_np[tr][:, keep].mean(0)
        tf = lambda Z: torch.from_numpy(((Z[:, keep] - muz) / sdz[keep]).astype(np.float32)).to(s4_ssl.DEV)
        Zw, Zs = s4_ssl.load_fold(M, fold)
        Znp = Zw.cpu().numpy()
        Zt_t, Zocc_t = tf(Zt), [tf(z) for z in Zocc]
        yt = y[te]
        for draw in range(DRAWS):
            g_ = Guard(M, P, fold, C.KNOWN_SHARE, draw)
            rho_k = s4_ssl.S.known_rho(M, Znp, g_.idx_known, g_.known_labels(g_.idx_known))
            for meth in METHODS:
                _, _, _, info = s4_ssl.run(meth, M, Zw, Zs, g_, seed=1000 * draw + 7, rho_known=rho_k)
                head = torch.nn.Linear(Zw.shape[1], 1).to(s4_ssl.DEV)
                head.load_state_dict({k: v.to(s4_ssl.DEV) for k, v in info["model"].items()})
                with torch.no_grad():
                    s0 = head(Zt_t).squeeze(1).cpu().numpy()
                    imp = np.array([np.abs(s0 - head(z).squeeze(1).cpu().numpy()).mean() for z in Zocc_t])
                imp = imp / (imp.sum() + 1e-9)
                auc = roc_auc_score(yt, s0) if len(np.unique(yt)) > 1 else np.nan
                rows.append(dict(fold=fold, draw=draw, method=meth, auc=auc,
                                 leak_align=spearmanr(imp, np.abs(Lg)).correlation,
                                 district_align=spearmanr(imp, Dg).correlation))
                profiles.append(dict(fold=fold, draw=draw, method=meth, **{f"b{g}": imp[g] for g in range(G)}))
        print(fold, flush=True)
    R = pd.DataFrame(rows)
    Pf = pd.DataFrame(profiles)
    R.to_csv(os.path.join(C.DERIVED, "s6_alignment.csv"), index=False)
    Pf.to_csv(os.path.join(C.DERIVED, "s6_importance.csv"), index=False)

    bcols = [f"b{g}" for g in range(G)]
    stab = {}
    for m, g in Pf.groupby("method"):
        prof = g.groupby("fold")[bcols].mean().values
        cc = [spearmanr(prof[i], prof[j]).correlation for i in range(len(prof)) for j in range(i + 1, len(prof))]
        stab[m] = np.mean(cc)
    S = R.groupby("method")[["auc", "leak_align", "district_align"]].mean()
    S["stability_across_districts"] = pd.Series(stab)
    S = S.loc[METHODS].round(3)
    S.to_csv(os.path.join(C.TABLES, "s6_summary.csv"))
    Rv = R.dropna(subset=["auc"]).copy()
    Rv["net_align"] = Rv["leak_align"] - Rv["district_align"]
    link = {c: spearmanr(Rv[c], Rv["auc"]) for c in ["leak_align", "district_align", "net_align"]}
    # within-fold link (removes district difficulty)
    Rv["auc_c"] = Rv["auc"] - Rv.groupby("fold")["auc"].transform("mean")
    Rv["net_c"] = Rv["net_align"] - Rv.groupby("fold")["net_align"].transform("mean")
    within = spearmanr(Rv["net_c"], Rv["auc_c"])
    imp_mean = Pf.groupby("method")[bcols].mean().loc[METHODS]
    imp_mean.columns = sig.index
    imp_mean.T.round(3).to_csv(os.path.join(C.TABLES, "s6_importance_by_band.csv"))
    pd.set_option("display.width", 220)
    print(sig.round(2).to_string())
    print(S.to_string())
    for c, r in link.items():
        print(f"link {c} vs AUC: Spearman {r.correlation:.2f} (p {r.pvalue:.3g}), n={len(Rv)}")
    print(f"within-district link net_align vs AUC: Spearman {within.correlation:.2f} (p {within.pvalue:.3g})")
    print(imp_mean.T.round(3).to_string())


if __name__ == "__main__":
    main()
