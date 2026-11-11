"""Stage 11. The one-time prospective test on Sites 8 and 9 (recorded after the plan was written).

    python code/s11_prospective.py

Run once, after every development choice is frozen and derived/preregistered_predictions.json
exists. Training uses Sites 1 to 7 with 25% of pipes labelled. The unlabelled pool is the other
development pipes plus the recordings of Sites 8 and 9. Labels of Sites 8 and 9 are opened only
for scoring. Every trained model is saved.

    A  frozen PANNs, 20 draws: sup, fixmatch, essm, freematch, meanteacher, dbfm_noM2 (DB-FixMatch), ceiling
    B  deep end to end, 5 draws: sup, fixmatch, essm, meanteacher, contrastive, dbfm, ceiling
    C  P5: checks needed to reach the leaking pipe when pipes are checked loudest first
    D  P6: leak band signature of Sites 8 and 9
    E  P7: label-free leak-share estimates
Outputs in derived/s11/ and tables/s11_*.csv
"""
import os
import json
import time
import warnings

os.environ["P3_UNLOCK_PROSPECTIVE"] = "yes"

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import p3config as C
import dbstruct as S
import s4_ssl
import s9_deep
from guard import Guard, load_retained
from s6_explain import band_energy, leak_cue, band_edges

warnings.filterwarnings("ignore")
OUT = os.path.join(C.DERIVED, "s11")
FROZEN = ["sup", "fixmatch", "essm", "freematch", "meanteacher", "dbfm_noM2", "ceiling"]
DEEP = ["sup", "fixmatch", "essm", "meanteacher", "contrastive", "dbfm", "ceiling"]


def per_site(M, rows, score, y):
    out = {}
    for s in C.PROSPECTIVE_SITES:
        ix = M["site"].values[rows] == s
        out[f"auc_{s.replace(' ', '')}"] = roc_auc_score(y[rows][ix], score[ix])
        # checks to reach the leaking pipe, loudest first (mean probability per pipe)
        T = pd.DataFrame(dict(dep=M["deployment"].values[rows][ix], s=score[ix], y=y[rows][ix]))
        P = T.groupby("dep").agg(s=("s", "mean"), y=("y", "mean")).sort_values("s", ascending=False)
        leak_rank = [i + 1 for i, v in enumerate(P["y"].values) if v > 0.5]
        out[f"checks_{s.replace(' ', '')}"] = leak_rank[0] if leak_rank else np.nan
        out[f"pipes_{s.replace(' ', '')}"] = len(P)
    out["auc_mean"] = np.mean([out[f"auc_{s.replace(' ', '')}"] for s in C.PROSPECTIVE_SITES])
    return out


def main():
    assert os.path.exists(os.path.join(C.DERIVED, "preregistered_predictions.json"))
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    M = load_retained()
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    y = (M["label"] == "leak").astype(int).values
    t0 = time.time()
    rows = []

    # A. frozen PANNs
    Zw, Zs = s4_ssl.load_fold(M, "P")
    Znp = Zw.cpu().numpy()
    for draw in range(C.N_DRAWS):
        g = Guard(M, P, "P", C.KNOWN_SHARE, draw)
        rho_k = S.known_rho(M, Znp, g.idx_known, g.known_labels(g.idx_known))
        heads = {}
        for meth in FROZEN:
            s_all, _, _, info = s4_ssl.run(meth, M, Zw, Zs, g, seed=1000 * draw + 7, rho_known=rho_k)
            heads[meth] = info["model"]
            te = g.idx_target
            r = dict(stage="frozen", method=meth, draw=draw, **per_site(M, te, s_all[te], y))
            for s in C.PROSPECTIVE_SITES:
                r[f"m3_pi_{s.replace(' ', '')}"] = info.get(f"pi_{s}", np.nan)
            rows.append(r)
        torch.save(dict(heads=heads, draw=draw, fold="P", norm_file="s4/norm/P.npz"),
                   os.path.join(OUT, "models", f"frozen_P_d{draw}.pt"))
        print("frozen draw", draw, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "results.csv"), index=False)

    # B. deep end to end
    X0 = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    X = s9_deep.load_fold(M, X0, "P")
    tr = M["site"].isin(C.DEV_SITES).values
    np.savez(os.path.join(OUT, "norm_P.npz"), mu=X0[tr].mean(axis=(0, 2), keepdims=True),
             sd=X0[tr].std(axis=(0, 2), keepdims=True) + 1e-6)
    g0 = Guard(M, P, "P", C.KNOWN_SHARE, 0)
    pool = np.concatenate([g0.idx_known, g0.idx_unknown, g0.idx_target])
    pre = s9_deep.pretrain_contrastive(X, pool, 1000, seed=99)
    torch.save(dict(state_dict=pre, width=s9_deep.WIDTH), os.path.join(OUT, "models", "contrastive_pretrain_P.pt"))
    Zp = np.load(os.path.join(C.DERIVED, "emb", "emb_P.npy")).astype(np.float32)
    for draw in range(5):
        g = Guard(M, P, "P", C.KNOWN_SHARE, draw)
        rho_k = S.known_rho(M, Zp, g.idx_known, g.known_labels(g.idx_known))
        for meth in DEEP:
            final, student, s_t, _, _ = s9_deep.run(meth, M, X, g, 1000, 1000 * draw + 11, rho_k, pre)
            torch.save(dict(state_dict=final.state_dict(), width=s9_deep.WIDTH, method=meth, draw=draw,
                            fold="P", norm_file="s11/norm_P.npz"),
                       os.path.join(OUT, "models", f"deep_{meth}_P_d{draw}.pt"))
            rows.append(dict(stage="deep", method=meth, draw=draw, **per_site(M, g.idx_target, s_t, y)))
            print("deep", draw, meth, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results.csv"), index=False)

    # D. band signature of the new districts
    X0b = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    E = band_energy(X0b)
    _, per = leak_cue(E, y, M["site"].values, C.PROSPECTIVE_SITES)
    sig = pd.DataFrame(per, index=[f"{a:.0f}-{b:.0f} Hz" for a, b in band_edges()])
    sig.round(3).to_csv(os.path.join(C.TABLES, "s11_band_signature.csv"))

    # summaries
    R = pd.DataFrame(rows)
    truth = {s: float(y[M["site"].values == s].mean()) for s in C.PROSPECTIVE_SITES}
    Sm = R.groupby(["stage", "method"]).mean(numeric_only=True).drop(columns="draw").round(3)
    Sm.to_csv(os.path.join(C.TABLES, "s11_summary.csv"))
    gains = {}
    for stage, g in R.groupby("stage"):
        base = g[g.method == "sup"].set_index("draw")["auc_mean"]
        for m, h in g.groupby("method"):
            d = h.set_index("draw")["auc_mean"] - base
            gains[(stage, m)] = dict(mean_gain=d.mean(), wins=int((d > 0).sum()), n=len(d))
    pd.DataFrame(gains).T.round(4).to_csv(os.path.join(C.TABLES, "s11_gains.csv"))
    with open(os.path.join(OUT, "truth.json"), "w") as f:
        json.dump(dict(leak_share=truth), f, indent=2)
    pd.set_option("display.width", 220)
    print(Sm.to_string())
    print(pd.DataFrame(gains).T.round(4).to_string())
    print(sig.round(2).to_string())
    print("true leak share", truth)


if __name__ == "__main__":
    main()
