"""Stage 4. Semi-supervised methods on frozen PANNs embeddings, development folds only.

    python code/s4_ssl.py [--share 0.25] [--draws 20] [--methods all]

Every method trains the same linear head on the same inputs:
    known part      labelled recordings (read through the Guard)
    unlabelled pool unknown training deployments + recordings of the target district
    weak view       embedding of the original log mel
    strong view     embedding of a SpecAugment copy (4 copies, cycled by epoch)

Methods
    sup           known part only
    fixmatch      Sohn et al. (2020), fixed threshold 0.95
    essm          Wang et al. (2025), threshold decays 0.95 -> 0.5 with the epoch
    freematch     Wang et al. (2023), self-adaptive global and class thresholds
    meanteacher   Tarvainen and Valpola (2017), EMA teacher with consistency loss
    dbfm          DB-FixMatch, modules M1 + M2 + M3
    dbfm_noM1 / dbfm_noM2 / dbfm_noM3   ablations, one module removed
    ceiling       all training labels (upper reference)

Outputs: derived/s4/pred_<share>.csv.gz (target scores), derived/s4/pseudo_<share>.csv (pseudo-label
quality on the unknown part), derived/s4/dep_<share>.csv (deployment posteriors and district priors).
"""
import os
import sys
import time
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import p3config as C
import dbstruct as S
from guard import Guard, load_retained

warnings.filterwarnings("ignore")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS, LR, WD, LAM_U = 300, 1e-3, 1e-2, 1.0
REFRESH, WARM = 25, 50
TAU = 0.95
RANK_LEAK, RANK_NOLEAK = 0.15, 0.50     # fixed before testing, not tuned
ALL = ["sup", "fixmatch", "essm", "freematch", "meanteacher",
       "dbfm", "dbfm_noM1", "dbfm_noM2", "dbfm_noM3", "fm_m1", "fm_m3raw", "ceiling"]
# dbfm_noM2 is the final DB-FixMatch (M1 + M3). fm_m1 and fm_m3raw add one module each to FixMatch.
# M3 (as reported): per district, EM prior correction (Saerens et al., 2002) of the head's
# probabilities, taking the leak share of the known recordings as the reference prior. The head is
# trained class-balanced, so this reference is below the head's own prior of 0.5 and the correction
# leans towards leak. Development tests (derived/dev_m3) showed this version gives the AUC gain; the
# variants with the matched prior (fm_m3b) or with a shrinkage prior (fm_m3) lose AUC. Its district
# leak-share estimates are not accurate and are not used as estimates.


def load_fold(M, fold):
    tag = fold.replace(" ", "")
    Zw = np.load(os.path.join(C.DERIVED, "emb", f"emb_{tag}.npy")).astype(np.float32)
    Zs = [np.load(os.path.join(C.DERIVED, "emb", f"aug_{tag}_{k}.npy")).astype(np.float32) for k in range(4)]
    tr = M["site"].isin([s for s in C.DEV_SITES if s != fold]).values
    sd = Zw[tr].std(0)
    keep = sd > 1e-4                       # most PANNs dims are dead on this narrowband input
    mu, sd = Zw[tr][:, keep].mean(0), sd[keep]
    nd = os.path.join(C.DERIVED, "s4", "norm")
    os.makedirs(nd, exist_ok=True)
    np.savez(os.path.join(nd, f"{tag}.npz"), keep=keep, mu=mu, sd=sd)
    t = lambda Z: torch.from_numpy(((Z[:, keep] - mu) / sd).astype(np.float32)).to(DEV)
    return t(Zw), [t(z) for z in Zs]


def eff_weights(dep, rho):
    """M1: a recording of a deployment with n recordings gets 1 / (1 + (n - 1) rho)."""
    n = pd.Series(dep).map(pd.Series(dep).value_counts()).values.astype(float)
    w = 1.0 / (1.0 + (n - 1.0) * rho)
    return w / w.mean()


def saerens(p, prior_src, iters=50, pi0=None, n_eff=None, alpha=2.0):
    """EM prior correction (Saerens et al., 2002) for one district's recordings.

    prior_src is the class prior the model was trained under (0.5 for class-balanced training).
    M3 adds a Beta prior centred on pi0 (the leak share of the known pipes) whose strength,
    alpha pseudo-pipes, is weighed against the district's effective number of independent
    recordings n_eff (Objective 1), not its raw count. A district of a few long deployments
    therefore cannot drive its estimate to 0 or 1 on weak evidence.
    """
    pi = prior_src if pi0 is None else pi0
    for _ in range(iters):
        a = p * pi / prior_src
        b = (1 - p) * (1 - pi) / (1 - prior_src)
        q = a / (a + b)
        if n_eff is None:
            pi = float(np.clip(q.mean(), 1e-3, 1 - 1e-3))
        else:
            pi = float(np.clip((q.mean() * n_eff + alpha * pi0) / (n_eff + alpha), 1e-3, 1 - 1e-3))
    return q, pi


def district_n_eff(dep, rho):
    n = pd.Series(dep).value_counts().values.astype(float)
    return float((n / (1 + (n - 1) * rho)).sum())


def run(method, M, Zw, Zs, g, seed, rho_known=0.5):
    torch.manual_seed(seed)
    kn = g.idx_known
    yk = g.known_labels(kn)
    if method == "ceiling":
        kn = np.concatenate([g.idx_known, g.idx_unknown])
        yk = np.concatenate([g.known_labels(g.idx_known), g.oracle_unknown_labels()])
    U = np.concatenate([g.idx_unknown, g.idx_target])
    dep = M["deployment"].values
    model = torch.nn.Linear(Zw.shape[1], 1).to(DEV)
    teacher = None
    if method == "meanteacher":
        teacher = torch.nn.Linear(Zw.shape[1], 1).to(DEV)
        teacher.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    yk_t = torch.tensor(yk, dtype=torch.float32, device=DEV)
    use_m1 = method in ("dbfm", "dbfm_noM2", "dbfm_noM3", "fm_m1", "fm_rank_m1")
    adapt = method.startswith("dbfm") or method.startswith("fm_m3") or method.startswith("fm_rank")
    rho = rho_known
    wk = eff_weights(dep[kn], rho) if use_m1 else np.ones(len(kn))
    pos = (wk * yk).sum()
    neg = (wk * (1 - yk)).sum()
    cb = np.where(yk == 1, (pos + neg) / (2 * pos), (pos + neg) / (2 * neg))
    wk_t = torch.tensor(wk * cb, dtype=torch.float32, device=DEV)
    tgt = torch.zeros(len(U), device=DEV)
    msk = torch.zeros(len(U), device=DEV)
    wu = (torch.tensor(eff_weights(dep[U], rho), dtype=torch.float32, device=DEV)
          if method == "fm_m1" else torch.ones(len(U), device=DEV))
    tau_g, pc_ema = 0.5, np.array([0.5, 0.5])
    info = {}
    for ep in range(EPOCHS):
        model.train()
        loss = (F.binary_cross_entropy_with_logits(model(Zw[kn]).squeeze(1), yk_t, reduction="none")
                * wk_t).mean()
        if method not in ("sup", "ceiling"):
            zs = Zs[ep % len(Zs)][U]
            with torch.no_grad():
                pw = torch.sigmoid(model(Zw[U]).squeeze(1))
            conf = torch.maximum(pw, 1 - pw)
            if method in ("fixmatch", "fm_m1"):
                tgt, msk = (pw > 0.5).float(), (conf >= TAU).float()
            elif method == "essm":
                th = 0.5 + (0.95 - 0.5) * np.exp(-ep / (EPOCHS / 5))
                tgt, msk = (pw > 0.5).float(), (conf >= th).float()
            elif method == "freematch":
                tau_g = 0.9 * tau_g + 0.1 * float(conf.mean())
                pc_ema = 0.9 * pc_ema + 0.1 * np.array([float((1 - pw).mean()), float(pw.mean())])
                loc = pc_ema / pc_ema.max() * tau_g
                th = torch.where(pw > 0.5, torch.tensor(loc[1], device=DEV), torch.tensor(loc[0], device=DEV))
                tgt, msk = (pw > 0.5).float(), (conf >= th).float()
            elif adapt and ep >= WARM and (ep - WARM) % REFRESH == 0:
                with torch.no_grad():
                    s_all = model(Zw).squeeze(1).cpu().numpy()
                if method.startswith("fm_rank"):
                    # district-rank pseudo-labels: within each district, the top RANK_LEAK share of
                    # recordings is called leak and the bottom RANK_NOLEAK share no leak. A district
                    # effect shifts every score of a district alike, so ranks inside a district are
                    # unaffected by it, while an absolute threshold is not.
                    q = np.full(len(U), 0.5)
                    sites = M["site"].values[U]
                    for s_ in np.unique(sites):
                        ix = np.where(sites == s_)[0]
                        r = s_all[U][ix].argsort().argsort() / max(len(ix) - 1, 1)
                        q[ix[r >= 1 - RANK_LEAK]] = 1.0
                        q[ix[r <= RANK_NOLEAK]] = 0.0
                elif method in ("dbfm_noM2", "fm_m3", "fm_m3raw", "fm_m3b"):
                    q = np.zeros(len(U))
                    p_rec = 1 / (1 + np.exp(-s_all[U]))
                    sites = M["site"].values[U]
                    for s_ in np.unique(sites):
                        ix = sites == s_
                        if method in ("dbfm_noM2", "fm_m3raw"):   # M3 as used in all reported runs
                            q[ix], info[f"pi_{s_}"] = saerens(p_rec[ix], float(yk.mean()))
                        elif method == "fm_m3b":       # correct training prior, no prior on the estimate
                            q[ix], info[f"pi_{s_}"] = saerens(p_rec[ix], 0.5)
                        else:
                            q[ix], info[f"pi_{s_}"] = saerens(p_rec[ix], 0.5, pi0=float(yk.mean()),
                                                              n_eff=district_n_eff(dep[U][ix], rho))
                else:
                    Mu = M.iloc[U]
                    N = S.night_table(Mu, s_all[U])
                    par, npost, D = S.fit_em(N, {}, use_device=False,
                                             per_site_prior=(method != "dbfm_noM3"),
                                             iters=15, init=S.init_unlabelled(N),
                                             rho_fixed=rho_known)
                    key = pd.Series(npost, index=pd.MultiIndex.from_frame(N[["deployment", "date"]]))
                    q = key.reindex(pd.MultiIndex.from_frame(Mu[["deployment", "date"]])).values
                    rho = float(np.clip(par["rho"], 0.05, 0.95))
                    info.update(pi_site=par["pi_site"], rho=rho, D=D)
                    if use_m1:
                        wk = eff_weights(dep[kn], rho)
                        wk_t = torch.tensor(wk * cb, dtype=torch.float32, device=DEV)
                q_t = torch.tensor(q, dtype=torch.float32, device=DEV)
                tgt = (q_t > 0.5).float()
                msk = (torch.maximum(q_t, 1 - q_t) >= TAU).float()
                if use_m1:
                    wu = torch.tensor(eff_weights(dep[U], rho), dtype=torch.float32, device=DEV)
            if method == "meanteacher":
                with torch.no_grad():
                    pt = torch.sigmoid(teacher(Zw[U]).squeeze(1))
                ramp = np.exp(-5 * (1 - min(ep / (EPOCHS / 3), 1.0)) ** 2)
                lu = 10.0 * ramp * F.mse_loss(torch.sigmoid(model(zs).squeeze(1)), pt)
            elif adapt and ep < WARM:
                lu = torch.zeros((), device=DEV)
            else:
                lu = (F.binary_cross_entropy_with_logits(model(zs).squeeze(1), tgt, reduction="none")
                      * msk * wu).mean()
            loss = loss + LAM_U * lu
        opt.zero_grad()
        loss.backward()
        opt.step()
        if teacher is not None:
            with torch.no_grad():
                for pt_, ps_ in zip(teacher.parameters(), model.parameters()):
                    pt_.mul_(0.99).add_(ps_, alpha=0.01)
    final = teacher if teacher is not None else model
    with torch.no_grad():
        s_all = final(Zw).squeeze(1).cpu().numpy()
    # pseudo-label quality on the unknown part, with the method's own final rule
    nu = len(g.idx_unknown)
    if method in ("sup", "ceiling", "meanteacher"):
        p_all = 1 / (1 + np.exp(-s_all[U]))
        pl_all, mk_all = (p_all > 0.5).astype(int), np.maximum(p_all, 1 - p_all) >= TAU
    else:
        pl_all = tgt.cpu().numpy().astype(int)
        mk_all = msk.cpu().numpy() > 0
    pl, mk = pl_all[:nu], mk_all[:nu]
    info["target_pseudo"] = (pl_all[nu:], mk_all[nu:])      # pseudo-labels given to the new district
    info["model"] = {k: v.detach().cpu() for k, v in final.state_dict().items()}
    return s_all, pl, mk, info


def target_pseudo_stats(tp_, y_t):
    """Leak pseudo-labels given to recordings of the new district (scored afterwards)."""
    pl, mk = tp_
    leak = (pl == 1) & mk
    return dict(t_coverage=float(mk.mean()), t_leak_labels=int(leak.sum()),
                t_false_leak=int((leak & (y_t == 0)).sum()),
                t_leak_precision=float((y_t[leak] == 1).mean()) if leak.any() else np.nan,
                t_false_leak_rate=float((leak & (y_t == 0)).sum() / max(int((y_t == 0).sum()), 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", type=float, default=C.KNOWN_SHARE)
    ap.add_argument("--draws", type=int, default=C.N_DRAWS)
    ap.add_argument("--methods", default="all")
    ap.add_argument("--folds", default="all")
    a = ap.parse_args()
    methods = ALL if a.methods == "all" else a.methods.split(",")
    folds = C.DEV_SITES if a.folds == "all" else [f"Site {x}" for x in a.folds.split(",")]
    M = load_retained()
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    out = os.path.join(C.DERIVED, "s4")
    os.makedirs(out, exist_ok=True)
    tag = f"{a.share:.2f}"
    preds, pseudo, deps = [], [], []
    t0 = time.time()
    for fold in folds:
        Zw, Zs = load_fold(M, fold)
        Znp = Zw.cpu().numpy()
        for draw in range(a.draws):
            g = Guard(M, P, fold, a.share, draw)
            y_u = g.oracle_unknown_labels()
            rho_k = S.known_rho(M, Znp, g.idx_known, g.known_labels(g.idx_known))
            heads = {}
            for meth in methods:
                s_all, pl, mk, info = run(meth, M, Zw, Zs, g, seed=1000 * draw + 7, rho_known=rho_k)
                heads[meth] = info["model"]
                ti = g.idx_target
                preds.append(pd.DataFrame(dict(fold=fold, draw=draw, method=meth, row=ti, score=s_all[ti])))
                tp = int(((pl == 1) & mk & (y_u == 1)).sum())
                fp = int(((pl == 1) & mk & (y_u == 0)).sum())
                pseudo.append(dict(fold=fold, draw=draw, method=meth, coverage=float(mk.mean()),
                                   acc=float((pl[mk] == y_u[mk]).mean()) if mk.any() else np.nan,
                                   leak_tp=tp, leak_fp=fp,
                                   leak_precision=tp / (tp + fp) if tp + fp else np.nan,
                                   leak_recall=tp / max(int((y_u == 1).sum()), 1),
                                   t_pi_est=info.get(f"pi_{fold}", np.nan),   # M3 leak-share estimate
                                   **target_pseudo_stats(info["target_pseudo"], g.score_labels())))
                if "D" in info:
                    D = info["D"]
                    for d, r in D.iterrows():
                        deps.append(dict(fold=fold, draw=draw, method=meth, deployment=d, site=r["site"],
                                         m=r["m"], p_leak=r["p_leak"], rho=info["rho"],
                                         pi_site=info["pi_site"].get(r["site"], np.nan)))
            mdir = os.path.join(out, "models", tag)
            os.makedirs(mdir, exist_ok=True)
            # every trained head of this draw, with what is needed to reuse it
            torch.save(dict(heads=heads, fold=fold, share=a.share, draw=draw, rho_known=rho_k,
                            norm_file=f"norm/{fold.replace(' ', '')}.npz",
                            known_deployments=sorted(set(M["deployment"].values[g.idx_known]))),
                       os.path.join(mdir, f"{fold.replace(' ', '')}_d{draw}.pt"))
            print(f"{fold} draw {draw} done, {time.time() - t0:.0f}s", flush=True)
    pd.concat(preds).to_csv(os.path.join(out, f"pred_{tag}.csv.gz"), index=False)
    pd.DataFrame(pseudo).to_csv(os.path.join(out, f"pseudo_{tag}.csv"), index=False)
    pd.DataFrame(deps).to_csv(os.path.join(out, f"dep_{tag}.csv"), index=False)


if __name__ == "__main__":
    main()
