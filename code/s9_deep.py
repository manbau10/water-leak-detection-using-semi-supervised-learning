"""Stage 9. End-to-end deep learning: every method trains a whole ResNet on the log mel input.

    python code/s9_deep.py [--share 0.25] [--draws 5] [--methods all] [--folds all] [--steps 1000]

Same folds, label guard and known / unknown / target parts as Stage 4.
Backbone: a small ResNet (nets.ResNetSmall), the network type used by ESSM.
Augmentation, done on the GPU:
    weak    random circular time shift and a gain change of up to 1 dB
    strong  weak + SpecAugment (two time masks up to 20 frames, two frequency masks up to 8 bands)

Methods
    sup          known part only
    fixmatch     fixed threshold 0.95
    essm         threshold decays 0.95 -> 0.5 with training (Wang et al., 2025)
    freematch    self-adaptive global and class thresholds
    meanteacher  EMA teacher, consistency loss
    contrastive  SimCLR pretraining on all unlabelled recordings, then fine tuning on the known part
                 (after Liu, Zayed and Xiao, 2024). Pretraining uses no labels and is shared by all draws.
    dbfm         DB-FixMatch: M1 (deployment weights) + M3 (district leak-rate correction of pseudo-labels)
    ceiling      all training labels

Outputs in derived/s9/: pred_<share>.csv.gz, pseudo_<share>.csv, and models of draw 0 in models/.
"""
import os
import time
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import p3config as C
import nets
import dbstruct as S
from guard import Guard, load_retained

warnings.filterwarnings("ignore")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
B_L, MU = 32, 3                      # labelled batch, unlabelled batch = MU * B_L
LR, WD, TAU = 1e-3, 5e-4, 0.95
WIDTH = 16                           # 16 channels at the first layer; width 32 is 4.5 times slower on this GPU
ALL = ["sup", "fixmatch", "essm", "freematch", "meanteacher", "contrastive", "dbfm", "ceiling",
       "essm_paper", "dbfm_fix"]
# essm       first ESSM copy: our ResNet and augmentations, threshold decay tau = T/5 (too fast)
# essm_paper ESSM as published (Wang et al., 2025): its network (nets.ESSMNet), weak and strong
#            augmentations, 4:1 unlabelled to labelled, plain cross-entropy, Adam 1e-3, lambda_u 1,
#            threshold 0.95 -> 0.5 with tau = T / ln(0.95 / 0.5) (Eqs. 6 and 7)
# dbfm       DB-FixMatch as pre-registered: M1 + M3, M3 reference prior = leak share of known pipes
# dbfm_fix   corrected after the prospective failure: M3 reference prior 0.5 (the class-balanced
#            training prior) and a Beta prior on each district's leak share, weighed against the
#            district's effective number of independent recordings
OUT = os.path.join(C.DERIVED, "s9")


def weak(x):
    n, _, T = x.shape
    shift = torch.randint(0, T, (n,), device=x.device)
    idx = (torch.arange(T, device=x.device)[None, :] + shift[:, None]) % T
    x = torch.gather(x, 2, idx[:, None, :].expand_as(x))
    return x + (torch.rand(n, 1, 1, device=x.device) - 0.5) * 0.2


def strong(x):
    x = weak(x).clone()
    n, Fq, T = x.shape
    ar_t = torch.arange(T, device=x.device)[None, :]
    ar_f = torch.arange(Fq, device=x.device)[None, :]
    for _ in range(2):
        w = torch.randint(0, 21, (n, 1), device=x.device)
        t0 = (torch.rand(n, 1, device=x.device) * (T - w)).long()
        mt = (ar_t >= t0) & (ar_t < t0 + w)
        x = x.masked_fill(mt[:, None, :], 0.0)
        w = torch.randint(0, 9, (n, 1), device=x.device)
        f0 = (torch.rand(n, 1, device=x.device) * (Fq - w)).long()
        mf = (ar_f >= f0) & (ar_f < f0 + w)
        x = x.masked_fill(mf[:, :, None], 0.0)
    return x


def _time_warp(x, w):
    """SpecAugment time warp: move a random centre frame by up to w frames, piecewise linear."""
    n, Fq, T = x.shape
    dev = x.device
    c = torch.randint(w + 1, T - w - 1, (n, 1), device=dev).float()
    d = (torch.rand(n, 1, device=dev) * 2 - 1) * w
    t = torch.arange(T, device=dev).float()[None, :]
    new_c = c + d
    src = torch.where(t < new_c, t * c / new_c, c + (t - new_c) * (T - 1 - c) / (T - 1 - new_c))
    lo = src.floor().clamp(0, T - 1).long()
    hi = (lo + 1).clamp(max=T - 1)
    fr = (src - lo.float())[:, None, :]
    return (torch.gather(x, 2, lo[:, None, :].expand(n, Fq, T)) * (1 - fr)
            + torch.gather(x, 2, hi[:, None, :].expand(n, Fq, T)) * fr)


def essm_weak(x):
    """ESSM weak augmentation (Table 8): brightness, contrast, horizontal (time) flip.

    Applied to each spectrogram scaled to [0, 1]: brightness factor in [0.2, 1.0] (the paper's
    range, read as a Keras brightness_range), contrast factor in [0.8, 1.2], flip with p 0.5.
    """
    n = x.shape[0]
    dev = x.device
    mn = x.amin(dim=(1, 2), keepdim=True)
    mx = x.amax(dim=(1, 2), keepdim=True)
    s = (x - mn) / (mx - mn + 1e-6)
    s = s * (0.2 + 0.8 * torch.rand(n, 1, 1, device=dev))
    m = s.mean(dim=(1, 2), keepdim=True)
    s = ((s - m) * (0.8 + 0.4 * torch.rand(n, 1, 1, device=dev)) + m).clamp(0, 1)
    flip = torch.rand(n, device=dev) < 0.5
    s = torch.where(flip[:, None, None], s.flip(2), s)
    return s * (mx - mn) + mn


def essm_strong(x):
    """ESSM strong augmentation: weak + SpecAugment (time warp, one time mask, one frequency mask).

    The paper uses up to 10 of 65 frames and 10 of 128 bands; scaled to our 157 frames and 64 bands.
    """
    x = _time_warp(essm_weak(x), 24)
    n, Fq, T = x.shape
    dev = x.device
    fill = x.amin(dim=(1, 2), keepdim=True)
    w = torch.randint(0, 25, (n, 1), device=dev)
    t0 = (torch.rand(n, 1, device=dev) * (T - w)).long()
    ar = torch.arange(T, device=dev)[None, :]
    x = torch.where(((ar >= t0) & (ar < t0 + w))[:, None, :], fill, x)
    w = torch.randint(0, 6, (n, 1), device=dev)
    f0 = (torch.rand(n, 1, device=dev) * (Fq - w)).long()
    ar = torch.arange(Fq, device=dev)[None, :]
    return torch.where(((ar >= f0) & (ar < f0 + w))[:, :, None], fill, x)


def load_fold(M, X, fold):
    tr = M["site"].isin([s for s in C.DEV_SITES if s != fold]).values
    mu = X[tr].mean(axis=(0, 2), keepdims=True)
    sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
    return torch.from_numpy((X - mu) / sd).to(DEV)


def saerens(p, prior_src, iters=50):
    pi = prior_src
    for _ in range(iters):
        a = p * pi / prior_src
        b = (1 - p) * (1 - pi) / (1 - prior_src)
        q = a / (a + b)
        pi = float(np.clip(q.mean(), 1e-3, 1 - 1e-3))
    return q


def saerens_shrunk(p, prior_src, pi0, n_eff, alpha=2.0, iters=50):
    """EM prior correction with a Beta prior (alpha pseudo-pipes, centred on pi0) on the leak share."""
    pi = pi0
    for _ in range(iters):
        a = p * pi / prior_src
        b = (1 - p) * (1 - pi) / (1 - prior_src)
        q = a / (a + b)
        pi = float(np.clip((q.mean() * n_eff + alpha * pi0) / (n_eff + alpha), 1e-3, 1 - 1e-3))
    return q


def district_n_eff(dep, rho):
    n = pd.Series(dep).value_counts().values.astype(float)
    return float((n / (1 + (n - 1) * rho)).sum())


def eff_weights(dep, rho):
    n = pd.Series(dep).map(pd.Series(dep).value_counts()).values.astype(float)
    w = 1.0 / (1.0 + (n - 1.0) * rho)
    return w / w.mean()


@torch.no_grad()
def predict(model, X, idx, batch=256):
    model.eval()
    out = [model(X[idx[i:i + batch]]) for i in range(0, len(idx), batch)]
    model.train()
    return torch.cat(out).float().cpu().numpy()


def pretrain_contrastive(X, pool, steps, seed):
    """SimCLR: two strong views of the same recording should match; NT-Xent loss, temperature 0.1."""
    torch.manual_seed(seed)
    net = nets.ResNetSmall(width=WIDTH).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    pool_t = torch.from_numpy(pool).to(DEV)
    for _ in range(steps):
        xb = X[pool_t[torch.randint(0, len(pool_t), (128,), device=DEV)]]
        z = F.normalize(net.proj(net.features(torch.cat([strong(xb), strong(xb)]))), dim=1)
        sim = z @ z.t() / 0.1
        sim.fill_diagonal_(-1e9)
        n = len(xb)
        target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(DEV)
        loss = F.cross_entropy(sim, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.state_dict()


def run(method, M, X, g, steps, seed, rho_known, pre_state=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    kn = g.idx_known
    yk = g.known_labels(kn).astype(float)
    if method == "ceiling":
        kn = np.concatenate([g.idx_known, g.idx_unknown])
        yk = np.concatenate([g.known_labels(g.idx_known), g.oracle_unknown_labels()]).astype(float)
    U = np.concatenate([g.idx_unknown, g.idx_target])
    dep, site = M["deployment"].values, M["site"].values
    paper = method == "essm_paper"
    is_db = method in ("dbfm", "dbfm_fix")
    wf, sf = (essm_weak, essm_strong) if paper else (weak, strong)
    mu_u = 4 if paper else MU
    model = (nets.ESSMNet() if paper else nets.ResNetSmall(width=WIDTH)).to(DEV)
    if method == "contrastive":
        model.load_state_dict(pre_state)
    teacher = None
    if method == "meanteacher":
        teacher = nets.ResNetSmall(width=WIDTH).to(DEV)
        teacher.load_state_dict(model.state_dict())
        for p in teacher.parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0 if paper else WD)
    wk = eff_weights(dep[kn], rho_known) if is_db else np.ones(len(kn))
    pos, neg = (wk * yk).sum(), (wk * (1 - yk)).sum()
    if not paper:                                        # ESSM uses plain cross-entropy (Eq. 4)
        wk = wk * np.where(yk == 1, (pos + neg) / (2 * pos), (pos + neg) / (2 * neg))
    kn_t, yk_t = torch.from_numpy(kn).to(DEV), torch.tensor(yk, dtype=torch.float32, device=DEV)
    wk_t = torch.tensor(wk, dtype=torch.float32, device=DEV)
    U_t = torch.from_numpy(U).to(DEV)
    wu_all = torch.tensor(eff_weights(dep[U], rho_known) if is_db else np.ones(len(U)),
                          dtype=torch.float32, device=DEV)
    q_all = None                                         # dbfm: corrected pseudo-label probabilities
    tau_g, pc = 0.5, torch.tensor([0.5, 0.5], device=DEV)
    use_u = method not in ("sup", "ceiling", "contrastive")
    for step in range(steps):
        bi = torch.randint(0, len(kn), (B_L,), device=DEV)
        xl, yl, wl = X[kn_t[bi]], yk_t[bi], wk_t[bi]
        if not use_u:
            loss = (F.binary_cross_entropy_with_logits(model(wf(xl)), yl, reduction="none") * wl).mean()
        else:
            ui = torch.randint(0, len(U), (mu_u * B_L,), device=DEV)
            xu = X[U_t[ui]]
            if method == "meanteacher":
                out = model(torch.cat([weak(xl), strong(xu)]))
                ls = (F.binary_cross_entropy_with_logits(out[:B_L], yl, reduction="none") * wl).mean()
                with torch.no_grad():
                    pt = torch.sigmoid(teacher(weak(xu)))
                ramp = float(np.exp(-5 * (1 - min(step / (steps / 3), 1.0)) ** 2))
                loss = ls + 10.0 * ramp * F.mse_loss(torch.sigmoid(out[B_L:]), pt)
            else:
                out = model(torch.cat([wf(xl), wf(xu), sf(xu)]))
                ls = (F.binary_cross_entropy_with_logits(out[:B_L], yl, reduction="none") * wl).mean()
                ow, os_ = out[B_L:B_L + len(ui)].detach(), out[B_L + len(ui):]
                pw = torch.sigmoid(ow)
                if is_db:
                    if step % 100 == 0 and step >= 200:
                        p_u = 1 / (1 + np.exp(-predict(model, X, U)))
                        q = np.zeros(len(U))
                        for s_ in np.unique(site[U]):
                            ix = site[U] == s_
                            if method == "dbfm":
                                q[ix] = saerens(p_u[ix], float(yk.mean()))
                            else:
                                q[ix] = saerens_shrunk(p_u[ix], 0.5, float(yk.mean()),
                                                       district_n_eff(dep[U][ix], rho_known))
                        q_all = torch.tensor(q, dtype=torch.float32, device=DEV)
                    if q_all is not None:
                        pw = q_all[ui]
                conf = torch.maximum(pw, 1 - pw)
                if method == "essm":
                    th = 0.5 + 0.45 * np.exp(-step / (steps / 5))
                elif paper:
                    th = 0.5 + 0.45 * np.exp(-step / (steps / np.log(0.95 / 0.5)))
                elif method == "freematch":
                    tau_g = 0.999 * tau_g + 0.001 * float(conf.mean())
                    pc = 0.999 * pc + 0.001 * torch.stack([(1 - pw).mean(), pw.mean()])
                    loc = pc / pc.max() * tau_g
                    th = torch.where(pw > 0.5, loc[1], loc[0])
                else:
                    th = TAU
                mask = (conf >= th).float()
                if is_db and q_all is None:
                    mask = torch.zeros_like(mask)        # warm-up: labelled loss only
                lu = (F.binary_cross_entropy_with_logits(os_, (pw > 0.5).float(), reduction="none")
                      * mask * wu_all[ui]).mean()
                loss = ls + lu
        opt.zero_grad()
        loss.backward()
        opt.step()
        if teacher is not None:
            with torch.no_grad():
                for pt_, ps_ in zip(teacher.parameters(), model.parameters()):
                    pt_.mul_(0.99).add_(ps_.detach(), alpha=0.01)
                for bt, bs in zip(teacher.buffers(), model.buffers()):
                    bt.copy_(bs)
    final = teacher if teacher is not None else model
    s_t = predict(final, X, g.idx_target)
    s_u = predict(final, X, g.idx_unknown)
    p_u = 1 / (1 + np.exp(-s_u))
    if is_db and q_all is not None:
        p_u = q_all[:len(g.idx_unknown)].cpu().numpy()
    return final, model, s_t, (p_u > 0.5).astype(int), np.maximum(p_u, 1 - p_u) >= TAU


def main():
    """Every trained network is saved, with what is needed to reuse it, and every run is
    written to its own file. A run whose files exist is skipped, so the stage can be
    stopped and restarted without training anything twice.

    derived/s9/models/<share>/<method>_<fold>_d<draw>.pt     network weights and metadata
    derived/s9/models/<share>/contrastive_pretrain_<fold>.pt self-supervised pretraining
    derived/s9/norm/<fold>.npz                               input standardisation of the fold
    derived/s9/runs/<share>/<method>_<fold>_d<draw>.npz      target scores and pseudo-label stats
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", type=float, default=C.KNOWN_SHARE)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--methods", default="all")
    ap.add_argument("--folds", default="all")
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    methods = ALL if a.methods == "all" else a.methods.split(",")
    folds = C.DEV_SITES if a.folds == "all" else [f"Site {x}" for x in a.folds.split(",")]
    tag = f"{a.share:.2f}"
    mdir = os.path.join(OUT, "models", tag)
    rdir = os.path.join(OUT, "runs", tag)
    ndir = os.path.join(OUT, "norm")
    for d in (mdir, rdir, ndir):
        os.makedirs(d, exist_ok=True)
    M = load_retained()
    P = pd.read_csv(os.path.join(C.DERIVED, "partitions.csv"))
    X0 = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    t0 = time.time()
    for fold in folds:
        ft = fold.replace(" ", "")
        tr = M["site"].isin([s_ for s_ in C.DEV_SITES if s_ != fold]).values
        np.savez(os.path.join(ndir, f"{ft}.npz"), mu=X0[tr].mean(axis=(0, 2), keepdims=True),
                 sd=X0[tr].std(axis=(0, 2), keepdims=True) + 1e-6)
        X = load_fold(M, X0, fold)
        Zp = np.load(os.path.join(C.DERIVED, "emb", f"emb_{ft}.npy")).astype(np.float32)
        pre = None
        if "contrastive" in methods:
            pp = os.path.join(mdir, f"contrastive_pretrain_{ft}.pt")
            if os.path.exists(pp):
                pre = torch.load(pp, map_location=DEV)["state_dict"]
            else:
                g0 = Guard(M, P, fold, a.share, 0)
                pool = np.concatenate([g0.idx_known, g0.idx_unknown, g0.idx_target])   # no labels used
                pre = pretrain_contrastive(X, pool, a.steps, seed=99)
                torch.save(dict(state_dict=pre, width=WIDTH, fold=fold, share=a.share,
                                steps=a.steps, note="SimCLR pretraining, no labels"), pp)
        for draw in range(a.draws):
            g = Guard(M, P, fold, a.share, draw)
            y_u = g.oracle_unknown_labels()
            rho_k = None
            for meth in methods:
                stem = f"{meth}_{ft}_d{draw}"
                if os.path.exists(os.path.join(rdir, stem + ".npz")) and                         os.path.exists(os.path.join(mdir, stem + ".pt")):
                    continue
                if rho_k is None:
                    rho_k = S.known_rho(M, Zp, g.idx_known, g.known_labels(g.idx_known))
                final, student, s_t, pl, mk = run(meth, M, X, g, a.steps, 1000 * draw + 11, rho_k, pre)
                torch.save(dict(state_dict=final.state_dict(),
                                student_state_dict=student.state_dict() if student is not final else None,
                                width=WIDTH, method=meth, arch="ESSMNet" if meth == "essm_paper" else "ResNetSmall", fold=fold, share=a.share, draw=draw,
                                steps=a.steps, rho_known=rho_k, seed=1000 * draw + 11,
                                known_deployments=sorted(set(M["deployment"].values[g.idx_known])),
                                norm_file=f"norm/{ft}.npz"),
                           os.path.join(mdir, stem + ".pt"))
                tp = int(((pl == 1) & mk & (y_u == 1)).sum())
                fp = int(((pl == 1) & mk & (y_u == 0)).sum())
                np.savez(os.path.join(rdir, stem + ".npz"), row=g.idx_target, score=s_t,
                         coverage=float(mk.mean()),
                         acc=float((pl[mk] == y_u[mk]).mean()) if mk.any() else np.nan,
                         leak_precision=tp / (tp + fp) if tp + fp else np.nan,
                         leak_recall=tp / max(int((y_u == 1).sum()), 1))
                print(f"{fold} draw {draw} {meth} {time.time() - t0:.0f}s", flush=True)
    collect(tag)


def collect(tag):
    """Gather the per-run files into the two tables used by the summary."""
    import glob
    preds, pseudo = [], []
    for f in sorted(glob.glob(os.path.join(OUT, "runs", tag, "*.npz"))):
        meth, ft, d = os.path.basename(f)[:-4].rsplit("_", 2)
        fold, draw = ft.replace("Site", "Site "), int(d[1:])
        z = np.load(f)
        preds.append(pd.DataFrame(dict(fold=fold, draw=draw, method=meth, row=z["row"], score=z["score"])))
        pseudo.append(dict(fold=fold, draw=draw, method=meth,
                           **{k: float(z[k]) for k in ("coverage", "acc", "leak_precision", "leak_recall")}))
    pd.concat(preds).to_csv(os.path.join(OUT, f"pred_{tag}.csv.gz"), index=False)
    pd.DataFrame(pseudo).to_csv(os.path.join(OUT, f"pseudo_{tag}.csv"), index=False)


if __name__ == "__main__":
    main()
