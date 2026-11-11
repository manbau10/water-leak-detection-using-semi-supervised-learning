"""The deployment structure behind DB-FixMatch (PLAN_v4, Section 2).

Night score of deployment d on night t:
    s_dt = mu(y_dt) + a_k(d) + b_d + e_dt
a_k is the device (logger) effect, b_d the pipe effect, e_dt night noise. sigma_u^2 =
sigma_a^2 + sigma_b^2. One change of state is allowed per deployment.

Functions here:
    night_table        recording scores -> one score per night
    components         variance components with labels (oracle or known part)
    device_effects     shrunken logger effects from residuals (no labels needed beyond posteriors)
    dep_posterior      M2, exact posterior over {no change, one change} hypotheses
    fit_em             M2 + M3, semi-supervised fit of the structure and per-district priors
"""
import numpy as np
import pandas as pd

EPS = 1e-9


def night_table(M, score):
    """Average the slots of one night. M has deployment, date, site, logger."""
    T = M[["deployment", "date", "site", "logger"]].copy()
    T["s"] = score
    N = (T.groupby(["deployment", "date"], sort=True)
         .agg(s=("s", "mean"), site=("site", "first"), logger=("logger", "first")).reset_index())
    return N


def dep_table(N):
    D = N.groupby("deployment").agg(sbar=("s", "mean"), m=("s", "size"),
                                    site=("site", "first"), logger=("logger", "first"))
    within = N.groupby("deployment")["s"].apply(lambda v: ((v - v.mean()) ** 2).sum())
    D["ss_within"] = within
    return D


def within_variance(D):
    df = (D["m"] - 1).clip(lower=0)
    return float(D["ss_within"].sum() / max(df.sum(), 1))


def components(N, dep_label):
    """Moment estimates with known deployment labels. dep_label: dict deployment -> 0/1."""
    D = dep_table(N)
    D = D[D.index.isin(dep_label)]
    D["y"] = [dep_label[d] for d in D.index]
    se2 = within_variance(D)
    mu = D.groupby("y")["sbar"].mean()
    su2 = []
    for y, g in D.groupby("y"):
        if len(g) > 1:
            su2.append(g["sbar"].var(ddof=1) - np.mean(se2 / g["m"]))
    su2 = max(float(np.mean(su2)) if su2 else 0.0, 1e-3 * se2)
    # device part from pairs of deployments that share a logger
    r = D["sbar"] - D["y"].map(mu)
    prods = []
    for lg, g in D.groupby("logger"):
        v = r[g.index].values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                prods.append(v[i] * v[j])
    sa2 = float(np.clip(np.mean(prods), 0, su2)) if prods else np.nan
    m = D["m"].values.astype(float)
    m_w = float((m ** 2).sum() / m.sum())
    rho = su2 / (su2 + se2)
    return dict(mu0=float(mu.get(0, np.nan)), mu1=float(mu.get(1, np.nan)), se2=se2, su2=su2,
                sa2=sa2, sb2=su2 - sa2 if sa2 == sa2 else np.nan, rho=rho,
                rho_dev=sa2 / (su2 + se2) if sa2 == sa2 else np.nan,
                m_w=m_w, deff=1 + (m_w - 1) * rho, n_dep=len(D))


def _loglik(r_sum, r_sq, m, se2, su2):
    """log p(nights | mean path) with the shared effect integrated out, up to a constant in m."""
    return -0.5 * (r_sq / se2 - (r_sum ** 2) * su2 / (se2 * (se2 + m * su2)))


def dep_posterior(s, mu0, mu1, se2, su2, pi, pc=0.05):
    """Posterior night states for one deployment (nights in date order).

    Hypotheses: all 0, all 1, change 0->1 after night tau, change 1->0 after tau.
    Returns night P(leak), P(no change and leak), and the log Bayes factor of a change.
    """
    s = np.asarray(s, float)
    m = len(s)
    c1, c2 = np.concatenate([[0], np.cumsum(s)]), np.concatenate([[0], np.cumsum(s ** 2)])

    def ll(mua, mub, tau):
        # mean mua on nights [0, tau), mub on [tau, m); tau may be an array
        rs = (c1[tau] - tau * mua) + (c1[m] - c1[tau] - (m - tau) * mub)
        rq = (c2[tau] - 2 * mua * c1[tau] + tau * mua ** 2
              + (c2[m] - c2[tau]) - 2 * mub * (c1[m] - c1[tau]) + (m - tau) * mub ** 2)
        return _loglik(rs, rq, m, se2, su2)

    pi = float(np.clip(pi, 1e-4, 1 - 1e-4))
    pc_eff = pc if m > 1 else 0.0
    l0 = np.log((1 - pi) * (1 - pc_eff) + EPS) + ll(mu0, mu0, m)
    l1 = np.log(pi * (1 - pc_eff) + EPS) + ll(mu1, mu1, m)
    if m > 1:
        tau = np.arange(1, m)
        w = np.log(pc_eff / (2 * (m - 1)))
        lu = w + ll(mu0, mu1, tau)               # 0 then 1
        ld = w + ll(mu1, mu0, tau)               # 1 then 0
    else:
        tau = lu = ld = np.zeros(0)
    allp = np.concatenate([[l0, l1], lu, ld])
    p = np.exp(allp - allp.max())
    p /= p.sum()
    pu, pd_ = p[2:2 + len(tau)], p[2 + len(tau):]
    t = np.arange(m)
    # night t is in state 1 if: all-1; or up-change with tau <= t; or down-change with tau > t
    up = np.array([pu[tau <= k].sum() for k in t]) if len(tau) else np.zeros(m)
    dn = np.array([pd_[tau > k].sum() for k in t]) if len(tau) else np.zeros(m)
    night = p[1] + up + dn
    lbf_change = float(np.log(p[2:].sum() + EPS) - np.log(p[:2].sum() + EPS)) if m > 1 else -np.inf
    return night, float(p[1]), lbf_change


def device_effects(D, resid, sa2, v_dep):
    """BLUP of each logger effect: shrink the mean residual of its deployments."""
    a = {}
    for lg, g in D.groupby("logger"):
        r = resid[g.index]
        v = v_dep[g.index]
        prec = (1.0 / v).sum()
        a[lg] = float(sa2 * (r / v).sum() / (1.0 + sa2 * prec)) if sa2 > 0 else 0.0
    return a


def fit_em(N, known_label, use_device=True, per_site_prior=True, pc=0.05, iters=30, init=None,
           rho_fixed=None):
    """Semi-supervised fit of mu0, mu1, se2, su2, sa2, logger effects and district priors.

    known_label: dict deployment -> 0/1 for the known part (clamped).
    rho_fixed: if given, sigma_u^2 is held at rho / (1 - rho) * sigma_e^2 (rho from the known part).
    Returns (params, night_post Series aligned with N, dep table with p_leak).
    """
    D = dep_table(N)
    se2 = within_variance(D)                      # label free
    par = init or components(N, known_label)
    mu0, mu1, su2 = par["mu0"], par["mu1"], max(par["su2"], 1e-3 * se2)
    if rho_fixed is not None:
        su2 = rho_fixed / (1 - rho_fixed) * se2
    sa2 = par["sa2"] if (use_device and par.get("sa2") == par.get("sa2")) else 0.0
    sa2 = 0.5 * su2 if (use_device and not sa2 > 0) else sa2
    known = pd.Series(known_label)
    pi_glob = float(known.mean()) if len(known) else float(np.clip((D["sbar"] > 0).mean(), 0.05, 0.95))
    pi_site = {s: pi_glob for s in D["site"].unique()}
    a = {lg: 0.0 for lg in D["logger"].unique()}
    gidx = N.groupby("deployment").indices          # positions in N, in date order
    sv = N["s"].values
    groups = {d: sv[ix] for d, ix in gidx.items()}
    for _ in range(iters):
        post, night = {}, {}
        for d, s in groups.items():
            off = a[D.at[d, "logger"]] if use_device else 0.0
            if d in known_label:
                pst = np.full(len(s), float(known_label[d]))
            else:
                pr = pi_site[D.at[d, "site"]] if per_site_prior else pi_glob
                pst, _, _ = dep_posterior(s - off, mu0, mu1, se2, max(su2 - sa2, 1e-6), pr, pc)
            night[d] = pst
            post[d] = float(pst.mean())
        p = pd.Series(post)
        # M-step: class means and between variance, weighted by posteriors
        off = D["logger"].map(a) if use_device else 0.0
        sb = D["sbar"] - off
        w1, w0 = p[D.index], 1 - p[D.index]
        mu1 = float((w1 * sb).sum() / max(w1.sum(), EPS))
        mu0 = float((w0 * sb).sum() / max(w0.sum(), EPS))
        dev2 = w1 * (sb - mu1) ** 2 + w0 * (sb - mu0) ** 2
        tot = float((dev2 - se2 / D["m"]).mean())
        resid = D["sbar"] - (w1 * mu1 + w0 * mu0)
        if use_device:
            v_dep = (su2 - sa2) + se2 / D["m"]
            a = device_effects(D, resid, sa2, v_dep)
            pairs = [resid[g.index].values for _, g in D.groupby("logger") if len(g) > 1]
            prods = [v[i] * v[j] for v in pairs for i in range(len(v)) for j in range(i + 1, len(v))]
            sa2 = float(np.clip(np.mean(prods), 0, 0.95 * max(tot + sa2, 1e-6))) if prods else 0.0
        if rho_fixed is None:
            su2 = max(tot + (sa2 if use_device else 0.0), 1e-3 * se2)
        if per_site_prior:
            for s_, g in D.groupby("site"):
                pi_site[s_] = float(np.clip(p[g.index].mean(), 0.005, 0.995))
        pi_glob = float(np.clip(p.mean(), 0.005, 0.995))
    out = dict(mu0=mu0, mu1=mu1, se2=se2, su2=su2, sa2=sa2, rho=su2 / (su2 + se2),
               pi_site=pi_site, pi_glob=pi_glob, a=a)
    D["p_leak"] = p[D.index]
    NP = np.zeros(len(N))
    for d, ix in gidx.items():
        NP[ix] = night[d]
    return out, NP, D


def init_unlabelled(N, known_label=None):
    """Starting values from the score sign (0 is the decision boundary of the head)."""
    D = dep_table(N)
    se2 = within_variance(D)
    lo, hi = D["sbar"][D["sbar"] < 0], D["sbar"][D["sbar"] >= 0]
    if len(lo) < 1 or len(hi) < 1:
        q = D["sbar"].quantile([0.25, 0.75]).values
        mu0, mu1 = q[0], q[1]
    else:
        mu0, mu1 = lo.mean(), hi.mean()
    if mu1 - mu0 < 0.5:
        mu1 = mu0 + 0.5
    su2 = max(float(np.mean([lo.var() if len(lo) > 1 else 0, hi.var() if len(hi) > 1 else 0])), 0.05 * se2)
    return dict(mu0=float(mu0), mu1=float(mu1), su2=su2, sa2=0.0)


def known_rho(M, Z, kn, yk, seed=0):
    """rho from the known part only: logistic scores cross-fitted by deployment, then components()."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    deps = M["deployment"].values[kn]
    sc = np.full(len(kn), np.nan)
    for a, b in GroupKFold(min(4, len(np.unique(deps)))).split(kn, groups=deps):
        if len(np.unique(yk[a])) < 2:
            continue
        from p3lib import active_standardise
        Zs = active_standardise(Z, kn[a])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.05)
        clf.fit(Zs[kn[a]], yk[a])
        sc[b] = clf.decision_function(Zs[kn[b]])
    ok = ~np.isnan(sc)
    Mk = M.iloc[kn[ok]]
    r = components(night_table(Mk, sc[ok]), dict(zip(Mk["deployment"], yk[ok])))
    return float(np.clip(r["rho"], 0.1, 0.9))
