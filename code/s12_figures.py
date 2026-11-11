"""Stage 12. Figures for the plain-language results summary.

    python code/s12_figures.py

Writes figures/fig1 ... fig7 (PNG, 200 dpi). Colours: our method blue, supervised dark grey,
ESSM orange, other methods light grey (highlight design; legend plus direct labels).
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import p3config as C

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e6e5e0", "#a9a8a2"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "lines.linewidth": 2, "figure.facecolor": "white"})
VISITS = {0.10: 3.6, 0.20: 7.1, 0.25: 8.7, 0.30: 10.3, 0.40: 14.1, 0.50: 17.6}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIGURES, name), dpi=200)
    plt.close(fig)


def fig1_fig2():
    R = pd.read_csv(os.path.join(C.DERIVED, "s5_budget.csv"))
    R = R[R.fold != "Site 7"]
    A = R[R.arm.isin(["pipe", "record"])].groupby(["arm", "share"]).agg(
        auc=("auc", "mean"), n=("n", "mean"), n_eff=("n_eff", "mean")).reset_index()
    RS = R[R.arm == "randsplit"].groupby("share")["auc"].mean()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for arm, col, lab in [("pipe", BLUE, "Labels come as whole pipes (crew visits)"),
                          ("record", MUTED, "Same number of labelled recordings,\nspread at random over all pipes")]:
        a = A[A.arm == arm]
        ax[0].plot([VISITS[s] for s in a.share], a.auc, "-o", color=col, ms=6, label=lab)
    ax[0].set_xlabel("Crew visits (labelled pipes)")
    ax[0].set_ylabel("Leak detection in a new site (AUC)")
    ax[0].set_ylim(0.5, 1.0)
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[0].set_title("a. A crew visit is worth fewer labels than it looks", fontsize=10, loc="left")
    x = np.arange(len(RS))
    newd = A[A.arm == "pipe"].set_index("share")["auc"]
    ax[1].bar(x - 0.2, RS.values, 0.38, color=MUTED, label="Random split (past studies)")
    ax[1].bar(x + 0.2, newd.loc[RS.index].values, 0.38, color=BLUE, label="New site (this study)")
    ax[1].set_xticks(x, [f"{int(s * 100)}%" for s in RS.index])
    ax[1].set_xlabel("Share of training pipes labelled")
    ax[1].set_ylim(0.5, 1.0)
    ax[1].legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax[1].set_title("b. Random splits make results look 0.2 to 0.35 better", fontsize=10, loc="left")
    save(fig, "fig1_crew_visits.png")

    R["key"] = np.where(R.arm == "record_grid", R.n.astype(str), R.share.astype(str))
    B = R[R.arm.isin(["pipe", "record_grid"])].groupby(["arm", "key"]).agg(
        auc=("auc", "mean"), n=("n", "mean"), n_eff=("n_eff", "mean")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i, (x, lab) in enumerate([("n", "Labelled recordings (log scale)"),
                                  ("n_eff", "Effective labels (log scale)")]):
        for arm, col, name in [("pipe", BLUE, "Whole pipes"), ("record_grid", MUTED, "Random recordings")]:
            b = B[B.arm == arm].sort_values(x)
            ax[i].plot(b[x], b.auc, "-o", color=col, ms=6, label=name)
        ax[i].set_xscale("log")
        ax[i].set_xlabel(lab)
    ax[0].set_ylabel("Leak detection in a new site (AUC)")
    ax[0].set_title("a. Counted in recordings: two separate curves", fontsize=10, loc="left")
    ax[1].set_title("b. Counted in effective labels: one curve", fontsize=10, loc="left")
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "fig2_effective_labels.png")


def fig3():
    rows = {}
    for s in VISITS:
        T = pd.read_csv(os.path.join(C.TABLES, f"s4_summary_{s:.2f}.csv"), index_col=0)
        rows[s] = T.auc_site.str.split().str[0].astype(float)
    A = pd.DataFrame(rows)
    x = [VISITS[s] for s in A.columns]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    style = [("fixmatch", "FixMatch", MUTED), ("freematch", "FreeMatch", MUTED),
             ("meanteacher", "Mean Teacher", MUTED), ("essm", "ESSM (Wang et al., 2025)", ORANGE),
             ("sup", "Supervised (labelled pipes only)", INK2), ("dbfm_noM2", "DB-FixMatch (ours)", BLUE)]
    for m, lab, col in style:
        ax.plot(x, A.loc[m].values, "-o", color=col, ms=5 if col == MUTED else 7,
                lw=1.5 if col == MUTED else 2.5, label=lab, zorder=3 if col == BLUE else 2)
    ax.axhline(A.loc["ceiling"].iloc[0], color=INK2, ls="--", lw=1)
    ax.text(x[-1], A.loc["ceiling"].iloc[0] + 0.006, "all pipes labelled", ha="right", color=INK2, fontsize=8.5)
    ax.set_xlabel("Crew visits (labelled pipes)")
    ax.set_ylabel("Leak detection in a new site (AUC)")
    ax.set_ylim(0.5, 0.82)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("Our method with 9 visits matches supervised learning with 18", fontsize=10, loc="left")
    save(fig, "fig3_methods_by_visits.png")


def fig4():
    S = pd.read_csv(os.path.join(C.TABLES, "s6_band_signatures.csv"), index_col=0)
    P = pd.read_csv(os.path.join(C.TABLES, "s11_band_signature.csv"), index_col=0)
    D = pd.concat([S[[c for c in S.columns if c.startswith("Site")]], P], axis=1).T
    D.index = [s for s in D.index]
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f1f0ec", "#e34948"])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    v = 4
    im = ax.imshow(D.values, cmap=cmap, vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(D.shape[1]), [c.replace(" Hz", "") for c in D.columns], rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(D.shape[0]), D.index, fontsize=9)
    ax.set_xlabel("Frequency band (Hz)")
    ax.grid(False)
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            ax.text(j, i, f"{D.values[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("Leak minus no leak (effect size)", fontsize=8.5)
    ax.set_title("Where leaks are louder: red = louder in leak recordings. Site 4 is pale everywhere",
                 fontsize=10, loc="left")
    save(fig, "fig4_leak_signature.png")


def fig5():
    R = pd.read_csv(os.path.join(C.DERIVED, "s8_acquisition.csv"))
    A = R.groupby(["strategy", "checks"])[["leaks_found", "auc"]].mean().reset_index()
    style = [("random", "Random order", MUTED), ("rec_uncert", "Most uncertain recordings", ORANGE),
             ("pipe_uncert", "Most uncertain pipe", VIOLET), ("loudest", "Loudest pipe first", INK2),
             ("index_l0.5", "Dig-or-learn index (ours)", BLUE)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for s, lab, col in style:
        a = A[A.strategy == s]
        ax[0].plot(a.checks, a.leaks_found, "-", color=col, label=lab, lw=2.5 if col == BLUE else 2)
        ax[1].plot(a.checks, a.auc, "-", color=col, label=lab, lw=2.5 if col == BLUE else 2)
    ax[0].set_xlabel("Crew checks made")
    ax[0].set_ylabel("Leaking pipes found")
    ax[0].set_title("a. Checking the loudest pipe finds 40% more leaks", fontsize=10, loc="left")
    ax[1].set_xlabel("Crew checks made")
    ax[1].set_ylabel("Leak detection in a new site (AUC)")
    ax[1].set_title("b. ... and it also trains a model as good or better", fontsize=10, loc="left")
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "fig5_which_pipe_next.png")


def fig6():
    T = pd.read_csv(os.path.join(C.TABLES, "s11_summary.csv"))
    pick = [("frozen", "sup", "Supervised", INK2), ("frozen", "essm", "ESSM", ORANGE),
            ("frozen", "fixmatch", "FixMatch", MUTED), ("frozen", "meanteacher", "Mean Teacher", MUTED),
            ("frozen", "dbfm_noM2", "DB-FixMatch (ours)", BLUE)]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, site in enumerate(["Site8", "Site9"]):
        for j, (st, m, lab, col) in enumerate(pick):
            v = T[(T.stage == st) & (T.method == m)][f"auc_{site}"].iloc[0]
            ax.bar(k * 6 + j, v, 0.8, color=col, label=lab if k == 0 else None,
                   hatch="///" if m == "meanteacher" else None, edgecolor="white", linewidth=0)
            ax.text(k * 6 + j, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks([2, 8], ["Site 8", "Site 9"])
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Leak detection (AUC)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Final test on the two new sites (25% of pipes labelled)", fontsize=10, loc="left")
    save(fig, "fig6_final_test.png")


def fig7():
    """Gain over supervised with site-and-pipe bootstrap intervals (s13)."""
    A = pd.read_csv(os.path.join(C.TABLES, "s13_s4_gains.csv"))
    A = A[(A.method == "dbfm_noM2") & (A.reference == "sup")].sort_values("share")
    D = pd.read_csv(os.path.join(C.TABLES, "s13_s9_gains.csv"))
    D = D[D.reference == "sup"]
    names = {"contrastive": "Contrastive", "meanteacher": "Mean Teacher", "fixmatch": "FixMatch",
             "dbfm_fix": "DB-FixMatch, corrected", "dbfm": "DB-FixMatch (ours)",
             "freematch": "FreeMatch", "essm_paper": "ESSM (published settings)",
             "ceiling": "All labels (upper limit)"}
    cols = {"dbfm": BLUE, "dbfm_fix": BLUE, "essm_paper": ORANGE, "ceiling": INK2}
    order = ["ceiling", "contrastive", "meanteacher", "fixmatch", "dbfm_fix", "dbfm", "freematch", "essm_paper"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    x = [VISITS[s] for s in A.share]
    a1.axhline(0, color=INK2, lw=1)
    a1.errorbar(x, A.mean_gain, yerr=[A.mean_gain - A.lo, A.hi - A.mean_gain], fmt="o", color=BLUE,
                capsize=3, lw=1.5)
    a1.set_xlabel("Crew visits (labelled pipes)")
    a1.set_ylabel("Gain over supervised (AUC)")
    a1.set_title("Ready-made sound model: DB-FixMatch", fontsize=10, loc="left")
    a1.grid(axis="x", visible=False)
    for i, m in enumerate(order):
        r = D[D.method == m].iloc[0]
        c = cols.get(m, MUTED)
        a2.errorbar(r.mean_gain, i, xerr=[[r.mean_gain - r.lo], [r.hi - r.mean_gain]], fmt="o", color=c,
                    capsize=3, lw=1.5, mfc="white" if m == "dbfm_fix" else c)
    a2.axvline(0, color=INK2, lw=1)
    a2.set_yticks(range(len(order)), [names[m] for m in order])
    a2.invert_yaxis()
    a2.set_xlabel("Gain over supervised (AUC)")
    a2.set_title("Deep network, 9 crew visits", fontsize=10, loc="left")
    a2.grid(axis="y", visible=False)
    save(fig, "fig7_uncertainty.png")


if __name__ == "__main__":
    fig1_fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    print("figures written to", C.FIGURES)
