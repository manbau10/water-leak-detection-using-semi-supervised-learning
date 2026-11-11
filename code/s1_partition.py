"""Stage 1. Folds, known and unknown deployments, and the label guard.

    python code/s1_partition.py

Development folds: leave one of Sites 1 to 7 out. The training districts are the other six.
Prospective fold "P": train on Sites 1 to 7, test on Sites 8 and 9 (locked).

In each fold, a share of the training deployments is "known" (labels readable). The rest
are "unknown" (recordings used, labels never read). Every known set has at least one
leaking and one non-leaking deployment. 20 draws per share, shares 0.10 to 0.50.

Output: derived/partitions.csv with columns fold, share, draw, deployment, role.
"""
import os

import numpy as np
import pandas as pd

import p3config as C


def folds(dep):
    out = []
    for t in C.DEV_SITES:
        out.append((t, [s for s in C.DEV_SITES if s != t], [t]))
    out.append(("P", list(C.DEV_SITES), list(C.PROSPECTIVE_SITES)))
    return out


def draw_known(rng, train_deps, is_leak, share):
    k = max(2, int(round(share * len(train_deps))))
    leak = [d for d in train_deps if is_leak[d]]
    nol = [d for d in train_deps if not is_leak[d]]
    pick = [rng.choice(leak), rng.choice(nol)]
    rest = [d for d in train_deps if d not in pick]
    pick += list(rng.choice(rest, size=k - 2, replace=False))
    return set(pick)


def main():
    dep = pd.read_csv(os.path.join(C.DERIVED, "deployments.csv"))
    is_leak = dict(zip(dep["deployment"], dep["label"] == "leak"))
    site = dict(zip(dep["deployment"], dep["site"]))
    rows = []
    for fi, (fold, train_sites, test_sites) in enumerate(folds(dep)):
        train = sorted(d for d in dep["deployment"] if site[d] in train_sites)
        test = sorted(d for d in dep["deployment"] if site[d] in test_sites)
        for share in (C.KNOWN_SHARE,) + C.KNOWN_SHARES_SENS:
            # each share has its own random stream, so adding a share never changes another
            rng = np.random.default_rng([C.SEED, int(round(share * 100)), fi])
            for draw in range(C.N_DRAWS):
                known = draw_known(rng, train, is_leak, share)
                for d in train:
                    rows.append((fold, share, draw, d, "known" if d in known else "unknown"))
                for d in test:
                    rows.append((fold, share, draw, d, "target"))
    P = pd.DataFrame(rows, columns=["fold", "share", "draw", "deployment", "role"])
    P.to_csv(os.path.join(C.DERIVED, "partitions.csv"), index=False)
    s = (P[P.role == "known"].groupby(["fold", "share", "draw"]).size()
         .groupby(["fold", "share"]).mean().unstack())
    print("known deployments per draw (mean)")
    print(s.round(1).to_string())
    print("training deployments per fold:",
          P[(P.share == C.KNOWN_SHARE) & (P.draw == 0) & (P.role != "target")]
          .groupby("fold").size().to_dict())


if __name__ == "__main__":
    main()
