"""The label guard. Every label read in Paper 3 goes through it.

A method receives a Guard. It can read labels of known deployments only. Asking for any
other label raises an error. Scoring code uses `Guard.score_labels`, which opens target
labels of development folds. Prospective labels (Sites 8 and 9) open only when the
environment variable P3_UNLOCK_PROSPECTIVE is "yes", which only s11_prospective.py sets.
"""
import os

import numpy as np
import pandas as pd

import p3config as C


class LabelAccessError(RuntimeError):
    pass


class Guard:
    def __init__(self, manifest, partitions, fold, share, draw):
        self.M = manifest
        P = partitions[(partitions.fold == fold) & (partitions.share == share) & (partitions.draw == draw)]
        self.fold = fold
        self.role = dict(zip(P.deployment, P.role))
        r = self.M["deployment"].map(self.role).fillna("unused").values
        self.idx_known = np.where(r == "known")[0]
        self.idx_unknown = np.where(r == "unknown")[0]
        self.idx_target = np.where(r == "target")[0]
        self._y = (self.M["label"] == "leak").astype(int).values

    def known_labels(self, idx):
        idx = np.asarray(idx)
        bad = np.setdiff1d(idx, self.idx_known)
        if len(bad):
            raise LabelAccessError(f"{len(bad)} labels outside the known part were requested")
        return self._y[idx]

    def score_labels(self):
        """Target labels, for scoring only."""
        if self.fold == "P" and os.environ.get("P3_UNLOCK_PROSPECTIVE") != "yes":
            raise LabelAccessError("prospective labels are locked")
        return self._y[self.idx_target]

    def oracle_unknown_labels(self):
        """Hidden labels of the unknown part, for measuring pseudo-label accuracy after training."""
        if self.fold == "P" and os.environ.get("P3_UNLOCK_PROSPECTIVE") != "yes":
            raise LabelAccessError("prospective fold is locked")
        return self._y[self.idx_unknown]


def load_retained():
    M = pd.read_csv(os.path.join(C.DERIVED, "manifest.csv"), parse_dates=["date"])
    M = M[M["retained"]].sort_values("row").reset_index(drop=True)
    assert (M["row"].values == np.arange(len(M))).all()
    return M
