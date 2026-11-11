"""Stage 2b. Embeddings of strongly augmented inputs, for the consistency term of FixMatch-type methods.

    python code/s2b_augment.py

Strong augmentation follows ESSM (Wang et al., 2025): SpecAugment with two time masks
(up to 20 frames) and two frequency masks (up to 8 bands), plus a random circular time
shift and a gain change of up to 3 dB. K = 4 augmented copies per fold.
Output: derived/emb/aug_<fold>_<k>.npy, float16.
"""
import os

import numpy as np
import torch

import p3config as C
import nets
from guard import load_retained

K = 4


def spec_augment(X, rng):
    X = X.copy()
    n, F_, T = X.shape
    fill = X.mean(axis=(1, 2))
    for i in range(n):
        X[i] = np.roll(X[i], rng.integers(0, T), axis=1) + rng.uniform(-3, 3)
        for _ in range(2):
            w = rng.integers(0, 21)
            t0 = rng.integers(0, T - w + 1)
            X[i, :, t0:t0 + w] = fill[i]
            w = rng.integers(0, 9)
            f0 = rng.integers(0, F_ - w + 1)
            X[i, f0:f0 + w, :] = fill[i]
    return X


def main():
    M = load_retained()
    X = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trunk = nets.load_panns().to(dev).eval()
    rng = np.random.default_rng(C.SEED + 7)
    augs = [spec_augment(X, rng) for _ in range(K)]
    fold_train = {t: [s for s in C.DEV_SITES if s != t] for t in C.DEV_SITES}
    fold_train["P"] = list(C.DEV_SITES)
    for fold, sites in fold_train.items():
        tr = M["site"].isin(sites).values
        mu = X[tr].mean(axis=(0, 2), keepdims=True)
        sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
        for k in range(K):
            Z = nets.embed(trunk, (augs[k] - mu) / sd, dev)
            np.save(os.path.join(C.DERIVED, "emb", f"aug_{fold.replace(' ', '')}_{k}.npy"), Z.astype(np.float16))
        print(fold, "done")


if __name__ == "__main__":
    main()
