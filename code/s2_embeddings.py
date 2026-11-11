"""Stage 2. Frozen PANNs CNN14 embeddings, one set per fold.

    python code/s2_embeddings.py

The log mel input is standardised per mel band with the recordings of the fold's
training districts only (no labels are used). The frozen trunk then embeds every
retained recording. Output: derived/emb/emb_<fold>.npy, float16, N x 2048.
"""
import os

import numpy as np
import torch

import p3config as C
import nets
from guard import load_retained


def main():
    M = load_retained()
    X = np.load(os.path.join(C.DERIVED, "logmel.npy")).astype(np.float32)
    assert len(X) == len(M)
    out_dir = os.path.join(C.DERIVED, "emb")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trunk = nets.load_panns().to(dev).eval()

    fold_train = {t: [s for s in C.DEV_SITES if s != t] for t in C.DEV_SITES}
    fold_train["P"] = list(C.DEV_SITES)
    for fold, train_sites in fold_train.items():
        tr = M["site"].isin(train_sites).values
        mu = X[tr].mean(axis=(0, 2), keepdims=True)
        sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
        Z = nets.embed(trunk, (X - mu) / sd, dev)
        name = fold.replace(" ", "")
        np.save(os.path.join(out_dir, f"emb_{name}.npy"), Z.astype(np.float16))
        print(fold, Z.shape, "train recordings", int(tr.sum()))


if __name__ == "__main__":
    main()
