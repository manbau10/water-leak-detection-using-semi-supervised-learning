"""Stage 0. Build the Paper 3 corpus from the raw Data folder.

    python code/s0_manifest.py

Outputs in derived/
    manifest.csv   one row per wav file on disk, with label, deployment and screening result
    logmel.npy     log mel input (64 x 157), retained files only, in manifest order of `row`
    counts.json    the corpus counts reported in the paper

A deployment is one logger at one location in one district. Pipe locations are
replaced by a code (L1, L2, ...) so they never appear in any output.
"""
import os
import glob
import json

import numpy as np
import pandas as pd

import p3config as C
import p3lib as L


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(C.DATA, "*", "*.wav"))):
        folder = os.path.basename(os.path.dirname(path))
        fn = os.path.basename(path)
        r = dict(path=path, folder=folder, file=fn, stem=L.make_stem(fn))
        r.update(L.parse_name(fn))
        rows.append(r)
    A = pd.DataFrame(rows)
    A["site"] = A["folder"].map(C.SITE_MAP)
    if A["site"].isna().any():
        raise SystemExit(f"unmapped folders {A.loc[A.site.isna(), 'folder'].unique()}")
    if A["date"].isna().any() or A["logger"].isna().any():
        raise SystemExit(f"unparsed names {A.loc[A.date.isna() | A.logger.isna(), 'file'].tolist()}")

    lab = L.load_labels()
    A = A.merge(lab, on=["folder", "stem"], how="left", validate="one_to_one")
    orphan = lab.merge(A[["folder", "stem"]], how="left", indicator=True).query("_merge == 'left_only'")
    if len(orphan):
        print("label rows with no file:", orphan[["folder", "stem"]].values.tolist())

    # anonymous location code within each district
    A["location"] = A["location"].fillna("unspecified")
    codes = {}
    for site, g in A.groupby("site"):
        for k, loc in enumerate(sorted(g["location"].unique()), 1):
            codes[(site, loc)] = f"L{k}"
    A["loc_code"] = [codes[(s, l)] for s, l in zip(A["site"], A["location"])]
    A["site_no"] = A["site"].str.replace("Site ", "").astype(int)
    A["deployment"] = ("S" + A["site_no"].astype(str) + "-" + A["logger"] + "-" + A["loc_code"])
    A = A.drop(columns=["location", "path"]).assign(path=A["path"])

    # screening and log mel
    fb = L.mel_filterbank()
    scr, mels = [], []
    for p in A["path"]:
        fs, x = L.read_wav(p)
        s = L.screen(x)
        s["fs"] = fs
        if fs != C.SAMPLE_RATE:
            s["retained"] = False
        scr.append(s)
        if s["retained"]:
            m = L.log_mel(x - x.mean(), fb)
            out = np.full((C.N_MELS, C.N_FRAMES), m.min(), dtype=np.float32)
            n = min(C.N_FRAMES, m.shape[1])
            out[:, :n] = m[:, :n]
            mels.append(out.astype(np.float16))
    A = pd.concat([A.reset_index(drop=True), pd.DataFrame(scr)], axis=1)
    A["row"] = -1
    A.loc[A["retained"], "row"] = np.arange(int(A["retained"].sum()))
    A["dev"] = A["site"].isin(C.DEV_SITES)
    A = A.sort_values(["site_no", "logger", "date", "slot"]).reset_index(drop=True)

    np.save(os.path.join(C.DERIVED, "logmel.npy"), np.stack(mels))
    A.drop(columns=["path"]).to_csv(os.path.join(C.DERIVED, "manifest.csv"), index=False)

    K = A[A["retained"]]
    dep = K.groupby("deployment").agg(site=("site", "first"), n=("file", "size"),
                                       nights=("date", "nunique"),
                                       leak=("label", lambda s: (s == "leak").mean()))
    dep["label"] = np.where(dep["leak"] >= 0.5, "leak", "no leak")
    counts = dict(
        files_on_disk=len(A), clipped=int(A["clipped"].sum()), too_short=int(A["too_short"].sum()),
        retained=int(len(K)), leak=int((K["label"] == "leak").sum()),
        no_leak=int((K["label"] == "no leak").sum()), unlabelled=int(K["label"].isna().sum()),
        districts=int(K["site"].nunique()), loggers=int(K["logger"].nunique()),
        deployments=int(len(dep)), leaking_deployments=int((dep["label"] == "leak").sum()),
        mixed_deployments=int(((dep["leak"] > 0) & (dep["leak"] < 1)).sum()),
        nights_per_deployment_median=float(dep["nights"].median()),
        nights_per_deployment_range=[int(dep["nights"].min()), int(dep["nights"].max())],
    )
    by_site = (K.groupby("site").agg(recordings=("file", "size"),
                                     leak=("label", lambda s: int((s == "leak").sum())),
                                     loggers=("logger", "nunique"),
                                     deployments=("deployment", "nunique")))
    by_site["leak_share"] = (by_site["leak"] / by_site["recordings"]).round(3)
    by_site["leaking_deployments"] = dep.groupby("site")["label"].apply(lambda s: int((s == "leak").sum()))
    counts["by_site"] = by_site.reset_index().to_dict(orient="records")
    with open(os.path.join(C.DERIVED, "counts.json"), "w") as f:
        json.dump(counts, f, indent=2, default=int)
    dep.to_csv(os.path.join(C.DERIVED, "deployments.csv"))

    print(json.dumps({k: v for k, v in counts.items() if k != "by_site"}, indent=1))
    print(by_site.to_string())
    if counts["unlabelled"]:
        print("UNLABELLED:", K.loc[K["label"].isna(), ["folder", "file"]].values.tolist())


if __name__ == "__main__":
    main()
