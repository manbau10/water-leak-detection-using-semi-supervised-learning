# Semi-supervised acoustic leak detection under crew-visit label budgets

Code for the study "Semi-supervised acoustic leak detection in water distribution networks under
crew-visit label budgets and transfer to new sites" (Ridwan Taiwo and Tarek Zayed).

The study evaluates semi-supervised learning for noise-logger leak detection when labels arrive as
crew visits (one visit labels one whole pipe) and every model is tested on a site it has never heard.

## What the code does

| Stage | Script | Purpose |
|---|---|---|
| 0 | `s0_manifest.py` | Build the recording manifest, deployments and log-mel spectrograms |
| 1 | `s1_partition.py` | Leave-one-site-out folds and labelled-pipe draws (10% to 50% of pipes, 20 draws) |
| 2 | `s2_embeddings.py`, `s2b_augment.py` | Frozen PANNs CNN14 embeddings and augmented copies |
| 3 | `s3_structure.py` | Within-pipe correlation and design effect |
| 4 | `s4_ssl.py`, `s4b_summary.py` | Frozen-backbone methods: supervised, FixMatch, ESSM, FreeMatch, Mean Teacher, DB-FixMatch |
| 5 | `s5_label_budget.py` | Objective 1: labels as whole pipes against random recordings; effective sample size; random split |
| 6 | `s6_explain.py`, `s6b_explain_deep.py` | Objective 3: band-level explanation by occlusion |
| 7 | `s7_prevalence.py` | Label-free leak-share estimates |
| 8 | `s8_acquisition.py` | Objective 4: which pipe to check next |
| 9 | `s9_deep.py` | End-to-end ResNet methods, including contrastive pretraining and ESSM with published settings |
| 11 | `s11_prospective.py`, `s11b_posthoc.py` | One-time test on the two prospective sites |
| 12 | `s12_figures.py` | Figures |
| 13 | `s13_uncertainty.py` | Hierarchical bootstrap over sites, pipes and draws |

Shared modules: `p3config.py` (paths and settings), `p3lib.py` (signal processing), `guard.py`
(label guard that blocks labels outside the labelled pipes and locks the prospective sites),
`dbstruct.py` (deployment structure), `nets.py` (networks).

Every trained model is saved, so results can be recomputed without retraining.

## Data

The recordings and labels belong to the Water Supplies Department, Hong Kong, and are not included.
Sites are identified by number only. The code expects:

- `../Data/` with one folder per site, holding the `.wav` recordings and the label sheet;
- `site_map_private.json` in the project folder, of the form
  `{"site_map": {"<site folder name>": "Site 1", ...}}`.

Recordings are 10 s at 4,096 Hz. Recordings with a raw sample above 16,000 (clipping) or shorter
than 1,024 samples are removed.

## Environment

Python 3.10 with the packages in `requirements.txt`. A CUDA graphics card is used when available.
The PANNs CNN14 weights (`Cnn14_mAP=0.431.pth`, Kong et al., 2020) are expected in
`derived/weights/`.

```
python code/s0_manifest.py
python code/s1_partition.py
python code/s2_embeddings.py
python code/s2b_augment.py
sh code/run_shares.sh
sh code/run_deep20.sh
```
