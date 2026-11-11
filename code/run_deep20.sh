#!/bin/sh
# Deep stage at 20 draws (draws 0-4 already done are skipped), plus the faithful ESSM and the
# corrected DB-FixMatch. Every model and result is saved as soon as it is trained (resumable).
# The first ESSM copy ("essm") keeps its 5 draws; it is superseded by "essm_paper".
PY="${PY:-python}"
cd "$(dirname "$0")"
"$PY" s9_deep.py --share 0.25 --draws 20 \
  --methods sup,fixmatch,freematch,meanteacher,contrastive,dbfm,ceiling,essm_paper,dbfm_fix \
  >> ../derived/s9/run_0.25_d20.log 2>&1
