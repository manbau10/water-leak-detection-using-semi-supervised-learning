#!/bin/sh
# 1) Deep stage, 25% labels, 5 draws (resumable).  2) Stage 4 again at every share, now saving every head.
PY="${PY:-python}"
cd "$(dirname "$0")"
mkdir -p ../derived/s9
"$PY" s9_deep.py --share 0.25 --draws 5 >> ../derived/s9/run_0.25.log 2>&1
for s in 0.10 0.20 0.25 0.30 0.40 0.50; do
  "$PY" s4_ssl.py --share $s > ../derived/s4/run_$s.log 2>&1
  "$PY" s4b_summary.py --share $s > ../derived/s4/summary_$s.txt 2>&1
done
