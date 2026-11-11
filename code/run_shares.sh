#!/bin/sh
# Stage 4 at every label share, one after another (GPU is shared).
PY="${PY:-python}"
cd "$(dirname "$0")"
for s in 0.10 0.20 0.25 0.30 0.40 0.50; do
  "$PY" s4_ssl.py --share $s > ../derived/s4/run_$s.log 2>&1
  "$PY" s4b_summary.py --share $s > ../derived/s4/summary_$s.txt 2>&1
done
