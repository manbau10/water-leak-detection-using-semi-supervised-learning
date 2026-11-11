#!/bin/sh
# Wait for the Stage 4 label-share runs, then run the deep stage (25% labels, 5 draws).
PY="${PY:-python}"
cd "$(dirname "$0")"
until [ -s ../derived/s4/summary_0.50.txt ]; do sleep 120; done
mkdir -p ../derived/s9
"$PY" s9_deep.py --share 0.25 --draws 5 > ../derived/s9/run_0.25.log 2>&1
