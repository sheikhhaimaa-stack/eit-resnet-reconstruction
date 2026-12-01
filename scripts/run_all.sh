#!/bin/bash
# Full experiment driver. Phase 1: pick beta on validation (seed 0). Phase 2: 3 seeds per config.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src:$PYTHONPATH
mkdir -p logs results
TRAIN="python3 src/train_one.py"
$TRAIN b0_s0 0 0 & $TRAIN b0.01_s0 0.01 0 & wait
$TRAIN b0.1_s0 0.1 0 & $TRAIN b1_s0 1.0 0 & wait
BETA=$(python3 - <<'PY'
import json, os
best = None
for b in ("0.01", "0.1", "1"):
    r = json.load(open(os.path.join("results", f"b{b}_s0.json")))["val"]
    m = sum(v["cc"] for v in r.values()) / 4
    if best is None or m > best[1]:
        best = (b, m)
print(best[0])
PY
)
echo "chosen beta: $BETA" | tee chosen_beta.txt
$TRAIN b0_s1 0 1 & $TRAIN b0_s2 0 2 & wait
$TRAIN bstar_s0 $BETA 0 & $TRAIN bstar_s1 $BETA 1 & wait
$TRAIN bstar_s2 $BETA 2 & $TRAIN oracle_s0 $BETA 0 clean & wait
$TRAIN oracle_s1 $BETA 1 clean & $TRAIN oracle_s2 $BETA 2 clean & wait
echo ALL_DONE > logs/done.txt
