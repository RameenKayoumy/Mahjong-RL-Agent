#!/usr/bin/env bash
# BC experiment: more demonstrations, and more data + width 128 + cosine LR, against the team clone.
# Run from DECREASING_KL_EXP after data/ukeire-teacher-6800.npz exists.
set -euo pipefail
export JAX_PLATFORMS=cpu JAX_COMPILATION_CACHE_DIR="$PWD/../models/.jax-test-cache"
PY=../.venv/Scripts/python.exe
OUT=results/bc-experiment
mkdir -p "$OUT"
DATA=data/ukeire-teacher-6800.npz
CONTROL=models/ukeire-teacher-bc-from-u460.npz

fit() {  # output, extra --set arguments...
  local out=$1; shift
  [ -f "$out" ] && { echo "exists: $out"; return; }
  "$PY" -u -m scripts.train_bc --config configs/discard_bc.yaml --set ukeire=true "$@" \
      --data "$DATA" --output "$out"
}

fit models/bc-ukeire-6800.npz > "$OUT/fit-6800.log" 2>&1 &
A=$!
fit models/bc-ukeire-6800-w128-cosine.npz --set width=128 --set bc_schedule=cosine \
    > "$OUT/fit-6800-w128-cosine.log" 2>&1 &
B=$!
wait $A; echo "fit 6800 done (exit $?)"
wait $B; echo "fit 6800 w128 cosine done (exit $?)"

"$PY" -u -m scripts.evaluate_bc_variants --deals 1024 --seed 35000000 --workers 4 --output "$OUT" \
    control=$CONTROL \
    control_greedy=$CONTROL:greedy \
    data6800=models/bc-ukeire-6800.npz \
    data6800_w128_cosine=models/bc-ukeire-6800-w128-cosine.npz
