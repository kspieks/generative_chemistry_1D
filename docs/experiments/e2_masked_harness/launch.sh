#!/bin/bash
# E2 masked re-run: 3 primary arms (batch-norm default + the two fixed arms), seeds 0-9, floor 0,
# 100 steps, RL likelihood masked (mask_after_eos=True in run.py). Same prior/objectives/harness as
# E2; seeds 0-9 pair directly against the committed e2_harness baseline. Per-cell output with resume.
# Writes results.tsv + STATUS next to this script. Wrap in `caffeinate -i` so the Mac does not sleep.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="$REPO/.venv/bin/python"
RES="$HERE/res"
mkdir -p "$RES"

ARMS=(
  "A_bn_std1_invfrac|A_bn_std1_invfrac|0"
  "B_fixed_equal|B_fixed_equal|0"
  "C_fixed_invfrac|C_fixed_invfrac|0"
)
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
MAXJOBS=${MAXJOBS:-5}
jr(){ jobs -rp | wc -l | tr -d ' '; }

start=$(date +%s)
for seed in $SEEDS; do
  for arm in "${ARMS[@]}"; do
    IFS='|' read -r label cond floor <<< "$arm"
    out="$RES/${label}_s${seed}.tsv"
    [ -s "$out" ] && continue
    while [ "$(jr)" -ge "$MAXJOBS" ]; do sleep 2; done
    OMP_NUM_THREADS=2 "$PY" "$HERE/run.py" --cond "$cond" --seed "$seed" --tag "$label" --floor "$floor" \
      --out "$out" > "$RES/${label}_s${seed}.log" 2>&1 &
  done
done
wait
end=$(date +%s)
cat "$RES"/*.tsv > "$HERE/results.tsv" 2>/dev/null
echo "DONE elapsed=$((end-start))s runs=$(ls "$RES"/*.tsv 2>/dev/null | wc -l) rows=$(wc -l < "$HERE/results.tsv")" > "$HERE/STATUS"
