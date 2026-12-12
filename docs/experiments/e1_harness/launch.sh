#!/bin/bash
# E1 driver: 5 conditions x 20 seeds, 4 concurrent, each run writes its own tsv row file.
# Self-contained: all paths resolve from this script's location. The work directory is the
# committed step_by_step example (prior, vocab, rf_lipo.pkl); run.py reads it read-only.
# Running this regenerates results.tsv next to this script.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="$REPO/.venv/bin/python"
WD="$REPO/examples/step_by_step"
YAML="$WD/input_bias_sample_iter2.yml"
RES="$HERE/res"
mkdir -p "$RES"
CONDS=(A_bn_std1_invfrac A_bn_std1.5_invfrac A_bn_std2_invfrac B_fixed_equal C_fixed_invfrac)
MAXJOBS=4

jobs_running() { jobs -rp | wc -l | tr -d ' '; }

start=$(date +%s)
for seed in $(seq 0 19); do
  for cond in "${CONDS[@]}"; do
    out="$RES/${cond}_s${seed}.tsv"
    [ -s "$out" ] && continue
    while [ "$(jobs_running)" -ge "$MAXJOBS" ]; do sleep 2; done
    OMP_NUM_THREADS=2 "$PY" "$HERE/run.py" --cond "$cond" --seed "$seed" \
      --workdir "$WD" --yaml "$YAML" --out "$out" --max_steps 100 \
      > "$RES/${cond}_s${seed}.log" 2>&1 &
  done
done
wait
end=$(date +%s)
cat "$RES"/*.tsv > "$HERE/results.tsv" 2>/dev/null
echo "DONE elapsed=$((end-start))s rows=$(wc -l < "$HERE/results.tsv")" > "$HERE/STATUS"
