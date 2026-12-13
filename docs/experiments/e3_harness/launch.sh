#!/bin/bash
# E3: 7 scoring arms (floor 0) + a 3-level substructure-floor sub-study on the default arm, on the
# Handa CDK2-selectivity task. Seeds 0-24 (25). Self-contained: paths resolve from this script's
# location, reusing the committed ChEMBL prior and the handa_kinase_selectivity RF models.
# Regenerates results.tsv next to this script. Wrap in `caffeinate -i` on a Mac so it does not sleep.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="$REPO/.venv/bin/python"
RES="$HERE/res"
mkdir -p "$RES"

# label | arm (scoring config key) | substructure floor
ARMS=(
  "A_bn_std1_invfrac|A_bn_std1_invfrac|0"
  "A_bn_std1.5_invfrac|A_bn_std1.5_invfrac|0"
  "A_bn_std2_invfrac|A_bn_std2_invfrac|0"
  "A_bn_std1_equal|A_bn_std1_equal|0"
  "B_fixed_equal|B_fixed_equal|0"
  "C_fixed_invfrac|C_fixed_invfrac|0"
  "T_fixed_sigmoid|T_fixed_sigmoid|0"
  "A_floor-0.5|A_bn_std1_invfrac|-0.5"
  "A_floor-1|A_bn_std1_invfrac|-1"
)
MAXJOBS=${MAXJOBS:-6}
jr(){ jobs -rp | wc -l | tr -d ' '; }

start=$(date +%s)
for seed in $(seq 0 24); do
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
