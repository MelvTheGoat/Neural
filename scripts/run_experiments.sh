#!/usr/bin/env bash
# Train every model at several forecast horizons and write one report per horizon.
#
#   bash scripts/run_experiments.sh data/surfaces.npz
#
set -euo pipefail

SURFACES=${1:-data/surfaces.npz}
HORIZONS=${HORIZONS:-"1 5 21"}
MODELS=${MODELS:-"mlp lstm convlstm"}

for h in $HORIZONS; do
  runs=()
  for m in $MODELS; do
    out="runs/h${h}/${m}"
    echo "=== ${m}, horizon ${h} ==="
    volsurf train --surfaces "$SURFACES" --config "configs/${m}.yaml" --horizon "$h" --out "$out"
    runs+=("$out")
  done
  volsurf evaluate --surfaces "$SURFACES" --runs "${runs[@]}" --horizon "$h" --out "reports/h${h}"
done

python scripts/summarize.py reports
