#!/usr/bin/env bash
# Walk-forward backtest of every model at several forecast horizons.
#
#   bash scripts/run_experiments.sh data/surfaces.npz [data/chain_state.csv]
#
# The optional simulator state file adds the "oracle" ceiling to the reports.
set -euo pipefail

SURFACES=${1:-data/surfaces.npz}
SIM_STATE=${2:-}
HORIZONS=${HORIZONS:-"1 5 21"}
CONFIGS=${CONFIGS:-"configs/mlp.yaml configs/lstm.yaml configs/convlstm.yaml"}

for h in $HORIZONS; do
  echo "=== horizon ${h} days ==="
  # shellcheck disable=SC2086
  volsurf backtest --surfaces "$SURFACES" --configs $CONFIGS --horizon "$h" \
    ${SIM_STATE:+--sim-state "$SIM_STATE"} --out "reports/h${h}"
done

python scripts/summarize.py reports
