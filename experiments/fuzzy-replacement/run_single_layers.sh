#!/usr/bin/env bash
# Single-block, seed-0 comparison at layers 1 and 5: diagonal K=320 vs dense K=8 (same parameter budget per block).
set -euo pipefail
cd "$(dirname "$0")"
run() {
  local name="$1"; shift
  uv run python multi_stage.py --steps-per-layer 4000 --eval-every 250 --seed 0 --name "$name" "$@" \
    > "runs/${name}.stdout" 2>&1
}
for L in 1 5; do
  run "single-L${L}-diag-K320" --layers "$L" --schedule progressive --consequent diag --rules 320
  run "single-L${L}-dense-K8"  --layers "$L" --schedule progressive --consequent dense --rules 8
done
echo SINGLE_LAYERS_DONE
