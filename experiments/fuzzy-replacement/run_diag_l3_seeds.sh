#!/usr/bin/env bash
# Ten-seed check, single-block diagonal K=320 at layer 3 (seed 0 is single-L3-diag-K320).
set -euo pipefail
cd "$(dirname "$0")"
for seed in 1 2 3 4 5 6 7 8 9; do
  name="single-L3-diag-K320-s${seed}"
  uv run python multi_stage.py --layers 3 --schedule progressive --consequent diag --rules 320 \
    --steps-per-layer 4000 --eval-every 250 --seed "$seed" --name "$name" > "runs/${name}.stdout" 2>&1
done
echo DIAG_L3_SEEDS_DONE
