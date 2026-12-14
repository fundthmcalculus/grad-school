#!/usr/bin/env bash
# Ten-seed check of the count-matched configuration: all-six progressive, K = 8 (seeds 1-9; seed 0 is pythia-all-prog-K8).
set -euo pipefail
cd "$(dirname "$0")"
for seed in 1 2 3 4 5 6 7 8 9; do
  name="pythia-all-prog-K8-s${seed}"
  uv run python multi_stage.py --schedule progressive --rules 8 --steps-per-layer 2000 --eval-every 250 \
    --seed "$seed" --name "$name" > "runs/${name}.stdout" 2>&1
done
echo PROG_K8_SEEDS_DONE
