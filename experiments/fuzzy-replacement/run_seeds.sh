#!/usr/bin/env bash
# Seeds 1-9 for the two pre-registered configurations (seed 0 already exists as pythia-L3-K4 / pythia-L3-K8).
# Sequential on purpose: parallel runs on one machine slow each other and do not change any result.
set -euo pipefail
cd "$(dirname "$0")"
for seed in 1 2 3 4 5 6 7 8 9; do
  for k in 4 8; do
    uv run python pythia_stage.py --layer 3 --rules "$k" --steps 4000 --eval-every 100 \
      --seed "$seed" --name "pythia-L3-K${k}-s${seed}" > "runs/pythia-L3-K${k}-s${seed}.stdout" 2>&1
  done
done
echo SEEDS_DONE
