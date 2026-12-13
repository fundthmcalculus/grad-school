#!/usr/bin/env bash
# Seeds 1-9 for the all-six-MLP replacement, one schedule per argument (progressive | independent).
# Seed 0 already exists as pythia-all-prog-K4 / pythia-all-ind-K4. Run the two schedules in parallel.
set -euo pipefail
cd "$(dirname "$0")"
sched="$1"
tag="${sched:0:4}"
for seed in 1 2 3 4 5 6 7 8 9; do
  uv run python multi_stage.py --schedule "$sched" --rules 4 --steps-per-layer 2000 --eval-every 250 \
    --seed "$seed" --name "pythia-all-${tag}-K4-s${seed}" > "runs/pythia-all-${tag}-K4-s${seed}.stdout" 2>&1
done
echo "SEEDS_DONE_${sched}"
