#!/usr/bin/env bash
# Seed-0 parameter sweep for the all-six replacement, one schedule per argument (progressive | independent).
# K = 4 already exists as pythia-all-{prog,ind}-K4. Names use a fixed prog/ind tag per schedule.
set -euo pipefail
cd "$(dirname "$0")"
sched="$1"
case "$sched" in
  progressive) tag=prog ;;
  independent) tag=ind ;;
  *) echo "schedule must be progressive or independent" >&2; exit 2 ;;
esac
for k in 2 8 16; do
  name="pythia-all-${tag}-K${k}"
  uv run python multi_stage.py --schedule "$sched" --rules "$k" --steps-per-layer 2000 --eval-every 250 \
    --seed 0 --name "$name" > "runs/${name}.stdout" 2>&1
done
echo "SWEEP_DONE_${tag}"
