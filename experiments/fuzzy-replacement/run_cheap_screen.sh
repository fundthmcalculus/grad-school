#!/usr/bin/env bash
# Seed-0 screen of cheaper consequent parameterizations, all six MLPs, progressive schedule.
# Names: pythia-all-prog-lr{r}-K{K} for low-rank, pythia-all-prog-diag-K{K} for diagonal.
set -euo pipefail
cd "$(dirname "$0")"
run() {
  local name="$1"; shift
  uv run python multi_stage.py --schedule progressive --steps-per-layer 2000 --eval-every 250 \
    --seed 0 --name "$name" "$@" > "runs/${name}.stdout" 2>&1
}
run pythia-all-prog-lr32-K16 --consequent lowrank --rank 32 --rules 16
run pythia-all-prog-lr8-K16  --consequent lowrank --rank 8  --rules 16
run pythia-all-prog-lr16-K16 --consequent lowrank --rank 16 --rules 16
run pythia-all-prog-lr8-K64  --consequent lowrank --rank 8  --rules 64
run pythia-all-prog-diag-K128 --consequent diag --rules 128
run pythia-all-prog-diag-K320 --consequent diag --rules 320
echo CHEAP_SCREEN_DONE
