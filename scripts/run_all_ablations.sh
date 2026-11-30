#!/usr/bin/env bash
set -euo pipefail

for dataset in mosi sims; do
  for variant in no_umg no_unc_gen no_unc_fusion no_obs_state_fusion no_unc_obs_fusion no_ur_fusion stage1_only; do
    bash scripts/run_experiments.sh "$dataset" missing_rate "$variant"
  done
done
