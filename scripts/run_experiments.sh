#!/usr/bin/env bash
set -euo pipefail

dataset="${1:-}"
experiment="${2:-}"
variant="${3:-full}"
if [[ ! "$dataset" =~ ^(mosi|sims)$ ]] || [[ ! "$experiment" =~ ^(missing_rate|modality_subset)$ ]]; then
  echo "Usage: bash scripts/run_experiments.sh {mosi|sims} {missing_rate|modality_subset} [ablation_variant]" >&2
  exit 2
fi
if [[ ! "$variant" =~ ^(full|no_umg|no_unc_gen|no_unc_fusion|no_obs_state_fusion|no_unc_obs_fusion|no_ur_fusion|stage1_only)$ ]]; then
  echo "Unsupported ablation variant: $variant" >&2
  exit 2
fi

python_bin="${PYTHON:-python}"
output_root="experiments/$dataset/$experiment/$variant"
args=(
  run1.py --datasetName "$dataset" --exp_type "$experiment" --run_sweep
  --ablation_variant "$variant"
  --model_save_dir "$output_root/models"
  --res_save_dir "$output_root/results"
  --log_dir "$output_root/logs"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  args+=(--dry_run)
fi
"$python_bin" "${args[@]}"
