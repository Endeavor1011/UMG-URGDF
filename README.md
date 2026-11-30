# UMG-URGDF

Code for **Uncertainty-Aware Modality Generation and Dynamic Fusion for Multimodal Sentiment Analysis with Missing Modalities**. The implementation contains the two-stage UMG-URGDF training pipeline used for the CMU-MOSI and CH-SIMS experiments.

## Setup

Use Python 3.10 or 3.11. Install PyTorch for your CUDA version first, then install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

Training requires the preprocessed, unaligned feature files below. These files and the BERT weights are not included in this code package. Obtain the datasets under their respective terms and place the processed files at:

```text
datasets/MOSI/Processed/unaligned_50.pkl
datasets/SIMS/Processed/unaligned_39.pkl
```

Alternatively, set `UMG_URGDF_DATA_DIR` to a directory containing `MOSI/Processed/unaligned_50.pkl` and `SIMS/Processed/unaligned_39.pkl`. The code expects the processed pickle structure used by `data/load_data.py`, including `train`, `valid`, and `test` splits with text, audio, vision, and labels. Raw dataset downloads alone are insufficient.

The text encoder uses `bert-base-uncased` for MOSI and `bert-base-chinese` for SIMS by default. Hugging Face downloads these on first use. To use local model directories, set `UMG_URGDF_BERT_EN` and `UMG_URGDF_BERT_CN` to their respective paths. The original private absolute paths have been removed.

## Experiments

Run commands from the repository root. Each sweep uses seeds `111,1111,11111`, two-stage training, and the settings defined in `run1.py`. Missing-rate sweeps cover 0.0 to 0.9 in steps of 0.1; modality-subset sweeps cover `all`, `a`, `v`, `t`, `at`, `av`, and `vt` (`t` = text, `a` = audio, `v` = vision).

```bash
# Main missing-rate and retained-modality experiments
bash scripts/run_experiments.sh mosi missing_rate
bash scripts/run_experiments.sh mosi modality_subset
bash scripts/run_experiments.sh sims missing_rate
bash scripts/run_experiments.sh sims modality_subset
```

The script accepts `PYTHON=...` to choose an interpreter and `DRY_RUN=1` to preview the exact settings without loading data or training. For example:

```bash
DRY_RUN=1 bash scripts/run_experiments.sh mosi missing_rate
```

For one condition instead of a full sweep:

```bash
python run1.py --datasetName mosi --exp_type missing_rate --missing 0.5
python run1.py --datasetName sims --exp_type modality_subset --keep_modality vt
```

### Ablations

The seven variants correspond to Table 9 and Table 10 in the paper. Each command runs the missing-rate sweep with three seeds:

```bash
bash scripts/run_experiments.sh mosi missing_rate no_umg
bash scripts/run_experiments.sh mosi missing_rate no_unc_gen
bash scripts/run_experiments.sh mosi missing_rate no_unc_fusion
bash scripts/run_experiments.sh mosi missing_rate no_obs_state_fusion
bash scripts/run_experiments.sh mosi missing_rate no_unc_obs_fusion
bash scripts/run_experiments.sh mosi missing_rate no_ur_fusion
bash scripts/run_experiments.sh mosi missing_rate stage1_only
```

Replace `mosi` with `sims` for CH-SIMS. To run all seven variants on both datasets, use `bash scripts/run_all_ablations.sh`.

For the temporal-segment sensitivity study, pass `--ur_num_segments` with 4, 6, 8, 10, or 12. Keep results in distinct directories, for example:

```bash
python run1.py --datasetName mosi --exp_type missing_rate --run_sweep --ur_num_segments 4 --model_save_dir experiments/segments/mosi/s4/models --res_save_dir experiments/segments/mosi/s4/results --log_dir experiments/segments/mosi/s4/logs
```

## Outputs

Outputs are written under `experiments/<dataset>/<experiment>/<variant>/` by the shell script. `models/` contains stage checkpoints, `logs/` contains training logs, and `results/` contains `all_runs.csv`, per-stage summaries, and `summary.csv`. These generated files are ignored by Git.

## Scope and verification

This package contains the model, trainer, data loader, metrics, and commands for the paper's main experiments and ablations. It does not bundle licensed datasets, pretrained BERT weights, or already-trained checkpoints. A dry run checks command parsing and the planned configuration; it does not establish that published metrics can be reproduced without the exact processed datasets and a complete GPU training run.
