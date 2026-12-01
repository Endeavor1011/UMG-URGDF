# UMG-URGDF

Code for **Uncertainty-Aware Modality Generation and Dynamic Fusion for Multimodal Sentiment Analysis with Missing Modalities**.

## 1. Environment

- Python: 3.11
- CUDA: Install a PyTorch build compatible with your NVIDIA GPU and CUDA driver.

Install PyTorch, then install the other dependencies:

```bash
python -m pip install -r requirements.txt
```

Core dependencies are listed in `requirements.txt`: Transformers, NumPy, pandas, scikit-learn, matplotlib, tqdm, and pynvml.

## 2. Datasets

This project uses two datasets:

1. **CMU-MOSI** — [download page](https://multicomp.cs.cmu.edu/resources/cmu-mosi-dataset/)
2. **CH-SIMS** — [MMSA dataset repository](https://github.com/thuiar/MMSA)

Place the preprocessed files in the following directories:

```text
datasets/
├── MOSI/Processed/unaligned_50.pkl
└── SIMS/Processed/unaligned_39.pkl
```

## 3. Data paths

The default data root is `datasets/`. To use another location, set `UMG_URGDF_DATA_DIR` to the directory containing `MOSI/` and `SIMS/`. The paths are defined in `config/config_regression.py`.

## 4. BERT

CMU-MOSI uses `bert-base-uncased`; CH-SIMS uses `bert-base-chinese`. For local BERT weights, set `UMG_URGDF_BERT_EN` and `UMG_URGDF_BERT_CN` to their model directories.

## 5. Main experiments

Run the following commands from the repository root:

```bash
# Missing-rate experiments
python run1.py --datasetName mosi --exp_type missing_rate --run_sweep
python run1.py --datasetName sims --exp_type missing_rate --run_sweep

# Retained-modality experiments
python run1.py --datasetName mosi --exp_type modality_subset --run_sweep
python run1.py --datasetName sims --exp_type modality_subset --run_sweep
```

The missing-rate sweep covers 0.0 to 0.9 in steps of 0.1. The retained-modality sweep covers `all`, `a`, `v`, `t`, `at`, `av`, and `vt`.

## 6. Random seeds

The default experiments use three seeds: **111, 1111, 11111**. Set `--seed_list` to change them.

## 7. Output metrics

- **CMU-MOSI:** Acc-2, Acc-5, Acc-7, F1, MAE, Pearson correlation.
- **CH-SIMS:** Acc-2, Acc-3, Acc-5, F1, MAE, Pearson correlation.

Checkpoints, logs, and CSV result summaries are saved under `experiments/`.