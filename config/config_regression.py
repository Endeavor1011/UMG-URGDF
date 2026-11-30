import os
from utils.functions import Storage

"""Regression configuration for UMG-URGDF."""


class ConfigRegression():
    """Merge CLI args + dataset params + model defaults into one Storage object."""
    def __init__(self, args):
        HYPER_MODEL_MAP = {
            'umg-urgdf': self.__UMG_URGDF,
        }
        HYPER_DATASET_MAP = self.__datasetCommonParams()

        model_name = str(args.modelName).strip().lower().replace('_', '-')
        dataset_name = str.lower(args.datasetName)

        commonArgs = HYPER_MODEL_MAP[model_name]()['commonParas']
        dataArgs = HYPER_DATASET_MAP[dataset_name]

        if commonArgs['data_missing']:
            dataArgs = dataArgs['aligned_missing'] if (commonArgs['need_data_aligned'] and 'aligned_missing' in dataArgs) else dataArgs['unaligned_missing']
        else:
            dataArgs = dataArgs['aligned'] if (commonArgs['need_data_aligned'] and 'aligned' in dataArgs) else dataArgs['unaligned']

        merged = dict(vars(args), **dataArgs, **commonArgs, **HYPER_MODEL_MAP[model_name]()['datasetParas'][dataset_name])
        merged = self.__apply_variant(merged)
        self.args = Storage(merged)

    def __apply_variant(self, merged):
        """
        Apply variant-specific defaults without changing externally passed values.

        Key flags documented for maintenance:
        - ur_variant: selects base/cri/unc/full behavior family.
        - use_ur_attn: whether to enable reliability-aware attention branch.
        - ur_attn_lambda_align: weight for optional reliability-uncertainty alignment loss.
        - logvar_clip: clipping range for generator log-variance in UNC mode.
        - lambda_gen: global multiplier for weighted generator losses.
        - obs_bias / miss_penalty: bias terms in uncertainty-aware fusion gating.
        """
        variant = str(merged.get('ur_variant', 'unc')).lower()
        merged['ur_variant'] = variant

        if variant == 'cri':
            merged['generatorModule'] = 'linear'
            merged['fusionModule'] = 'cri_seg'
            merged['recloss_type'] = 'combine'
            merged['lambda_decorr_max'] = merged.get('lambda_decorr_max', 0.01)
        elif variant == 'unc':
            merged['generatorModule'] = 'linear_unc'
            merged['fusionModule'] = 'unc_seg'
            merged['recloss_type'] = 'hetero_nll'
            merged['lambda_decorr_max'] = 0.0
        elif variant == 'full':
            merged['generatorModule'] = 'linear_unc'
            merged['fusionModule'] = 'full_seg'
            merged['recloss_type'] = 'hetero_nll'
            merged['lambda_decorr_max'] = merged.get('lambda_decorr_max', 0.005)
        else:
            merged['generatorModule'] = 'linear'
            merged['fusionModule'] = 'c_gate'
            merged['recloss_type'] = 'combine'
            merged['lambda_decorr_max'] = 0.0

        merged.setdefault('lambda_decorr_warmup', 12)
        # Finer default segment granularity improves random-missing-rate stability.
        merged.setdefault('ur_num_segments', 8)
        merged.setdefault('ur_common_dim', merged.get('dst_feature_dim_nheads', (30, 1))[0] * 3)
        merged.setdefault('gate_hidden', 32)
        # UNC generator variance stabilization (used by linear_unc).
        merged.setdefault('logvar_clip', 4.0)
        merged.setdefault('weight_sim_loss', 0.0)
        # Stage loss: total_gen = lambda_gen * (weighted modal rec losses + 0.001 * sm_loss).
        merged.setdefault('lambda_gen', 0.05)
        # Stage2 LR scaling is kept but exposed as a configurable knob.
        merged.setdefault('stage2_lr_scale', 0.5)
        # Train-time dynamic missing refresh (train-only; valid/test stay fixed for reproducibility).
        merged.setdefault('train_dynamic_missing', True)
        merged.setdefault('train_missing_mix_block_prob', 0.3)
        merged.setdefault('train_missing_block_count', 2)
        merged.setdefault('train_missing_block_min_ratio', 0.08)
        merged.setdefault('train_missing_block_max_ratio', 0.25)

        if merged.get('use_ur_attn') is None:
            merged['use_ur_attn'] = False
        if merged.get('ur_attn_stage') is None:
            merged['ur_attn_stage'] = 'stage2'
        if merged.get('ur_attn_bias_lambda') is None:
            merged['ur_attn_bias_lambda'] = 1.0
        if merged.get('ur_attn_eps') is None:
            merged['ur_attn_eps'] = 1e-6
        if merged.get('ur_attn_only_crossmodal') is None:
            merged['ur_attn_only_crossmodal'] = True
        # Default keeps rel_align_loss disabled in the main training objective.
        if merged.get('ur_attn_lambda_align') is None:
            merged['ur_attn_lambda_align'] = 0.0
        if merged.get('ur_attn_beta') is None:
            merged['ur_attn_beta'] = 1.0
        return merged

    def __datasetCommonParams(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        root_dataset_dir = os.path.abspath(
            os.environ.get('UMG_URGDF_DATA_DIR', os.path.join(project_root, 'datasets'))
        )
        return {
            'mosi': {
                'unaligned': {
                    'dataPath': os.path.join(root_dataset_dir, 'MOSI/Processed/unaligned_50.pkl'),
                    'seq_lens': None,
                    'feature_dims': (768, 5, 20),
                    'train_samples': 1284,
                    'num_classes': 3,
                    'language': 'en',
                    'KeyEval': 'Loss',
                    'a_dim': 375,
                    'v_dim': 500,
                    't_dim': 50,
                    'd_out': 64
                },
                'unaligned_missing': {
                    'dataPath': os.path.join(root_dataset_dir, 'MOSI/Processed/unaligned_50.pkl'),
                    'seq_lens': None,
                    'feature_dims': (768, 5, 20),
                    'train_samples': 1284,
                    'num_classes': 3,
                    'language': 'en',
                    'KeyEval': 'Loss',
                    'missing_seed': (111, 1111, 11111),
                    'a_dim': 375,
                    'v_dim': 500,
                    't_dim': 50,
                    'd_out': 64
                }
            },
            'sims': {
                'unaligned': {
                    'dataPath': os.path.join(root_dataset_dir, 'SIMS/Processed/unaligned_39.pkl'),
                    'seq_lens': (39, 400, 55),
                    'feature_dims': (768, 33, 709),
                    'train_samples': 1368,
                    'num_classes': 3,
                    'language': 'cn',
                    'KeyEval': 'Loss',
                    'a_dim': 400,
                    'v_dim': 55,
                    't_dim': 39,
                    'd_out': 64
                },
                'unaligned_missing': {
                    'dataPath': os.path.join(root_dataset_dir, 'SIMS/Processed/unaligned_39.pkl'),
                    'seq_lens': None,
                    'feature_dims': (768, 33, 709),
                    'train_samples': 1368,
                    'num_classes': 3,
                    'language': 'cn',
                    'KeyEval': 'Loss',
                    'missing_seed': (111, 1111, 11111),
                    'a_dim': 400,
                    'v_dim': 55,
                    't_dim': 39,
                    'd_out': 64
                }
            }
        }

    def __UMG_URGDF(self):
        return {
            'commonParas': {
                'data_missing': True,
                'deal_missing': True,
                'need_data_aligned': False,
                'alignmentModule': 'crossmodal_attn',
                'generatorModule': 'linear_unc',
                'fusionModule': 'unc_seg',
                'recloss_type': 'hetero_nll',
                'without_generator': False,
                'early_stop': 6,
                'use_bert': True,
                'use_bert_finetune': True,
                'attn_mask': True,
                'update_epochs': 1,
            },
            'datasetParas': {
                'mosi': {
                    'text_dropout': 0.2,
                    'conv1d_kernel_size_l': 1,
                    'conv1d_kernel_size_a': 5,
                    'conv1d_kernel_size_v': 3,
                    'attn_dropout': 0.2,
                    'attn_dropout_a': 0.1,
                    'attn_dropout_v': 0.0,
                    'relu_dropout': 0.2,
                    'embed_dropout': 0.2,
                    'res_dropout': 0.2,
                    'dst_feature_dim_nheads': (30, 1),
                    'nlevels': 3,
                    'fusion_t_in': 90,
                    'fusion_a_in': 90,
                    'fusion_v_in': 90,
                    'fusion_t_hid': 36,
                    'fusion_a_hid': 20,
                    'fusion_v_hid': 48,
                    'fusion_gru_layers': 3,
                    'fusion_drop': 0.2,
                    'cls_hidden_dim': 128,
                    'cls_dropout': 0.0,
                    'grad_clip': 0.8,
                    'batch_size': 24,
                    'learning_rate_bert': 1e-5,
                    'learning_rate_other': 0.002,
                    'patience': 5,
                    'weight_decay_bert': 1e-4,
                    'weight_decay_other': 1e-3,
                    # Per-modality reconstruction weights for (text, audio, vision) generator loss.
                    'weight_gen_loss': (5, 2, 20),
                    'lambda_decorr_max': 0.001,
                    'lambda_decorr_warmup': 16,
                    'ur_num_segments': 8,
                    'gate_hidden': 32,
                    # Clamp range for predicted log-variance in UNC generator.
                    'logvar_clip': 1.0,
                    # Global multiplier on weighted generator reconstruction objective.
                    'lambda_gen': 0.2,
                    # Uncertainty-aware gate priors in `unc_seg` / `full_seg`.
                    # Higher `obs_bias` favors observed tokens; higher `miss_penalty` penalizes missing ratio.
                    'obs_bias': 1.0,
                    'miss_penalty': 0.0,
                    'ur_attn_bias_lambda': 1.0,
                },
                'sims': {
                    'text_dropout': 0.2,
                    'conv1d_kernel_size_l': 1,
                    'conv1d_kernel_size_a': 5,
                    'conv1d_kernel_size_v': 3,
                    'attn_dropout': 0.2,
                    'attn_dropout_a': 0.1,
                    'attn_dropout_v': 0.0,
                    'relu_dropout': 0.0,
                    'embed_dropout': 0.1,
                    'res_dropout': 0.2,
                    'dst_feature_dim_nheads': (30, 1),
                    'nlevels': 2,
                    'fusion_t_in': 90,
                    'fusion_a_in': 90,
                    'fusion_v_in': 90,
                    'fusion_t_hid': 36,
                    'fusion_a_hid': 20,
                    'fusion_v_hid': 48,
                    'fusion_gru_layers': 3,
                    'fusion_drop': 0.2,
                    'cls_hidden_dim': 128,
                    'cls_dropout': 0.1,
                    'grad_clip': 0.8,
                    'batch_size': 24,
                    'learning_rate_bert': 1e-5,
                    'learning_rate_other': 0.002,
                    'patience': 10,
                    'weight_decay_bert': 1e-4,
                    'weight_decay_other': 1e-3,
                    # Per-modality reconstruction weights for (text, audio, vision) generator loss.
                    'weight_gen_loss': (1, 0.01, 0.0005),
                    'lambda_decorr_max': 0.01,
                    'lambda_decorr_warmup': 8,
                    'ur_num_segments': 8,
                    'gate_hidden': 32,
                    # Clamp range for predicted log-variance in UNC generator.
                    'logvar_clip': 1.0,
                    # Global multiplier on weighted generator reconstruction objective.
                    'lambda_gen': 0.01,
                    # Uncertainty-aware gate priors in `unc_seg` / `full_seg`.
                    'obs_bias': 0.3,
                    'miss_penalty': 0.2,
                    'ur_attn_bias_lambda': 1.0,
                },
            },
        }

    def get_config(self):
        return self.args
