import os
import gc
import copy
import time
import random
import logging
import argparse
import sys

import torch
try:
    import pynvml
except ImportError:
    pynvml = None
import numpy as np
import pandas as pd

from config.config_regression import ConfigRegression

"""Entry script for UMG-URGDF experiments."""

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

MODALITY_ORDER = ('t', 'a', 'v')
# Ablation-only branch; default full model is unchanged.
ABLATION_VARIANTS = (
    'full',
    'no_unc_fusion',
    'no_obs_state_fusion',
    'no_unc_obs_fusion',
    'no_unc_gen',
    'no_umg',
    'no_ur_fusion',
    'stage1_only',
)
MISSING_RATE_SWEEP_VALUES = tuple(round(i * 0.1, 1) for i in range(10))
MODALITY_SUBSET_SWEEP_VALUES = ('all', 'a', 'v', 't', 'at', 'av', 'vt')

EXPERIMENT_PROFILES = {
    ('mosi', 'missing_rate'): {
        'name': 'mosi_missing_rate',
        'sweep_param': 'missing',
        'sweep_values': MISSING_RATE_SWEEP_VALUES,
        'defaults': {
            'modelName': 'UMG-URGDF',
            'ur_variant': 'unc',
            'stage_mode': 'two_stage',
            'stage2_lr_scale': 0.5,
            'seed_list': '111,1111,11111',
            'model_save_dir': './experiments/mosi_final_missing_rate/models',
            'res_save_dir': './experiments/mosi_final_missing_rate/results',
            'log_dir': './experiments/mosi_final_missing_rate/logs',
        },
    },
    ('mosi', 'modality_subset'): {
        'name': 'mosi_modality_subset',
        'sweep_param': 'keep_modality',
        'sweep_values': MODALITY_SUBSET_SWEEP_VALUES,
        'defaults': {
            'modelName': 'UMG-URGDF',
            'ur_variant': 'unc',
            'stage_mode': 'two_stage',
            'stage2_lr_scale': 0.5,
            'seed_list': '111,1111,11111',
            'model_save_dir': './experiments/mosi_final_modality_subset/models',
            'res_save_dir': './experiments/mosi_final_modality_subset/results',
            'log_dir': './experiments/mosi_final_modality_subset/logs',
        },
    },
    ('sims', 'missing_rate'): {
        'name': 'sims_missing_rate',
        'sweep_param': 'missing',
        'sweep_values': MISSING_RATE_SWEEP_VALUES,
        'defaults': {
            'modelName': 'UMG-URGDF',
            'ur_variant': 'unc',
            'stage_mode': 'two_stage',
            'sims_stage2_lr_scale': 0.45,
            'sims_obs_bias': 0.45,
            'sims_miss_penalty': 0.10,
            'sims_ur_gate_temperature': 1.25,
            'train_dynamic_missing': 1,
            'train_missing_mix_block_prob': 0.3,
            'train_missing_block_count': 2,
            'train_missing_block_min_ratio': 0.08,
            'train_missing_block_max_ratio': 0.25,
            'train_high_missing_focus': 1,
            'train_high_missing_start': 0.6,
            'train_high_missing_mix_prob': 0.4,
            'train_high_missing_delta_low': 0.02,
            'train_high_missing_delta_high': 0.04,
            'train_high_missing_focus_after_epoch': 6,
            'seed_list': '111,1111,11111',
            'model_save_dir': './experiments/sims_final_missing_rate/models',
            'res_save_dir': './experiments/sims_final_missing_rate/results',
            'log_dir': './experiments/sims_final_missing_rate/logs',
        },
    },
    ('sims', 'modality_subset'): {
        'name': 'sims_modality_subset',
        'sweep_param': 'keep_modality',
        'sweep_values': MODALITY_SUBSET_SWEEP_VALUES,
        'defaults': {
            'modelName': 'UMG-URGDF',
            'ur_variant': 'unc',
            'stage_mode': 'two_stage',
            'stage2_lr_scale': 0.5,
            'seed_list': '111,1111,11111',
            'model_save_dir': './experiments/sims_final_modality_subset/models',
            'res_save_dir': './experiments/sims_final_modality_subset/results',
            'log_dir': './experiments/sims_final_modality_subset/logs',
        },
    },
}

DETAIL_ID_COLUMNS = [
    'dataset', 'exp_type', 'missing', 'keep_modality', 'seed', 'stage',
    'stage_mode', 'train_mode', 'modelName', 'ur_variant',
    'ablation_variant', 'use_ur_attn', 'Model',
]
SUMMARY_ID_COLUMNS = [
    'dataset', 'exp_type', 'missing', 'keep_modality', 'stage',
    'num_seeds', 'train_mode', 'modelName', 'ur_variant', 'ablation_variant',
    'use_ur_attn', 'Model',
]
RESULT_DEDUPE_COLUMNS = [
    'dataset', 'exp_type', 'missing', 'keep_modality', 'seed', 'stage',
    'train_mode', 'modelName', 'ur_variant', 'ablation_variant', 'use_ur_attn',
]
SUMMARY_GROUP_COLUMNS = [
    'dataset', 'exp_type', 'missing', 'keep_modality', 'stage',
    'train_mode', 'modelName', 'ur_variant', 'ablation_variant', 'use_ur_attn',
]
FINAL_SUMMARY_GROUP_COLUMNS = [
    col for col in SUMMARY_GROUP_COLUMNS if col != 'stage'
]


def collect_explicit_cli_args(parser, argv):
    option_to_dest = {}
    for action in parser._actions:
        for option in action.option_strings:
            option_to_dest[option] = action.dest

    explicit = set()
    for token in argv:
        if token == '--':
            break
        if not token.startswith('--'):
            continue
        option = token.split('=', 1)[0]
        dest = option_to_dest.get(option)
        if dest is not None:
            explicit.add(dest)
    return explicit


def profile_key(args):
    dataset = str(getattr(args, 'datasetName', '')).strip().lower()
    exp_type = str(getattr(args, 'exp_type', 'missing_rate')).strip()
    return dataset, exp_type


def get_experiment_profile(args):
    key = profile_key(args)
    if key not in EXPERIMENT_PROFILES:
        supported = ', '.join(f'{d}/{e}' for d, e in sorted(EXPERIMENT_PROFILES))
        raise ValueError(
            f'Unsupported datasetName/exp_type combination: {key[0]}/{key[1]}. '
            f'Supported combinations: {supported}'
        )
    return EXPERIMENT_PROFILES[key]


def apply_experiment_profile(args):
    dataset, exp_type = profile_key(args)
    args.datasetName = dataset
    args.exp_type = exp_type
    profile = get_experiment_profile(args)
    explicit = set(getattr(args, '_explicit_cli_args', set()))

    if (
        dataset == 'sims'
        and exp_type == 'missing_rate'
        and 'stage2_lr_scale' in explicit
        and 'sims_stage2_lr_scale' in explicit
    ):
        raise ValueError(
            'Do not pass both --stage2_lr_scale and --sims_stage2_lr_scale '
            'for SIMS missing-rate experiments.'
        )

    for key, value in profile['defaults'].items():
        if key in explicit:
            continue
        # A user-specified general Stage 2 LR scale should override the SIMS profile.
        if key == 'sims_stage2_lr_scale' and 'stage2_lr_scale' in explicit:
            continue
        setattr(args, key, copy.deepcopy(value))

    args.profile_name = profile['name']
    return args


def parse_seed_list(seed_list):
    seeds = [int(x.strip()) for x in str(seed_list).split(',') if x.strip()]
    if len(seeds) == 0:
        raise ValueError('--seed_list must contain at least one integer seed.')
    return seeds


def validate_base_args(args):
    explicit = set(getattr(args, '_explicit_cli_args', set()))

    if args.exp_type == 'missing_rate':
        missing = float(getattr(args, 'missing', 0.0))
        if missing < 0.0 or missing > 1.0:
            raise ValueError(f'--missing must be in [0.0, 1.0], got {missing}')
        if getattr(args, 'run_sweep', False) and 'missing' in explicit:
            raise ValueError(
                '--run_sweep traverses all missing rates. Remove --run_sweep '
                'for a single --missing run.'
            )
    elif args.exp_type == 'modality_subset':
        args.keep_modality = canonicalize_keep_modality(getattr(args, 'keep_modality', 'all'))
        if getattr(args, 'run_sweep', False) and 'keep_modality' in explicit:
            raise ValueError(
                '--run_sweep traverses all keep_modality values. Remove '
                '--run_sweep for a single --keep_modality run.'
            )
    else:
        raise ValueError(f'Unsupported exp_type: {args.exp_type}')


def prepare_base_args(args):
    args = apply_experiment_profile(args)
    validate_base_args(args)
    args.seeds = parse_seed_list(args.seed_list)
    args = setup_experiment_fields(args)
    # Ablation-only branch; default full model is unchanged.
    args = apply_ablation_variant(args)
    return args


def get_requested_stages(args):
    if args.stage_mode == 'two_stage':
        return ['stage1', 'stage2']
    if args.stage_mode in {'stage1', 'stage2'}:
        return [args.stage_mode]
    raise ValueError(f'Unsupported stage_mode: {args.stage_mode}')


def build_run_base_args(base_args):
    if not getattr(base_args, 'run_sweep', False):
        args = copy.deepcopy(base_args)
        return [setup_experiment_fields(args)]

    profile = get_experiment_profile(base_args)
    sweep_param = profile['sweep_param']
    run_args = []
    for value in profile['sweep_values']:
        args = copy.deepcopy(base_args)
        setattr(args, sweep_param, value)
        args = setup_experiment_fields(args)
        run_args.append(args)
    return run_args


def format_missing_value(value):
    value = float(value)
    if abs(value - round(value, 1)) < 1e-9:
        return f'{value:.1f}'
    return f'{value:g}'


def condition_value(args):
    if getattr(args, 'exp_type', 'missing_rate') == 'missing_rate':
        return format_missing_value(getattr(args, 'missing', 0.0))
    return canonicalize_keep_modality(getattr(args, 'keep_modality', 'all'))


def model_registry_key(model_name):
    """Normalize the public model name for the model and trainer registries."""
    key = str(model_name).strip().lower().replace('_', '-')
    if key == 'umg-urgdf':
        return 'umg-urgdf'
    raise ValueError(f'Unsupported modelName: {model_name}. Use UMG-URGDF.')


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def canonicalize_keep_modality(spec):
    """
    用户侧实验标签：
      单模态：a / v / t
      双模态：at / av / vt
      全模态：all / tav
    内部缺失率顺序固定是 (t, a, v)
    """
    if spec is None:
        return 'all'

    raw = str(spec).strip().lower().replace('_', '').replace('-', '')
    alias_map = {
        'onlya': 'a',
        'onlyv': 'v',
        'onlyt': 't',
        'onlyat': 'at',
        'onlyta': 'at',
        'onlyav': 'av',
        'onlyva': 'av',
        'onlyvt': 'vt',
        'onlytv': 'vt',
        'tav': 'all',
        'atv': 'all',
        'avt': 'all',
        'vat': 'all',
        'vta': 'all',
        'tva': 'all',
    }
    raw = alias_map.get(raw, raw)

    valid = {'a', 'v', 't', 'at', 'av', 'vt', 'all'}
    if raw in valid:
        return raw

    chars = set(raw)
    if not chars or not chars.issubset({'a', 'v', 't'}):
        raise ValueError(f'Unsupported keep_modality: {spec}')

    if chars == {'a'}:
        return 'a'
    if chars == {'v'}:
        return 'v'
    if chars == {'t'}:
        return 't'
    if chars == {'a', 't'}:
        return 'at'
    if chars == {'a', 'v'}:
        return 'av'
    if chars == {'v', 't'}:
        return 'vt'
    if chars == {'a', 'v', 't'}:
        return 'all'

    raise ValueError(f'Unsupported keep_modality: {spec}')


def build_missing_rate(args):
    """
    exp_type = missing_rate:
        原实验，三模态统一缺失率 (r, r, r)

    exp_type = modality_subset:
        固定保留子集，其余模态彻底缺失。
        例如 only a  => keep a, drop t/v => (1.0, 0.0, 1.0)
        注意内部顺序始终是 (t, a, v)
    """
    exp_type = getattr(args, 'exp_type', 'missing_rate')

    if exp_type == 'missing_rate':
        r = float(getattr(args, 'missing', 0.0))
        return (r, r, r)

    if exp_type == 'modality_subset':
        keep = canonicalize_keep_modality(getattr(args, 'keep_modality', 'all'))
        keep_set = {
            'a': {'a'},
            'v': {'v'},
            't': {'t'},
            'at': {'a', 't'},
            'av': {'a', 'v'},
            'vt': {'v', 't'},
            'all': {'a', 'v', 't'},
        }[keep]
        return tuple(0.0 if m in keep_set else 1.0 for m in MODALITY_ORDER)

    raise ValueError(f'Unsupported exp_type: {exp_type}')


def get_experiment_tag(args):
    exp_type = getattr(args, 'exp_type', 'missing_rate')
    if exp_type == 'missing_rate':
        return 'rate-all'
    if exp_type == 'modality_subset':
        keep = canonicalize_keep_modality(getattr(args, 'keep_modality', 'all'))
        return f'keep-{keep}'
    raise ValueError(f'Unsupported exp_type: {exp_type}')


def get_run_tag(args):
    exp_tag = get_experiment_tag(args)
    if getattr(args, 'exp_type', 'missing_rate') == 'missing_rate':
        return f'{exp_tag}-missing{getattr(args, "missing", 0.0)}'
    return exp_tag


def setup_experiment_fields(args):
    args.keep_modality = canonicalize_keep_modality(getattr(args, 'keep_modality', 'all'))
    args.experiment_tag = get_experiment_tag(args)
    args.missing_rate = build_missing_rate(args)
    return args


def apply_ablation_variant(args):
    """Normalize module-ablation switches while keeping default behavior unchanged."""
    variant = str(getattr(args, 'ablation_variant', 'full')).strip()
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f'Unsupported ablation_variant: {variant}')

    args.ablation_variant = variant
    args.disable_unc_in_fusion = False
    args.disable_obs_state_in_fusion = False
    args.disable_unc_generation = False
    args.without_generator = False

    if variant == 'stage1_only':
        args.stage_mode = 'stage1'

    elif variant == 'no_unc_fusion':
        # Keep heteroscedastic auxiliary reconstruction, but prevent
        # reconstruction uncertainty from entering the fusion gate.
        args.disable_unc_in_fusion = True

    elif variant == 'no_obs_state_fusion':
        # Retain uncertainty and other gating cues, but remove
        # observation-state inputs and their explicit score correction.
        args.disable_obs_state_in_fusion = True

    elif variant == 'no_unc_obs_fusion':
        # Remove both reconstruction-uncertainty and observation-state
        # cues while retaining the remaining gating inputs.
        args.disable_unc_in_fusion = True
        args.disable_obs_state_in_fusion = True

    elif variant == 'no_unc_gen':
        # Retain fixed-variance mean reconstruction, but remove learned
        # reconstruction uncertainty and its fusion inputs.
        args.disable_unc_generation = True
        args.disable_unc_in_fusion = True

    elif variant == 'no_umg':
        # Remove the complete auxiliary modality-generation branch.
        # URGDF is retained and continues to use all non-UMG cues.
        args.without_generator = True
        args.disable_unc_generation = True
        args.disable_unc_in_fusion = True

    return args

def apply_sims_missingrate_tuning(args, base_args):
    """Apply explicit low-risk tuning knobs only to SIMS missing-rate runs."""
    if str(getattr(args, 'datasetName', '')).lower() != 'sims':
        return args
    if str(getattr(args, 'exp_type', 'missing_rate')) != 'missing_rate':
        return args

    # SIMS-only tuning, does not affect MOSI.
    float_overrides = {
        'sims_obs_bias': 'obs_bias',
        'sims_miss_penalty': 'miss_penalty',
        'sims_stage2_lr_scale': 'stage2_lr_scale',
        'sims_fusion_drop': 'fusion_drop',
        'sims_cls_dropout': 'cls_dropout',
        'sims_text_dropout': 'text_dropout',
        'sims_lambda_gen': 'lambda_gen',
        'sims_ur_attn_bias_lambda': 'ur_attn_bias_lambda',
        'sims_ur_attn_beta': 'ur_attn_beta',
        'sims_ur_gate_temperature': 'ur_gate_temperature',
    }
    for cli_name, attr_name in float_overrides.items():
        value = getattr(base_args, cli_name, None)
        if value is not None:
            setattr(args, attr_name, float(value))
    return args


def exp_suffix(args):
    tags = []
    if getattr(args, 'use_ur_attn', False):
        bias = float(getattr(args, "ur_attn_bias_lambda", 1.0))
        align = float(getattr(args, 'ur_attn_lambda_align', 0.0))
        if align > 0:
            tags.append(f'urattnv2-b{bias:g}-la{align:g}')
        else:
            tags.append(f'urattnv1-b{bias:g}')
    return ('-' + '-'.join(tags)) if len(tags) > 0 else ''


def set_log(args):
    variant = getattr(args, 'ur_variant', 'unc')
    stage_tag = getattr(args, 'stage_tag', 'stage1')
    run_tag = get_run_tag(args)
    seed = getattr(args, 'seed', None)
    seed_tag = f"seed{seed}" if seed is not None else "seedinit"

    log_dir = getattr(args, 'log_dir', 'logs')
    os.makedirs(log_dir, exist_ok=True)

    log_file_path = os.path.join(
        log_dir,
        f'{args.modelName}-{args.datasetName}-{variant}-{stage_tag}-{run_tag}-{seed_tag}{exp_suffix(args)}.log'
    )

    logger = logging.getLogger(f'{args.modelName}-{args.datasetName}-{variant}-{stage_tag}-{run_tag}-{seed_tag}{exp_suffix(args)}')
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    for ph in list(logger.handlers):
        logger.removeHandler(ph)

    formatter_file = logging.Formatter(
        '%(asctime)s:%(levelname)s:%(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    fh = logging.FileHandler(log_file_path, mode='w')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter_file)
    logger.addHandler(fh)
    return logger


def pick_gpu_if_needed(args, logger):
    if len(args.gpu_ids) == 0 and torch.cuda.is_available():
        if pynvml is None:
            logger.warning('pynvml is not installed; fallback to visible cuda:0.')
            args.gpu_ids = [0]
            return
        pynvml.nvmlInit()
        visible_cnt = torch.cuda.device_count()
        dst_gpu_id, min_mem_used = 0, 1e18
        for g_id in range(visible_cnt):
            handle = pynvml.nvmlDeviceGetHandleByIndex(g_id)
            meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
            if meminfo.used < min_mem_used:
                min_mem_used = meminfo.used
                dst_gpu_id = g_id
        logger.info(f'Find gpu: {dst_gpu_id}, use memory: {min_mem_used}!')
        args.gpu_ids = [dst_gpu_id]


def make_stage_save_path(args):
    return os.path.join(
        args.model_save_dir,
        f'{args.modelName}-{args.datasetName}-{args.ur_variant}-{args.stage_tag}-{args.train_mode}-{get_run_tag(args)}-seed{args.seed}{exp_suffix(args)}.pth'
    )


def configure_args(base_args, seed, stage_tag, create_dirs=True):
    """
    Build per-seed, per-stage runtime args while preserving existing behavior.

    Notes:
    - Do not change stage1/stage2 protocol.
    - Do not change external CLI/paths/naming semantics.
    - Keep variant routing exactly compatible with previous runs.
    """
    args = copy.deepcopy(base_args)
    args.stage_tag = stage_tag
    args = setup_experiment_fields(args)

    config = ConfigRegression(args)
    args = config.get_config()

    args.seed = seed
    args.stage_tag = stage_tag
    args.ur_variant = getattr(base_args, 'ur_variant', 'unc')
    args.stage_mode = getattr(base_args, 'stage_mode', 'two_stage')
    # Ablation-only branch; default full model is unchanged.
    args.ablation_variant = getattr(base_args, 'ablation_variant', 'full')
    args = apply_ablation_variant(args)
    args.log_dir = getattr(base_args, 'log_dir', 'logs')
    args.num_workers = getattr(base_args, 'num_workers', 0)
    args.gpu_ids = list(getattr(base_args, 'gpu_ids', []))
    args.missing = float(getattr(base_args, 'missing', 0.0))
    args.exp_type = getattr(base_args, 'exp_type', 'missing_rate')
    args.keep_modality = getattr(base_args, 'keep_modality', 'all')
    args = setup_experiment_fields(args)

    if hasattr(base_args, 'lambda_decorr_max') and base_args.lambda_decorr_max is not None:
        args.lambda_decorr_max = float(base_args.lambda_decorr_max)
    if hasattr(base_args, 'lambda_decorr_warmup') and base_args.lambda_decorr_warmup is not None:
        args.lambda_decorr_warmup = int(base_args.lambda_decorr_warmup)
    if hasattr(base_args, 'ur_num_segments') and base_args.ur_num_segments is not None:
        args.ur_num_segments = int(base_args.ur_num_segments)
    if hasattr(base_args, 'stage2_lr_scale') and base_args.stage2_lr_scale is not None:
        args.stage2_lr_scale = float(base_args.stage2_lr_scale)
    if hasattr(base_args, 'train_dynamic_missing') and base_args.train_dynamic_missing is not None:
        args.train_dynamic_missing = bool(int(base_args.train_dynamic_missing))
    if hasattr(base_args, 'train_missing_mix_block_prob') and base_args.train_missing_mix_block_prob is not None:
        args.train_missing_mix_block_prob = float(base_args.train_missing_mix_block_prob)
    if hasattr(base_args, 'train_missing_block_count') and base_args.train_missing_block_count is not None:
        args.train_missing_block_count = int(base_args.train_missing_block_count)
    if hasattr(base_args, 'train_missing_block_min_ratio') and base_args.train_missing_block_min_ratio is not None:
        args.train_missing_block_min_ratio = float(base_args.train_missing_block_min_ratio)
    if hasattr(base_args, 'train_missing_block_max_ratio') and base_args.train_missing_block_max_ratio is not None:
        args.train_missing_block_max_ratio = float(base_args.train_missing_block_max_ratio)

    # SIMS-only high-missing focused train distribution controls.
    if hasattr(base_args, 'train_high_missing_focus') and base_args.train_high_missing_focus is not None:
        args.train_high_missing_focus = bool(int(base_args.train_high_missing_focus))
    if hasattr(base_args, 'train_high_missing_start') and base_args.train_high_missing_start is not None:
        args.train_high_missing_start = float(base_args.train_high_missing_start)
    if hasattr(base_args, 'train_high_missing_mix_prob') and base_args.train_high_missing_mix_prob is not None:
        args.train_high_missing_mix_prob = float(base_args.train_high_missing_mix_prob)
    if hasattr(base_args, 'train_high_missing_delta_low') and base_args.train_high_missing_delta_low is not None:
        args.train_high_missing_delta_low = float(base_args.train_high_missing_delta_low)
    if hasattr(base_args, 'train_high_missing_delta_high') and base_args.train_high_missing_delta_high is not None:
        args.train_high_missing_delta_high = float(base_args.train_high_missing_delta_high)
    if hasattr(base_args, 'train_high_missing_focus_after_epoch') and base_args.train_high_missing_focus_after_epoch is not None:
        args.train_high_missing_focus_after_epoch = int(base_args.train_high_missing_focus_after_epoch)

    if hasattr(base_args, 'ur_attn_stage') and base_args.ur_attn_stage is not None:
        args.ur_attn_stage = str(base_args.ur_attn_stage)
    if hasattr(base_args, 'ur_attn_bias_lambda') and base_args.ur_attn_bias_lambda is not None:
        args.ur_attn_bias_lambda = float(base_args.ur_attn_bias_lambda)
    if hasattr(base_args, 'ur_attn_eps') and base_args.ur_attn_eps is not None:
        args.ur_attn_eps = float(base_args.ur_attn_eps)
    if hasattr(base_args, 'ur_attn_only_crossmodal') and base_args.ur_attn_only_crossmodal is not None:
        args.ur_attn_only_crossmodal = bool(int(base_args.ur_attn_only_crossmodal))
    if hasattr(base_args, 'ur_attn_lambda_align') and base_args.ur_attn_lambda_align is not None:
        args.ur_attn_lambda_align = float(base_args.ur_attn_lambda_align)
    if hasattr(base_args, 'ur_attn_beta') and base_args.ur_attn_beta is not None:
        args.ur_attn_beta = float(base_args.ur_attn_beta)

    args = apply_sims_missingrate_tuning(args, base_args)

    is_sims_subset = (
        str(getattr(args, 'datasetName', '')).lower() == 'sims'
        and str(getattr(args, 'exp_type', '')) == 'modality_subset'
    )

    if is_sims_subset:
        # SIMS modality-subset-only tuning, does not affect MOSI or SIMS missing-rate.
        if getattr(base_args, 'sims_subset_stage2_lr_scale', None) is not None:
            args.stage2_lr_scale = float(base_args.sims_subset_stage2_lr_scale)

        if getattr(base_args, 'sims_subset_obs_bias', None) is not None:
            args.obs_bias = float(base_args.sims_subset_obs_bias)

        if getattr(base_args, 'sims_subset_miss_penalty', None) is not None:
            args.miss_penalty = float(base_args.sims_subset_miss_penalty)

        if getattr(base_args, 'sims_subset_ur_gate_temperature', None) is not None:
            args.ur_gate_temperature = float(base_args.sims_subset_ur_gate_temperature)

        if getattr(base_args, 'sims_subset_key_eval', None) is not None:
            args.sims_subset_key_eval = base_args.sims_subset_key_eval

        if (
            stage_tag == 'stage2'
            and getattr(base_args, 'sims_subset_lambda_gen_scale', None) is not None
        ):
            args.lambda_gen = (
                float(getattr(args, 'lambda_gen', 1.0))
                * float(base_args.sims_subset_lambda_gen_scale)
            )

    variant = args.ur_variant.lower()
    decorr_default = float(getattr(args, 'lambda_decorr_max', getattr(args, 'lambda_decorr', 0.01)))

    if variant == 'base':
        args.generatorModule = 'linear'
        args.recloss_type = 'combine'
        args.fusionModule = 'c_gate'
        args.lambda_decorr = 0.0

    elif variant == 'cri':
        args.generatorModule = 'linear'
        args.recloss_type = 'combine'
        args.fusionModule = 'c_gate' if stage_tag == 'stage1' else 'cri_seg'
        args.lambda_decorr = 0.0 if stage_tag == 'stage1' else decorr_default

    elif variant == 'unc':
        args.generatorModule = 'linear_unc'
        args.recloss_type = 'hetero_nll'
        args.fusionModule = 'c_gate' if stage_tag == 'stage1' else 'unc_seg'
        args.lambda_decorr = 0.0

    elif variant == 'full':
        args.generatorModule = 'linear_unc'
        args.recloss_type = 'hetero_nll'
        args.fusionModule = 'c_gate' if stage_tag == 'stage1' else 'full_seg'
        args.lambda_decorr = 0.0 if stage_tag == 'stage1' else decorr_default

    else:
        raise ValueError(f'Unsupported ur_variant: {args.ur_variant}')

    if args.ablation_variant == 'no_ur_fusion' and stage_tag == 'stage2':
        # Ablation-only branch; default full model is unchanged.
        args.fusionModule = 'c_gate'
        args.lambda_decorr = 0.0

    requested_ur_attn = bool(int(getattr(base_args, 'use_ur_attn', getattr(args, 'use_ur_attn', False))))
    args.use_ur_attn = requested_ur_attn and (variant == 'unc') and (stage_tag == getattr(args, 'ur_attn_stage', 'stage2'))
    args.ur_attn_only_crossmodal = bool(getattr(args, 'ur_attn_only_crossmodal', True))

    if stage_tag == 'stage2':
        stage2_lr_scale = float(getattr(args, 'stage2_lr_scale', 0.5))
        if hasattr(args, 'learning_rate_bert'):
            args.learning_rate_bert = float(args.learning_rate_bert) * stage2_lr_scale
        if hasattr(args, 'learning_rate_other'):
            args.learning_rate_other = float(args.learning_rate_other) * stage2_lr_scale

    stage_model_dir = os.path.join(base_args.model_save_dir, stage_tag)
    result_dir = base_args.res_save_dir
    stage_log_dir = os.path.join(base_args.log_dir, stage_tag)

    if create_dirs:
        os.makedirs(stage_model_dir, exist_ok=True)
        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(stage_log_dir, exist_ok=True)

    args.model_save_dir = stage_model_dir
    args.res_save_dir = result_dir
    args.log_dir = stage_log_dir
    args.model_save_path = make_stage_save_path(args)
    return args


def maybe_load_checkpoint(model, ckpt_path, device, logger, strict=True):
    if ckpt_path is None:
        return
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
        ckpt = ckpt['state_dict']

    model_sd = model.state_dict()
    loadable_sd = {}
    skipped = []

    for k, v in ckpt.items():
        if k.startswith('Model.fusion_subnet'):
            skipped.append((k, 'skip_stage_specific_fusion_head'))
            continue

        if k not in model_sd:
            skipped.append((k, 'missing_in_current_model'))
            continue

        if model_sd[k].shape != v.shape:
            skipped.append((k, f'shape_mismatch ckpt={tuple(v.shape)} cur={tuple(model_sd[k].shape)}'))
            continue

        loadable_sd[k] = v

    incompatible = model.load_state_dict(loadable_sd, strict=False)

    logger.info(f'Load ckpt from: {ckpt_path}')
    logger.info(f'Loaded params: {len(loadable_sd)}')
    logger.info(f'Skipped params: {len(skipped)}')

    if len(skipped) > 0:
        for item in skipped[:30]:
            logger.info(f'SKIP {item[0]}: {item[1]}')
        if len(skipped) > 30:
            logger.info(f'... {len(skipped) - 30} more skipped params')

    logger.info(f'missing_keys={incompatible.missing_keys}')
    logger.info(f'unexpected_keys={incompatible.unexpected_keys}')


def run_single_stage(args, logger, init_ckpt=None):
    from data.load_data import MMDataLoader
    from models.AMIO import AMIO
    from trains.ATIO import ATIO

    os.makedirs(args.model_save_dir, exist_ok=True)

    pick_gpu_if_needed(args, logger)
    using_cuda = len(args.gpu_ids) > 0 and torch.cuda.is_available()
    device = torch.device('cuda:%d' % int(args.gpu_ids[0]) if using_cuda else 'cpu')
    args.device = device

    dataloader = MMDataLoader(args)

    model_init_args = copy.deepcopy(args)
    model_init_args.modelName = model_registry_key(args.modelName)
    model = AMIO(model_init_args).to(device)

    if init_ckpt is not None:
        maybe_load_checkpoint(model, init_ckpt, device, logger, strict=False)

    def count_parameters(model_):
        return sum(p.numel() for p in model_.parameters() if p.requires_grad)

    logger.info(f'Stage={args.stage_tag}, variant={args.ur_variant}')
    # Ablation-only branch; default full model is unchanged.
    logger.info(
        f'exp_type={args.exp_type}, keep_modality={args.keep_modality}, '
        f'missing={args.missing}, missing_rate={args.missing_rate}, '
        f'ablation_variant={getattr(args, "ablation_variant", "full")}, '
        f'disable_unc_in_fusion={getattr(args, "disable_unc_in_fusion", False)}, '
        f'disable_unc_generation={getattr(args, "disable_unc_generation", False)}, '
        f'without_generator={getattr(args, "without_generator", False)}, '
        f'fusionModule={args.fusionModule}, generatorModule={args.generatorModule}, '
        f'recloss_type={args.recloss_type}, lambda_decorr={getattr(args, "lambda_decorr", None)}, '
        f'lambda_gen={getattr(args, "lambda_gen", None)}, '
        f'stage2_lr_scale={getattr(args, "stage2_lr_scale", None)}, '
        f'train_dynamic_missing={getattr(args, "train_dynamic_missing", None)}, '
        f'train_missing_mix_block_prob={getattr(args, "train_missing_mix_block_prob", None)}, '
        f'train_missing_block_count={getattr(args, "train_missing_block_count", None)}, '
        f'train_missing_block_min_ratio={getattr(args, "train_missing_block_min_ratio", None)}, '
        f'train_missing_block_max_ratio={getattr(args, "train_missing_block_max_ratio", None)}, '
        f'train_high_missing_focus={getattr(args, "train_high_missing_focus", None)}, '
        f'train_high_missing_start={getattr(args, "train_high_missing_start", None)}, '
        f'train_high_missing_mix_prob={getattr(args, "train_high_missing_mix_prob", None)}, '
        f'train_high_missing_delta_low={getattr(args, "train_high_missing_delta_low", None)}, '
        f'train_high_missing_delta_high={getattr(args, "train_high_missing_delta_high", None)}, '
        f'train_high_missing_focus_after_epoch={getattr(args, "train_high_missing_focus_after_epoch", None)}, '
        f'use_ur_attn={getattr(args, "use_ur_attn", False)}, '
        f'ur_attn_bias_lambda={getattr(args, "ur_attn_bias_lambda", None)}, '
        f'ur_attn_lambda_align={getattr(args, "ur_attn_lambda_align", None)}, '
        f'ur_attn_beta={getattr(args, "ur_attn_beta", None)}, '
        f'obs_bias={getattr(args, "obs_bias", None)}, '
        f'miss_penalty={getattr(args, "miss_penalty", None)}, '
        f'ur_gate_temperature={getattr(args, "ur_gate_temperature", None)}, '
        f'fusion_drop={getattr(args, "fusion_drop", None)}, '
        f'cls_dropout={getattr(args, "cls_dropout", None)}, '
        f'text_dropout={getattr(args, "text_dropout", None)}, '
        f'lr_bert={getattr(args, "learning_rate_bert", None)}, '
        f'lr_other={getattr(args, "learning_rate_other", None)}'
    )
    logger.info(f'The model has {count_parameters(model)} trainable parameters')
    logger.info(f'Model save path: {args.model_save_path}')

    trainer_key = model_registry_key(args.modelName)
    train_map = ATIO().TRAIN_MAP
    if trainer_key not in train_map:
        raise ValueError(f'Unsupported modelName: {args.modelName}')
    atio = train_map[trainer_key](args)
    atio.do_train(model, dataloader)

    assert os.path.exists(args.model_save_path), f"Model not saved: {args.model_save_path}"
    model.load_state_dict(torch.load(args.model_save_path, map_location=device), strict=False)
    model.to(device)

    results = atio.do_test(model, dataloader['test'], mode="TEST")

    del model
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(2)
    return results, args.model_save_path


def atomic_write_csv(df, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tmp_path = f'{save_path}.tmp.{os.getpid()}'
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, save_path)


def read_csv_or_empty(save_path, columns):
    if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
        return pd.read_csv(save_path)
    return pd.DataFrame(columns=columns)


def align_columns(df, preferred_columns):
    df = df.copy()
    for col in preferred_columns:
        if col not in df.columns:
            df[col] = ''
    extra_columns = [c for c in df.columns if c not in preferred_columns]
    return df[preferred_columns + extra_columns]


def normalize_condition_columns(df):
    if df.empty:
        return df
    df = df.copy()
    for col in ['dataset', 'exp_type', 'missing', 'keep_modality']:
        if col not in df.columns:
            df[col] = ''
    df['dataset'] = df['dataset'].astype(str).str.lower()
    df['exp_type'] = df['exp_type'].astype(str)
    df['keep_modality'] = df['keep_modality'].apply(
        lambda x: '' if pd.isna(x) or str(x) == '' else canonicalize_keep_modality(x)
    )
    df['missing'] = df['missing'].apply(
        lambda x: '' if pd.isna(x) or str(x) == '' else format_missing_value(x)
    )
    return df


def normalize_ablation_variant(value):
    if pd.isna(value):
        return 'full'
    value = str(value).strip()
    if value == '' or value.lower() in {'none', 'nan'}:
        return 'full'
    return value


def normalize_stage_tag(value):
    if pd.isna(value):
        return ''
    value = str(value).strip().lower()
    aliases = {
        '1': 'stage1',
        'first': 'stage1',
        'stage_1': 'stage1',
        '2': 'stage2',
        'second': 'stage2',
        'stage_2': 'stage2',
    }
    return aliases.get(value, value)


def normalize_result_frame(df):
    if df.empty:
        return df
    df = df.copy()
    for col in DETAIL_ID_COLUMNS:
        if col not in df.columns:
            df[col] = ''
    df['stage'] = df['stage'].apply(normalize_stage_tag)
    df['ablation_variant'] = df['ablation_variant'].apply(normalize_ablation_variant)
    return normalize_condition_columns(df)


def condition_sort_value(row):
    if row.get('exp_type') == 'missing_rate':
        order = {format_missing_value(v): i for i, v in enumerate(MISSING_RATE_SWEEP_VALUES)}
        value = row.get('missing', '')
        return order.get(str(value), len(order) + 100)
    if row.get('exp_type') == 'modality_subset':
        order = {v: i for i, v in enumerate(MODALITY_SUBSET_SWEEP_VALUES)}
        value = row.get('keep_modality', '')
        return order.get(str(value), len(order) + 100)
    return 1000


def sort_result_frame(df):
    if df.empty:
        return df
    df = df.copy()
    df['_condition_order'] = df.apply(condition_sort_value, axis=1)
    if 'seed' in df.columns:
        df['_seed_order'] = pd.to_numeric(df['seed'], errors='coerce').fillna(10 ** 12)
    else:
        df['_seed_order'] = 0
    if 'stage' in df.columns:
        df['_stage_order'] = df['stage'].map({'stage1': 1, 'stage2': 2}).fillna(100)
    else:
        df['_stage_order'] = 0
    sort_cols = [
        'dataset', 'exp_type', '_condition_order', 'modelName', 'ur_variant',
        'ablation_variant', 'use_ur_attn', '_seed_order', '_stage_order',
    ]
    sort_cols = [c for c in sort_cols if c in df.columns]
    df = df.sort_values(sort_cols, kind='mergesort')
    return df.drop(columns=[c for c in ['_condition_order', '_seed_order', '_stage_order'] if c in df.columns])


def result_model_tag(args, stage_tag):
    return f'{args.modelName}-{args.ur_variant}-{stage_tag}-{args.experiment_tag}{exp_suffix(args)}'


def build_detail_row(args, result, stage_tag):
    row = {
        'dataset': str(args.datasetName).lower(),
        'exp_type': args.exp_type,
        'missing': format_missing_value(args.missing) if args.exp_type == 'missing_rate' else '',
        'keep_modality': args.keep_modality if args.exp_type == 'modality_subset' else '',
        'seed': int(args.seed),
        'stage': stage_tag,
        'stage_mode': args.stage_mode,
        'train_mode': args.train_mode,
        'modelName': args.modelName,
        'ur_variant': args.ur_variant,
        'ablation_variant': normalize_ablation_variant(getattr(args, 'ablation_variant', 'full')),
        'use_ur_attn': bool(getattr(args, 'use_ur_attn', False)),
        'Model': result_model_tag(args, stage_tag),
    }
    for key, value in result.items():
        row[key] = value
    return row


def upsert_all_runs_csv(stage_args, results_list, stage_tag):
    res_dir = stage_args[0].res_save_dir
    save_path = os.path.join(res_dir, 'all_runs.csv')
    metric_columns = list(results_list[0].keys())
    preferred_columns = DETAIL_ID_COLUMNS + metric_columns

    existing = read_csv_or_empty(save_path, preferred_columns)
    new_rows = [build_detail_row(args, result, stage_tag) for args, result in zip(stage_args, results_list)]
    incoming = pd.DataFrame(new_rows)

    if existing.empty:
        combined = incoming
    else:
        combined = pd.concat([existing, incoming], ignore_index=True, sort=False)
    combined = align_columns(combined, preferred_columns)
    combined = normalize_result_frame(combined)
    combined = combined.drop_duplicates(subset=RESULT_DEDUPE_COLUMNS, keep='last')
    combined = sort_result_frame(combined)
    atomic_write_csv(combined, save_path)
    return save_path, combined


def get_metric_columns(detail_df):
    non_metric_columns = set(DETAIL_ID_COLUMNS + ['num_seeds'])
    return [c for c in detail_df.columns if c not in non_metric_columns]


def count_unique_seeds(group_df):
    if 'seed' not in group_df.columns:
        return len(group_df)
    seeds = group_df['seed'].dropna().astype(str)
    seeds = seeds[seeds != '']
    return int(seeds.nunique())


def build_summary_frame(source_df, group_columns, metric_columns, forced_stage=None):
    rows = []
    if source_df.empty:
        return pd.DataFrame(columns=SUMMARY_ID_COLUMNS + metric_columns)

    for group_values, group_df in source_df.groupby(group_columns, dropna=False, sort=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        row = dict(zip(group_columns, group_values))
        if 'stage' not in row:
            row['stage'] = forced_stage if forced_stage is not None else group_df['stage'].iloc[-1]
        row['num_seeds'] = count_unique_seeds(group_df)
        row['Model'] = group_df['Model'].iloc[-1] if 'Model' in group_df.columns else ''
        for metric in metric_columns:
            vals = pd.to_numeric(group_df[metric], errors='coerce').dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                row[metric] = ''
            else:
                row[metric] = (round(float(np.mean(vals)) * 100, 2), round(float(np.std(vals)) * 100, 2))
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df = align_columns(summary_df, SUMMARY_ID_COLUMNS + metric_columns)
    summary_df = normalize_condition_columns(summary_df)
    summary_df['stage'] = summary_df['stage'].apply(normalize_stage_tag)
    summary_df['ablation_variant'] = summary_df['ablation_variant'].apply(normalize_ablation_variant)
    summary_df = sort_result_frame(summary_df)
    return summary_df


def write_stage_summary_csv(detail_df, res_dir, stage_tag):
    stage_tag = normalize_stage_tag(stage_tag)
    save_path = os.path.join(res_dir, f'{stage_tag}_summary.csv')
    detail_df = normalize_result_frame(detail_df)
    metric_columns = get_metric_columns(detail_df)

    if detail_df.empty:
        return None

    stage_df = detail_df[detail_df['stage'].astype(str) == stage_tag].copy()
    if stage_df.empty:
        return None

    summary_df = build_summary_frame(stage_df, SUMMARY_GROUP_COLUMNS, metric_columns, forced_stage=stage_tag)
    atomic_write_csv(summary_df, save_path)
    return save_path


def choose_final_stage_for_group(group_df):
    stages = set(group_df['stage'].astype(str))
    ablation = normalize_ablation_variant(group_df['ablation_variant'].iloc[-1])
    if ablation == 'stage1_only':
        return 'stage1' if 'stage1' in stages else None
    if 'stage2' in stages:
        return 'stage2'

    stage_modes = set(group_df.get('stage_mode', pd.Series(dtype=str)).astype(str))
    if 'stage1' in stages and 'two_stage' not in stage_modes:
        return 'stage1'
    return None


def write_final_summary_csv(detail_df, res_dir):
    save_path = os.path.join(res_dir, 'summary.csv')
    detail_df = normalize_result_frame(detail_df)
    metric_columns = get_metric_columns(detail_df)
    summary_columns = SUMMARY_ID_COLUMNS + metric_columns

    if detail_df.empty:
        summary_df = pd.DataFrame(columns=summary_columns)
        atomic_write_csv(summary_df, save_path)
        return save_path

    summary_frames = []
    for _, group_df in detail_df.groupby(FINAL_SUMMARY_GROUP_COLUMNS, dropna=False, sort=False):
        final_stage = choose_final_stage_for_group(group_df)
        if final_stage is None:
            continue
        final_df = group_df[group_df['stage'].astype(str) == final_stage].copy()
        if final_df.empty:
            continue
        summary_frames.append(
            build_summary_frame(
                final_df,
                FINAL_SUMMARY_GROUP_COLUMNS,
                metric_columns,
                forced_stage=final_stage,
            )
        )

    if summary_frames:
        summary_df = pd.concat(summary_frames, ignore_index=True, sort=False)
        summary_df = align_columns(summary_df, summary_columns)
        summary_df = normalize_condition_columns(summary_df)
        summary_df['stage'] = summary_df['stage'].apply(normalize_stage_tag)
        summary_df['ablation_variant'] = summary_df['ablation_variant'].apply(normalize_ablation_variant)
        summary_df = sort_result_frame(summary_df)
    else:
        summary_df = pd.DataFrame(columns=summary_columns)

    atomic_write_csv(summary_df, save_path)
    return save_path


def matching_stage_rows(detail_df, args, stage_tag):
    detail_df = normalize_result_frame(detail_df)
    stage_tag = normalize_stage_tag(stage_tag)
    mask = (
        (detail_df['dataset'].astype(str) == str(args.datasetName).lower())
        & (detail_df['exp_type'].astype(str) == str(args.exp_type))
        & (detail_df['stage'].astype(str) == stage_tag)
        & (detail_df['train_mode'].astype(str) == str(args.train_mode))
        & (detail_df['modelName'].astype(str) == str(args.modelName))
        & (detail_df['ur_variant'].astype(str) == str(args.ur_variant))
        & (detail_df['ablation_variant'].astype(str) == normalize_ablation_variant(getattr(args, 'ablation_variant', 'full')))
        & (detail_df['use_ur_attn'].astype(str) == str(bool(getattr(args, 'use_ur_attn', False))))
    )
    if getattr(args, 'exp_type', 'missing_rate') == 'missing_rate':
        mask &= detail_df['missing'].astype(str) == format_missing_value(getattr(args, 'missing', 0.0))
    else:
        mask &= detail_df['keep_modality'].astype(str) == canonicalize_keep_modality(getattr(args, 'keep_modality', 'all'))
    return detail_df[mask].copy()


def condition_log_text(args):
    if getattr(args, 'exp_type', 'missing_rate') == 'missing_rate':
        return f'missing={format_missing_value(getattr(args, "missing", 0.0))}'
    return f'keep_modality={canonicalize_keep_modality(getattr(args, "keep_modality", "all"))}'


def append_results_csv(stage_args, results_list, stage_tag, update_final_summary=True):
    if len(results_list) == 0:
        raise ValueError('No results to write.')
    if len(stage_args) != len(results_list):
        raise ValueError('stage_args and results_list length mismatch.')

    all_runs_path, detail_df = upsert_all_runs_csv(stage_args, results_list, stage_tag)
    stage_summary_path = write_stage_summary_csv(detail_df, stage_args[0].res_save_dir, stage_tag)
    summary_path = None
    if update_final_summary:
        summary_path = write_final_summary_csv(detail_df, stage_args[0].res_save_dir)

    num_seeds = count_unique_seeds(matching_stage_rows(detail_df, stage_args[0], stage_tag))
    return {
        'all_runs': all_runs_path,
        'stage_summary': stage_summary_path,
        'summary': summary_path,
        'num_seeds': num_seeds,
    }


def run_stage_group(base_args, stage_tag, stage1_ckpt_map=None):
    stage_results = []
    stage_ckpt_map = {}
    update_final_summary = stage_tag == 'stage2' or base_args.stage_mode == 'stage1'

    for i, seed in enumerate(base_args.seeds):
        args = configure_args(base_args, seed=seed, stage_tag=stage_tag)
        args.cur_time = i + 1
        setup_seed(seed)

        logger = set_log(args)
        logger.info('Start running %s...' % args.modelName)
        logger.info(args)

        init_ckpt = None
        if stage_tag == 'stage2' and stage1_ckpt_map is not None:
            init_ckpt = stage1_ckpt_map.get(seed, None)

        result, ckpt_path = run_single_stage(args, logger, init_ckpt=init_ckpt)
        stage_results.append(result)
        stage_ckpt_map[seed] = ckpt_path

        save_paths = append_results_csv(
            [args],
            [result],
            stage_tag,
            update_final_summary=update_final_summary,
        )
        condition_text = condition_log_text(args)
        logger.info(
            f'[Result] Updated all_runs.csv: stage={stage_tag}, '
            f'{condition_text}, seed={seed}'
        )
        if save_paths['stage_summary'] is not None:
            logger.info(
                f'[Result] Updated {os.path.basename(save_paths["stage_summary"])}: '
                f'{condition_text}, num_seeds={save_paths["num_seeds"]}'
            )
        if save_paths['summary'] is not None:
            logger.info(f'[Result] Updated final summary.csv from {stage_tag}')
            if getattr(args, 'ablation_variant', 'full') == 'stage1_only':
                logger.info('[Result] stage1_only: final summary.csv uses stage1')
                logger.info('[Result] Stage2 is not executed')
    return stage_results, stage_ckpt_map


def run_two_stage(base_args):
    stage1_results, stage1_ckpt_map = run_stage_group(base_args, stage_tag='stage1')
    stage2_results, stage2_ckpt_map = run_stage_group(base_args, stage_tag='stage2', stage1_ckpt_map=stage1_ckpt_map)
    return {
        'stage1': stage1_results,
        'stage2': stage2_results,
        'stage1_ckpts': stage1_ckpt_map,
        'stage2_ckpts': stage2_ckpt_map,
    }


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_mode', type=str, default='regression')
    parser.add_argument('--modelName', type=str, default='UMG-URGDF')
    parser.add_argument('--datasetName', type=str, default='mosi')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--model_save_dir', type=str, default='experiments/default/models')
    parser.add_argument('--res_save_dir', type=str, default='experiments/default/results')
    parser.add_argument('--log_dir', type=str, default='experiments/default/logs')
    parser.add_argument('--gpu_ids', nargs='*', type=int, default=[])
    parser.add_argument('--missing', type=float, default=0.0)
    parser.add_argument('--run_sweep', action='store_true')
    parser.add_argument('--dry_run', action='store_true')

    parser.add_argument(
        '--exp_type',
        type=str,
        default='missing_rate',
        choices=['missing_rate', 'modality_subset'],
        help='missing_rate: 原0.0-1.0缺失率实验；modality_subset: 固定保留单/双模态实验'
    )
    parser.add_argument(
        '--keep_modality',
        type=str,
        default='all',
        help='当 exp_type=modality_subset 时生效，可选: a / v / t / at / av / vt / all'
    )

    for action in parser._actions:
        if action.dest == 'exp_type':
            action.help = (
                'missing_rate: run a numeric missing-rate experiment; '
                'modality_subset: run a fixed modality subset experiment.'
            )
        elif action.dest == 'keep_modality':
            action.help = 'Used with exp_type=modality_subset. Choices: a / v / t / at / av / vt / all.'

    parser.add_argument('--ur_variant', type=str, default='unc', choices=['base', 'cri', 'unc', 'full'])
    parser.add_argument('--stage_mode', type=str, default='two_stage', choices=['stage1', 'stage2', 'two_stage'])
    # Ablation-only branch; default full model is unchanged.
    parser.add_argument('--ablation_variant', type=str, default='full', choices=ABLATION_VARIANTS)
    parser.add_argument('--stage1_ckpt', type=str, default='')
    parser.add_argument('--stage1_ckpt_dir', type=str, default='')

    parser.add_argument('--lambda_decorr_max', type=float, default=None)
    parser.add_argument('--lambda_decorr_warmup', type=int, default=None)
    parser.add_argument('--ur_num_segments', type=int, default=None)
    parser.add_argument('--stage2_lr_scale', type=float, default=None)

    # SIMS modality-subset-only tuning, does not affect MOSI or SIMS missing-rate.
    parser.add_argument('--sims_subset_key_eval', type=str, default=None, choices=['PredLoss', 'F1', 'Acc_2', 'Loss'])
    parser.add_argument('--sims_subset_stage2_lr_scale', type=float, default=None)
    parser.add_argument('--sims_subset_obs_bias', type=float, default=None)
    parser.add_argument('--sims_subset_miss_penalty', type=float, default=None)
    parser.add_argument('--sims_subset_ur_gate_temperature', type=float, default=None)
    parser.add_argument('--sims_subset_lambda_gen_scale', type=float, default=None)

    # SIMS-only tuning, does not affect MOSI.
    parser.add_argument('--sims_obs_bias', type=float, default=None)
    parser.add_argument('--sims_miss_penalty', type=float, default=None)
    parser.add_argument('--sims_stage2_lr_scale', type=float, default=None)
    parser.add_argument('--sims_fusion_drop', type=float, default=None)
    parser.add_argument('--sims_cls_dropout', type=float, default=None)
    parser.add_argument('--sims_text_dropout', type=float, default=None)
    parser.add_argument('--sims_lambda_gen', type=float, default=None)
    parser.add_argument('--sims_ur_attn_bias_lambda', type=float, default=None)
    parser.add_argument('--sims_ur_attn_beta', type=float, default=None)
    parser.add_argument('--sims_ur_gate_temperature', type=float, default=None)

    parser.add_argument('--train_dynamic_missing', type=int, default=None)
    parser.add_argument('--train_missing_mix_block_prob', type=float, default=None)
    parser.add_argument('--train_missing_block_count', type=int, default=None)
    parser.add_argument('--train_missing_block_min_ratio', type=float, default=None)
    parser.add_argument('--train_missing_block_max_ratio', type=float, default=None)

    parser.add_argument('--train_high_missing_focus', type=int, default=None)
    parser.add_argument('--train_high_missing_start', type=float, default=None)
    parser.add_argument('--train_high_missing_mix_prob', type=float, default=None)
    parser.add_argument('--train_high_missing_delta_low', type=float, default=None)
    parser.add_argument('--train_high_missing_delta_high', type=float, default=None)
    parser.add_argument('--train_high_missing_focus_after_epoch', type=int, default=None)

    parser.add_argument('--use_ur_attn', type=int, default=0)
    parser.add_argument('--ur_attn_stage', type=str, default='stage2')
    parser.add_argument('--ur_attn_bias_lambda', type=float, default=None)
    parser.add_argument('--ur_attn_eps', type=float, default=None)
    parser.add_argument('--ur_attn_only_crossmodal', type=int, default=1)
    parser.add_argument('--ur_attn_lambda_align', type=float, default=None)
    parser.add_argument('--ur_attn_beta', type=float, default=None)

    parser.add_argument('--seed_list', type=str, default='111,1111,11111')
    args = parser.parse_args(argv)
    args._explicit_cli_args = collect_explicit_cli_args(parser, argv)
    return args


def config_items(args):
    if isinstance(args, dict):
        items = args.items()
    else:
        items = vars(args).items()
    return [(k, v) for k, v in items if not str(k).startswith('_')]


def print_config(args, prefix='  '):
    for key, value in sorted(config_items(args), key=lambda item: item[0]):
        print(f'{prefix}{key}: {value}')


def print_dry_run(base_args):
    profile = get_experiment_profile(base_args)
    run_args_list = build_run_base_args(base_args)
    stages = get_requested_stages(base_args)
    seed_preview = base_args.seeds[0]

    print('DRY RUN: no dataset loading, no training, no checkpoint creation.')
    print(f'profile: {profile["name"]}')
    print(f'run_sweep: {bool(base_args.run_sweep)}')
    print(f'stage_mode: {base_args.stage_mode}')
    print(f'seeds: {base_args.seeds}')
    print(f'sweep_parameter: {profile["sweep_param"]}')
    print('sweep_values: ' + ', '.join(str(v) for v in profile['sweep_values']))
    print('base_effective_config:')
    print_config(base_args)

    print('planned_conditions:')
    for run_args in run_args_list:
        print(
            f'  condition={condition_value(run_args)} '
            f'missing_rate={getattr(run_args, "missing_rate", None)} '
            f'model_dir={run_args.model_save_dir} '
            f'result_dir={run_args.res_save_dir} '
            f'log_dir={run_args.log_dir}'
        )

    print(f'stage_path_preview_for_seed: {seed_preview}')
    first_run_args = run_args_list[0]
    for stage in stages:
        preview_args = configure_args(first_run_args, seed=seed_preview, stage_tag=stage, create_dirs=False)
        print(f'  stage={stage}')
        print(f'    model_save_dir: {preview_args.model_save_dir}')
        print(f'    model_save_path: {preview_args.model_save_path}')
        print(f'    res_save_dir: {preview_args.res_save_dir}')
        print(f'    all_runs_csv: {os.path.join(preview_args.res_save_dir, "all_runs.csv")}')
        print(f'    stage_summary_csv: {os.path.join(preview_args.res_save_dir, stage + "_summary.csv")}')
        print(f'    summary_csv: {os.path.join(preview_args.res_save_dir, "summary.csv")}')
        print(f'    log_dir: {preview_args.log_dir}')

    print('first_condition_stage_effective_config:')
    for stage in stages:
        preview_args = configure_args(first_run_args, seed=seed_preview, stage_tag=stage, create_dirs=False)
        print(f'  [{stage}]')
        print_config(preview_args, prefix='    ')


def run_configured_experiment(args):
    if args.stage_mode == 'two_stage':
        return run_two_stage(args)
    if args.stage_mode == 'stage1':
        stage_results, stage_ckpt_map = run_stage_group(args, stage_tag='stage1')
        return {'stage1': stage_results, 'stage1_ckpts': stage_ckpt_map}
    if args.stage_mode == 'stage2':
        ckpt_map = {}

        if args.stage1_ckpt_dir:
            for seed in args.seeds:
                stage1_args = configure_args(args, seed=seed, stage_tag='stage1')
                ckpt_path = os.path.join(args.stage1_ckpt_dir, os.path.basename(stage1_args.model_save_path))
                if not os.path.exists(ckpt_path):
                    raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
                ckpt_map[seed] = ckpt_path

        elif args.stage1_ckpt:
            ckpt_map = {seed: args.stage1_ckpt for seed in args.seeds}

        else:
            raise ValueError('stage_mode=stage2 requires --stage1_ckpt or --stage1_ckpt_dir')

        stage_results, stage_ckpt_map = run_stage_group(args, stage_tag='stage2', stage1_ckpt_map=ckpt_map)
        return {'stage2': stage_results, 'stage2_ckpts': stage_ckpt_map}
    raise ValueError(f'Unsupported stage_mode: {args.stage_mode}')


def main():
    args = prepare_base_args(parse_args())
    if args.dry_run:
        print_dry_run(args)
        return

    for run_args in build_run_base_args(args):
        run_configured_experiment(run_args)


if __name__ == '__main__':
    main()

