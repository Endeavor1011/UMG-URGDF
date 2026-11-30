import logging
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
__all__ = ['MMDataLoader']
logger = logging.getLogger('MSA')

"""
Data loading and missingness simulation.

Protocol note:
- Missing masks are generated with fixed seeds from config (`missing_seed`).
- Keep-mask/missing-mask semantics are preserved because training/fusion logic relies on them.
- Dynamic missing resampling is train-only so valid/test masks remain fixed and reproducible.
"""

class MMDataset(Dataset):
    """Multimodal dataset wrapper used by train/valid/test splits."""
    def __init__(self, args, mode='train'):
        self.mode = mode
        self.args = args
        self._missing_epoch = 0
        self._dynamic_missing_enabled = False
        self._missing_seed = (111, 1111, 11111)
        self._current_refresh_missing_rate = None
        DATA_MAP = {
            'mosi': self.__init_mosi,
            'mosei': self.__init_mosei,
            'sims': self.__init_sims,
        }
        DATA_MAP[args.datasetName]()

    @staticmethod
    def _as_bool(value):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {'1', 'true', 'yes', 'y', 'on'}
        return bool(value)

    @staticmethod
    def _sanitize_lengths(lengths, max_len):
        arr = np.asarray(lengths, dtype=np.int64)
        return np.clip(arr, 0, max_len)

    @staticmethod
    def _lengths_to_mask(lengths, max_len):
        lengths = np.asarray(lengths, dtype=np.int64)
        steps = np.arange(max_len, dtype=np.int64)[None, :]
        return (steps < lengths[:, None]).astype(np.float32)

    @staticmethod
    def _infer_text_lengths(input_mask):
        zero_mask = (input_mask <= 0)
        has_zero = zero_mask.any(axis=1)
        first_zero = np.argmax(zero_mask, axis=1)
        lengths = np.where(has_zero, first_zero, input_mask.shape[1]).astype(np.int64)
        # Keep at least one token to avoid invalid indexing on edge data.
        return np.clip(lengths, 1, input_mask.shape[1])

    def _build_missing_rng(self, missing_seed, epoch, mode):
        """
        Build deterministic RNG for missing mask generation.

        - epoch <= 0: keep legacy seed behavior unchanged.
        - epoch > 0: shift seed by epoch for train-time dynamic refresh.
        """
        if int(epoch) <= 0:
            seed = int(missing_seed)
        else:
            mode_offset = {'text': 13, 'audio': 29, 'vision': 47, 'focus': 71}.get(mode, 0)
            seed = int(missing_seed) + int(epoch) * 1009 + mode_offset
        seed = int(seed) % (2 ** 31 - 1)
        return np.random.RandomState(seed)

    def _sample_short_block_keep_row(self, valid_row_mask, valid_len, missing_rate, rng):
        """
        Sample short contiguous missing blocks within the valid range of one sample.

        This strategy targets random-local corruption (missing-rate experiments) rather than
        modality-drop specialization. Missing count is matched to target ratio as closely as possible.
        """
        keep_row = valid_row_mask.astype(np.float32).copy()
        valid_len = int(valid_len)
        if valid_len <= 0:
            return keep_row

        target_missing = int(round(valid_len * float(missing_rate)))
        target_missing = max(0, min(valid_len, target_missing))
        if target_missing <= 0:
            return keep_row

        max_blocks = max(1, int(getattr(self.args, 'train_missing_block_count', 2)))
        block_num = int(rng.randint(1, max_blocks + 1))

        min_ratio = float(getattr(self.args, 'train_missing_block_min_ratio', 0.08))
        max_ratio = float(getattr(self.args, 'train_missing_block_max_ratio', 0.25))
        min_ratio = max(0.0, min(1.0, min_ratio))
        max_ratio = max(min_ratio, min(1.0, max_ratio))

        min_block = max(1, int(round(valid_len * min_ratio)))
        max_block = max(min_block, int(round(valid_len * max_ratio)))
        if target_missing < min_block:
            min_block = max_block = max(1, target_missing)

        missing_row = np.zeros(valid_len, dtype=np.float32)

        for bidx in range(block_num):
            current_missing = int(missing_row.sum())
            remain = target_missing - current_missing
            if remain <= 0:
                break
            blocks_left = block_num - bidx

            max_allow = min(max_block, remain)
            min_allow = min(min_block, max_allow)
            min_allow = max(1, min_allow)
            if remain > blocks_left:
                min_allow = max(min_allow, 1)
            if max_allow < min_allow:
                min_allow = max_allow
            if max_allow <= 0:
                continue

            block_len = int(rng.randint(min_allow, max_allow + 1))
            start_max = max(0, valid_len - block_len)
            start = int(rng.randint(0, start_max + 1)) if start_max > 0 else 0
            missing_row[start:start + block_len] = 1.0

        current_missing = int(missing_row.sum())
        if current_missing < target_missing:
            remain = target_missing - current_missing
            candidates = np.where(missing_row < 0.5)[0]
            if len(candidates) > 0:
                add_cnt = min(remain, len(candidates))
                add_idx = rng.choice(candidates, size=add_cnt, replace=False)
                missing_row[add_idx] = 1.0
        elif current_missing > target_missing:
            reduce_cnt = current_missing - target_missing
            candidates = np.where(missing_row > 0.5)[0]
            if len(candidates) > 0:
                drop_cnt = min(reduce_cnt, len(candidates))
                drop_idx = rng.choice(candidates, size=drop_cnt, replace=False)
                missing_row[drop_idx] = 0.0

        keep_row[:valid_len] = 1.0 - missing_row
        return keep_row * valid_row_mask.astype(np.float32)

    def _sample_mixed_keep_mask(self, input_mask, input_len, missing_rate, rng):
        """
        Train-time mixed missing strategy:
        - Bernoulli random missing (default 70%)
        - Short contiguous block missing (default 30%)
        """
        block_prob = float(getattr(self.args, 'train_missing_mix_block_prob', 0.3))
        block_prob = max(0.0, min(1.0, block_prob))
        keep_mask = np.zeros_like(input_mask, dtype=np.float32)

        for i in range(input_mask.shape[0]):
            valid_row_mask = input_mask[i].astype(np.float32)
            valid_len = int(input_len[i])
            use_block = (missing_rate > 0.0) and (rng.uniform() < block_prob)
            if use_block:
                keep_row = self._sample_short_block_keep_row(valid_row_mask, valid_len, missing_rate, rng)
            else:
                keep_row = (rng.uniform(size=valid_row_mask.shape) > missing_rate).astype(np.float32) * valid_row_mask
            keep_mask[i] = keep_row

        return keep_mask

    def _base_sims_high_missing_focus_enabled(self):
        """
        Base enablement conditions for SIMS-only high-missing focus.

        IMPORTANT:
        - Only enabled for SIMS.
        - Only enabled for stage2.
        - Only enabled for UNC variant.
        - Only enabled for train split.
        - Only enabled when explicit CLI/config switch is on.
        - Valid/test and MOSI remain unchanged.
        """
        if self.mode != 'train':
            return False
        if not self._dynamic_missing_enabled:
            return False
        if str(getattr(self.args, 'datasetName', '')).lower() != 'sims':
            return False
        if str(getattr(self.args, 'ur_variant', '')).lower() != 'unc':
            return False
        if str(getattr(self.args, 'stage_tag', '')) != 'stage2':
            return False
        if str(getattr(self.args, 'exp_type', 'missing_rate')) != 'missing_rate':
            return False
        if not self._as_bool(getattr(self.args, 'train_high_missing_focus', False)):
            return False

        base_missing = float(getattr(self.args, 'missing', self.args.missing_rate[0]))
        start = float(getattr(self.args, 'train_high_missing_start', 0.6))
        return base_missing >= start

    def _should_use_sims_high_missing_focus(self, epoch=None):
        """
        Decide whether high-missing focus should be active at current epoch.

        New behavior:
        - Same SIMS-only gate as before.
        - Additionally supports delayed activation in late stage2 epochs via
          `train_high_missing_focus_after_epoch`.
        """
        if not self._base_sims_high_missing_focus_enabled():
            return False

        if epoch is None:
            epoch = self._missing_epoch

        after_epoch = getattr(self.args, 'train_high_missing_focus_after_epoch', None)
        if after_epoch is None:
            after_epoch = 1
        after_epoch = max(1, int(after_epoch))

        return int(epoch) >= after_epoch

    def _get_effective_train_missing_rate(self, epoch):
        """
        Return the missing-rate tuple actually used for current train refresh.

        Default behavior:
        - exactly the original configured tuple

        SIMS-stage2 focused behavior:
        - only for high-missing experiments
        - can be delayed until late stage2 epochs
        - 70% probability (configurable): sample from a local high-missing neighborhood
        - remaining probability: keep the original base missing rate
        """
        base_rates = tuple(float(x) for x in self.args.missing_rate)
        if not self._should_use_sims_high_missing_focus(epoch):
            return base_rates

        base_missing = float(getattr(self.args, 'missing', base_rates[0]))
        start = float(getattr(self.args, 'train_high_missing_start', 0.6))
        mix_prob = float(getattr(self.args, 'train_high_missing_mix_prob', 0.7))
        delta_low = float(getattr(self.args, 'train_high_missing_delta_low', 0.1))
        delta_high = float(getattr(self.args, 'train_high_missing_delta_high', 0.05))

        rng = self._build_missing_rng(self._missing_seed[0], epoch=epoch, mode='focus')

        sampled_missing = base_missing
        if rng.uniform() < mix_prob:
            low = max(start, base_missing - delta_low)
            high = min(0.95, base_missing + delta_high)
            if high >= low:
                sampled_missing = float(rng.uniform(low, high + 1e-12))

        sampled_missing = max(0.0, min(1.0, sampled_missing))
        return (sampled_missing, sampled_missing, sampled_missing)

    def __init_mosi(self):
        with open(self.args.dataPath, 'rb') as f:
            data = pickle.load(f)
        if self.args.use_bert:
            self.text = data[self.mode]['text_bert'].astype(np.float32)
        else:
            self.text = data[self.mode]['text'].astype(np.float32)
        self.vision = data[self.mode]['vision'].astype(np.float32)
        self.audio = data[self.mode]['audio'].astype(np.float32)
        self.rawText = data[self.mode]['raw_text']
        self.ids = data[self.mode]['id']
        self.labels = {
            'M': data[self.mode][self.args.train_mode + '_labels'].astype(np.float32)
        }
        if self.args.datasetName == 'sims':
            for m in "TAV":
                self.labels[m] = data[self.mode][self.args.train_mode + '_labels_' + m]
        logger.info(f"{self.mode} samples: {self.labels['M'].shape}")
        if not self.args.need_data_aligned:
            self.audio_lengths = data[self.mode]['audio_lengths']
            self.vision_lengths = data[self.mode]['vision_lengths']
        else:
            self.audio_lengths = np.full((self.audio.shape[0],), self.audio.shape[1], dtype=np.int64)
            self.vision_lengths = np.full((self.vision.shape[0],), self.vision.shape[1], dtype=np.int64)
        self.audio[self.audio == -np.inf] = 0

        if self.args.data_missing:
            self._missing_seed = tuple(getattr(self.args, 'missing_seed', (111, 1111, 11111)))
            self._dynamic_missing_enabled = (
                self.mode == 'train'
                and self._as_bool(getattr(self.args, 'train_dynamic_missing', True))
            )
            self.text_mask = self.text[:, 1, :].astype(np.float32)
            self.text_length = self._infer_text_lengths(self.text_mask)
            self.audio_length = self._sanitize_lengths(self.audio_lengths, self.audio.shape[1])
            self.vision_length = self._sanitize_lengths(self.vision_lengths, self.vision.shape[1])
            self.audio_mask = self._lengths_to_mask(self.audio_length, self.audio.shape[1])
            self.vision_mask = self._lengths_to_mask(self.vision_length, self.vision.shape[1])
            self.refresh_missing(epoch=0)

        if self.args.need_truncated:
            self.__truncated()
        if self.args.need_normalized:
            self.__normalize()

    def __init_mosei(self):
        return self.__init_mosi()

    def __init_sims(self):
        return self.__init_mosi()

    def generate_m(self, modality, input_mask, input_len, missing_rate, missing_seed, mode='text', epoch=0, dynamic_missing=False):
        """
        Generate missing-view tensors and corresponding masks.

        Returns:
        - modality_m: masked modality input
        - input_len: sequence length
        - input_mask: valid token/frame mask
        - missing_mask: keep mask (1 means observed/kept)
        """
        input_mask = input_mask.astype(np.float32)
        input_len = np.asarray(input_len, dtype=np.int64)
        rng = self._build_missing_rng(missing_seed, epoch=epoch if dynamic_missing else 0, mode=mode)

        if dynamic_missing:
            missing_mask = self._sample_mixed_keep_mask(input_mask, input_len, missing_rate, rng)
        else:
            # Fixed missing protocol for valid/test and optional static train mode.
            missing_mask = (rng.uniform(size=input_mask.shape) > missing_rate).astype(np.float32) * input_mask

        assert missing_mask.shape == input_mask.shape

        if mode == 'text':
            # Keep [CLS] and sentence-tail token observed for BERT stability.
            for i, instance in enumerate(missing_mask):
                if input_len[i] > 0:
                    instance[0] = 1.0
                    instance[input_len[i] - 1] = 1.0
            # UNK token id: 100.
            modality_m = missing_mask * modality + (100 * np.ones_like(modality)) * (input_mask - missing_mask)
        elif mode == 'audio' or mode == 'vision':
            modality_m = missing_mask.reshape(modality.shape[0], modality.shape[1], 1) * modality

        return modality_m, input_len, input_mask, missing_mask

    def refresh_missing(self, epoch=None):
        """
        Refresh missing masks for current split.

        Why train-only dynamic refresh:
        - Train benefits from seeing more missing realizations for robustness.
        - Valid/test must stay fixed to keep evaluation protocol reproducible.
        """
        if not self.args.data_missing:
            return
        if epoch is None:
            epoch = self._missing_epoch + 1
        self._missing_epoch = int(epoch)

        dynamic = self._dynamic_missing_enabled
        effective_missing_rate = self._get_effective_train_missing_rate(self._missing_epoch)
        self._current_refresh_missing_rate = effective_missing_rate

        if self._base_sims_high_missing_focus_enabled():
            after_epoch = getattr(self.args, 'train_high_missing_focus_after_epoch', None)
            if after_epoch is None:
                after_epoch = 1
            after_epoch = max(1, int(after_epoch))

            if self._should_use_sims_high_missing_focus(self._missing_epoch):
                logger.info(
                    f"[SIMS stage2 high-missing focus] epoch={self._missing_epoch} "
                    f"activate_after={after_epoch} "
                    f"base_missing={float(getattr(self.args, 'missing', self.args.missing_rate[0])):.4f} "
                    f"effective_missing={effective_missing_rate[0]:.4f}"
                )
            else:
                logger.info(
                    f"[SIMS stage2 high-missing focus-wait] epoch={self._missing_epoch} "
                    f"activate_after={after_epoch} "
                    f"base_missing={float(getattr(self.args, 'missing', self.args.missing_rate[0])):.4f} "
                    f"effective_missing={effective_missing_rate[0]:.4f}"
                )

        self.text_m, self.text_length, self.text_mask, self.text_missing_mask = self.generate_m(
            self.text[:, 0, :],
            self.text_mask,
            self.text_length,
            effective_missing_rate[0],
            self._missing_seed[0],
            mode='text',
            epoch=self._missing_epoch,
            dynamic_missing=dynamic,
        )
        input_ids_m = np.expand_dims(self.text_m, 1)
        input_mask = np.expand_dims(self.text_mask, 1)
        segment_ids = np.expand_dims(self.text[:, 2, :], 1)
        self.text_m = np.concatenate((input_ids_m, input_mask, segment_ids), axis=1)

        self.audio_m, self.audio_length, self.audio_mask, self.audio_missing_mask = self.generate_m(
            self.audio,
            self.audio_mask,
            self.audio_length,
            effective_missing_rate[1],
            self._missing_seed[1],
            mode='audio',
            epoch=self._missing_epoch,
            dynamic_missing=dynamic,
        )
        self.vision_m, self.vision_length, self.vision_mask, self.vision_missing_mask = self.generate_m(
            self.vision,
            self.vision_mask,
            self.vision_length,
            effective_missing_rate[2],
            self._missing_seed[2],
            mode='vision',
            epoch=self._missing_epoch,
            dynamic_missing=dynamic,
        )

    def set_epoch(self, epoch):
        """Public hook for trainer to trigger train-time missing refresh per epoch."""
        if self.mode == 'train' and self._dynamic_missing_enabled:
            self.refresh_missing(epoch=epoch)

    def __truncated(self):
        def Truncated(modal_features, length):
            if length == modal_features.shape[1]:
                return modal_features
            truncated_feature = []
            padding = np.array([0 for i in range(modal_features.shape[2])])
            for instance in modal_features:
                for index in range(modal_features.shape[1]):
                    if ((instance[index] == padding).all()):
                        if (index + length >= modal_features.shape[1]):
                            truncated_feature.append(instance[index:index + 20])
                            break
                    else:
                        truncated_feature.append(instance[index:index + 20])
                        break
            truncated_feature = np.array(truncated_feature)
            return truncated_feature
        text_length, audio_length, video_length = self.args.seq_lens
        self.vision = Truncated(self.vision, video_length)
        self.text = Truncated(self.text, text_length)
        self.audio = Truncated(self.audio, audio_length)

    def __normalize(self):
        self.vision = np.transpose(self.vision, (1, 0, 2))
        self.audio = np.transpose(self.audio, (1, 0, 2))
        self.vision = np.mean(self.vision, axis=0, keepdims=True)
        self.audio = np.mean(self.audio, axis=0, keepdims=True)
        self.vision[self.vision != self.vision] = 0
        self.audio[self.audio != self.audio] = 0
        self.vision = np.transpose(self.vision, (1, 0, 2))
        self.audio = np.transpose(self.audio, (1, 0, 2))
        if self.args.data_missing:
            self.vision_m = np.transpose(self.vision_m, (1, 0, 2))
            self.audio_m = np.transpose(self.audio_m, (1, 0, 2))
            self.vision_m = np.mean(self.vision_m, axis=0, keepdims=True)
            self.audio_m = np.mean(self.audio_m, axis=0, keepdims=True)
            self.vision_m[self.vision_m != self.vision_m] = 0
            self.audio_m[self.audio_m != self.audio_m] = 0
            self.vision_m = np.transpose(self.vision_m, (1, 0, 2))
            self.audio_m = np.transpose(self.audio_m, (1, 0, 2))

    def __len__(self):
        return len(self.labels['M'])

    def get_seq_len(self):
        if self.args.use_bert:
            return (self.text.shape[2], self.audio.shape[1], self.vision.shape[1])
        else:
            return (self.text.shape[1], self.audio.shape[1], self.vision.shape[1])

    def get_feature_dim(self):
        return self.text.shape[2], self.audio.shape[2], self.vision.shape[2]

    def __getitem__(self, index):
        if self.args.data_missing:
            sample = {
                'text': torch.Tensor(self.text[index]),
                'text_m': torch.Tensor(self.text_m[index]),
                'text_missing_mask': torch.Tensor(self.text_missing_mask[index]),
                'audio': torch.Tensor(self.audio[index]),
                'audio_m': torch.Tensor(self.audio_m[index]),
                'audio_lengths': self.audio_lengths[index],
                'audio_mask': torch.Tensor(self.audio_mask[index]),
                'audio_missing_mask': torch.Tensor(self.audio_missing_mask[index]),
                'vision': torch.Tensor(self.vision[index]),
                'vision_m': torch.Tensor(self.vision_m[index]),
                'vision_lengths': self.vision_lengths[index],
                'vision_mask': torch.Tensor(self.vision_mask[index]),
                'vision_missing_mask': torch.Tensor(self.vision_missing_mask[index]),
                'index': index,
                'id': self.ids[index],
                'labels': {k: torch.Tensor(v[index].reshape(-1)) for k, v in self.labels.items()}
            }
        else:
            sample = {
                'raw_text': self.rawText[index],
                'text': torch.Tensor(self.text[index]),
                'audio': torch.Tensor(self.audio[index]),
                'vision': torch.Tensor(self.vision[index]),
                'index': index,
                'id': self.ids[index],
                'labels': {k: torch.Tensor(v[index].reshape(-1)) for k, v in self.labels.items()}
            }
            if not self.args.need_data_aligned:
                sample['audio_lengths'] = self.audio_lengths[index]
                sample['vision_lengths'] = self.vision_lengths[index]
        return sample


def MMDataLoader(args):
    datasets = {
        'train': MMDataset(args, mode='train'),
        'valid': MMDataset(args, mode='valid'),
        'test': MMDataset(args, mode='test')
    }
    if 'seq_lens' in args:
        args.seq_lens = datasets['train'].get_seq_len()
    dataLoader = {
        ds: DataLoader(datasets[ds],
                       batch_size=args.batch_size,
                       num_workers=args.num_workers,
                       shuffle=True)
        for ds in datasets.keys()
    }
    return dataLoader