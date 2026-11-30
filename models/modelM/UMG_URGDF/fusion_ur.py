import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

"""
Fusion modules for UMG-URGDF.

Compatibility:
- Keep original fusion module keys (`c_gate`, `cri_seg`, `unc_seg`, `full_seg`).
- Keep forward signatures unchanged for run scripts/checkpoint compatibility.

"""


def _to_BLD(x, mask_BL=None):
    """Convert sequence tensors to [B, L, D] when needed."""
    if x is None or x.dim() != 3:
        return x
    if mask_BL is None:
        return x
    B, L = mask_BL.shape
    if x.shape[0] == B and x.shape[1] == L:
        return x
    if x.shape[0] == L and x.shape[1] == B:
        return x.permute(1, 0, 2).contiguous()
    return x


def _segment_reduce_seq(x, mask, num_segments):
    """Segment-wise masked average for sequence features."""
    x = _to_BLD(x, mask)
    mask = mask.float()
    B, L, D = x.shape
    seg_feats, seg_masks = [], []
    for s in range(num_segments):
        st = int(round(s * L / num_segments))
        ed = int(round((s + 1) * L / num_segments))
        chunk_x = x[:, st:ed, :]
        chunk_m = mask[:, st:ed]
        denom = chunk_m.sum(dim=1, keepdim=True).clamp(min=1.0)
        feat = (chunk_x * chunk_m.unsqueeze(-1)).sum(dim=1) / denom
        seg_feats.append(feat)
        seg_masks.append((chunk_m.sum(dim=1) > 0).float())
    return torch.stack(seg_feats, dim=1), torch.stack(seg_masks, dim=1)


def _segment_reduce_scalar(x, base_mask, num_segments, fill_value=0.0, reduce_mask=None):
    """
    Segment-wise masked average for scalar/token-wise statistics.

    base_mask: validity mask for sequence range.
    reduce_mask: optional subset mask for averaging (e.g., missing-only positions).
    """
    base_mask = base_mask.float()
    B, L = base_mask.shape

    if x is None:
        return torch.full((B, num_segments, 1), fill_value, device=base_mask.device, dtype=torch.float32)

    if x.dim() == 3:
        x = x.mean(dim=-1)
    x = x.float()

    if reduce_mask is None:
        reduce_mask = base_mask
    else:
        reduce_mask = reduce_mask.float() * base_mask

    seg_vals = []
    for s in range(num_segments):
        st = int(round(s * L / num_segments))
        ed = int(round((s + 1) * L / num_segments))
        chunk_x = x[:, st:ed]
        chunk_rm = reduce_mask[:, st:ed]
        denom = chunk_rm.sum(dim=1, keepdim=True)
        val = (chunk_x * chunk_rm).sum(dim=1, keepdim=True) / denom.clamp(min=1.0)
        if fill_value != 0.0:
            val = torch.where(denom > 0, val, torch.full_like(val, float(fill_value)))
        seg_vals.append(val)
    return torch.stack(seg_vals, dim=1)


class GRUencoder(nn.Module):
    """Bidirectional GRU encoder used by C_GATE pooling."""
    def __init__(self, embedding_dim, utterance_dim, num_layers):
        super().__init__()
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=utterance_dim,
            bidirectional=True,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(self, utterance, utterance_lens):
        utterance_lens = utterance_lens.clamp(min=1).long().cpu()
        packed = pack_padded_sequence(utterance, utterance_lens, batch_first=True, enforce_sorted=False)
        packed_out = self.gru(packed)[0]
        utterance_output = pad_packed_sequence(packed_out, batch_first=True, total_length=utterance.size(1))[0]
        return utterance_output


class C_GATE(nn.Module):
    """Original C_GATE temporal pooling head from the legacy baseline branch."""
    def __init__(self, embedding_dim, hidden_dim, num_layers, drop):
        super().__init__()
        self.gru = GRUencoder(embedding_dim, hidden_dim, num_layers)
        self.cnn = nn.Conv1d(in_channels=2 * hidden_dim, out_channels=1, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(hidden_dim * 2 + embedding_dim, hidden_dim)
        self.dropout_in = nn.Dropout(drop)

    def forward(self, utterance, utterance_mask):
        utterance_mask = utterance_mask.float()
        utterance_lens = utterance_mask.sum(dim=1).clamp(min=1).long()
        transformed_ = self.gru(utterance, utterance_lens)
        gate = torch.sigmoid(self.cnn(transformed_.transpose(1, 2)).transpose(1, 2))
        gate_x = torch.tanh(transformed_) * gate
        utterance_rep = torch.tanh(self.fc(torch.cat([utterance, gate_x], dim=-1)))
        invalid = (utterance_mask.unsqueeze(-1) <= 0)
        utterance_rep = utterance_rep.masked_fill(invalid, -1e4)
        utterance_rep = torch.max(utterance_rep, dim=1)[0]
        utterance_rep = self.dropout_in(utterance_rep)
        return utterance_rep


class BaseGateFusion(nn.Module):
    """Baseline fusion head (`fusionModule='c_gate'`) kept for compatibility."""
    def __init__(self, args):
        super().__init__()
        self.text_encoder = C_GATE(args.fusion_t_in, args.fusion_t_hid, args.fusion_gru_layers, args.fusion_drop)
        self.audio_encoder = C_GATE(args.fusion_a_in, args.fusion_a_hid, args.fusion_gru_layers, args.fusion_drop)
        self.vision_encoder = C_GATE(args.fusion_v_in, args.fusion_v_hid, args.fusion_gru_layers, args.fusion_drop)
        total_dim = args.fusion_t_hid + args.fusion_a_hid + args.fusion_v_hid
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(total_dim),
            nn.Linear(total_dim, args.cls_hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(args.cls_dropout),
            nn.Linear(args.cls_hidden_dim, 1),
        )

    def forward(self, text_x, audio_x, vision_x):
        text_x, text_mask = text_x[:2]
        audio_x, audio_mask = audio_x[:2]
        vision_x, vision_mask = vision_x[:2]
        text_rep = self.text_encoder(_to_BLD(text_x, text_mask), text_mask)
        audio_rep = self.audio_encoder(_to_BLD(audio_x, audio_mask), audio_mask)
        vision_rep = self.vision_encoder(_to_BLD(vision_x, vision_mask), vision_mask)
        utterance_rep = torch.cat((text_rep, audio_rep, vision_rep), dim=1)
        pred = self.classifier(utterance_rep)
        zero = pred.new_zeros(())
        return pred, zero


class SegmentURFusion(nn.Module):
    """
    Segment-level fusion used by CRI/UNC/FULL variants.

    UNC line:
    - Uses quality-aware dual uncertainty (`u_all`, `u_miss`).
    - Uses missing-only reliability (`rel_miss`) in gate scoring.
    - Uses missing/observed ratios to stabilize modality weighting across missing rates.
    """
    def __init__(self, args, use_cri=True, use_unc=True):
        super().__init__()
        self.args = args
        self.use_cri = use_cri
        self.use_unc = use_unc
        # Ablation-only branch; default full model is unchanged.
        self.disable_unc_in_fusion = bool(getattr(args, 'disable_unc_in_fusion', False))
        self.disable_obs_state_in_fusion = bool(
            getattr(args, 'disable_obs_state_in_fusion', False)
        )
        self.num_segments = int(getattr(args, 'ur_num_segments', 5))
        self.common_dim = int(getattr(args, 'ur_common_dim', args.dst_feature_dim_nheads[0] * 3))
        in_dim = args.fusion_t_in

        self.proj_t = nn.Linear(in_dim, self.common_dim)
        self.proj_a = nn.Linear(in_dim, self.common_dim)
        self.proj_v = nn.Linear(in_dim, self.common_dim)

        if self.use_cri:
            self.P_t = nn.Sequential(nn.Linear(self.common_dim * 2, self.common_dim), nn.LeakyReLU())
            self.P_a = nn.Sequential(nn.Linear(self.common_dim * 2, self.common_dim), nn.LeakyReLU())
            self.P_v = nn.Sequential(nn.Linear(self.common_dim * 2, self.common_dim), nn.LeakyReLU())

        # feat_norm / u_all / u_miss / rel_miss / missing_ratio / observed_ratio
        gate_in = 6
        hid = int(getattr(args, 'gate_hidden', 32))
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in, hid),
            nn.LeakyReLU(),
            nn.Linear(hid, 1),
        )

        self.obs_bias = float(getattr(args, 'obs_bias', 2.0))
        self.miss_penalty = float(getattr(args, 'miss_penalty', 0.5))
        self.ur_gate_temperature = max(
            1e-6,
            float(getattr(args, 'ur_gate_temperature', 1.0))
        )

        self.fused_encoder = C_GATE(self.common_dim, args.fusion_t_hid, max(1, args.fusion_gru_layers - 1), args.fusion_drop)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(args.fusion_t_hid),
            nn.Linear(args.fusion_t_hid, args.cls_hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(args.cls_dropout),
            nn.Linear(args.cls_hidden_dim, 1),
        )
        self.cos_eps = 1e-8

    @staticmethod
    def _unpack_x(x):
        """
        Unpack modality tuple with backward compatibility.

        Supported forms:
        - (seq, mask)
        - (seq, mask, u_miss)
        - (seq, mask, u_miss, keep_mask)
        - (seq, mask, u_all, u_miss, keep_mask)
        - (seq, mask, u_all, u_miss, rel_miss, keep_mask)
        """
        seq, mask = x[:2]
        u_all, u_miss, rel_miss, keep_mask = None, None, None, None

        if len(x) == 3:
            u_miss = x[2]
        elif len(x) == 4:
            u_miss = x[2]
            keep_mask = x[3]
        elif len(x) == 5:
            u_all = x[2]
            u_miss = x[3]
            keep_mask = x[4]
        elif len(x) >= 6:
            u_all = x[2]
            u_miss = x[3]
            rel_miss = x[4]
            keep_mask = x[5]

        if u_all is None and u_miss is not None:
            u_all = u_miss

        return seq, mask, u_all, u_miss, rel_miss, keep_mask

    def _segmentize(self, x):
        """
        Convert token-level inputs into segment-level features/statistics.

        Returns:
        - seg_seq: segment representations
        - seg_valid: segment validity mask
        - seg_u_all: uncertainty averaged on all valid positions
        - seg_u_miss: uncertainty averaged on missing positions
        - seg_rel_miss: reliability averaged on missing positions
        - seg_mr: missing ratio
        - seg_or: observed ratio
        """
        seq, mask, u_all, u_miss, rel_miss, keep_mask = self._unpack_x(x)
        seq = _to_BLD(seq, mask)
        mask = mask.float()

        seg_seq, seg_valid = _segment_reduce_seq(seq, mask, self.num_segments)

        if keep_mask is None:
            keep_mask = mask
            # Legacy fallback: when keep-mask is absent but missing-aware signals exist,
            # reduce them on valid positions to keep old behavior runnable.
            if (u_miss is not None) or (rel_miss is not None):
                miss_mask = mask
            else:
                miss_mask = torch.zeros_like(mask)
        else:
            keep_mask = keep_mask.float() * mask
            miss_mask = (mask - keep_mask).clamp(0.0, 1.0)

        seg_keep = _segment_reduce_scalar(keep_mask, mask, self.num_segments, fill_value=1.0, reduce_mask=mask)
        seg_mr = (1.0 - seg_keep).clamp(0.0, 1.0)
        seg_or = seg_keep.clamp(0.0, 1.0)

        seg_u_all = _segment_reduce_scalar(u_all, mask, self.num_segments, fill_value=0.0, reduce_mask=mask)
        seg_u_miss = _segment_reduce_scalar(u_miss, mask, self.num_segments, fill_value=0.0, reduce_mask=miss_mask)
        seg_rel_miss = _segment_reduce_scalar(rel_miss, mask, self.num_segments, fill_value=0.0, reduce_mask=miss_mask)

        return seg_seq, seg_valid, seg_u_all, seg_u_miss, seg_rel_miss, seg_mr, seg_or

    @staticmethod
    def _ensure_stat_shape(x, ref_like):
        if x is None:
            return torch.zeros_like(ref_like)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        return x.float()

    def _modality_scores(self, feat, u_all, u_miss, rel_miss, mr, obs, valid):
        """Compute per-segment modality score used by UNC soft weighting."""
        feat_norm = torch.norm(feat, p=2, dim=-1, keepdim=True) / (feat.size(-1) ** 0.5 + self.cos_eps)

        u_all = self._ensure_stat_shape(u_all, feat_norm)
        u_miss = self._ensure_stat_shape(u_miss, feat_norm)
        rel_miss = self._ensure_stat_shape(rel_miss, feat_norm)
        mr = self._ensure_stat_shape(mr, feat_norm)
        obs = self._ensure_stat_shape(obs, feat_norm)

        # if self.disable_unc_in_fusion:
        #     # Ablation-only branch; default full model is unchanged.
        #     u_all = torch.zeros_like(u_all)
        #     u_miss = torch.zeros_like(u_miss)
        #
        # gate_in = torch.cat([feat_norm, u_all, u_miss, rel_miss, mr, obs], dim=-1)
        if self.disable_unc_in_fusion:
            # Ablation-only branch; default full model is unchanged.
            u_all = torch.zeros_like(u_all)
            u_miss = torch.zeros_like(u_miss)

        if self.disable_obs_state_in_fusion:
            # Remove observation-state cues from both the learned gate
            # input and the explicit score correction.
            mr = torch.zeros_like(mr)
            obs = torch.zeros_like(obs)

        gate_in = torch.cat(
            [feat_norm, u_all, u_miss, rel_miss, mr, obs],
            dim=-1
        )
        score = self.gate_mlp(gate_in).squeeze(-1)

        score = score + self.obs_bias * obs.squeeze(-1) - self.miss_penalty * mr.squeeze(-1)
        score = score.masked_fill(valid <= 0, -1e4)
        return score

    def _masked_average(self, x_stack, valid_stack):
        denom = valid_stack.sum(dim=2, keepdim=True).clamp(min=1.0)
        return (x_stack * valid_stack.unsqueeze(-1)).sum(dim=2) / denom

    def forward(self, text_x, audio_x, vision_x):
        """
        Forward for segment-level fusion.

        `unc_seg` path (`use_unc=True, use_cri=False`) keeps UNC-only modulation.
        `full_seg` path (`use_unc=True, use_cri=True`) combines CRI residual + UNC gating.
        """
        t_seq, t_valid, t_u_all, t_u_miss, t_rel_miss, t_mr, t_or = self._segmentize(text_x)
        a_seq, a_valid, a_u_all, a_u_miss, a_rel_miss, a_mr, a_or = self._segmentize(audio_x)
        v_seq, v_valid, v_u_all, v_u_miss, v_rel_miss, v_mr, v_or = self._segmentize(vision_x)

        p_t = self.proj_t(t_seq)
        p_a = self.proj_a(a_seq)
        p_v = self.proj_v(v_seq)

        valid_stack = torch.stack([t_valid, a_valid, v_valid], dim=2)
        p_stack = torch.stack([p_t, p_a, p_v], dim=2)

        if self.use_cri:
            z_inv = self._masked_average(p_stack, valid_stack)
            s_t = self.P_t(torch.cat([p_t, z_inv], dim=-1))
            s_a = self.P_a(torch.cat([p_a, z_inv], dim=-1))
            s_v = self.P_v(torch.cat([p_v, z_inv], dim=-1))
            r_t = p_t - s_t
            r_a = p_a - s_a
            r_v = p_v - s_v

            def _cos_loss(r, z, valid):
                cos = F.cosine_similarity(r, z, dim=-1, eps=self.cos_eps).abs()
                cos = cos * valid
                return cos.sum() / valid.sum().clamp(min=1.0)

            decor_loss = (
                _cos_loss(r_t, z_inv, t_valid)
                + _cos_loss(r_a, z_inv, a_valid)
                + _cos_loss(r_v, z_inv, v_valid)
            ) / 3.0

            if self.use_unc:
                score_t = self._modality_scores(r_t, t_u_all, t_u_miss, t_rel_miss, t_mr, t_or, t_valid)
                score_a = self._modality_scores(r_a, a_u_all, a_u_miss, a_rel_miss, a_mr, a_or, a_valid)
                score_v = self._modality_scores(r_v, v_u_all, v_u_miss, v_rel_miss, v_mr, v_or, v_valid)
                score_stack = torch.stack([score_t, score_a, score_v], dim=2) / self.ur_gate_temperature
                alpha = torch.softmax(score_stack, dim=2)
                r_stack = torch.stack([r_t, r_a, r_v], dim=2)
                fused_seq = z_inv + (alpha.unsqueeze(-1) * r_stack).sum(dim=2)
            else:
                r_stack = torch.stack([r_t, r_a, r_v], dim=2)
                fused_seq = z_inv + self._masked_average(r_stack, valid_stack)
        else:
            decor_loss = p_t.new_zeros(())
            if self.use_unc:
                score_t = self._modality_scores(p_t, t_u_all, t_u_miss, t_rel_miss, t_mr, t_or, t_valid)
                score_a = self._modality_scores(p_a, a_u_all, a_u_miss, a_rel_miss, a_mr, a_or, a_valid)
                score_v = self._modality_scores(p_v, v_u_all, v_u_miss, v_rel_miss, v_mr, v_or, v_valid)
                score_stack = torch.stack([score_t, score_a, score_v], dim=2) / self.ur_gate_temperature
                alpha = torch.softmax(score_stack, dim=2)
                fused_seq = (alpha.unsqueeze(-1) * p_stack).sum(dim=2)
            else:
                fused_seq = self._masked_average(p_stack, valid_stack)

        fused_mask = ((t_valid + a_valid + v_valid) > 0).float()
        fused_rep = self.fused_encoder(fused_seq, fused_mask)
        pred = self.classifier(fused_rep)
        return pred, decor_loss


MODULE_MAP = {
    'c_gate': lambda args: BaseGateFusion(args),
    'cri_seg': lambda args: SegmentURFusion(args, use_cri=True, use_unc=False),
    'unc_seg': lambda args: SegmentURFusion(args, use_cri=False, use_unc=True),
    'full_seg': lambda args: SegmentURFusion(args, use_cri=True, use_unc=True),
}


class Fusion(nn.Module):
    """Factory wrapper preserving historical fusion module names."""
    def __init__(self, args):
        super().__init__()
        if args.fusionModule not in MODULE_MAP:
            raise ValueError(f'Unsupported fusionModule: {args.fusionModule}')
        self.Model = MODULE_MAP[args.fusionModule](args)

    def forward(self, text_x, audio_x, vision_x):
        return self.Model(text_x, audio_x, vision_x)
