import torch
from torch import nn
import torch.nn.functional as F
from models.subNets.transformers_encoder.transformer import TransformerEncoder

"""
Alignment modules for UMG-URGDF.

Current extension:
- Optional UR-Attention reliability heads (`use_ur_attn`).
- Reliability info is exported through `latest_rel_info` and forward return chain.

"""


class CM_ATTN(nn.Module):
    """
    Cross-modal alignment backbone.

    When `use_ur_attn=True`, each modality has a token reliability head and its
    reliability is converted to attention-key bias for cross-modal attention.
    """
    def __init__(self, args):
        super(CM_ATTN, self).__init__()
        self.seq_lens = args.seq_lens
        dst_feature_dims, nheads = args.dst_feature_dim_nheads
        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d_l = self.d_a = self.d_v = dst_feature_dims
        args.generator_in = (dst_feature_dims * 2, dst_feature_dims * 2, dst_feature_dims * 2)
        self.num_heads = nheads
        self.layers = args.nlevels
        self.attn_dropout = args.attn_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.text_dropout = args.text_dropout
        self.attn_mask = args.attn_mask

        self.use_ur_attn = bool(getattr(args, 'use_ur_attn', False))
        self.ur_attn_bias_lambda = float(getattr(args, 'ur_attn_bias_lambda', 1.0))
        self.ur_attn_eps = float(getattr(args, 'ur_attn_eps', 1e-6))
        self.ur_attn_only_crossmodal = bool(getattr(args, 'ur_attn_only_crossmodal', True))

        self.proj_l = nn.Conv1d(
            self.orig_d_l, self.d_l,
            kernel_size=args.conv1d_kernel_size_l,
            padding=(args.conv1d_kernel_size_l - 1) // 2,
            bias=False,
        )
        self.proj_a = nn.Conv1d(
            self.orig_d_a, self.d_a,
            kernel_size=args.conv1d_kernel_size_a,
            padding=(args.conv1d_kernel_size_a - 1) // 2,
            bias=False,
        )
        self.proj_v = nn.Conv1d(
            self.orig_d_v, self.d_v,
            kernel_size=args.conv1d_kernel_size_v,
            padding=(args.conv1d_kernel_size_v - 1) // 2,
            bias=False,
        )

        if self.use_ur_attn:
            self.rel_head_l = nn.Linear(self.d_l, 1)
            self.rel_head_a = nn.Linear(self.d_a, 1)
            self.rel_head_v = nn.Linear(self.d_v, 1)
        else:
            self.rel_head_l = None
            self.rel_head_a = None
            self.rel_head_v = None

        self.trans_l_with_a = self.get_network(self_type='la')
        self.trans_l_with_v = self.get_network(self_type='lv')
        self.trans_a_with_l = self.get_network(self_type='al')
        self.trans_a_with_v = self.get_network(self_type='av')
        self.trans_v_with_l = self.get_network(self_type='vl')
        self.trans_v_with_a = self.get_network(self_type='va')
        self.trans_l_mem = self.get_network(self_type='l_mem', layers=3)
        self.trans_a_mem = self.get_network(self_type='a_mem', layers=3)
        self.trans_v_mem = self.get_network(self_type='v_mem', layers=3)
        self.trans_l_final = self.get_network(self_type='l_final', layers=3)
        self.trans_a_final = self.get_network(self_type='a_final', layers=3)
        self.trans_v_final = self.get_network(self_type='v_final', layers=3)

        self.latest_rel_info = {'text': None, 'audio': None, 'vision': None}
        self.last_rel_l = None
        self.last_rel_a = None
        self.last_rel_v = None

    def get_network(self, self_type='l', layers=-1):
        if self_type in ['l', 'al', 'vl']:
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_l, self.attn_dropout, self.num_heads, True
        elif self_type in ['a', 'la', 'va']:
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_a, self.attn_dropout_a, self.num_heads, True
        elif self_type in ['v', 'lv', 'av']:
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_v, self.attn_dropout_v, self.num_heads, True
        elif self_type == 'l_mem':
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_l, self.attn_dropout, self.num_heads, True
        elif self_type == 'a_mem':
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_a, self.attn_dropout, self.num_heads, True
        elif self_type == 'v_mem':
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_v, self.attn_dropout, self.num_heads, True
        elif self_type == 'l_final':
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_l * 3, self.attn_dropout, self.num_heads, False
        elif self_type == 'a_final':
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_a * 3, self.attn_dropout_a, self.num_heads, False
        elif self_type == 'v_final':
            embed_dim, attn_dropout, num_heads, position_embedding = self.d_v * 3, self.attn_dropout_v, self.num_heads, False
        else:
            raise ValueError('Unknown network type')

        return TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            layers=max(self.layers, layers),
            attn_dropout=attn_dropout,
            relu_dropout=self.relu_dropout,
            res_dropout=self.res_dropout,
            embed_dropout=self.embed_dropout,
            attn_mask=self.attn_mask,
            position_embedding=position_embedding,
        )

    def _token_reliability(self, proj_x, rel_head):
        """
        proj_x: [seq_len, batch, dim]
        return: [batch, seq_len]
        """
        if (not self.use_ur_attn) or (rel_head is None):
            return None

        rel = torch.sigmoid(rel_head(proj_x))  # [seq_len, batch, 1]
        rel = rel.squeeze(-1).transpose(0, 1)  # [batch, seq_len]
        return rel

    def _build_key_rel_bias(self, rel_key, tgt_len):
        """
        rel_key: [batch, key_len]
        return : [batch, tgt_len, key_len]
        """
        if (not self.use_ur_attn) or (rel_key is None):
            return None

        key_rel = torch.clamp(rel_key, min=self.ur_attn_eps, max=1.0)  # [batch, key_len]
        bias = self.ur_attn_bias_lambda * torch.log(key_rel)  # [batch, key_len]
        bias = bias.unsqueeze(1).expand(-1, tgt_len, -1).contiguous()  # [batch, tgt_len, key_len]
        return bias

    def forward(self, text, audio, vision, keep_mask_t=None, keep_mask_a=None, keep_mask_v=None):
        """
        Forward alignment and optionally export modality reliability maps.

        Soft keep-mask idea:
        - observed tokens (keep_mask==1) are forced to reliability 1.0,
        - missing tokens keep learned soft reliability in (0, 1),
        so reliability can down-weight uncertain imputed regions without hard cutoff.
        """
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training)
        x_a = audio.transpose(1, 2)
        x_v = vision.transpose(1, 2)

        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

        proj_x_a = proj_x_a.permute(2, 0, 1)
        proj_x_v = proj_x_v.permute(2, 0, 1)
        proj_x_l = proj_x_l.permute(2, 0, 1)

        rel_l = self._token_reliability(proj_x_l, self.rel_head_l)
        rel_a = self._token_reliability(proj_x_a, self.rel_head_a)
        rel_v = self._token_reliability(proj_x_v, self.rel_head_v)

        if rel_l is not None and keep_mask_t is not None:
            km_t = keep_mask_t.to(rel_l.device).float()
            rel_l = km_t + (1.0 - km_t) * rel_l

        if rel_a is not None and keep_mask_a is not None:
            km_a = keep_mask_a.to(rel_a.device).float()
            rel_a = km_a + (1.0 - km_a) * rel_a

        if rel_v is not None and keep_mask_v is not None:
            km_v = keep_mask_v.to(rel_v.device).float()
            rel_v = km_v + (1.0 - km_v) * rel_v

        bias_l_from_a = self._build_key_rel_bias(rel_a, tgt_len=proj_x_l.size(0))
        bias_l_from_v = self._build_key_rel_bias(rel_v, tgt_len=proj_x_l.size(0))
        bias_a_from_l = self._build_key_rel_bias(rel_l, tgt_len=proj_x_a.size(0))
        bias_a_from_v = self._build_key_rel_bias(rel_v, tgt_len=proj_x_a.size(0))
        bias_v_from_l = self._build_key_rel_bias(rel_l, tgt_len=proj_x_v.size(0))
        bias_v_from_a = self._build_key_rel_bias(rel_a, tgt_len=proj_x_v.size(0))

        h_l = self.trans_l_mem(proj_x_l)
        h_l_with_as = self.trans_l_with_a(proj_x_l, proj_x_a, proj_x_a, rel_bias=bias_l_from_a)
        h_l_with_vs = self.trans_l_with_v(proj_x_l, proj_x_v, proj_x_v, rel_bias=bias_l_from_v)
        h_ls = torch.cat([h_l, h_l_with_as, h_l_with_vs], dim=2)
        h_ls_n = self.trans_l_final(h_ls).transpose(0, 1)

        h_a = self.trans_a_mem(proj_x_a)
        h_a_with_ls = self.trans_a_with_l(proj_x_a, proj_x_l, proj_x_l, rel_bias=bias_a_from_l)
        h_a_with_vs = self.trans_a_with_v(proj_x_a, proj_x_v, proj_x_v, rel_bias=bias_a_from_v)
        h_as = torch.cat([h_a, h_a_with_ls, h_a_with_vs], dim=2)
        h_as_n = self.trans_a_final(h_as).transpose(0, 1)

        h_v = self.trans_v_mem(proj_x_v)
        h_v_with_ls = self.trans_v_with_l(proj_x_v, proj_x_l, proj_x_l, rel_bias=bias_v_from_l)
        h_v_with_as = self.trans_v_with_a(proj_x_v, proj_x_a, proj_x_a, rel_bias=bias_v_from_a)
        h_vs = torch.cat([h_v, h_v_with_ls, h_v_with_as], dim=2)
        h_vs_n = self.trans_v_final(h_vs).transpose(0, 1)

        self.latest_rel_info = {
            'text': rel_l,
            'audio': rel_a,
            'vision': rel_v,
        }
        self.last_rel_l = rel_l
        self.last_rel_a = rel_a
        self.last_rel_v = rel_v

        return (
            h_ls.transpose(0, 1),
            h_as.transpose(0, 1),
            h_vs.transpose(0, 1),
            h_ls_n,
            h_as_n,
            h_vs_n,
            self.latest_rel_info,
        )


MODULE_MAP = {
    'crossmodal_attn': CM_ATTN,
}


class Alignment(nn.Module):
    """Factory wrapper preserving `alignmentModule` external key names."""
    def __init__(self, args):
        super(Alignment, self).__init__()
        select_model = MODULE_MAP[args.alignmentModule]
        self.Model = select_model(args)

    def forward(self, text, audio, vision, keep_mask_t=None, keep_mask_a=None, keep_mask_v=None):
        return self.Model(text, audio, vision, keep_mask_t, keep_mask_a, keep_mask_v)
