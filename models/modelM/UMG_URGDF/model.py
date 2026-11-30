import torch
import torch.nn.functional as F
from torch import nn

from .alignment import Alignment
from .generator_ur import Generator
from .fusion_ur import Fusion
from .Utils import SMLossAVT
from models.subNets.BertTextEncoder import BertTextEncoder

"""Main model implementation for UMG-URGDF."""


class CMD(nn.Module):
    """Central moment discrepancy helper used in optional reconstruction similarity."""
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2, n_moments=3):
        x1 = x1.view(-1, x1.shape[-1])
        x2 = x2.view(-1, x2.shape[-1])
        mx1 = torch.mean(x1, 0)
        mx2 = torch.mean(x2, 0)
        sx1 = x1 - mx1
        sx2 = x2 - mx2

        terms = [self.matchnorm(mx1, mx2)]
        for i in range(n_moments - 1):
            terms.append(self.scm(sx1, sx2, i + 2))

        scms = terms[0]
        for t in terms[1:]:
            scms = scms + t
        return scms

    def matchnorm(self, x1, x2):
        return torch.sqrt(torch.sum(torch.pow(x1 - x2, 2)) + 1e-12)

    def scm(self, sx1, sx2, k):
        return self.matchnorm(torch.mean(torch.pow(sx1, k), 0), torch.mean(torch.pow(sx2, k), 0))


def _to_BLD(x, mask_BL=None):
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


class RECLoss(nn.Module):
    """
    Reconstruction loss wrapper for generator outputs.

    UNC path:
    - If prediction is `(mu, logvar)`, use heteroscedastic NLL.
    Other paths:
    - Keep historical MSE/CMD/SmoothL1 combinations.
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.eps = 1e-6
        self.smooth_l1 = nn.SmoothL1Loss(reduction='sum')
        self.mse = nn.MSELoss(reduction='sum')
        self.cmd = CMD()

    def _expand_mask(self, target, mask):
        mask = mask.float()
        if target.dim() == 3 and target.shape[0] == mask.shape[1] and target.shape[1] == mask.shape[0]:
            target = target.permute(1, 0, 2).contiguous()
        mask3 = mask.unsqueeze(-1).expand(target.shape[0], target.shape[1], target.shape[2])
        return target, mask3

    def forward(self, pred, target, mask):
        target, mask3 = self._expand_mask(target, mask)
        denom = mask3.sum().clamp(min=1.0)

        if isinstance(pred, tuple):
            mu, logvar = pred
            if mu.dim() == 3 and mu.shape[0] == mask.shape[1] and mu.shape[1] == mask.shape[0]:
                mu = mu.permute(1, 0, 2).contiguous()
                logvar = logvar.permute(1, 0, 2).contiguous()
            diff2 = torch.pow(mu - target, 2)
            nll = 0.5 * (logvar + diff2 / torch.exp(logvar).clamp(min=self.eps))
            return (nll * mask3).sum() / denom

        if pred.dim() == 3 and pred.shape[0] == mask.shape[1] and pred.shape[1] == mask.shape[0]:
            pred = pred.permute(1, 0, 2).contiguous()

        masked_pred = pred * mask3
        masked_target = target * mask3

        if self.args.recloss_type == 'MSELoss':
            return self.mse(masked_pred, masked_target) / denom

        if self.args.recloss_type == 'cmd':
            return self.cmd(masked_pred, masked_target) / denom

        if self.args.recloss_type == 'combine':
            loss = self.smooth_l1(masked_pred, masked_target) / denom
            weight_sim = float(getattr(self.args, 'weight_sim_loss', 0.0))
            if weight_sim != 0.0:
                loss = loss + weight_sim * self.cmd(masked_pred, masked_target) / denom
            return loss

        return self.smooth_l1(masked_pred, masked_target) / denom


class UMG_URGDF(nn.Module):
    """
    UMG-URGDF main network with UNC and optional UR-Attention extensions.

    Naming:
    - Public model name: UMG-URGDF

    UNC main line:
    1) generator outputs `(mu, logvar)`,
    2) reconstruction uses heteroscedastic NLL on missing positions,
    3) dual uncertainty (`u_all`, `u_miss`) feeds segment fusion,
    4) reliability contributes via missing-only `rel_miss`.

    UR-Attention main line:
    1) reliability heads are produced in alignment module,
    2) reliability travels through `rel_info` return chain,
    3) soft keep-mask is used (observed tokens forced to reliability 1 there),
    4) rel_align_loss is available but disabled by default (`ur_attn_lambda_align=0`).
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.d_out = args.d_out

        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_bert_finetune)
        self.align_subnet = Alignment(args)
        self.sm_loss_func = SMLossAVT("gau", "vec")

        if not args.without_generator:
            self.generator_t = Generator(args, modality='text')
            self.generator_a = Generator(args, modality='audio')
            self.generator_v = Generator(args, modality='vision')
            self.gen_loss = RECLoss(args)
            proj_in = args.dst_feature_dim_nheads[0] * 3
            self.fc_t = nn.Linear(proj_in, self.d_out)
            self.fc_a = nn.Linear(proj_in, self.d_out)
            self.fc_v = nn.Linear(proj_in, self.d_out)

        args.fusion_t_in = args.fusion_a_in = args.fusion_v_in = args.dst_feature_dim_nheads[0] * 3
        self.fusion_subnet = Fusion(args)
        self.latest_aux = {
            'RelAlignLoss': 0.0,
            'RelText': 0.0, 'RelAudio': 0.0, 'RelVision': 0.0,
            'RelTextMiss': 0.0, 'RelAudioMiss': 0.0, 'RelVisionMiss': 0.0,
            'UncText': 0.0, 'UncAudio': 0.0, 'UncVision': 0.0,
            'UncTextAll': 0.0, 'UncAudioAll': 0.0, 'UncVisionAll': 0.0,
            'UsedProxyRel': 0.0,
        }

    def _sm_loss(self, text_h_g, audio_h_g, vision_h_g, text_mask, audio_mask, vision_mask):
        """Auxiliary modality consistency term for generator training."""
        text_h_g = _to_BLD(text_h_g, text_mask)
        audio_h_g = _to_BLD(audio_h_g, audio_mask)
        vision_h_g = _to_BLD(vision_h_g, vision_mask)

        T = self.fc_t(text_h_g) * text_mask.float().unsqueeze(-1)
        A = self.fc_a(audio_h_g) * audio_mask.float().unsqueeze(-1)
        V = self.fc_v(vision_h_g) * vision_mask.float().unsqueeze(-1)

        if T.shape == A.shape == V.shape:
            return self.sm_loss_func((V, A, T))
        return T.new_zeros(())

    @staticmethod
    def _uncertainty_from_pred(pred, mask):
        """Convert `(mu, logvar)` to token uncertainty scale."""
        if not isinstance(pred, tuple):
            return None
        _, logvar = pred
        if logvar.dim() == 3 and logvar.shape[0] == mask.shape[1] and logvar.shape[1] == mask.shape[0]:
            logvar = logvar.permute(1, 0, 2).contiguous()
        return torch.exp(0.5 * logvar).mean(dim=-1)

    @staticmethod
    def _missing_aware_uncertainty(u, miss_mask):
        """Retain uncertainty only at missing positions."""
        if u is None:
            return None
        return u * miss_mask.float()

    @staticmethod
    def _all_valid_uncertainty(u, valid_mask):
        """Retain uncertainty on all valid (non-padding) positions."""
        if u is None:
            return None
        return u * valid_mask.float()

    @staticmethod
    def _missing_aware_reliability(rel, miss_mask):
        """
        Keep reliability only on missing positions.

        Observed regions are usually reliability-saturated in UR-Attention, so using
        missing-only reliability avoids redundant gating signals with observed ratio.
        """
        if rel is None:
            return None
        return rel * miss_mask.float()

    @staticmethod
    def _safe_mean(x, mask=None):
        if x is None:
            return 0.0
        if mask is None:
            return float(x.mean().item())
        m = mask.float()
        denom = m.sum().clamp(min=1.0)
        return float(((x * m).sum() / denom).item())

    def _proxy_reliability(self, h, mask):
        """Fallback reliability proxy when explicit reliability head is unavailable."""
        if h is None:
            return None
        score = torch.norm(h, dim=-1)
        score = score / score.mean(dim=1, keepdim=True).clamp(min=1e-6)
        rel = torch.sigmoid(score - 1.0)
        return rel * mask.float()

    def _extract_rel_info(self):
        """Extract reliability tensors from multiple compatibility field names."""
        align_model = getattr(self.align_subnet, 'Model', self.align_subnet)

        if hasattr(align_model, 'latest_rel_info') and isinstance(align_model.latest_rel_info, dict):
            info = align_model.latest_rel_info
            return info.get('text'), info.get('audio'), info.get('vision')

        for name in ['last_rel_info', 'rel_info']:
            info = getattr(align_model, name, None)
            if isinstance(info, dict):
                return info.get('text'), info.get('audio'), info.get('vision')

        rel_t = getattr(align_model, 'last_rel_l', None)
        rel_a = getattr(align_model, 'last_rel_a', None)
        rel_v = getattr(align_model, 'last_rel_v', None)
        return rel_t, rel_a, rel_v

    def _rel_align_loss(self, rel, unc, valid_mask):
        """Optional regularizer: reliability should align with uncertainty-derived target."""
        if rel is None or unc is None or valid_mask is None:
            device = next(self.parameters()).device
            return torch.zeros((), device=device)

        beta = float(getattr(self.args, 'ur_attn_beta', 1.0))
        target = torch.exp(-beta * unc.detach())
        mask = valid_mask.float()
        denom = mask.sum().clamp(min=1.0)
        return (torch.abs(rel - target) * mask).sum() / denom

    def forward(self, text, audio, vision):
        text, text_m, keep_mask_t = text
        audio, audio_m, audio_mask, keep_mask_a = audio
        vision, vision_m, vision_mask, keep_mask_v = vision

        text_mask = text[:, 1, :]

        text_m = self.text_model(text_m)
        text = self.text_model(text)

        align_out = self.align_subnet(
            text_m, audio_m, vision_m,
            keep_mask_t.float(), keep_mask_a.float(), keep_mask_v.float()
        )
        if isinstance(align_out, tuple) and len(align_out) == 7 and isinstance(align_out[-1], dict):
            text_h, audio_h, vision_h, text_h_g, audio_h_g, vision_h_g, rel_info = align_out
        else:
            text_h, audio_h, vision_h, text_h_g, audio_h_g, vision_h_g = align_out
            rel_info = None

        if self.args.without_generator:
            # True w/o UMG:
            # remove generator heads and reconstruction loss while retaining
            # observation-state, missing-ratio, feature-support, and reliability cues.

            miss_t = (text_mask.float() - keep_mask_t.float()).clamp(0.0, 1.0)
            miss_a = (audio_mask.float() - keep_mask_a.float()).clamp(0.0, 1.0)
            miss_v = (vision_mask.float() - keep_mask_v.float()).clamp(0.0, 1.0)

            rel_t, rel_a, rel_v = (None, None, None)

            if isinstance(rel_info, dict):
                rel_t = rel_info.get('text', None)
                rel_a = rel_info.get('audio', None)
                rel_v = rel_info.get('vision', None)

            if rel_t is None or rel_a is None or rel_v is None:
                ext_t, ext_a, ext_v = self._extract_rel_info()
                rel_t = rel_t if rel_t is not None else ext_t
                rel_a = rel_a if rel_a is not None else ext_a
                rel_v = rel_v if rel_v is not None else ext_v

            text_h_bld = _to_BLD(text_h, text_mask)
            audio_h_bld = _to_BLD(audio_h, audio_mask)
            vision_h_bld = _to_BLD(vision_h, vision_mask)

            used_proxy = 0.0

            if rel_t is None:
                rel_t = self._proxy_reliability(text_h_bld, text_mask)
                used_proxy = 1.0

            if rel_a is None:
                rel_a = self._proxy_reliability(audio_h_bld, audio_mask)
                used_proxy = 1.0

            if rel_v is None:
                rel_v = self._proxy_reliability(vision_h_bld, vision_mask)
                used_proxy = 1.0

            rel_t_miss = self._missing_aware_reliability(rel_t, miss_t)
            rel_a_miss = self._missing_aware_reliability(rel_a, miss_a)
            rel_v_miss = self._missing_aware_reliability(rel_v, miss_v)

            # UMG-derived uncertainty is absent, while non-UMG gate inputs remain.
            zero_u_t = torch.zeros_like(text_mask.float())
            zero_u_a = torch.zeros_like(audio_mask.float())
            zero_u_v = torch.zeros_like(vision_mask.float())

            fusion_out = self.fusion_subnet(
                (
                    text_h,
                    text_mask,
                    zero_u_t,
                    zero_u_t,
                    rel_t_miss,
                    keep_mask_t.float(),
                ),
                (
                    audio_h,
                    audio_mask,
                    zero_u_a,
                    zero_u_a,
                    rel_a_miss,
                    keep_mask_a.float(),
                ),
                (
                    vision_h,
                    vision_mask,
                    zero_u_v,
                    zero_u_v,
                    rel_v_miss,
                    keep_mask_v.float(),
                ),
            )

            if isinstance(fusion_out, tuple):
                pred, decor_loss = fusion_out
            else:
                pred = fusion_out
                decor_loss = pred.new_zeros(())

            zero = pred.new_zeros(())

            self.latest_aux = {
                'RelAlignLoss': 0.0,
                'RelText': self._safe_mean(rel_t, text_mask.float()),
                'RelAudio': self._safe_mean(rel_a, audio_mask.float()),
                'RelVision': self._safe_mean(rel_v, vision_mask.float()),
                'RelTextMiss': self._safe_mean(rel_t_miss, miss_t),
                'RelAudioMiss': self._safe_mean(rel_a_miss, miss_a),
                'RelVisionMiss': self._safe_mean(rel_v_miss, miss_v),
                'UncText': 0.0,
                'UncAudio': 0.0,
                'UncVision': 0.0,
                'UncTextAll': 0.0,
                'UncAudioAll': 0.0,
                'UncVisionAll': 0.0,
                'UsedProxyRel': used_proxy,
            }

            return pred, zero, decor_loss, zero

        # if self.args.without_generator:
        #     pred, decor_loss = self.fusion_subnet(
        #         (text_h, text_mask),
        #         (audio_h, audio_mask),
        #         (vision_h, vision_mask),
        #     )
        #     zero = torch.zeros((), device=text_mask.device)
        #     self.latest_aux = {
        #         'RelAlignLoss': 0.0,
        #         'RelText': 0.0, 'RelAudio': 0.0, 'RelVision': 0.0,
        #         'RelTextMiss': 0.0, 'RelAudioMiss': 0.0, 'RelVisionMiss': 0.0,
        #         'UncText': 0.0, 'UncAudio': 0.0, 'UncVision': 0.0,
        #         'UncTextAll': 0.0, 'UncAudioAll': 0.0, 'UncVisionAll': 0.0,
        #         'UsedProxyRel': 0.0,
        #     }
        #     return pred, zero, decor_loss, zero

        pred_t = self.generator_t(text_h_g)
        pred_a = self.generator_a(audio_h_g)
        pred_v = self.generator_v(vision_h_g)

        loss_sm = self._sm_loss(text_h_g, audio_h_g, vision_h_g, text_mask, audio_mask, vision_mask)

        miss_t = (text_mask.float() - keep_mask_t.float()).clamp(0.0, 1.0)
        miss_a = (audio_mask.float() - keep_mask_a.float()).clamp(0.0, 1.0)
        miss_v = (vision_mask.float() - keep_mask_v.float()).clamp(0.0, 1.0)

        text_gen_loss = self.gen_loss(pred_t, text, miss_t)
        audio_gen_loss = self.gen_loss(pred_a, audio, miss_a)
        vision_gen_loss = self.gen_loss(pred_v, vision, miss_v)

        u_t = self._uncertainty_from_pred(pred_t, text_mask)
        u_a = self._uncertainty_from_pred(pred_a, audio_mask)
        u_v = self._uncertainty_from_pred(pred_v, vision_mask)

        if getattr(self.args, 'disable_unc_generation', False):
            # Ablation-only branch; default full model is unchanged.
            u_t = torch.zeros_like(text_mask.float())
            u_a = torch.zeros_like(audio_mask.float())
            u_v = torch.zeros_like(vision_mask.float())

        # Dual uncertainty: quality over all valid regions + missing-focused robustness.
        u_t_all = self._all_valid_uncertainty(u_t, text_mask)
        u_a_all = self._all_valid_uncertainty(u_a, audio_mask)
        u_v_all = self._all_valid_uncertainty(u_v, vision_mask)

        u_t_miss = self._missing_aware_uncertainty(u_t, miss_t)
        u_a_miss = self._missing_aware_uncertainty(u_a, miss_a)
        u_v_miss = self._missing_aware_uncertainty(u_v, miss_v)

        raw_gen_loss = (
            self.args.weight_gen_loss[0] * text_gen_loss
            + self.args.weight_gen_loss[1] * audio_gen_loss
            + self.args.weight_gen_loss[2] * vision_gen_loss
            + 0.001 * loss_sm
        )
        lambda_gen = float(getattr(self.args, 'lambda_gen', 1.0))
        gen_loss = lambda_gen * raw_gen_loss

        rel_t, rel_a, rel_v = (None, None, None)
        if isinstance(rel_info, dict):
            rel_t = rel_info.get('text', None)
            rel_a = rel_info.get('audio', None)
            rel_v = rel_info.get('vision', None)

        if rel_t is None or rel_a is None or rel_v is None:
            ext_t, ext_a, ext_v = self._extract_rel_info()
            rel_t = rel_t if rel_t is not None else ext_t
            rel_a = rel_a if rel_a is not None else ext_a
            rel_v = rel_v if rel_v is not None else ext_v

        text_h_bld = _to_BLD(text_h, text_mask)
        audio_h_bld = _to_BLD(audio_h, audio_mask)
        vision_h_bld = _to_BLD(vision_h, vision_mask)

        used_proxy = 0.0
        if rel_t is None:
            rel_t = self._proxy_reliability(text_h_bld, text_mask)
            used_proxy = 1.0
        if rel_a is None:
            rel_a = self._proxy_reliability(audio_h_bld, audio_mask)
            used_proxy = 1.0
        if rel_v is None:
            rel_v = self._proxy_reliability(vision_h_bld, vision_mask)
            used_proxy = 1.0

        # Missing-only reliability is explicitly injected into fusion scoring.
        rel_t_miss = self._missing_aware_reliability(rel_t, miss_t)
        rel_a_miss = self._missing_aware_reliability(rel_a, miss_a)
        rel_v_miss = self._missing_aware_reliability(rel_v, miss_v)

        fusion_out = self.fusion_subnet(
            (text_h, text_mask, u_t_all, u_t_miss, rel_t_miss, keep_mask_t.float()),
            (audio_h, audio_mask, u_a_all, u_a_miss, rel_a_miss, keep_mask_a.float()),
            (vision_h, vision_mask, u_v_all, u_v_miss, rel_v_miss, keep_mask_v.float()),
        )

        if isinstance(fusion_out, tuple):
            pred, decor_loss = fusion_out
        else:
            pred = fusion_out
            decor_loss = pred.new_zeros(())

        # Keep rel_align monitoring behavior on observed regions for compatibility.
        rel_t_obs = rel_t * keep_mask_t.float() if rel_t is not None else None
        rel_a_obs = rel_a * keep_mask_a.float() if rel_a is not None else None
        rel_v_obs = rel_v * keep_mask_v.float() if rel_v is not None else None

        raw_rel_align_loss = (
            self._rel_align_loss(rel_t_obs, u_t, keep_mask_t.float())
            + self._rel_align_loss(rel_a_obs, u_a, keep_mask_a.float())
            + self._rel_align_loss(rel_v_obs, u_v, keep_mask_v.float())
        ) / 3.0

        # Main default keeps this term disabled (lambda=0), mainly for monitoring.
        lambda_align = float(getattr(self.args, 'ur_attn_lambda_align', 0.0))
        rel_align_loss = lambda_align * raw_rel_align_loss

        self.latest_aux = {
            'RelAlignLoss': float(rel_align_loss.item()),
            'RelText': self._safe_mean(rel_t_obs, keep_mask_t.float()),
            'RelAudio': self._safe_mean(rel_a_obs, keep_mask_a.float()),
            'RelVision': self._safe_mean(rel_v_obs, keep_mask_v.float()),
            'RelTextMiss': self._safe_mean(rel_t_miss, miss_t),
            'RelAudioMiss': self._safe_mean(rel_a_miss, miss_a),
            'RelVisionMiss': self._safe_mean(rel_v_miss, miss_v),
            'UncTextAll': self._safe_mean(u_t_all, text_mask.float()),
            'UncAudioAll': self._safe_mean(u_a_all, audio_mask.float()),
            'UncVisionAll': self._safe_mean(u_v_all, vision_mask.float()),
            'UncText': self._safe_mean(u_t_miss, miss_t),
            'UncAudio': self._safe_mean(u_a_miss, miss_a),
            'UncVision': self._safe_mean(u_v_miss, miss_v),
            'UsedProxyRel': used_proxy,
        }

        return pred, gen_loss, decor_loss, rel_align_loss


