import torch
from torch import nn


def _get_modality_dims(args, modality):
    """Return `(in_dim, out_dim)` for the selected modality branch."""
    if modality == 'text':
        return args.dst_feature_dim_nheads[0] * 3, args.feature_dims[0]
    if modality == 'audio':
        return args.dst_feature_dim_nheads[0] * 3, args.feature_dims[1]
    if modality == 'vision':
        return args.dst_feature_dim_nheads[0] * 3, args.feature_dims[2]
    raise ValueError(f'Unknown modality: {modality}')


class LinearTrans(nn.Module):
    """Deterministic generator head used by baseline/CRI branches."""
    def __init__(self, args, modality='text'):
        super().__init__()
        in_dim, out_dim = _get_modality_dims(args, modality)
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.linear(x)


class LinearTransUnc(nn.Module):
    """
    UNC generator head that outputs `(mu, logvar)` for heteroscedastic NLL.

    `logvar` is clipped by `logvar_clip` for numerical stability.
    """
    def __init__(self, args, modality='text'):
        super().__init__()
        in_dim, out_dim = _get_modality_dims(args, modality)

        self.out_dim = out_dim
        self.logvar_clip = float(getattr(args, 'logvar_clip', 4.0))
        # Ablation-only branch; default full model is unchanged.
        self.disable_unc_generation = bool(getattr(args, 'disable_unc_generation', False))
        hidden = max(in_dim, min(512, out_dim))

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim * 2)
        )

    def forward(self, x):
        y = self.net(x)
        mu = y[..., :self.out_dim]
        logvar = y[..., self.out_dim:]
        if self.disable_unc_generation:
            # Ablation-only branch; default full model is unchanged.
            logvar = torch.zeros_like(logvar)
        else:
            logvar = torch.clamp(logvar, -self.logvar_clip, self.logvar_clip)
        return mu, logvar


MODULE_MAP = {
    'linear': LinearTrans,
    'linear_unc': LinearTransUnc,
}


class Generator(nn.Module):
    """Factory wrapper that preserves historical `generatorModule` names."""
    def __init__(self, args, modality='text'):
        super().__init__()
        if args.generatorModule not in MODULE_MAP:
            raise ValueError(f'Unsupported generatorModule: {args.generatorModule}')
        self.Model = MODULE_MAP[args.generatorModule](args, modality=modality)

    def forward(self, x):
        return self.Model(x)
