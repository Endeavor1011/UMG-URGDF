import torch.nn as nn
from models.modelM import *

__all__ = ['AMIO']

MODEL_MAP = {
    'umg-urgdf': UMG_URGDF,
}


class AMIO(nn.Module):
    """Model entry wrapper for UMG-URGDF."""
    def __init__(self, args):
        super(AMIO, self).__init__()
        model_name = str(args.modelName).strip().lower().replace('_', '-')
        last_model = MODEL_MAP[model_name]
        self.Model = last_model(args)

    def forward(self, text_x, audio_x, video_x):
        return self.Model(text_x, audio_x, video_x)
