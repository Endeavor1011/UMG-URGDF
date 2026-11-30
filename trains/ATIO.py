from trains.modelM import *

__all__ = ['ATIO']


class ATIO():
    """Trainer entry wrapper for UMG-URGDF."""
    def __init__(self):
        self.TRAIN_MAP = {
            'umg-urgdf': UMG_URGDF_Trainer,
        }

    def getTrain(self, args):
        key = str(args.modelName).strip().lower().replace('_', '-')
        return self.TRAIN_MAP[key](args)
