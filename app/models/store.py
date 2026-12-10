from __future__ import annotations

import json

from app.models.train import WEIGHTS_PATH
from app.mpc.nn import JointNet


def load_joint_net() -> JointNet:
    if not WEIGHTS_PATH.exists():
        from app.models.train import train_and_save

        return train_and_save()
    return JointNet.from_json(json.loads(WEIGHTS_PATH.read_text()))
