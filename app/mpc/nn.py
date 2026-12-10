from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import FEATURE_DIM, HIDDEN_DIM, N_CLASSES
from app.mpc.runtime import MPCRuntime
from app.mpc.sharing import SharedVec


@dataclass
class JointNet:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def forward_plain(self, x: np.ndarray) -> np.ndarray:
        hidden = np.square(x @ self.w1.T + self.b1)
        return hidden @ self.w2.T + self.b2

    def forward_mpc(self, runtime: MPCRuntime, x: SharedVec) -> SharedVec:
        h_lin = runtime.add_public_bias(
            runtime.matvec_public(self.w1.tolist(), x, "w1"),
            self.b1.tolist(),
            "b1",
        )
        hidden = runtime.square_vec_fp(h_lin, "h.sq")
        logits = runtime.add_public_bias(
            runtime.matvec_public(self.w2.tolist(), hidden, "w2"),
            self.b2.tolist(),
            "b2",
        )
        return logits

    def to_json(self) -> dict:
        return {
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2.tolist(),
        }

    @classmethod
    def from_json(cls, payload: dict) -> JointNet:
        return cls(
            w1=np.asarray(payload["w1"], dtype=np.float64),
            b1=np.asarray(payload["b1"], dtype=np.float64),
            w2=np.asarray(payload["w2"], dtype=np.float64),
            b2=np.asarray(payload["b2"], dtype=np.float64),
        )

    @classmethod
    def random(cls, rng: np.random.Generator) -> JointNet:
        scale1 = (2.0 / FEATURE_DIM) ** 0.5
        scale2 = (2.0 / HIDDEN_DIM) ** 0.5
        return cls(
            w1=rng.normal(0, scale1, (HIDDEN_DIM, FEATURE_DIM)),
            b1=np.zeros(HIDDEN_DIM),
            w2=rng.normal(0, scale2, (N_CLASSES, HIDDEN_DIM)),
            b2=np.zeros(N_CLASSES),
        )
