from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.gemma.config import SHAPE
from app.gemma.evidence import VOCAB


@dataclass
class LayerWeights:
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    o: np.ndarray
    gate: np.ndarray
    up: np.ndarray
    down: np.ndarray
    q_norm: np.ndarray
    k_norm: np.ndarray
    attn_norm: np.ndarray
    post_attn_norm: np.ndarray
    ffn_norm: np.ndarray
    post_ffn_norm: np.ndarray
    layer_type: str


@dataclass
class JointGemma:
    embed: np.ndarray
    head: np.ndarray
    head_bias: np.ndarray
    final_norm: np.ndarray
    layers: list[LayerWeights] = field(default_factory=list)
    fusion_queries: np.ndarray | None = None
    fusion_head: np.ndarray | None = None
    fusion_head_bias: np.ndarray | None = None
    residual_scale: float = 1.0
    source: str = "task-specialised-gemma3-270m-shape"

    def to_jsonable(self) -> dict:
        payload = {
            "embed": self.embed.tolist(),
            "head": self.head.tolist(),
            "head_bias": self.head_bias.tolist(),
            "final_norm": self.final_norm.tolist(),
            "source": self.source,
        }
        if self.fusion_queries is not None:
            payload["fusion_queries"] = self.fusion_queries.tolist()
        if self.fusion_head is not None:
            payload["fusion_head"] = self.fusion_head.tolist()
        if self.fusion_head_bias is not None:
            payload["fusion_head_bias"] = self.fusion_head_bias.tolist()
        return payload

    @classmethod
    def from_jsonable(cls, payload: dict, layers: list[LayerWeights]) -> JointGemma:
        return cls(
            embed=np.asarray(payload["embed"], dtype=np.float64),
            head=np.asarray(payload["head"], dtype=np.float64),
            head_bias=np.asarray(payload["head_bias"], dtype=np.float64),
            final_norm=np.asarray(payload["final_norm"], dtype=np.float64),
            layers=layers,
            fusion_queries=np.asarray(payload["fusion_queries"], dtype=np.float64) if "fusion_queries" in payload else None,
            fusion_head=np.asarray(payload["fusion_head"], dtype=np.float64) if "fusion_head" in payload else None,
            fusion_head_bias=np.asarray(payload["fusion_head_bias"], dtype=np.float64) if "fusion_head_bias" in payload else None,
            source=payload.get("source", "task-specialised-gemma3-270m-shape"),
        )


def tiny_layers(rng: np.random.Generator, scale: float = 1e-4) -> list[LayerWeights]:
    h, i, hd = SHAPE.hidden, SHAPE.intermediate, SHAPE.head_dim
    q_out = SHAPE.heads * hd
    kv_out = SHAPE.kv_heads * hd
    layers = []
    for kind in SHAPE.layer_types:
        layers.append(
            LayerWeights(
                q=rng.normal(0, scale, (q_out, h)),
                k=rng.normal(0, scale, (kv_out, h)),
                v=rng.normal(0, scale, (kv_out, h)),
                o=rng.normal(0, scale, (h, q_out)),
                gate=rng.normal(0, scale, (i, h)),
                up=rng.normal(0, scale, (i, h)),
                down=rng.normal(0, scale, (h, i)),
                q_norm=np.ones(hd),
                k_norm=np.ones(hd),
                attn_norm=np.ones(h),
                post_attn_norm=np.ones(h),
                ffn_norm=np.ones(h),
                post_ffn_norm=np.ones(h),
                layer_type=kind,
            )
        )
    return layers


def empty_joint(rng: np.random.Generator) -> JointGemma:
    return JointGemma(
        embed=rng.normal(0, 0.02, (len(VOCAB), SHAPE.hidden)),
        head=rng.normal(0, 0.02, (4, SHAPE.hidden)),
        head_bias=np.zeros(4),
        final_norm=np.ones(SHAPE.hidden),
        layers=tiny_layers(rng),
    )
