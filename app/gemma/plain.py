from __future__ import annotations

import numpy as np

from app.gemma.config import SHAPE
from app.gemma.weights import JointGemma, LayerWeights


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = SHAPE.eps) -> np.ndarray:
    var = np.mean(np.square(x), axis=-1, keepdims=True)
    return x / np.sqrt(var + eps) * weight


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    inner = 0.79788456 * (x + 0.044715 * np.power(x, 3))
    return 0.5 * x * (1.0 + np.tanh(inner))


def _rope_cache(seq: int, dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    half = dim // 2
    freq = 1.0 / (theta ** (np.arange(0, dim, 2)[:half] / dim))
    pos = np.arange(seq)[:, None] * freq[None, :]
    return np.cos(pos), np.sin(pos)


def apply_rope(x: np.ndarray, theta: float) -> np.ndarray:
    # x: (seq, heads, dim)
    seq, _, dim = x.shape[0], x.shape[1], x.shape[2]
    cos, sin = _rope_cache(seq, dim, theta)
    x1, x2 = x[..., ::2], x[..., 1::2]
    rot = np.stack([x1 * cos[:, None, :] - x2 * sin[:, None, :], x1 * sin[:, None, :] + x2 * cos[:, None, :]], axis=-1)
    return rot.reshape(x.shape)


def attention(x: np.ndarray, layer: LayerWeights, theta: float) -> np.ndarray:
    seq = x.shape[0]
    q = (x @ layer.q.T).reshape(seq, SHAPE.heads, SHAPE.head_dim)
    k = (x @ layer.k.T).reshape(seq, SHAPE.kv_heads, SHAPE.head_dim)
    v = (x @ layer.v.T).reshape(seq, SHAPE.kv_heads, SHAPE.head_dim)
    q = apply_rope(rms_norm(q, layer.q_norm), theta)
    k = apply_rope(rms_norm(k, layer.k_norm), theta)
    k = np.repeat(k, SHAPE.heads // SHAPE.kv_heads, axis=1)
    v = np.repeat(v, SHAPE.heads // SHAPE.kv_heads, axis=1)
    scores = np.einsum("qhd,khd->hqk", q, k) * SHAPE.attn_scale
    idx_q = np.arange(seq)[:, None]
    idx_k = np.arange(seq)[None, :]
    causal = idx_k > idx_q
    if layer.layer_type == "sliding_attention":
        causal = causal | (idx_k < idx_q - SHAPE.sliding_window)
    scores = np.where(causal[None, ...], -1e9, scores)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = weights / weights.sum(axis=-1, keepdims=True)
    mixed = np.einsum("hqk,khd->qhd", weights, v).reshape(seq, SHAPE.heads * SHAPE.head_dim)
    return mixed @ layer.o.T


def ffn(x: np.ndarray, layer: LayerWeights) -> np.ndarray:
    return (gelu_tanh(x @ layer.gate.T) * (x @ layer.up.T)) @ layer.down.T


def layer_forward(x: np.ndarray, layer: LayerWeights, theta: float, residual_scale: float = 1.0) -> np.ndarray:
    attn = attention(rms_norm(x, layer.attn_norm), layer, theta)
    x = x + residual_scale * rms_norm(attn, layer.post_attn_norm)
    x = x + residual_scale * rms_norm(ffn(rms_norm(x, layer.ffn_norm), layer), layer.post_ffn_norm)
    return x


def embed_tokens(model: JointGemma, token_ids: list[int] | np.ndarray) -> np.ndarray:
    return model.embed[np.asarray(token_ids, dtype=np.int64)]


def transformer(model: JointGemma, hidden: np.ndarray, start: int = 0, end: int | None = None) -> np.ndarray:
    layers = model.layers[start:end]
    x = hidden
    scale = getattr(model, "residual_scale", 1.0)
    for index, layer in enumerate(layers):
        theta = SHAPE.rope_local if layer.layer_type == "sliding_attention" else SHAPE.rope_theta
        x = layer_forward(x, layer, theta, residual_scale=scale)
    return x


def classify(model: JointGemma, hidden: np.ndarray, *, head: np.ndarray | None = None, bias: np.ndarray | None = None) -> np.ndarray:
    pooled = rms_norm(hidden.mean(axis=0), model.final_norm)
    weight = model.head if head is None else head
    offset = model.head_bias if bias is None else bias
    return pooled @ weight.T + offset


def forward_tokens(model: JointGemma, token_ids: list[int], start: int = 0, end: int | None = None) -> np.ndarray:
    return classify(model, transformer(model, embed_tokens(model, token_ids), start, end))
