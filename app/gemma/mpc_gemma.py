from __future__ import annotations

import numpy as np

from app.gemma.config import SHAPE
from app.gemma.plain import _rope_cache
from app.gemma.weights import JointGemma, LayerWeights
from app.mpc.engine import Engine, decode_array


def _rope(engine: Engine, x: np.ndarray, theta: float) -> np.ndarray:
    seq, dim = x.shape[2] if False else x.shape[1], x.shape[-1]
    seq = x.shape[1]
    cos, sin = _rope_cache(seq, dim, theta)
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos_b = cos[None, :, None, :]
    sin_b = sin[None, :, None, :]
    even = engine.add(engine.mul_public(x1, cos_b), engine.mul_public(x2, -sin_b))
    odd = engine.add(engine.mul_public(x1, sin_b), engine.mul_public(x2, cos_b))
    out = np.empty_like(x)
    out[..., ::2] = even
    out[..., 1::2] = odd
    return out


def _repeat_kv(x: np.ndarray) -> np.ndarray:
    reps = SHAPE.heads // SHAPE.kv_heads
    return np.repeat(x, reps, axis=2)


def mpc_attention(engine: Engine, x: np.ndarray, layer: LayerWeights, theta: float) -> np.ndarray:
    q = engine.affine_public(x, layer.q).reshape(x.shape[0], x.shape[1], SHAPE.heads, SHAPE.head_dim)
    k = engine.affine_public(x, layer.k).reshape(x.shape[0], x.shape[1], SHAPE.kv_heads, SHAPE.head_dim)
    v = engine.affine_public(x, layer.v).reshape(x.shape[0], x.shape[1], SHAPE.kv_heads, SHAPE.head_dim)
    q = _rope(engine, engine.rms_norm(q, layer.q_norm, SHAPE.eps), theta)
    k = _rope(engine, engine.rms_norm(k, layer.k_norm, SHAPE.eps), theta)
    k = _repeat_kv(k)
    v = _repeat_kv(v)
    qh = np.moveaxis(q, 2, 1)
    kh = np.moveaxis(k, 2, 1)
    vh = np.moveaxis(v, 2, 1)
    dots = engine.mul_fp(qh[:, :, :, None, :], kh[:, :, None, :, :]).sum(axis=-1)
    scores = engine.mul_public(dots, SHAPE.attn_scale)
    seq = x.shape[1]
    idx_q = np.arange(seq)[:, None]
    idx_k = np.arange(seq)[None, :]
    blocked = idx_k > idx_q
    if layer.layer_type == "sliding_attention":
        blocked = blocked | (idx_k < idx_q - SHAPE.sliding_window)
    weights = engine.softmax(scores)
    weights = engine.mul_public(weights, np.where(blocked, 0.0, 1.0))
    total = weights.sum(axis=-1, keepdims=True)
    weights = engine.mul_fp(weights, engine.reciprocal(total, init=1.0 / max(seq, 1)))
    mixed = engine.mul_fp(weights[..., None], vh[:, :, None, :, :]).sum(axis=3)
    mixed = np.moveaxis(mixed, 1, 2).reshape(x.shape[0], x.shape[1], SHAPE.heads * SHAPE.head_dim)
    return engine.affine_public(mixed, layer.o)


def mpc_ffn(engine: Engine, x: np.ndarray, layer: LayerWeights) -> np.ndarray:
    gated = engine.gelu_tanh(engine.affine_public(x, layer.gate))
    up = engine.affine_public(x, layer.up)
    return engine.affine_public(engine.mul_fp(gated, up), layer.down)


def mpc_layer(engine: Engine, x: np.ndarray, layer: LayerWeights, residual_scale: float = 1.0) -> np.ndarray:
    theta = SHAPE.rope_local if layer.layer_type == "sliding_attention" else SHAPE.rope_theta
    attn = mpc_attention(engine, engine.rms_norm(x, layer.attn_norm, SHAPE.eps), layer, theta)
    attn = engine.mul_public(engine.rms_norm(attn, layer.post_attn_norm, SHAPE.eps), residual_scale)
    x = engine.add(x, attn)
    ff = mpc_ffn(engine, engine.rms_norm(x, layer.ffn_norm, SHAPE.eps), layer)
    ff = engine.mul_public(engine.rms_norm(ff, layer.post_ffn_norm, SHAPE.eps), residual_scale)
    return engine.add(x, ff)


def mpc_transformer(engine: Engine, hidden: np.ndarray, model: JointGemma, start: int = 0, end: int | None = None) -> np.ndarray:
    x = hidden
    scale = getattr(model, "residual_scale", 1.0)
    for layer in model.layers[start:end]:
        x = mpc_layer(engine, x, layer, residual_scale=scale)
    return x


def mpc_classify(
    engine: Engine,
    hidden: np.ndarray,
    model: JointGemma,
    *,
    head: np.ndarray | None = None,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    pooled = engine.mul_public(hidden.sum(axis=1), 1.0 / hidden.shape[1])
    normed = engine.rms_norm(pooled[:, None, :], model.final_norm, SHAPE.eps)[:, 0, :]
    weight = model.head if head is None else head
    offset = model.head_bias if bias is None else bias
    return engine.affine_public(normed[:, None, :], weight, offset)[:, 0, :]


def output_logits(engine: Engine, logits: np.ndarray) -> np.ndarray:
    return decode_array(engine.reconstruct(logits, output=True))
