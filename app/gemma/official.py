from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from app.gemma.config import HF_MODEL_ID, LOCAL_HF_CANDIDATES, SHAPE
from app.gemma.weights import JointGemma, LayerWeights


def hf_token() -> str:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.getenv(key, "").strip()
        if value:
            return value
    for path in (
        Path.home() / ".cache/huggingface/token",
        Path.home() / ".huggingface/token",
    ):
        if path.exists():
            return path.read_text().strip()
    return ""


def ensure_hf_env() -> str:
    token = hf_token()
    if token:
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)
    return token


def hub_cache_dir(model_id: str) -> Path:
    return Path.home() / ".cache/huggingface/hub" / f"models--{model_id.replace('/', '--')}"


def hub_allowed(model_id: str) -> bool:
    if ensure_hf_env() or hub_cache_dir(model_id).exists():
        return True
    return False


def _tensor(module, *names: str) -> np.ndarray | None:
    for name in names:
        if hasattr(module, name):
            value = getattr(module, name)
            weight = getattr(value, "weight", value)
            if hasattr(weight, "detach"):
                return weight.detach().float().cpu().numpy().astype(np.float64)
    return None


def layer_from_hf(layer, layer_type: str) -> LayerWeights | None:
    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    if attn is None or mlp is None:
        return None
    q = _tensor(attn, "q_proj")
    k = _tensor(attn, "k_proj")
    v = _tensor(attn, "v_proj")
    o = _tensor(attn, "o_proj")
    gate = _tensor(mlp, "gate_proj")
    up = _tensor(mlp, "up_proj")
    down = _tensor(mlp, "down_proj")
    if any(item is None for item in (q, k, v, o, gate, up, down)):
        return None
    hidden = q.shape[1]
    head_dim = SHAPE.head_dim
    return LayerWeights(
        q=q,
        k=k,
        v=v,
        o=o,
        gate=gate,
        up=up,
        down=down,
        q_norm=_tensor(attn, "q_norm") if _tensor(attn, "q_norm") is not None else np.ones(head_dim),
        k_norm=_tensor(attn, "k_norm") if _tensor(attn, "k_norm") is not None else np.ones(head_dim),
        attn_norm=_tensor(layer, "input_layernorm") if _tensor(layer, "input_layernorm") is not None else np.ones(hidden),
        post_attn_norm=_tensor(layer, "post_attention_layernorm") if _tensor(layer, "post_attention_layernorm") is not None else np.ones(hidden),
        ffn_norm=_tensor(layer, "pre_feedforward_layernorm") if _tensor(layer, "pre_feedforward_layernorm") is not None else np.ones(hidden),
        post_ffn_norm=_tensor(layer, "post_feedforward_layernorm") if _tensor(layer, "post_feedforward_layernorm") is not None else np.ones(hidden),
        layer_type=layer_type,
    )


def official_layers(model) -> list[LayerWeights] | None:
    candidates: list[object] = []
    core = getattr(model, "model", model)
    candidates.append(getattr(core, "layers", None))
    language = getattr(core, "language_model", None) or getattr(model, "language_model", None)
    if language is not None:
        candidates.append(getattr(language, "layers", None))
        inner = getattr(language, "model", None)
        if inner is not None:
            candidates.append(getattr(inner, "layers", None))
    layers = next((item for item in candidates if item is not None), None)
    if layers is None:
        return None
    converted = []
    for index, layer in enumerate(layers):
        kind = SHAPE.layer_types[index] if index < len(SHAPE.layer_types) else "full_attention"
        item = layer_from_hf(layer, kind)
        if item is None:
            return None
        converted.append(item)
    return converted


def attach_official_layers(joint: JointGemma, hf_model) -> str:
    """Replace tiny residual layers with official public Gemma weights when present.

    Embeddings still stay local. The 4-class head remains task-trained; official
    layers are only attached when their hidden size matches the joint graph.
    """
    layers = official_layers(hf_model)
    if not layers:
        return "official-layers-unavailable"
    if layers[0].q.shape[1] != SHAPE.hidden:
        return f"official-hidden-mismatch:{layers[0].q.shape[1]}"
    joint.layers = layers
    joint.source = f"official:{HF_MODEL_ID}"
    return joint.source
