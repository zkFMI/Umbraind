from __future__ import annotations

from dataclasses import dataclass

# Official Gemma 3 270M text config (google/gemma-3-270m-it).
GEMMA3_270M = {
    "hidden_size": 640,
    "intermediate_size": 2048,
    "num_hidden_layers": 18,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "query_pre_attn_scalar": 256,
    "rope_theta": 1_000_000.0,
    "rope_local_base_freq": 10_000.0,
    "sliding_window": 512,
    "vocab_size": 262_144,
    "hidden_activation": "gelu_pytorch_tanh",
    "layer_types": (
        ["sliding_attention"] * 5
        + ["full_attention"]
        + ["sliding_attention"] * 5
        + ["full_attention"]
        + ["sliding_attention"] * 5
        + ["full_attention"]
    ),
}

TOKENS_PER_BANK = 8
N_BANKS = 3
JOINT_SEQ = TOKENS_PER_BANK * N_BANKS
LOCAL_LAYERS = 12
FUSION_LAYERS = 6
LATENT_PER_BANK = 2
FUSION_SEQ = LATENT_PER_BANK * N_BANKS
N_CLASSES = 4
HF_MODEL_ID = "google/gemma-3-270m-it"
LOCAL_HF_CANDIDATES = (
    "google/gemma-4-E4B-it",
    "google/gemma-3-270m-it",
    "google/gemma-4-E2B-it",
)


@dataclass(frozen=True)
class GemmaShape:
    hidden: int = GEMMA3_270M["hidden_size"]
    intermediate: int = GEMMA3_270M["intermediate_size"]
    layers: int = GEMMA3_270M["num_hidden_layers"]
    heads: int = GEMMA3_270M["num_attention_heads"]
    kv_heads: int = GEMMA3_270M["num_key_value_heads"]
    head_dim: int = GEMMA3_270M["head_dim"]
    eps: float = GEMMA3_270M["rms_norm_eps"]
    attn_scale: float = 1.0 / (GEMMA3_270M["query_pre_attn_scalar"] ** 0.5)
    rope_theta: float = GEMMA3_270M["rope_theta"]
    rope_local: float = GEMMA3_270M["rope_local_base_freq"]
    sliding_window: int = GEMMA3_270M["sliding_window"]
    layer_types: tuple[str, ...] = tuple(GEMMA3_270M["layer_types"])


SHAPE = GemmaShape()
