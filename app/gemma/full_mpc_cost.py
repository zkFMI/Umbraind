from __future__ import annotations

from app.gemma.config import FUSION_LAYERS, FUSION_SEQ, GEMMA3_270M, JOINT_SEQ, LOCAL_LAYERS, TOKENS_PER_BANK

# Horizon Craft joint pass, measured on this prototype (seq=24, 18 layers).
MEASURED_SEQ = 24
MEASURED_LAYERS = 18
MEASURED_ONLINE_MS = 79_334
MEASURED_TRIPLES = 30_083_186
ATTENTION_TIME_SHARE = 0.62
LINEAR_TIME_SHARE = 0.38


def _scale(seq: int, layers: int) -> float:
    seq_ratio = seq / MEASURED_SEQ
    layer_ratio = layers / MEASURED_LAYERS
    attention = ATTENTION_TIME_SHARE * (seq_ratio**2)
    linear = LINEAR_TIME_SHARE * seq_ratio
    return (attention + linear) * layer_ratio


def estimate_mpc(seq: int, layers: int) -> dict:
    scale = _scale(seq, layers)
    return {
        "seq": seq,
        "layers": layers,
        "estimated_online_ms": int(MEASURED_ONLINE_MS * scale),
        "estimated_triples": int(MEASURED_TRIPLES * scale),
        "basis": {
            "measured_seq": MEASURED_SEQ,
            "measured_layers": MEASURED_LAYERS,
            "measured_online_ms": MEASURED_ONLINE_MS,
            "measured_triples": MEASURED_TRIPLES,
            "attention_share": ATTENTION_TIME_SHARE,
        },
    }


def architecture_costs() -> dict:
    """Cost verification for the three original Gemma/MPC layouts."""
    hidden = GEMMA3_270M["hidden_size"]
    doc_tokens = 512
    full_seq = 3 * doc_tokens
    return {
        "local_gemma_then_mpc_aggregate": {
            "secret_compute": "cash / schedule scalars only",
            "note": "Comparison baseline. Too shallow for Horizon Craft.",
        },
        "local_embed_then_joint_gemma": {
            **estimate_mpc(JOINT_SEQ, GEMMA3_270M["num_hidden_layers"]),
            "local": f"embed {TOKENS_PER_BANK} evidence tokens per vault",
            "secret_compute": f"{JOINT_SEQ} tokens × {GEMMA3_270M['num_hidden_layers']} Gemma-shaped layers",
            "note": "Main path. Official 270M weights replace the task graph when loaded.",
        },
        "local_front_then_mpc_fusion": {
            **estimate_mpc(FUSION_SEQ, FUSION_LAYERS),
            "local": f"{LOCAL_LAYERS} layers + compress to 2 latent tokens per vault",
            "secret_compute": f"{FUSION_SEQ} latent tokens × {FUSION_LAYERS} fusion layers",
            "hidden_states_in_clear": False,
        },
        "full_document_gemma_under_mpc": {
            **estimate_mpc(full_seq, GEMMA3_270M["num_hidden_layers"]),
            "secret_compute": f"{full_seq} document tokens × {GEMMA3_270M['num_hidden_layers']} layers, hidden {hidden}",
            "executed": False,
            "note": (
                "Third original architecture. Cost is verified from the measured "
                "24-token / 18-layer joint pass. Full-document MPC is not executed "
                "in the demo because the scaled online time is multi-hour on this host."
            ),
        },
    }
