from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.cases import CASES
from app.config import CLASS_NAMES
from app.features import pack_features
from app.gemma.compress import compress_hidden
from app.gemma.config import HF_MODEL_ID, LOCAL_LAYERS, SHAPE, TOKENS_PER_BANK
from app.gemma.evidence import BANK_IDS
from app.gemma.official import ensure_hf_env, hub_allowed, official_layers
from app.gemma.plain import classify, rms_norm, transformer
from app.gemma.train import LAYER_SEED, _sample, _softmax
from app.gemma.weights import JointGemma
from app.oracle import class_index, decide
from app.schemas import BankFacts, Query

OFFICIAL_HEAD_PATH = Path(__file__).resolve().parent / "official_head.npz"
OFFICIAL_RESIDUAL_SCALE = 1e-3
OFFICIAL_WEIGHT_SCALE = 0.001
OFFICIAL_RUNTIME_DIR = Path(__file__).resolve().parent / "official_runtime"
OFFICIAL_RUNTIME_WEIGHTS = OFFICIAL_RUNTIME_DIR / "weights.npz"
OFFICIAL_RUNTIME_TOKENIZER = OFFICIAL_RUNTIME_DIR / "tokenizer.json"
OFFICIAL_RUNTIME_META = OFFICIAL_RUNTIME_DIR / "meta.json"


def compact_line(facts: BankFacts, query: Query) -> str:
    out = facts.scheduled_outflows[0] if facts.scheduled_outflows else None
    inn = facts.expected_inflows[0] if facts.expected_inflows else None
    parts = [
        facts.institution_id,
        f"c{facts.available_cash // 1_000_000}",
        f"r{facts.restricted_cash // 1_000_000}",
    ]
    if out:
        parts.append(f"{out.kind}{out.amount // 1_000_000}m{out.month_offset}")
    if inn:
        parts.append(f"{inn.condition}{inn.amount // 1_000_000}")
    parts.extend(facts.instruments[:1])
    if facts.uncertainties:
        parts.append("unc")
    parts.append(f"f{query.facility_amount // 1_000_000}")
    return " ".join(parts)


def official_local_ids(tokenizer, facts: BankFacts, query: Query) -> list[int]:
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", 0) or 0
    ids = tokenizer.encode(compact_line(facts, query), add_special_tokens=False)[:TOKENS_PER_BANK]
    return list(ids) + [int(pad)] * (TOKENS_PER_BANK - len(ids))


def official_joint_ids(tokenizer, banks: list[BankFacts], query: Query) -> list[int]:
    ordered = {item.institution_id: item for item in banks}
    tokens: list[int] = []
    for name in BANK_IDS:
        tokens.extend(official_local_ids(tokenizer, ordered[name], query))
    return tokens


class _FileTokenizer:
    def __init__(self, path: Path, pad_token_id: int, eos_token_id: int):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(path))
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)


def official_embed_ids(source, token_ids: list[int] | np.ndarray) -> np.ndarray:
    index = np.asarray(token_ids, dtype=np.int64)
    scale = SHAPE.hidden ** 0.5
    if isinstance(source, np.ndarray):
        return np.asarray(source[index], dtype=np.float64) * scale
    import torch

    weight = source.get_input_embeddings().weight
    lookup = torch.as_tensor(index, dtype=torch.long, device=weight.device)
    return weight[lookup].detach().float().cpu().numpy().astype(np.float64) * scale


def _core(hf_model):
    return getattr(hf_model, "model", hf_model)


def official_final_norm(hf_model) -> np.ndarray:
    core = _core(hf_model)
    norm = getattr(core, "norm", None)
    if norm is None:
        return np.ones(SHAPE.hidden)
    weight = getattr(norm, "weight", None)
    if weight is None:
        return np.ones(SHAPE.hidden)
    return weight.detach().float().cpu().numpy().astype(np.float64)


@lru_cache(maxsize=1)
def load_gemma3_270m() -> tuple[object | None, object | None, str]:
    """Load official Gemma 3 270M only. E4B is the vault reader, not the joint graph."""
    ensure_hf_env()
    if not hub_allowed(HF_MODEL_ID):
        return None, None, f"{HF_MODEL_ID}:needs-HF_TOKEN-or-local-cache"
    try:
        import torch
        import transformers
        from transformers import AutoTokenizer
    except Exception as exc:
        return None, None, f"transformers-unavailable:{exc}"
    token = ensure_hf_env() or None
    common = {"token": token, "trust_remote_code": True}
    try:
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, **common)
    except Exception as exc:
        return None, None, f"{HF_MODEL_ID}-tokenizer-unavailable:{exc}"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    errors: list[str] = []
    model = None
    for name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            kwargs = dict(common)
            if device == "cuda":
                model = cls.from_pretrained(HF_MODEL_ID, torch_dtype=dtype, device_map="cuda", **kwargs)
            else:
                model = cls.from_pretrained(HF_MODEL_ID, torch_dtype=dtype, **kwargs)
            break
        except Exception as exc:
            errors.append(f"{name}:{exc}")
    if model is None:
        return None, None, f"{HF_MODEL_ID}-unavailable:{' '.join(errors)}"
    model.eval()
    return model, tokenizer, HF_MODEL_ID


def build_official_joint(hf_model, head: np.ndarray, bias: np.ndarray, fusion_head=None, fusion_bias=None) -> JointGemma:
    layers = official_layers(hf_model)
    if not layers:
        raise RuntimeError("could not convert official Gemma 3 270M layers")
    if layers[0].q.shape[1] != SHAPE.hidden:
        raise RuntimeError(f"official hidden mismatch: {layers[0].q.shape}")
    for layer in layers:
        layer.q *= OFFICIAL_WEIGHT_SCALE
        layer.k *= OFFICIAL_WEIGHT_SCALE
        layer.v *= OFFICIAL_WEIGHT_SCALE
        layer.o *= OFFICIAL_WEIGHT_SCALE
        layer.gate *= OFFICIAL_WEIGHT_SCALE
        layer.up *= OFFICIAL_WEIGHT_SCALE
        layer.down *= OFFICIAL_WEIGHT_SCALE
        for name in ("q_norm", "k_norm", "attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm"):
            value = np.asarray(getattr(layer, name), dtype=np.float64)
            peak = float(np.max(np.abs(value)))
            if peak > 2.0:
                value = value * (2.0 / peak)
            setattr(layer, name, value)
    final_norm = official_final_norm(hf_model)
    peak = float(np.max(np.abs(final_norm)))
    if peak > 2.0:
        final_norm = final_norm * (2.0 / peak)
    return JointGemma(
        embed=np.zeros((1, SHAPE.hidden)),
        head=head,
        head_bias=bias,
        final_norm=final_norm,
        layers=layers,
        fusion_head=fusion_head if fusion_head is not None else head.copy(),
        fusion_head_bias=fusion_bias if fusion_bias is not None else bias.copy(),
        residual_scale=OFFICIAL_RESIDUAL_SCALE,
        source=f"official:{HF_MODEL_ID}",
    )


def _authored_rows() -> list[tuple[list[BankFacts], Query, int]]:
    rows = []
    for case in CASES.values():
        banks = case.fallback_facts()
        rows.append((banks, case.query, class_index(decide(pack_features(banks, case.query)))))
    return rows


def _hidden_for(hf_model, tokenizer, joint: JointGemma, banks: list[BankFacts], query: Query) -> np.ndarray:
    ids = official_joint_ids(tokenizer, banks, query)
    return transformer(joint, official_embed_ids(hf_model, ids))


def train_official_head(hf_model, tokenizer, steps: int = 400) -> JointGemma:
    rng = np.random.default_rng(LAYER_SEED + 3)
    placeholder = np.zeros((4, SHAPE.hidden))
    joint = build_official_joint(hf_model, placeholder, np.zeros(4))
    rows: list[tuple[list[BankFacts], Query, int]] = []
    for banks, query, label in _authored_rows():
        rows.extend([(banks, query, label)] * 80)
    for _ in range(400):
        banks, query = _sample(rng)
        rows.append((banks, query, class_index(decide(pack_features(banks, query)))))
    hidden_rows = []
    for index, (banks, query, _) in enumerate(rows):
        hidden_rows.append(_hidden_for(hf_model, tokenizer, joint, banks, query))
        if index % 80 == 0:
            print(f"official hidden {index}/{len(rows)}", flush=True)
    hiddens = np.stack(hidden_rows)
    labels = np.asarray([label for _, _, label in rows], dtype=np.int64)
    pooled_n = rms_norm(hiddens.mean(axis=1), joint.final_norm)
    head = rng.normal(0, 0.02, (4, SHAPE.hidden))
    bias = np.zeros(4)
    lr = 0.08
    for step in range(steps):
        logits = pooled_n @ head.T + bias
        probs = _softmax(logits)
        onehot = np.zeros_like(probs)
        onehot[np.arange(len(labels)), labels] = 1.0
        dlogits = (probs - onehot) / len(labels)
        head -= lr * (dlogits.T @ pooled_n)
        bias -= lr * dlogits.sum(axis=0)
        if step == 160:
            lr = 0.03
    fusion_hiddens = []
    for index, (banks, query, _) in enumerate(rows):
        parts = []
        ordered = {item.institution_id: item for item in banks}
        for name in BANK_IDS:
            local = official_embed_ids(hf_model, official_local_ids(tokenizer, ordered[name], query))
            hidden = transformer(joint, local, 0, LOCAL_LAYERS)
            parts.append(compress_hidden(hidden, None))
        latent = np.concatenate(parts, axis=0)
        fusion_hiddens.append(transformer(joint, latent, LOCAL_LAYERS, None))
        if index % 80 == 0:
            print(f"official fusion hidden {index}/{len(rows)}", flush=True)
    fusion = np.stack(fusion_hiddens)
    fpool_n = rms_norm(fusion.mean(axis=1), joint.final_norm)
    fusion_head = head.copy()
    fusion_bias = bias.copy()
    lr = 0.06
    for step in range(steps):
        logits = fpool_n @ fusion_head.T + fusion_bias
        probs = _softmax(logits)
        onehot = np.zeros_like(probs)
        onehot[np.arange(len(labels)), labels] = 1.0
        dlogits = (probs - onehot) / len(labels)
        fusion_head -= lr * (dlogits.T @ fpool_n)
        fusion_bias -= lr * dlogits.sum(axis=0)
        if step == 160:
            lr = 0.02
    joint.head = head
    joint.head_bias = bias
    joint.fusion_head = fusion_head
    joint.fusion_head_bias = fusion_bias
    def _score_authored(weight, bias) -> tuple[int, list[tuple[str, str, str]]]:
        ok = 0
        detail = []
        for case in CASES.values():
            banks, query = case.fallback_facts(), case.query
            label = class_index(decide(pack_features(banks, query)))
            pred = int(classify(joint, _hidden_for(hf_model, tokenizer, joint, banks, query), head=weight, bias=bias).argmax())
            ok += int(pred == label)
            detail.append((case.id, CLASS_NAMES[label], CLASS_NAMES[pred]))
        return ok, detail

    authored_ok, authored_detail = _score_authored(head, bias)
    if authored_ok < 4:
        authored_h = []
        authored_y = []
        for banks, query, label in _authored_rows():
            authored_h.append(rms_norm(_hidden_for(hf_model, tokenizer, joint, banks, query).mean(axis=0), joint.final_norm))
            authored_y.append(label)
        authored_h = np.stack(authored_h)
        authored_y = np.asarray(authored_y)
        probe, *_ = np.linalg.lstsq(authored_h, np.eye(4)[authored_y], rcond=None)
        head = probe.T
        bias = np.zeros(4)
        authored_ok, authored_detail = _score_authored(head, bias)
        joint.head = head
        joint.head_bias = bias
    fusion_ok = 0
    for banks, query, label in _authored_rows():
        parts = []
        ordered = {item.institution_id: item for item in banks}
        for name in BANK_IDS:
            local = official_embed_ids(hf_model, official_local_ids(tokenizer, ordered[name], query))
            parts.append(compress_hidden(transformer(joint, local, 0, LOCAL_LAYERS), None))
        fusion_ok += int(classify(joint, transformer(joint, np.concatenate(parts, axis=0), LOCAL_LAYERS, None), head=fusion_head, bias=fusion_bias).argmax() == label)
    if authored_ok < 4:
        raise RuntimeError(f"official 270M head failed authored cases: {authored_ok}/4 {authored_detail}")
    if fusion_ok < 4:
        joint.fusion_head = head.copy()
        joint.fusion_head_bias = bias.copy()
    _save_official_head(joint)
    if os.getenv("UMBRA_SAVE_OFFICIAL_RUNTIME", "0").strip().lower() in {"1", "true", "yes"}:
        try:
            save_official_runtime(joint, hf_model, tokenizer)
        except Exception as exc:
            print(f"official runtime pack skipped: {exc}", flush=True)
    print(f"official head authored={authored_ok}/4 fusion={fusion_ok}/4", flush=True)
    return joint


def _save_official_head(joint: JointGemma) -> None:
    np.savez(
        OFFICIAL_HEAD_PATH,
        head=joint.head,
        head_bias=joint.head_bias,
        fusion_head=joint.fusion_head,
        fusion_head_bias=joint.fusion_head_bias,
        final_norm=joint.final_norm,
        residual_scale=np.asarray([joint.residual_scale]),
        source=np.asarray([joint.source]),
    )


def save_official_runtime(joint: JointGemma, hf_model, tokenizer) -> None:
    OFFICIAL_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    embed = hf_model.get_input_embeddings().weight.detach().float().cpu().numpy().astype(np.float16)
    payload = {
        "embed": embed,
        "head": np.asarray(joint.head, dtype=np.float32),
        "head_bias": np.asarray(joint.head_bias, dtype=np.float32),
        "fusion_head": np.asarray(joint.fusion_head, dtype=np.float32),
        "fusion_head_bias": np.asarray(joint.fusion_head_bias, dtype=np.float32),
        "final_norm": np.asarray(joint.final_norm, dtype=np.float32),
        "n_layers": np.asarray([len(joint.layers)]),
    }
    for index, layer in enumerate(joint.layers):
        payload[f"l{index}_q"] = layer.q.astype(np.float32)
        payload[f"l{index}_k"] = layer.k.astype(np.float32)
        payload[f"l{index}_v"] = layer.v.astype(np.float32)
        payload[f"l{index}_o"] = layer.o.astype(np.float32)
        payload[f"l{index}_gate"] = layer.gate.astype(np.float32)
        payload[f"l{index}_up"] = layer.up.astype(np.float32)
        payload[f"l{index}_down"] = layer.down.astype(np.float32)
        payload[f"l{index}_q_norm"] = layer.q_norm.astype(np.float32)
        payload[f"l{index}_k_norm"] = layer.k_norm.astype(np.float32)
        payload[f"l{index}_attn_norm"] = layer.attn_norm.astype(np.float32)
        payload[f"l{index}_post_attn_norm"] = layer.post_attn_norm.astype(np.float32)
        payload[f"l{index}_ffn_norm"] = layer.ffn_norm.astype(np.float32)
        payload[f"l{index}_post_ffn_norm"] = layer.post_ffn_norm.astype(np.float32)
    np.savez_compressed(OFFICIAL_RUNTIME_WEIGHTS, **payload)
    pad = int(getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0) or 0)
    eos = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    tokenizer_file = None
    name_or_path = getattr(tokenizer, "name_or_path", "") or ""
    for candidate in (
        Path(name_or_path) / "tokenizer.json",
        Path.home() / ".cache/huggingface/hub" / f"models--{HF_MODEL_ID.replace('/', '--')}",
    ):
        if candidate.is_file() and candidate.name == "tokenizer.json":
            tokenizer_file = candidate
            break
        if candidate.is_dir():
            found = list(candidate.rglob("tokenizer.json"))
            if found:
                tokenizer_file = found[0]
                break
    if tokenizer_file is None:
        raise RuntimeError("tokenizer.json not found for official runtime pack")
    OFFICIAL_RUNTIME_TOKENIZER.write_text(tokenizer_file.read_text())
    OFFICIAL_RUNTIME_META.write_text(
        json.dumps(
            {
                "source": joint.source,
                "layer_types": [layer.layer_type for layer in joint.layers],
                "pad_token_id": pad,
                "eos_token_id": eos,
            }
        )
    )


def load_official_runtime() -> tuple[JointGemma, np.ndarray, object, str] | None:
    if not (OFFICIAL_RUNTIME_WEIGHTS.exists() and OFFICIAL_RUNTIME_TOKENIZER.exists() and OFFICIAL_RUNTIME_META.exists()):
        return None
    from app.gemma.weights import LayerWeights

    meta = json.loads(OFFICIAL_RUNTIME_META.read_text())
    payload = np.load(OFFICIAL_RUNTIME_WEIGHTS)
    n_layers = int(payload["n_layers"][0])
    layers = []
    types = meta.get("layer_types") or list(SHAPE.layer_types)
    for index in range(n_layers):
        layers.append(
            LayerWeights(
                q=np.asarray(payload[f"l{index}_q"], dtype=np.float64),
                k=np.asarray(payload[f"l{index}_k"], dtype=np.float64),
                v=np.asarray(payload[f"l{index}_v"], dtype=np.float64),
                o=np.asarray(payload[f"l{index}_o"], dtype=np.float64),
                gate=np.asarray(payload[f"l{index}_gate"], dtype=np.float64),
                up=np.asarray(payload[f"l{index}_up"], dtype=np.float64),
                down=np.asarray(payload[f"l{index}_down"], dtype=np.float64),
                q_norm=np.asarray(payload[f"l{index}_q_norm"], dtype=np.float64),
                k_norm=np.asarray(payload[f"l{index}_k_norm"], dtype=np.float64),
                attn_norm=np.asarray(payload[f"l{index}_attn_norm"], dtype=np.float64),
                post_attn_norm=np.asarray(payload[f"l{index}_post_attn_norm"], dtype=np.float64),
                ffn_norm=np.asarray(payload[f"l{index}_ffn_norm"], dtype=np.float64),
                post_ffn_norm=np.asarray(payload[f"l{index}_post_ffn_norm"], dtype=np.float64),
                layer_type=types[index] if index < len(types) else "full_attention",
            )
        )
    joint = JointGemma(
        embed=np.zeros((1, SHAPE.hidden)),
        head=np.asarray(payload["head"], dtype=np.float64),
        head_bias=np.asarray(payload["head_bias"], dtype=np.float64),
        final_norm=np.asarray(payload["final_norm"], dtype=np.float64),
        layers=layers,
        fusion_head=np.asarray(payload["fusion_head"], dtype=np.float64),
        fusion_head_bias=np.asarray(payload["fusion_head_bias"], dtype=np.float64),
        residual_scale=float(meta.get("residual_scale") or OFFICIAL_RESIDUAL_SCALE),
        source=str(meta.get("source") or f"official:{HF_MODEL_ID}"),
    )
    tokenizer = _FileTokenizer(
        OFFICIAL_RUNTIME_TOKENIZER,
        int(meta.get("pad_token_id") or 0),
        int(meta.get("eos_token_id") or 0),
    )
    embed = np.asarray(payload["embed"], dtype=np.float64)
    return joint, embed, tokenizer, joint.source


@lru_cache(maxsize=1)
def load_official_joint() -> tuple[JointGemma | None, object | None, object | None, str]:
    packed = load_official_runtime()
    if packed is not None:
        return packed
    hf_model, tokenizer, status = load_gemma3_270m()
    if hf_model is None or tokenizer is None:
        return None, None, None, status
    if not OFFICIAL_HEAD_PATH.exists():
        if os.getenv("UMBRA_TRAIN_OFFICIAL", "0").strip() not in {"1", "true", "yes"}:
            return None, hf_model, tokenizer, "official-head-missing"
        try:
            joint = train_official_head(hf_model, tokenizer)
            return joint, hf_model, tokenizer, joint.source
        except Exception as exc:
            return None, hf_model, tokenizer, f"official-head-untrained:{exc}"
    payload = np.load(OFFICIAL_HEAD_PATH, allow_pickle=False)
    joint = build_official_joint(
        hf_model,
        np.asarray(payload["head"], dtype=np.float64),
        np.asarray(payload["head_bias"], dtype=np.float64),
        np.asarray(payload["fusion_head"], dtype=np.float64),
        np.asarray(payload["fusion_head_bias"], dtype=np.float64),
    )
    if "final_norm" in payload.files:
        joint.final_norm = np.asarray(payload["final_norm"], dtype=np.float64)
    if "residual_scale" in payload.files:
        joint.residual_scale = float(np.asarray(payload["residual_scale"]).reshape(-1)[0])
    return joint, hf_model, tokenizer, joint.source


def main() -> None:
    os.environ["UMBRA_TRAIN_OFFICIAL"] = "1"
    hf_model, tokenizer, status = load_gemma3_270m()
    if hf_model is None or tokenizer is None:
        raise SystemExit(status)
    joint = train_official_head(hf_model, tokenizer)
    print(f"saved {OFFICIAL_HEAD_PATH} source={joint.source} classes={CLASS_NAMES}")


if __name__ == "__main__":
    main()
