"""Export the unmodified official Gemma 3 270M graph for native MPC.

The exporter deliberately does not import ``app.gemma.official_joint`` or the
older SPDZ exporter: those paths rescale checkpoint tensors and use a trained
task head.  This module loads one cached Hugging Face snapshot in float32,
uses the official tokenizer and scaled embedding module, and exports all 18
decoder layers followed by the official tied LM-head rows for A/B/C/D.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

from app.cases import get_case
from app.extract import heuristic_extract
from app.schemas import BankFacts, Query

MODEL_ID = "google/gemma-3-270m-it"
REQUESTED_REVISION = "main"
FRACTION_BITS = 24
OWNER_BANKS = ("harbor", "northbridge", "cedar")
DECISIONS = (
    ("A", "continue"),
    ("B", "need_info"),
    ("C", "inconsistency"),
    ("D", "infeasible"),
)

PUBLIC_PREFIX = (
    "Confidential joint credit review.\n"
    "Decision classes:\n"
    "A=continue\n"
    "B=need_info\n"
    "C=inconsistency\n"
    "D=infeasible\n"
    "Review every institution fact record together with the applicant query.\n"
)
PUBLIC_SUFFIX = (
    "\n\nRespond with exactly one letter: A, B, C, or D.\n"
    "One-letter response:\n"
)

# Exact public procedure from features.pack_features and oracle.decide. No
# case identifiers, expected labels, or precomputed private aggregates occur here.
PUBLIC_DECISION_RULES = (
    "Apply these rules in order, using all institution records.\n"
    "If any instrument ID occurs in two institutions, answer C.\n"
    "Cash = sum(available_cash - restricted_cash). "
    "Outflows = sum scheduled_outflows with month_offset null or between 0 and horizon_months inclusive.\n"
    "Include expected_inflows unless month_offset exceeds horizon_months. "
    "Conditions inspection, covenant, unknown are conditional; all others are confirmed.\n"
    "Need = Outflows + facility_amount. "
    "If Cash + confirmed + conditional < Need, answer D. "
    "Otherwise, if Cash + confirmed < Need and conditional > 0, answer B. "
    "Otherwise answer A.\n"
)

EXPECTED_CONFIG = {
    "hidden_size": 640,
    "intermediate_size": 2048,
    "num_hidden_layers": 18,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "query_pre_attn_scalar": 256,
    "rms_norm_eps": 1e-6,
    "sliding_window": 512,
    "hidden_activation": "gelu_pytorch_tanh",
    "vocab_size": 262_144,
}
EXPECTED_LAYER_TYPES = tuple(
    "full_attention" if (index + 1) % 6 == 0 else "sliding_attention"
    for index in range(18)
)
WEIGHT_ORDER = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "q_norm",
    "k_norm",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _facts_payload(facts: BankFacts) -> dict:
    """Render every decision-bearing extracted field without case rules.

    Source spans are vault-local provenance by the extractor's contract. The
    joint input instead carries every amount, month, kind, condition,
    instrument, uncertainty, evidence claim, confidence value, and extraction
    verification result from ``BankFacts``.
    """

    return {
        "institution_id": facts.institution_id,
        "available_cash": int(facts.available_cash),
        "restricted_cash": int(facts.restricted_cash),
        "scheduled_outflows": [
            {
                "amount": int(item.amount),
                "month_offset": None if item.month_offset is None else int(item.month_offset),
                "kind": item.kind,
            }
            for item in facts.scheduled_outflows
        ],
        "expected_inflows": [
            {
                "amount": int(item.amount),
                "month_offset": None if item.month_offset is None else int(item.month_offset),
                "condition": item.condition,
            }
            for item in facts.expected_inflows
        ],
        "instruments": list(facts.instruments),
        "uncertainties": list(facts.uncertainties),
        "evidence": list(facts.evidence),
        "verification": {
            "ok": bool(facts.verification.ok),
            "issues": list(facts.verification.issues),
            "kept_in_vault": bool(facts.verification.kept_in_vault),
        },
        "confidence": float(facts.confidence),
    }


def _query_payload(query: Query) -> dict:
    return {
        "applicant_bank": query.applicant_bank,
        "subject": query.subject,
        "facility_amount": int(query.facility_amount),
        "horizon_months": int(query.horizon_months),
        "purpose": query.purpose,
    }


def _prompt_segments(facts_by_bank: dict[str, BankFacts], query: Query, *, public_rules: bool = False) -> list[str]:
    missing = [bank for bank in OWNER_BANKS if bank not in facts_by_bank]
    extras = sorted(set(facts_by_bank) - set(OWNER_BANKS))
    if missing or extras:
        raise ValueError(f"Expected exactly {OWNER_BANKS}; missing={missing}, extras={extras}")

    rendered = {
        bank: _canonical_json(_facts_payload(facts_by_bank[bank]))
        for bank in OWNER_BANKS
    }
    return [
        PUBLIC_PREFIX + (PUBLIC_DECISION_RULES if public_rules else "")
        + f"\nInstitution facts ({OWNER_BANKS[0]}): {rendered[OWNER_BANKS[0]]}",
        f"\n\nInstitution facts ({OWNER_BANKS[1]}): {rendered[OWNER_BANKS[1]]}",
        (
            f"\n\nInstitution facts ({OWNER_BANKS[2]}): {rendered[OWNER_BANKS[2]]}"
            f"\n\nApplicant query: {_canonical_json(_query_payload(query))}"
            + PUBLIC_SUFFIX
        ),
    ]


def _chat_prompt_segments(tokenizer, segments: list[str]) -> tuple[list[str], dict]:
    body = "".join(segments)
    messages = [{"role": "user", "content": body}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    trimmed = body.strip()
    if rendered.count(trimmed) != 1 or not rendered.startswith(tokenizer.bos_token):
        raise RuntimeError("Official chat template changed the message beyond boundary whitespace")
    start = rendered.index(trimmed)
    prefix = rendered[len(tokenizer.bos_token):start]
    suffix = rendered[start + len(trimmed):]
    trimmed_segments = [segments[0].lstrip(), segments[1], segments[2].rstrip()]
    if "".join(trimmed_segments) != trimmed:
        raise RuntimeError("Provider trim affected more than public boundary whitespace")
    result = [prefix + trimmed_segments[0], trimmed_segments[1], trimmed_segments[2] + suffix]
    _, layout = _tokenize_segments(tokenizer, result)
    official_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True,
    )["input_ids"]
    if layout["input_ids"] != list(official_ids):
        raise RuntimeError("Owner token IDs differ from official chat template")
    return result, {"chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
                    "provider_trim_leading_chars": len(body) - len(body.lstrip()),
                    "provider_trim_trailing_chars": len(body) - len(body.rstrip()),
                    "official_chat_ids_verified": True, "public_control_owners": {"prefix": 0, "suffix": 2}}


def _resolve_snapshot() -> tuple[Path, str]:
    from huggingface_hub import snapshot_download

    # These flags complement local_files_only and make an accidental network
    # fallback impossible even if a future library changes its defaults.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    snapshot = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=REQUESTED_REVISION,
            local_files_only=True,
        )
    )
    revision = snapshot.name
    if snapshot.parent.name != "snapshots" or len(revision) != 40 or any(
        char not in "0123456789abcdef" for char in revision
    ):
        raise RuntimeError(f"Could not identify an immutable cached revision from {snapshot}")
    return snapshot, revision


def _checkpoint_manifest(snapshot: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    files: dict[str, dict] = {}
    raw_weights: dict[str, dict] = {}
    for path in sorted(item for item in snapshot.rglob("*") if item.is_file()):
        relative = path.relative_to(snapshot).as_posix()
        entry = {"sha256": _digest(path), "bytes": path.stat().st_size}
        files[relative] = entry
        if path.suffix in {".safetensors", ".bin"} or relative.endswith(
            (".safetensors.index.json", ".bin.index.json")
        ):
            raw_weights[relative] = entry
    if "config.json" not in files:
        raise RuntimeError("Cached checkpoint has no config.json")
    if not any(name.endswith((".safetensors", ".bin")) for name in raw_weights):
        raise RuntimeError("Cached checkpoint has no raw model weight file")
    return files, raw_weights


def _validate_config(model) -> dict:
    config = model.config
    for name, expected in EXPECTED_CONFIG.items():
        actual = getattr(config, name, None)
        if isinstance(expected, float):
            if actual is None or float(actual) != expected:
                raise RuntimeError(f"Official config mismatch for {name}: {actual!r} != {expected!r}")
        elif actual != expected:
            raise RuntimeError(f"Official config mismatch for {name}: {actual!r} != {expected!r}")

    layer_types = tuple(config.layer_types)
    if layer_types != EXPECTED_LAYER_TYPES:
        raise RuntimeError(f"Official layer_types mismatch: {layer_types!r}")
    if getattr(config, "final_logit_softcapping", None) is not None:
        raise RuntimeError("This checkpoint unexpectedly enables final logit softcapping")
    if getattr(config, "attn_logit_softcapping", None) is not None:
        raise RuntimeError("This checkpoint unexpectedly enables attention logit softcapping")
    if not bool(getattr(config, "tie_word_embeddings", False)):
        raise RuntimeError("Official checkpoint must use tied word embeddings")
    if bool(getattr(config, "attention_bias", False)):
        raise RuntimeError("Official checkpoint unexpectedly enables projection biases")
    if bool(getattr(config, "use_bidirectional_attention", False)):
        raise RuntimeError("Official text graph unexpectedly enables bidirectional attention")

    rope = config.rope_parameters
    local_theta = float(rope["sliding_attention"]["rope_theta"])
    global_theta = float(rope["full_attention"]["rope_theta"])
    if local_theta != 10_000.0 or global_theta != 1_000_000.0:
        raise RuntimeError(f"Official RoPE bases mismatch: local={local_theta}, global={global_theta}")

    attention_implementation = getattr(config, "_attn_implementation", None)
    if attention_implementation != "eager":
        raise RuntimeError(f"Expected eager attention, got {attention_implementation!r}")

    core = getattr(model, "model", None)
    if core is None or not hasattr(core, "embed_tokens") or not hasattr(core, "layers"):
        raise RuntimeError("Expected the text-only Gemma3ForCausalLM module layout")
    if len(core.layers) != 18:
        raise RuntimeError(f"Expected 18 decoder layers, got {len(core.layers)}")
    if model.lm_head.bias is not None:
        raise RuntimeError("Official LM head unexpectedly has a bias")
    if model.lm_head.weight.data_ptr() != core.embed_tokens.weight.data_ptr():
        raise RuntimeError("Official LM head is not tied to the input embedding table")

    for index, layer in enumerate(core.layers):
        modules = (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        )
        if any(module.bias is not None for module in modules):
            raise RuntimeError(f"Decoder layer {index} unexpectedly has a projection bias")

    parameter_dtype = next(model.parameters()).dtype
    if str(parameter_dtype) != "torch.float32":
        raise RuntimeError(f"Official model did not load as float32: {parameter_dtype}")

    return {
        **EXPECTED_CONFIG,
        "attention_scale": 1.0 / float(EXPECTED_CONFIG["query_pre_attn_scalar"]) ** 0.5,
        "layer_types": list(layer_types),
        "rope_rotation": "rotate_half",
        "rope_theta_local": local_theta,
        "rope_theta_global": global_theta,
        "final_logit_softcapping": None,
        "attn_logit_softcapping": None,
        "attention_implementation": attention_implementation,
        "tie_word_embeddings": True,
        "attention_bias": False,
    }


def _candidate_token_ids(tokenizer) -> list[int]:
    result: list[int] = []
    for letter, _ in DECISIONS:
        token_ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(token_ids) != 1:
            raise RuntimeError(f"Decision letter {letter!r} is not one tokenizer token: {token_ids}")
        token_id = int(token_ids[0])
        if tokenizer.decode([token_id], clean_up_tokenization_spaces=False) != letter:
            raise RuntimeError(f"Decision token {token_id} does not decode exactly to {letter!r}")
        result.append(token_id)
    if len(set(result)) != len(result):
        raise RuntimeError(f"Decision letters do not map to distinct tokens: {result}")
    return result


def _tokenize_segments(tokenizer, segment_texts: list[str]) -> tuple[list[list[int]], dict]:
    if len(segment_texts) != len(OWNER_BANKS):
        raise ValueError("One prompt segment is required per evidence owner")
    if not bool(getattr(tokenizer, "is_fast", False)):
        raise RuntimeError("A fast official tokenizer is required for boundary ownership checks")
    if tokenizer.bos_token_id is None:
        raise RuntimeError("The official tokenizer has no BOS token")

    prompt_text = "".join(segment_texts)
    encoded = tokenizer(
        prompt_text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_offsets_mapping=True,
    )
    plain_ids = [int(value) for value in encoded["input_ids"]]
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    if len(plain_ids) != len(offsets):
        raise RuntimeError("Tokenizer IDs and offset mapping have different lengths")

    boundaries = (len(segment_texts[0]), len(segment_texts[0]) + len(segment_texts[1]))
    by_owner: list[list[int]] = [[int(tokenizer.bos_token_id)], [], []]
    owner_trace: list[int] = []
    for token_id, (start, end) in zip(plain_ids, offsets, strict=True):
        if end <= boundaries[0]:
            owner = 0
        elif start >= boundaries[0] and end <= boundaries[1]:
            owner = 1
        elif start >= boundaries[1]:
            owner = 2
        else:
            raise RuntimeError(
                f"Tokenizer token {token_id} at {(start, end)} crosses private segment boundary {boundaries}"
            )
        owner_trace.append(owner)
        by_owner[owner].append(token_id)
    if owner_trace != sorted(owner_trace):
        raise RuntimeError("Tokenizer ownership ranges are not contiguous")
    if any(not token_ids for token_ids in by_owner):
        raise RuntimeError("Every evidence owner must contribute at least one token")

    input_ids = [token_id for token_ids in by_owner for token_id in token_ids]
    expected_ids = [int(tokenizer.bos_token_id), *plain_ids]
    if input_ids != expected_ids:
        raise RuntimeError("Concatenated owner IDs differ from the exact whole-prompt tokenization")
    standard_ids = tokenizer(prompt_text, add_special_tokens=True, return_attention_mask=False)["input_ids"]
    if [int(value) for value in standard_ids] != input_ids:
        raise RuntimeError("Explicit BOS plus prompt IDs differ from the official tokenizer input")

    segments = []
    token_start = 0
    for party, (bank, text, token_ids) in enumerate(zip(OWNER_BANKS, segment_texts, by_owner, strict=True)):
        token_end = token_start + len(token_ids)
        segments.append(
            {
                "party": party,
                "institution_id": bank,
                "includes_public_prefix": party == 0,
                "includes_public_suffix": party == 2,
                "text": text,
                "input_ids": token_ids,
                "token_start": token_start,
                "token_end": token_end,
                "token_length": len(token_ids),
            }
        )
        token_start = token_end

    decoded = tokenizer.decode(input_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    layout = {
        "prompt_text": prompt_text,
        "input_ids": input_ids,
        "decoded_prompt_text": decoded,
        "decoded_prompt_matches_text": decoded == prompt_text,
        "bos_token_id": int(tokenizer.bos_token_id),
        "segments": segments,
    }
    return by_owner, layout


def _write_private_inputs(output: Path, core, token_ids: list[list[int]], device, torch) -> dict[str, str]:
    hashes: dict[str, str] = {}
    hidden_size = int(core.embed_tokens.embedding_dim)
    for party, owner_ids in enumerate(token_ids):
        ids = torch.tensor(owner_ids, dtype=torch.long, device=device).unsqueeze(0)
        with torch.inference_mode():
            # Gemma3TextScaledWordEmbedding applies sqrt(hidden_size) here.
            values = core.embed_tokens(ids)[0].detach().to(device="cpu", dtype=torch.float32).numpy()
        if values.shape != (len(owner_ids), hidden_size):
            raise RuntimeError(f"Unexpected embedding shape for party {party}: {values.shape}")
        if not np.isfinite(values).all():
            raise RuntimeError(f"Non-finite official embeddings for party {party}")
        folder = output / f"party-{party}" / "Player-Data"
        folder.mkdir(parents=True)
        path = folder / f"Input-P{party}-0"
        np.savetxt(path, values.reshape(-1), fmt="%.17g")
        hashes[path.relative_to(output).as_posix()] = _digest(path)
    return hashes


def _weight_tensors(model, candidate_ids: list[int], torch) -> Iterator[tuple[str, object, bool]]:
    """Yield checkpoint tensors in the exact order consumed by the MPC graph.

    The boolean marks Gemma RMSNorm parameters, whose forward multiplier is
    ``1 + weight``.  Adding one is a semantic encoding of the official layer,
    not clipping or model scaling.
    """

    core = model.model
    for index, layer in enumerate(core.layers):
        attention = layer.self_attn
        mlp = layer.mlp
        yield f"layers.{index}.q_proj.weight", attention.q_proj.weight, False
        yield f"layers.{index}.k_proj.weight", attention.k_proj.weight, False
        yield f"layers.{index}.v_proj.weight", attention.v_proj.weight, False
        yield f"layers.{index}.o_proj.weight", attention.o_proj.weight, False
        yield f"layers.{index}.gate_proj.weight", mlp.gate_proj.weight, False
        yield f"layers.{index}.up_proj.weight", mlp.up_proj.weight, False
        yield f"layers.{index}.down_proj.weight", mlp.down_proj.weight, False
        yield f"layers.{index}.q_norm.multiplier", attention.q_norm.weight, True
        yield f"layers.{index}.k_norm.multiplier", attention.k_norm.weight, True
        yield f"layers.{index}.input_layernorm.multiplier", layer.input_layernorm.weight, True
        yield f"layers.{index}.post_attention_layernorm.multiplier", layer.post_attention_layernorm.weight, True
        yield f"layers.{index}.pre_feedforward_layernorm.multiplier", layer.pre_feedforward_layernorm.weight, True
        yield f"layers.{index}.post_feedforward_layernorm.multiplier", layer.post_feedforward_layernorm.weight, True
    yield "final_norm.multiplier", core.norm.weight, True
    row_ids = torch.tensor(candidate_ids, dtype=torch.long, device=model.lm_head.weight.device)
    yield "lm_head.rows[A,B,C,D]", model.lm_head.weight.index_select(0, row_ids), False


class _HashingTextWriter:
    def __init__(self, path: Path):
        self.path = path
        self._stream = None
        self._hash = hashlib.sha256()

    def __enter__(self):
        self._stream = self.path.open("wb")
        return self

    def write(self, value: str) -> int:
        data = value.encode("ascii")
        self._hash.update(data)
        return self._stream.write(data)

    def flush(self) -> None:
        self._stream.flush()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stream.close()

    @property
    def hexdigest(self) -> str:
        return self._hash.hexdigest()


def _export_public_weights(
    path: Path,
    model,
    candidate_ids: list[int],
    fraction_bits: int,
    torch,
) -> tuple[str, str, list[dict], int]:
    if not 1 <= fraction_bits <= 40:
        raise ValueError("fraction_bits must be in [1, 40]")
    scale = 1 << fraction_bits
    float_hash = hashlib.sha256()
    layout: list[dict] = []
    offset = 0
    int64_max = np.iinfo(np.int64).max

    writer = _HashingTextWriter(path)
    with writer as stream:
        for name, tensor, add_one in _weight_tensors(model, candidate_ids, torch):
            array = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            if add_one:
                array = array + np.float32(1.0)
            array = np.ascontiguousarray(array, dtype=np.float32)
            if not np.isfinite(array).all():
                raise RuntimeError(f"Non-finite official weight tensor: {name}")

            little_endian = array.astype("<f4", copy=False)
            float_hash.update(little_endian.tobytes(order="C"))
            flat = array.reshape(-1)
            maximum = float(np.max(np.abs(flat))) if flat.size else 0.0
            if maximum * scale + 0.5 > int64_max:
                raise OverflowError(f"Fixed-point int64 overflow in {name}: max_abs={maximum}")

            # Keep peak memory bounded while emitting the 270M-parameter text
            # file. np.rint uses deterministic ties-to-even rounding.
            for start in range(0, flat.size, 262_144):
                values = flat[start : start + 262_144].astype(np.float64)
                encoded = np.rint(values * scale)
                if not np.isfinite(encoded).all():
                    raise RuntimeError(f"Non-finite quantized values in {name}")
                np.savetxt(stream, encoded.astype(np.int64), fmt="%d")

            layout.append(
                {
                    "name": name,
                    "shape": list(array.shape),
                    "elements": int(flat.size),
                    "element_offset": offset,
                    "rmsnorm_one_added": add_one,
                }
            )
            offset += int(flat.size)

    return float_hash.hexdigest(), writer.hexdigest, layout, offset


def export(output: Path, case_id: str, fraction_bits: int = FRACTION_BITS, *,
           prompt_style: str = "raw", require_reference_quality: bool = False) -> dict:
    """Create a synthetic three-owner official Gemma 3 270M MPC bundle."""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    import huggingface_hub
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snapshot, revision = _resolve_snapshot()
    checkpoint_files, checkpoint_weights = _checkpoint_manifest(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot,
        local_files_only=True,
        use_fast=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model.to(device)
    model.eval()
    official_config = _validate_config(model)

    candidate_ids = _candidate_token_ids(tokenizer)
    case = get_case(case_id)
    facts = [heuristic_extract(bank_file) for bank_file in case.files]
    facts_by_bank = {item.institution_id: item for item in facts}
    if len(facts_by_bank) != len(facts):
        raise RuntimeError("Case extraction produced duplicate institution IDs")
    if prompt_style not in ("raw", "official-chat-rules"):
        raise ValueError("Unknown official prompt style")
    segment_texts = _prompt_segments(facts_by_bank, case.query, public_rules=prompt_style == "official-chat-rules")
    prompt_format = {"style": prompt_style}
    if prompt_style == "official-chat-rules":
        segment_texts, details = _chat_prompt_segments(tokenizer, segment_texts)
        prompt_format.update(details, public_rules_sha256=hashlib.sha256(PUBLIC_DECISION_RULES.encode()).hexdigest(),
                             rule_sources=["app/features.py:pack_features", "app/oracle.py:decide"])
    owner_ids, input_layout = _tokenize_segments(tokenizer, segment_texts)
    input_ids = input_layout["input_ids"]

    input_layout_path = output / "input-layout.json"
    input_layout_path.write_text(
        json.dumps(input_layout, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    all_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(all_ids)
    with torch.inference_mode():
        result = model(
            input_ids=all_ids,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=1,
        )
        last_logits = result.logits[0, -1]
        selected = last_logits[
            torch.tensor(candidate_ids, dtype=torch.long, device=last_logits.device)
        ].detach().to(device="cpu", dtype=torch.float32).numpy()
    if selected.shape != (4,) or not np.isfinite(selected).all():
        raise RuntimeError(f"Invalid official reference logits: {selected!r}")
    winner = int(np.argmax(selected))
    actual_class = DECISIONS[winner][1]

    quality = {"case_id": case.id, "checkpoint_revision": revision,
               "reference_class": actual_class, "expected_class": case.expected,
               "matched_expected": actual_class == case.expected, "prompt_format": prompt_format,
               "input_ids": input_ids, "party_lengths": [len(ids) for ids in owner_ids],
               "reference_logits": [float(value) for value in selected],
               "native_executed": False, "weights_modified": False, "synthetic_data_only": True}
    (output / "reference-quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    if require_reference_quality and not quality["matched_expected"]:
        raise RuntimeError("Official model fails authored task quality; native execution would not resolve it")

    inputs = _write_private_inputs(output, model.model, owner_ids, device, torch)

    public_path = output / "public-weights.txt"
    float_weights_sha256, public_weights_sha256, weight_layout, weight_elements = _export_public_weights(
        public_path,
        model,
        candidate_ids,
        fraction_bits,
        torch,
    )

    party_lengths = [len(ids) for ids in owner_ids]
    sequence_layout = [
        {
            "party": item["party"],
            "institution_id": item["institution_id"],
            "token_start": item["token_start"],
            "token_end": item["token_end"],
            "token_length": item["token_length"],
            "includes_public_prefix": item["includes_public_prefix"],
            "includes_public_suffix": item["includes_public_suffix"],
        }
        for item in input_layout["segments"]
    ]
    logits_in_abcd_order = [float(value) for value in selected]
    logits_by_class = {
        class_name: float(selected[index])
        for index, (_, class_name) in enumerate(DECISIONS)
    }
    config_path = snapshot / "config.json"
    embed_scale = float(getattr(model.model.embed_tokens, "scalar_embed_scale", 640**0.5))
    receipt = {
        "case_id": case_id,
        "synthetic_data_only": True,
        "model_source": f"official:{MODEL_ID}@{revision}",
        "prompt_format": prompt_format,
        "model_id": MODEL_ID,
        "requested_revision": REQUESTED_REVISION,
        "checkpoint_revision": revision,
        "checkpoint_config_sha256": _digest(config_path),
        "checkpoint_files": checkpoint_files,
        "checkpoint_weight_files": checkpoint_weights,
        "official_config": official_config,
        "weights_modified": False,
        "quantization": {
            "method": "round_ties_to_even(value * 2**fraction_bits)",
            "integer_type": "int64",
            "fraction_bits": fraction_bits,
            "allowed_model_change": "fixed-point quantization only",
        },
        "fraction_bits": fraction_bits,
        "weight_order_per_layer": list(WEIGHT_ORDER),
        "weight_layout": weight_layout,
        "weight_elements": weight_elements,
        "canonical_float_format": "concatenated little-endian float32 C-order in weight_layout order",
        "float_weights_sha256": float_weights_sha256,
        "public_weights_sha256": public_weights_sha256,
        "norm_encoding": "1 + official checkpoint RMSNorm parameter",
        "projection_scaling": None,
        "residual_scaling": None,
        "lm_head_bias": None,
        "lm_head_rows": {
            letter: {"class": class_name, "token_id": candidate_ids[index]}
            for index, (letter, class_name) in enumerate(DECISIONS)
        },
        "embedding_module": "model.model.embed_tokens(input_ids)",
        "embedding_scale": embed_scale,
        "input_layout_file": input_layout_path.name,
        "input_layout_sha256": _digest(input_layout_path),
        "party_lengths": party_lengths,
        "sequence_length": sum(party_lengths),
        "sequence_layout": sequence_layout,
        "input_ids": input_ids,
        "mpc_sequence_limit": 1024,
        "mpc_sequence_within_limit": sum(party_lengths) <= 1024,
        "inputs": inputs,
        "compute_parties": 3,
        "corrupt_threshold": 1,
        "private_output_party": 0,
        "mpc_revealed_value": "class_index_only",
        "reference_graph": "official float32 eager Gemma3ForCausalLM, all 18 layers, last position",
        "reference_logits_to_keep": 1,
        "actual_class": actual_class,
        "reference_class": actual_class,
        "reference_letter": DECISIONS[winner][0],
        "reference_logits_order": [letter for letter, _ in DECISIONS],
        "reference_logits": logits_in_abcd_order,
        "reference_logits_by_class": logits_by_class,
        "expected_class": case.expected,
        "matched_expected": actual_class == case.expected,
        "extractor": "heuristic_extract",
        "extractor_source_spans_shared": False,
        "framework": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "numpy": np.__version__,
            "device_type": device.type,
            "dtype": "float32",
            "attention_implementation": "eager",
            "cuda_tf32": False if device.type == "cuda" else None,
        },
        "exporter": {
            "path": Path(__file__).resolve().as_posix(),
            "sha256": _digest(Path(__file__).resolve()),
            "argv": list(sys.argv),
        },
    }
    receipt_path = output / "export-receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


def _main() -> int:
    parser = argparse.ArgumentParser(
        description="Export cached official google/gemma-3-270m-it for the three-party MPC runner."
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", default="horizon-balloon")
    parser.add_argument("--fraction-bits", type=int, default=FRACTION_BITS)
    parser.add_argument("--prompt-style", choices=("raw", "official-chat-rules"), default="raw")
    parser.add_argument("--require-reference-quality", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            export(args.output, args.case, args.fraction_bits,
                   prompt_style=args.prompt_style, require_reference_quality=args.require_reference_quality),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
