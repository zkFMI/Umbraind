"""Real frozen-270M encoding and integer-yen MPC inputs. No recorded verdicts.

The fitted projections are recovered once from the original 64 training examples.
Only projections/model/compiled code may be cached; target encodings and native
protocol randomness are regenerated for each request by the outcome-first runner.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np

from app.cases import get_case
from app.features import inflow_bucket
from app.mpc.confidential_credit_export import (
    CLASSES, F, HORIZONS, LOGIC_CODES, POLICY_ANCHORS, SYSTEM_PROMPTS,
    _fit_pca, _llm_embed_text, _extract_policy_gates_with_gemma,
    _fixed_mlp_forward, compute_joint_features_q24, factual_logic_q24,
    encode_credit_target_p0_only, encode_reference_vault, _truth_logic_vector,
)
from app.mpc.official_spdz_export import MODEL_ID, OWNER_BANKS, _facts_payload, _query_payload, _validate_config
from app.mpc.learned_fusion_export import state_digest

REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
CHECKPOINT_SHA = "700b710a9a99c295ed546647aa81cacf9f81f4c573ea2be613a0e2517a44afab"
PINNED_PROJECTION_SHA = "c0995ff98b84a253e82bd02a4736d0a8596dea15835b5a788bec0a27d0a3e7cb"
ARTIFACT = Path(__file__).resolve().parents[1] / "data/confidential-credit-live"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_yen(facts: dict) -> list[int]:
    """No float conversion, division, or quantization in the accounting input."""
    amounts = [facts["available_cash"], facts["restricted_cash"]]
    for horizon in HORIZONS:
        amounts.append(sum(item["amount"] for item in facts.get("scheduled_outflows", [])
                           if item["month_offset"] is None or 0 <= item["month_offset"] <= horizon))
    for bucket in ("confirmed", "conditional"):
        for horizon in HORIZONS:
            amounts.append(sum(item["amount"] for item in facts.get("expected_inflows", [])
                               if inflow_bucket(item["month_offset"], item["condition"], horizon) == bucket))
    if any(type(x) is not int for x in amounts):
        raise ValueError("Currency must be integer JPY")
    # k=48/f=24 neural arithmetic needs bounded encoded feature magnitudes.
    # The stricter bound is checked from actual joint/weights below, not a credit rule.
    if sum(abs(x) for x in amounts) >= 2**60:
        raise ValueError("Currency exceeds this circuit's signed 64-bit accounting domain")
    return amounts


def integer_yen_features(target, prompts, refs, yen_rows, facilities, horizons):
    """Shared live/research accounting; no model prediction or truth labels."""
    joint = compute_joint_features_q24(target, prompts, refs)
    for i, (facility, horizon_months) in enumerate(zip(facilities, horizons, strict=True)):
        if type(facility) is not int or abs(facility) >= 2**60:
            raise ValueError("Facility is outside the signed integer-yen circuit domain")
        h = HORIZONS.index(horizon_months)
        gates = np.sum([p[i, :3] for p in prompts], axis=0)
        if any(x not in (0, F) for x in gates):
            raise ValueError("Unsupported policy routing: expected exclusive binary domain gates")
        yen = [rows[i] for rows in yen_rows]
        cash = sum(r[0] for r in yen)-int(gates[0]//F)*sum(r[1] for r in yen)
        out = int(gates[1]//F)*sum(r[2+h] for r in yen)
        cond = int(gates[2]//F)*sum(r[10+h] for r in yen)
        confirmed = sum(r[6+h]+r[10+h] for r in yen)-cond
        need = out+facility
        joint[i, [10, 11, 13, 14]] = np.array(
            [out>0, cond>0, cash+confirmed<need, cash+confirmed+cond<need], dtype=np.int64)*F
    return joint


def verified_artifact(name, source):
    data = (ARTIFACT / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != source["sha256"][name]:
        raise RuntimeError(f"Frozen fusion artifact changed: {name}")
    return data


def projection_identity(source, original_parameters):
    return {"source": source, "checkpoint_revision": REVISION,
            "original_parameter_sha256": original_parameters, "training_rows": 64,
            "evaluation_used": False, "fusion_training_executed": False}


def load_projections(path, receipt_path, source, original_parameters,
                     expected_sha256=PINNED_PROJECTION_SHA):
    receipt = json.loads(receipt_path.read_text())
    for name, expected in projection_identity(source, original_parameters).items():
        if receipt.get(name) != expected:
            raise RuntimeError(f"Recovered projections do not match the current {name}")
    payload = path.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    if checksum != expected_sha256:
        raise RuntimeError("Recovered projections differ from the pinned training artifact")
    if checksum != receipt.get("projection_sha256"):
        raise RuntimeError("Recovered projections changed")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return dict(archive), checksum


@lru_cache(maxsize=1)
def runtime():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    started = time.monotonic()
    packaged = os.environ.get("UMBRA_MODEL_SNAPSHOT")
    snapshot = Path(packaged) if packaged else Path(snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True))
    if snapshot.name != REVISION or digest(snapshot / "model.safetensors") != CHECKPOINT_SHA:
        raise RuntimeError("Pinned original 270M checkpoint unavailable or changed; no fallback")
    torch.set_num_threads(8)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                dtype=torch.float32, attn_implementation="eager").eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    _validate_config(model)
    before = state_digest(model)
    anchors = np.stack([_llm_embed_text(model, tokenizer, text)[0] for text in POLICY_ANCHORS])
    neutral = _llm_embed_text(model, tokenizer, "General financial review.")[0]
    source = json.loads((ARTIFACT / "source.json").read_text())
    train_bytes = verified_artifact("train.json", source)
    verified_artifact("public-weights.txt", source)
    projections = ARTIFACT / "projections.npz"
    receipt_path = ARTIFACT / "projection-receipt.json"
    # A fully populated cache can be mounted read-only in serving containers.
    if not projections.is_file() or not receipt_path.is_file():
        from filelock import FileLock
        from tempfile import TemporaryDirectory
        with FileLock(str(projections) + ".lock"):
            if not projections.is_file() or not receipt_path.is_file():
                train = json.loads(train_bytes)
                if len(train) != 64 or any(row["group"] != "train" for row in train):
                    raise RuntimeError("Projection recovery must use only the original 64 training examples")
                prompts = [_extract_policy_gates_with_gemma(model, tokenizer, SYSTEM_PROMPTS[b], anchors, neutral)[1] for b in OWNER_BANKS]
                pm, pc = _fit_pca(np.stack(prompts), 3)
                target_raw, reference_raw = [], [[], [], []]
                for row in train:
                    target_raw.append(encode_credit_target_p0_only(0, row["query"], SYSTEM_PROMPTS["harbor"], model, tokenizer)[1])
                    for party, bank in enumerate(OWNER_BANKS):
                        reference_raw[party].append(encode_reference_vault(party, bank, row["facts"][party], SYSTEM_PROMPTS[bank], None, model, tokenizer)[1])
                tm, tc = _fit_pca(np.stack(target_raw), 4)
                rm, rc = _fit_pca(np.concatenate([np.stack(x) for x in reference_raw]), 6)
                with TemporaryDirectory(dir=ARTIFACT) as temp:
                    tmp = Path(temp)
                    archive = tmp / projections.name
                    np.savez(archive, prompt_mean=pm, prompt_components=pc, target_mean=tm,
                             target_components=tc, ref_mean=rm, ref_components=rc)
                    record = projection_identity(source, before) | {
                        "projection_sha256": digest(archive), "setup_seconds": time.monotonic()-started,
                    }
                    receipt = tmp / receipt_path.name
                    receipt.write_text(json.dumps(record, indent=2))
                    archive.replace(projections)
                    receipt.replace(receipt_path)
    arrays, projection_sha = load_projections(projections, receipt_path, source, before)
    return model, tokenizer, anchors, neutral, arrays, before, source, projection_sha


def prepare(root: Path, output: Path, manifest: dict) -> dict:
    """Called inside the existing sealed, atomic outcome-first launch."""
    started = time.monotonic()
    model, tokenizer, anchors, neutral, pca, before, source, projection_sha = runtime()
    if json.loads((ARTIFACT / "source.json").read_text()) != source:
        raise RuntimeError("Serving projection and current fusion source differ")
    verified_artifact("train.json", source)
    weights = verified_artifact("public-weights.txt", source)
    case = get_case(manifest["live_credit_case"])
    query = _query_payload(case.query)
    # Structured public fixtures are the authoritative ledgers, also shown in UI.
    facts = [_facts_payload(case.file_for(b).fallback.model_copy(deep=True)) for b in OWNER_BANKS]
    target_s, target_v, t_meta = encode_credit_target_p0_only(0, query, SYSTEM_PROMPTS["harbor"], model, tokenizer)
    target = np.rint(np.r_[target_s, (target_v-pca["target_mean"])@pca["target_components"]]*F).astype(np.int64)[None, :]
    prompts, refs, yen, audits = [], [], [], []
    for party, bank in enumerate(OWNER_BANKS):
        gates, pv, tokens, prompt_hash = _extract_policy_gates_with_gemma(model, tokenizer, SYSTEM_PROMPTS[bank], anchors, neutral)
        prompt = np.r_[gates, (pv-pca["prompt_mean"])@pca["prompt_components"], pv.mean()]
        rs, rv, meta = encode_reference_vault(party, bank, facts[party], SYSTEM_PROMPTS[bank], None, model, tokenizer)
        prompts.append(np.rint(prompt*F).astype(np.int64)[None, :])
        refs.append(np.rint(np.r_[rs, (rv-pca["ref_mean"])@pca["ref_components"]]*F).astype(np.int64)[None, :])
        yen.append(reference_yen(facts[party]))
        audits.append({**meta, "policy_tokens": tokens, "policy_prompt_sha256": prompt_hash,
                       "policy_gates": gates.tolist(), "integer_yen_inputs": 14})
    joint = integer_yen_features(target, prompts, refs, [[row] for row in yen],
                                 [query["facility_amount"]], [query["horizon_months"]])
    raw_weights = np.array([int(x) for x in weights.split()], dtype=np.int64)
    w1, b1 = raw_weights[:1536].reshape(32, 48), raw_weights[1536:1568]
    w2, b2 = raw_weights[1568:1856].reshape(9, 32), raw_weights[1856:1865]
    # Verify the actual encoded features and products fit the pinned sfix format.
    hidden_bound = (np.abs(joint.astype(object)) @ np.abs(w1.astype(object)).T)//F + np.abs(b1)
    output_bound = (hidden_bound @ np.abs(w2.astype(object)).T)//F + np.abs(b2)
    if max(max(abs(int(x)) for x in joint.flat), max(map(int, hidden_bound.flat)), max(map(int, output_bound.flat))) >= 2**47:
        raise ValueError("Input exceeds the pinned neural fixed-point numeric range")
    scores = _fixed_mlp_forward(joint, w1, b1, w2, b2)
    predicted = int(scores[0, :4].argmax())
    logic = factual_logic_q24(joint, np.array([predicted]))[0].tolist()
    truth_class, truth_logic = _truth_logic_vector(facts, query)  # evaluation only; never the released result
    after = state_digest(model)
    if after != before:
        raise RuntimeError("Original Gemma parameters changed")
    bundle = output/"bundle"
    bundle.mkdir()
    inputs = {}
    for party in range(3):
        lines = ([*target.flat, query["facility_amount"]] if party == 0 else []) + [*prompts[party].flat, *refs[party].flat, *yen[party]]
        relative = f"party-{party}/Player-Data/Input-P{party}-0"
        path = bundle/relative
        path.parent.mkdir(parents=True)
        path.write_text("\n".join(map(str, lines))+"\n")
        inputs[relative] = digest(path)
    (bundle/"public-weights.txt").write_bytes(weights)
    result = {
        "checkpoint_revision": REVISION, "checkpoint_weight_sha256": CHECKPOINT_SHA,
        "original_parameter_sha256_before": before, "original_parameter_sha256_after": after,
        "weights_modified": False, "training_executed": False,
        "encoder_executed_this_request": True, "gemma_forward_calls_this_request": 7,
        "case_count": 1, "integer_yen": True, "input_sha256": inputs,
        "public_weights_sha256": digest(bundle/"public-weights.txt"),
        "projection_sha256": projection_sha,
        "target_encoder": t_meta, "reference_encoders": audits,
        "input_fingerprint": hashlib.sha256(json.dumps({"query": query, "facts": facts, "prompts": SYSTEM_PROMPTS}, sort_keys=True).encode()).hexdigest(),
        "gemma_and_export_seconds": time.monotonic()-started,
        "dp_channel": {"same_class_weight": 2**32, "each_other_class_weight": 0, "exact_privacy_parameter": None},
        "cases": [{"case_id": case.id, "group": "authored", "authored_class": truth_class,
                   "authored_logic_bits": truth_logic, "synthetic_fixed_class": CLASSES[predicted],
                   "synthetic_fixed_logic_bits": logic}],
        "evaluation_summary": {"population": "one current public synthetic request; no generalization claim"},
    }
    (bundle/"export-receipt.json").write_text(json.dumps(result, indent=2))
    return result
