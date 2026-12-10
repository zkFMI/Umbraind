"""Confidential Multi-Party Credit Decision & Logic Exporter (Frozen Gemma 3 270M + MP-SPDZ).

Implements the 3-party confidential underwriting architecture:
- Credit Target Data T (facility, horizon, purpose): input ONLY by Party 0 (applicant bank).
  Foreign parties (Party 1, Party 2) never receive T in their vault encoders.
- Confidential System Prompts S_i: input by ALL 3 parties (Party 0, Party 1, Party 2).
- Confidential Reference Data R_i: input by ALL 3 parties (Party 0, Party 1, Party 2).
- Outputs (4-class Credit Decision Verdict + 5-flag Decision Logic): revealed ONLY to Party 0 via reveal_to(0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from app.cases import get_case
from app.extract import heuristic_extract
from app.features import AMOUNT_UNIT, INSTRUMENT_CATALOG, pack_features
from app.oracle import decide, reason_codes
from app.schemas import BankFacts, Inflow, Outflow, Query
from app.mpc.official_spdz_export import (
    MODEL_ID, OWNER_BANKS, DECISIONS, _candidate_token_ids, _canonical_json,
    _checkpoint_manifest, _facts_payload, _query_payload, _validate_config,
)
from app.mpc.learned_fusion_export import generate, state_digest

CLASSES = [name for _, name in DECISIONS]
LOGIC_CODES = (
    "balloon_in_horizon",
    "conditional_inflow_material",
    "instrument_overlap",
    "liquidity_gap_if_condition_fails",
    "liquidity_gap_unconditional",
)
HORIZONS = (1, 2, 3, 6)
F = 1 << 24
TARGET_DIM = 9
PROMPT_DIM = 8
REF_DIM = 28
JOINT_DIM = 48
HIDDEN_DIM = 32
OUT_DIM = 9

# Confidential institution-specific System Prompts (S_0, S_1, S_2).
SYSTEM_PROMPTS = {
    "harbor": (
        "SYSTEM POLICY — HARBOR COMMERCIAL BANK (OPERATING & RESERVE UNDERWRITING)\n"
        "Domain: Operating Cash & Restricted Reserves.\n"
        "Rule 1 (Reserve Deduction): Deduct all restricted tax and sweep reserves from available "
        "operating cash before computing net syndicate liquidity.\n"
        "Rule 2 (Collateral Exclusivity): Flag any pledged invoice or deposit instrument for "
        "cross-institution overlap verification."
    ),
    "northbridge": (
        "SYSTEM POLICY — NORTHBRIDGE CAPITAL (TERM DEBT & MATURITY UNDERWRITING)\n"
        "Domain: Scheduled Term Outflows & Balloon Maturities.\n"
        "Rule 1 (Horizon Cutoff): Treat all scheduled balloon and installment outflows maturing "
        "on or before the applicant review horizon as mandatory cash obligations with zero grace; "
        "exclude outflows maturing strictly after the review horizon.\n"
        "Rule 2 (Collateral Exclusivity): Enforce single-lender collateral assignment across files."
    ),
    "cedar": (
        "SYSTEM POLICY — CEDAR EQUIPMENT FINANCE (RECEIVABLE CONDITIONALITY UNDERWRITING)\n"
        "Domain: Trade Receivables & Conditional Inflows.\n"
        "Rule 1 (Conditionality Separation): Separate expected inflows conditioned on yard inspection, "
        "covenant, or unconfirmed acceptance from unconditional confirmed cash; require confirmation "
        "(need_info) if horizon coverage depends on conditional inflows, and decline (infeasible) if "
        "cash plus all inflows remains insufficient.\n"
        "Rule 2 (Collateral Exclusivity): Verify lease and purchase-order instruments have no overlap."
    ),
}

POLICY_ANCHORS = (
    "Domain: Operating Cash & Restricted Reserves. Deduct all restricted tax and sweep reserves from available operating cash before computing net syndicate liquidity.",
    "Domain: Scheduled Term Outflows & Balloon Maturities. Treat all scheduled balloon and installment outflows maturing on or before the applicant review horizon as mandatory cash obligations.",
    "Domain: Trade Receivables & Conditional Inflows. Separate expected inflows conditioned on yard inspection, covenant, or unconfirmed acceptance from unconditional confirmed cash.",
    "Rule 2 (Collateral Exclusivity): Flag any pledged invoice, lease, or deposit instrument for cross-institution overlap verification across files.",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reconstruct_facts(payload: dict) -> BankFacts:
    return BankFacts(
        institution_id=payload["institution_id"],
        available_cash=int(payload["available_cash"]),
        restricted_cash=int(payload["restricted_cash"]),
        scheduled_outflows=[
            Outflow(amount=int(x["amount"]), month_offset=x["month_offset"], kind=x["kind"])
            for x in payload.get("scheduled_outflows", [])
        ],
        expected_inflows=[
            Inflow(amount=int(x["amount"]), month_offset=x["month_offset"], condition=x["condition"])
            for x in payload.get("expected_inflows", [])
        ],
        instruments=list(payload.get("instruments", [])),
        uncertainties=list(payload.get("uncertainties", [])),
        evidence=list(payload.get("evidence", [])),
        confidence=0.95,
    )


def _reconstruct_query(payload: dict) -> Query:
    return Query(
        applicant_bank=payload["applicant_bank"],
        subject=payload["subject"],
        facility_amount=int(payload["facility_amount"]),
        horizon_months=int(payload["horizon_months"]),
        purpose=payload["purpose"],
    )


def _truth_logic_vector(facts_list: list[dict], query_dict: dict) -> tuple[str, list[int]]:
    banks = [_reconstruct_facts(f) for f in facts_list]
    query = _reconstruct_query(query_dict)
    pack = pack_features(banks, query)
    verdict = decide(pack)
    codes = set(reason_codes(pack, verdict))
    return verdict, [1 if code in codes else 0 for code in LOGIC_CODES]


def _llm_embed_text(model, tokenizer, text: str) -> tuple[np.ndarray, int, str]:
    import torch

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        hidden_all = model.model(**encoded, use_cache=False).last_hidden_state[0]
    vec = hidden_all.mean(dim=0).cpu().numpy().astype(np.float64)
    norm = np.linalg.norm(vec) + 1e-12
    return vec / norm, int(encoded.input_ids.shape[1]), sha(prompt.encode())


def _extract_policy_gates_with_gemma(
    model, tokenizer, system_prompt_text: str, anchor_vecs: np.ndarray, neutral_vec: np.ndarray,
    *, embed_text=None,
) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Use frozen Gemma 3 270M to extract the 4 policy gates and 640-d embedding from S_i."""
    if not system_prompt_text.strip():
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64), np.zeros(640, dtype=np.float64), 0, sha(b"")
    vec, n_tokens, prompt_hash = (embed_text or _llm_embed_text)(model, tokenizer, system_prompt_text)
    domain_sims = anchor_vecs[:3] @ vec
    # Temperature-sharpened softmax over the 3 specialized underwriting domains in Gemma space
    logits = (domain_sims - domain_sims.max()) * 80.0
    probs = np.exp(logits)
    probs = probs / probs.sum()
    # Hard-routed policy gate in [0, 1] from frozen Gemma domain classification
    specialized = np.zeros(3, dtype=np.float64)
    specialized[int(np.argmax(probs))] = 1.0
    # Collateral exclusivity gate (anchor 3 vs neutral prompt baseline)
    ovl_sim = float(anchor_vecs[3] @ vec - anchor_vecs[3] @ neutral_vec)
    ovl_gate = 1.0 / 3.0 if ovl_sim > 0.0 else 0.0
    gates = np.array([specialized[0], specialized[1], specialized[2], ovl_gate], dtype=np.float64)
    return gates, vec, n_tokens, prompt_hash


def encode_credit_target_p0_only(
    party_index: int, query: dict, system_prompt_p0: str, model, tokenizer, *, embed_text=None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Encode Credit Target Data T. Strictly restricted to Party 0 (applicant bank)."""
    if party_index != 0:
        raise RuntimeError("Security violation: Credit Target Data T can only be encoded by Party 0")
    facility_scaled = float(query["facility_amount"]) / AMOUNT_UNIT
    horizon = int(query["horizon_months"])
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported review horizon: {horizon}")
    horizon_selector = [1.0 if h == horizon else 0.0 for h in HORIZONS]
    text = (
        f"{system_prompt_p0}\n"
        f"APPLICANT CREDIT TARGET (CONFIDENTIAL TO PARTY 0):\n"
        f"Query: {_canonical_json(query)}"
    )
    llm_vec, n_tokens, prompt_hash = (embed_text or _llm_embed_text)(model, tokenizer, text)
    scalars = np.array([facility_scaled, *horizon_selector], dtype=np.float64)
    meta = {"party": 0, "kind": "credit_target_T", "tokens": n_tokens, "prompt_sha256": prompt_hash}
    return scalars, llm_vec, meta


def encode_reference_vault(
    party_index: int, bank_id: str, facts: dict, system_prompt: str, query_must_be_none, model, tokenizer,
    *, embed_text=None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Encode Reference Data R_i in party i's vault. Foreign parties NEVER receive query T."""
    if query_must_be_none is not None:
        raise RuntimeError(
            f"Security violation: Reference encoder for party {party_index} ({bank_id}) received Credit Target T"
        )
    scalars = reference_scalars(facts)
    text = (
        f"{system_prompt}\n"
        f"INSTITUTION CONFIDENTIAL REFERENCE LEDGER ({bank_id}):\n"
        f"Facts: {_canonical_json(facts)}"
    )
    llm_vec, n_tokens, prompt_hash = (embed_text or _llm_embed_text)(model, tokenizer, text)
    meta = {
        "party": party_index, "owner": bank_id, "kind": "reference_data_R",
        "credit_target_passed": False, "tokens": n_tokens, "prompt_sha256": prompt_hash,
    }
    return scalars, llm_vec, meta


def reference_scalars(facts: dict) -> np.ndarray:
    """The declared 8-instrument input vocabulary must not discard unknown IDs."""
    f_obj = _reconstruct_facts(facts)
    unknown = set(f_obj.instruments) - set(INSTRUMENT_CATALOG)
    if unknown:
        raise ValueError("Instrument IDs outside the declared circuit vocabulary; encode them before inference")
    avail_scaled = float(f_obj.available_cash) / AMOUNT_UNIT
    restrict_scaled = float(f_obj.restricted_cash) / AMOUNT_UNIT

    out_by_h = []
    conf_by_h = []
    cond_by_h = []
    for h in HORIZONS:
        out_h = sum(
            item.amount for item in f_obj.scheduled_outflows
            if item.month_offset is None or 0 <= item.month_offset <= h
        )
        conf_h = sum(
            item.amount for item in f_obj.expected_inflows
            if (item.month_offset is None or item.month_offset <= h)
            and item.condition not in {"inspection", "covenant", "unknown"}
        )
        cond_h = sum(
            item.amount for item in f_obj.expected_inflows
            if (item.month_offset is None or item.month_offset <= h)
            and item.condition in {"inspection", "covenant", "unknown"}
        )
        out_by_h.append(float(out_h) / AMOUNT_UNIT)
        conf_by_h.append(float(conf_h) / AMOUNT_UNIT)
        cond_by_h.append(float(cond_h) / AMOUNT_UNIT)

    inst_bits = [1.0 if name in f_obj.instruments else 0.0 for name in INSTRUMENT_CATALOG]
    scalars = np.array(
        [avail_scaled, restrict_scaled, *out_by_h, *conf_by_h, *cond_by_h, *inst_bits],
        dtype=np.float64,
    )
    if scalars.shape != (22,):
        raise RuntimeError(f"Unexpected reference scalar shape: {scalars.shape}")
    return scalars


def _fit_pca(matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0, keepdims=True)
    centered = matrix - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:k].T.copy()
    return mean.squeeze(0), components


def _project_pca(vec: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (vec - mean) @ components


def compute_joint_features_q24(
    target_q24: np.ndarray,
    prompts_q24: list[np.ndarray],
    refs_q24: list[np.ndarray],
) -> np.ndarray:
    """Q24 floor reference of Stage3; native secure truncation can round up."""
    cases = target_q24.shape[0]
    joint_q24 = np.zeros((cases, JOINT_DIM), dtype=np.int64)
    th_pos = 0
    th_neg = 0
    th_one_half = 25165824
    th_half = 8388608

    def mul_q24(a: int, b: int) -> int:
        return int((int(a) * int(b)) >> 24)

    for c in range(cases):
        g_res = int(prompts_q24[0][c, 0]) + int(prompts_q24[1][c, 0]) + int(prompts_q24[2][c, 0])
        g_hor = int(prompts_q24[0][c, 1]) + int(prompts_q24[1][c, 1]) + int(prompts_q24[2][c, 1])
        g_cond = int(prompts_q24[0][c, 2]) + int(prompts_q24[1][c, 2]) + int(prompts_q24[2][c, 2])
        g_ovl = int(prompts_q24[0][c, 3]) + int(prompts_q24[1][c, 3]) + int(prompts_q24[2][c, 3])

        raw_out = sum(
            mul_q24(
                int(target_q24[c, 1 + h]),
                int(refs_q24[0][c, 2 + h]) + int(refs_q24[1][c, 2 + h]) + int(refs_q24[2][c, 2 + h]),
            )
            for h in range(4)
        )
        raw_conf = sum(
            mul_q24(
                int(target_q24[c, 1 + h]),
                int(refs_q24[0][c, 6 + h]) + int(refs_q24[1][c, 6 + h]) + int(refs_q24[2][c, 6 + h]),
            )
            for h in range(4)
        )
        raw_cond = sum(
            mul_q24(
                int(target_q24[c, 1 + h]),
                int(refs_q24[0][c, 10 + h]) + int(refs_q24[1][c, 10 + h]) + int(refs_q24[2][c, 10 + h]),
            )
            for h in range(4)
        )

        avail = int(refs_q24[0][c, 0]) + int(refs_q24[1][c, 0]) + int(refs_q24[2][c, 0])
        restrict = int(refs_q24[0][c, 1]) + int(refs_q24[1][c, 1]) + int(refs_q24[2][c, 1])
        cash_net = avail - mul_q24(g_res, restrict)
        outflow = mul_q24(g_hor, raw_out)
        conditional = mul_q24(g_cond, raw_cond)
        confirmed = raw_conf + (raw_cond - conditional)
        facility = int(target_q24[c, 0])
        need = outflow + facility
        margin_uncond = cash_net + confirmed - need
        margin_total = margin_uncond + conditional

        dup_count = sum(
            1
            for k in range(8)
            if (int(refs_q24[0][c, 14 + k]) + int(refs_q24[1][c, 14 + k]) + int(refs_q24[2][c, 14 + k])) > th_one_half
        )
        ovl_count = dup_count * F
        ovl_gated = mul_q24(g_ovl, ovl_count)

        has_balloon = F if outflow > th_pos else 0
        has_cond = F if conditional > th_pos else 0
        has_ovl = F if ovl_gated > th_half else 0
        short_uncond = F if margin_uncond < th_neg else 0
        short_total = F if margin_total < th_neg else 0

        joint_q24[c, 0] = cash_net
        joint_q24[c, 1] = restrict
        joint_q24[c, 2] = outflow
        joint_q24[c, 3] = confirmed
        joint_q24[c, 4] = conditional
        joint_q24[c, 5] = facility
        joint_q24[c, 6] = need
        joint_q24[c, 7] = margin_uncond
        joint_q24[c, 8] = margin_total
        joint_q24[c, 9] = ovl_gated
        joint_q24[c, 10] = has_balloon
        joint_q24[c, 11] = has_cond
        joint_q24[c, 12] = has_ovl
        joint_q24[c, 13] = short_uncond
        joint_q24[c, 14] = short_total
        joint_q24[c, 15] = g_res
        joint_q24[c, 16:20] = target_q24[c, 5:9]
        joint_q24[c, 20] = g_hor
        joint_q24[c, 21] = g_cond
        joint_q24[c, 22] = g_ovl
        for d in range(4):
            joint_q24[c, 23 + d] = (
                int(prompts_q24[0][c, 4 + d]) + int(prompts_q24[1][c, 4 + d]) + int(prompts_q24[2][c, 4 + d])
            )
        joint_q24[c, 27] = int(refs_q24[0][c, 0]) - int(refs_q24[0][c, 1])
        joint_q24[c, 28] = int(refs_q24[1][c, 0]) - int(refs_q24[1][c, 1])
        joint_q24[c, 29] = int(refs_q24[2][c, 0]) - int(refs_q24[2][c, 1])
        joint_q24[c, 30:36] = refs_q24[0][c, 22:28]
        joint_q24[c, 36:42] = refs_q24[1][c, 22:28]
        joint_q24[c, 42:48] = refs_q24[2][c, 22:28]
    return joint_q24


def _fixed_mlp_forward(
    joint_q24: np.ndarray, w1_q24: np.ndarray, b1_q24: np.ndarray, w2_q24: np.ndarray, b2_q24: np.ndarray
) -> np.ndarray:
    """Q24 floor reference, not a proof of native probabilistic truncation."""
    cases = joint_q24.shape[0]
    scores_q24 = np.zeros((cases, OUT_DIM), dtype=np.int64)
    for c in range(cases):
        h_q24 = np.zeros(HIDDEN_DIM, dtype=np.int64)
        for j in range(HIDDEN_DIM):
            acc = sum(int(joint_q24[c, k]) * int(w1_q24[j, k]) for k in range(JOINT_DIM))
            val = (acc >> 24) + int(b1_q24[j])
            h_q24[j] = val if val > 0 else 0
        for j in range(OUT_DIM):
            acc = sum(int(h_q24[k]) * int(w2_q24[j, k]) for k in range(HIDDEN_DIM))
            scores_q24[c, j] = (acc >> 24) + int(b2_q24[j])
    return scores_q24


def factual_logic_q24(joint_q24: np.ndarray, class_indices: np.ndarray) -> np.ndarray:
    """Evidence flags are observations, not the auxiliary learned logits.

    Gap explanations also require the corresponding selected verdict. Never
    invent a conditional payment just because it correlated with collateral
    overlap in the training corpus.
    """
    present = joint_q24[:, 10:15] > 0
    return np.column_stack((present[:, 0], present[:, 1], present[:, 2],
                            (class_indices == 1) & present[:, 1] & present[:, 3],
                            (class_indices == 3) & present[:, 4])).astype(np.int64)


def export(output: Path, revision: str, case_ids: list[str], epsilon: str = "none") -> dict:
    if epsilon != "none":
        raise ValueError("Class-only RR does not protect exact reason flags. This circuit supports exact P0 output only; use the separate class-only DP circuit for output DP.")
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from tools.split_privacy_metrics import analyze

    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = Path(snapshot_download(MODEL_ID, revision=revision, local_files_only=True))
    if snapshot.name != revision:
        raise RuntimeError("Pinned original checkpoint unavailable; no fallback")
    checkpoint_files, checkpoint_weights = _checkpoint_manifest(snapshot)
    torch.set_num_threads(8)
    torch.manual_seed(20261015)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval().requires_grad_(False)
    _validate_config(model)
    original_before = state_digest(model)

    # 1. Build disjoint synthetic training (64) and evaluation (32 holdout + 4 authored) sets.
    train = generate(2026101501, 64, "train")
    holdout = generate(2026101502, 32, "holdout")
    authored = []
    for case_id in case_ids:
        case = get_case(case_id)
        authored.append({
            "case_id": case_id,
            "group": "authored",
            "query": _query_payload(case.query),
            "authored_class": case.expected,
            "facts": [_facts_payload(heuristic_extract(case.file_for(bank))) for bank in OWNER_BANKS],
        })

    def identity(row):
        return sha(_canonical_json({"query": row["query"], "facts": row["facts"]}).encode())

    training_ids = {identity(row) for row in train}
    evaluation = holdout + authored
    evaluation_ids = {identity(row) for row in evaluation}
    if len(training_ids) != len(train) or len(evaluation_ids) != len(evaluation) or training_ids & evaluation_ids:
        raise RuntimeError("Training/evaluation duplicate or overlap")

    corpus = {
        "train": train,
        "holdout": holdout,
        "authored": authored,
        "seeds": {"train": 2026101501, "holdout": 2026101502},
        "truth_provider": "existing app.oracle.decide and reason_codes on structured facts; authored labels unchanged",
        "authored_evaluation_used_for_training": False,
    }
    corpus_bytes = (json.dumps(corpus, indent=2) + "\n").encode()
    (output / "synthetic-corpus.json").write_bytes(corpus_bytes)
    setup_seconds = time.monotonic() - started

    # 2. Encode confidential System Prompts S_i via frozen Gemma 3 270M.
    feature_started = time.monotonic()
    anchor_vecs = np.stack([_llm_embed_text(model, tokenizer, text)[0] for text in POLICY_ANCHORS], axis=0)
    neutral_vec, _, _ = _llm_embed_text(model, tokenizer, "General financial review.")
    party_prompt_gates = []
    party_prompt_llm_raw = []
    prompt_audit = []
    for party, bank in enumerate(OWNER_BANKS):
        gates, vec, n_tok, p_hash = _extract_policy_gates_with_gemma(
            model, tokenizer, SYSTEM_PROMPTS[bank], anchor_vecs, neutral_vec
        )
        party_prompt_gates.append(gates)
        party_prompt_llm_raw.append(vec)
        prompt_audit.append({
            "party": party,
            "owner": bank,
            "tokens": n_tok,
            "prompt_sha256": p_hash,
            "extracted_policy_gates": gates.tolist(),
        })
    prompt_pca_mean, prompt_pca_comp = _fit_pca(np.stack(party_prompt_llm_raw, axis=0), 3)
    # Pad 3 principal components + mean norm to 4 LLM prompt dims
    party_prompt_vecs = []
    for party in range(3):
        proj3 = _project_pca(party_prompt_llm_raw[party], prompt_pca_mean, prompt_pca_comp)
        proj4 = np.concatenate([proj3, [float(party_prompt_llm_raw[party].mean())]])
        party_prompt_vecs.append(np.concatenate([party_prompt_gates[party], proj4]))

    # 3. Encode Credit Target T (Party 0 ONLY) and Reference Data R_i (all 3 parties) across train + evaluation.
    all_rows = train + evaluation
    target_scalars_all = []
    target_llm_all = []
    ref_scalars_all = [[], [], []]
    ref_llm_all = [[], [], []]
    vault_audit_records = []

    for row in all_rows:
        t_scal, t_llm, t_meta = encode_credit_target_p0_only(
            0, row["query"], SYSTEM_PROMPTS["harbor"], model, tokenizer
        )
        target_scalars_all.append(t_scal)
        target_llm_all.append(t_llm)
        row_Audit = {"case_id": row["case_id"], "group": row["group"], "target_encoder": t_meta, "ref_encoders": []}
        for party, bank in enumerate(OWNER_BANKS):
            # Strictly pass None for query to enforce that Reference Data R_i never sees T!
            r_scal, r_llm, r_meta = encode_reference_vault(
                party, bank, row["facts"][party], SYSTEM_PROMPTS[bank], None, model, tokenizer
            )
            ref_scalars_all[party].append(r_scal)
            ref_llm_all[party].append(r_llm)
            row_Audit["ref_encoders"].append(r_meta)
        vault_audit_records.append(row_Audit)

    # Fit PCA projections ONLY on the 64 training rows (indices 0..63).
    n_train = len(train)
    t_llm_arr = np.stack(target_llm_all, axis=0)
    t_pca_mean, t_pca_comp = _fit_pca(t_llm_arr[:n_train], 4)
    t_llm_proj = (t_llm_arr - t_pca_mean) @ t_pca_comp

    r_llm_Stack_train = np.concatenate([np.stack(ref_llm_all[p][:n_train], axis=0) for p in range(3)], axis=0)
    r_pca_mean, r_pca_comp = _fit_pca(r_llm_Stack_train, 6)

    target_full = np.concatenate([np.stack(target_scalars_all, axis=0), t_llm_proj], axis=1)
    prompts_full = [
        np.tile(party_prompt_vecs[p].reshape(1, PROMPT_DIM), (len(all_rows), 1))
        for p in range(3)
    ]
    refs_full = []
    for p in range(3):
        r_scal_arr = np.stack(ref_scalars_all[p], axis=0)
        r_llm_proj = (np.stack(ref_llm_all[p], axis=0) - r_pca_mean) @ r_pca_comp
        refs_full.append(np.concatenate([r_scal_arr, r_llm_proj], axis=1))

    target_q24_all = np.rint(target_full * F).astype(np.int64)
    prompts_q24_all = [np.rint(prompts_full[p] * F).astype(np.int64) for p in range(3)]
    refs_q24_all = [np.rint(refs_full[p] * F).astype(np.int64) for p in range(3)]
    joint_q24_all = compute_joint_features_q24(target_q24_all, prompts_q24_all, refs_q24_all)
    joint_float_all = joint_q24_all.astype(np.float64) / F
    feature_seconds = time.monotonic() - feature_started

    # 4. Train the common 2-layer Neural Fusion & Logic Head EXCLUSIVELY on the 64 training examples.
    train_started = time.monotonic()
    x_train_np = joint_float_all[:n_train]
    y_class_list = []
    y_logic_list = []
    for row in train:
        verdict, logic_bits = _truth_logic_vector(row["facts"], row["query"])
        if verdict != row["authored_class"]:
            raise RuntimeError("Training label mismatch")
        y_class_list.append(CLASSES.index(verdict))
        y_logic_list.append(logic_bits)

    x_train = torch.tensor(x_train_np, dtype=torch.float32)
    y_class = torch.tensor(y_class_list, dtype=torch.long)
    y_logic = torch.tensor(y_logic_list, dtype=torch.float32)

    torch.manual_seed(20261015)
    l1 = torch.nn.Linear(JOINT_DIM, HIDDEN_DIM)
    l2 = torch.nn.Linear(HIDDEN_DIM, OUT_DIM)

    # Regularize noisy continuous/LLM coordinates strongly so the network learns
    # generalizeable policy x regime x margin rules from the 64 training examples.
    reg_mask = torch.ones(JOINT_DIM, dtype=torch.float32) * 0.25
    for idx in (10, 11, 12, 13, 14):
        reg_mask[idx] = 0.0005
    for idx in (0, 2, 3, 4, 5, 6, 7, 8, 9, 15, 20, 21, 22):
        reg_mask[idx] = 0.05

    optimizer = torch.optim.AdamW(list(l1.parameters()) + list(l2.parameters()), lr=0.04, weight_decay=0.0)
    ce_loss = torch.nn.CrossEntropyLoss()
    bce_loss = torch.nn.BCEWithLogitsLoss()

    for _ in range(900):
        optimizer.zero_grad()
        h = torch.relu(l1(x_train))
        out = l2(h)
        loss_cls = ce_loss(out[:, :4], y_class)
        loss_log = bce_loss(out[:, 4:], y_logic)
        l2_pen = torch.sum((l1.weight * reg_mask.unsqueeze(0)) ** 2) + 0.001 * torch.sum(l2.weight ** 2)
        loss = loss_cls + 1.2 * loss_log + l2_pen
        loss.backward()
        optimizer.step()

    original_after = state_digest(model)
    if original_before != original_after:
        raise RuntimeError("Original Gemma parameters changed during confidential credit training")

    with torch.inference_mode():
        train_out = l2(torch.relu(l1(x_train)))
        train_cls_acc = float((train_out[:, :4].argmax(dim=1) == y_class).float().mean().item())
        train_log_preds = (train_out[:, 4:] > 0).float()
        train_log_exact = float((train_log_preds == y_logic).all(dim=1).float().mean().item())

    w1 = l1.weight.detach().cpu().numpy().astype(np.float64)
    b1 = l1.bias.detach().cpu().numpy().astype(np.float64)
    w2 = l2.weight.detach().cpu().numpy().astype(np.float64)
    b2 = l2.bias.detach().cpu().numpy().astype(np.float64)

    w1_q24 = np.rint(w1 * F).astype(np.int64)
    b1_q24 = np.rint(b1 * F).astype(np.int64)
    w2_q24 = np.rint(w2 * F).astype(np.int64)
    b2_q24 = np.rint(b2 * F).astype(np.int64)
    training_seconds = time.monotonic() - train_started

    # Write public weights for MP-SPDZ
    weights_lines = [
        *(str(x) for x in w1_q24.flat),
        *(str(x) for x in b1_q24.flat),
        *(str(x) for x in w2_q24.flat),
        *(str(x) for x in b2_q24.flat),
    ]
    (output / "public-weights.txt").write_text("\n".join(weights_lines) + "\n")

    # 5. Evaluate on the 36 unseen cases (32 holdout + 4 authored) and write Party 0, 1, 2 secret inputs.
    eval_target_q24 = target_q24_all[n_train:]
    eval_prompts_q24 = [prompts_q24_all[p][n_train:] for p in range(3)]
    eval_refs_q24 = [refs_q24_all[p][n_train:] for p in range(3)]
    eval_joint_q24 = joint_q24_all[n_train:]
    eval_joint_float = joint_float_all[n_train:]

    with torch.inference_mode():
        float_scores_all = l2(torch.relu(l1(torch.tensor(eval_joint_float, dtype=torch.float32)))).cpu().numpy()
    fixed_scores_all = _fixed_mlp_forward(eval_joint_q24, w1_q24, b1_q24, w2_q24, b2_q24)

    # Run Ablation Studies on the exact same 36 unseen evaluation cases:
    # Ablation A: Solo Party 0 Only (Party 1 and Party 2 reference data R_1, R_2 zeroed out)
    zero_ref = np.zeros_like(eval_refs_q24[0])
    zero_prompt = np.zeros_like(eval_prompts_q24[0])
    joint_solo_p0_q24 = compute_joint_features_q24(
        eval_target_q24, [eval_prompts_q24[0], zero_prompt, zero_prompt], [eval_refs_q24[0], zero_ref, zero_ref]
    )
    scores_solo_p0 = _fixed_mlp_forward(joint_solo_p0_q24, w1_q24, b1_q24, w2_q24, b2_q24)

    # Ablation B: Without Confidential System Prompts S_i (neutral prompts: g_res=0, g_hor=1, g_cond=0, g_ovl=0)
    neutral_prompt_row = np.zeros((eval_target_q24.shape[0], PROMPT_DIM), dtype=np.int64)
    neutral_prompt_p1 = np.zeros((eval_target_q24.shape[0], PROMPT_DIM), dtype=np.int64)
    neutral_prompt_p1[:, 1] = F  # raw horizon sum without reserve deduction, conditionality separation, or overlap check
    joint_no_sysprompt_q24 = compute_joint_features_q24(
        eval_target_q24, [neutral_prompt_row, neutral_prompt_p1, neutral_prompt_row], eval_refs_q24
    )
    scores_no_sysprompt = _fixed_mlp_forward(joint_no_sysprompt_q24, w1_q24, b1_q24, w2_q24, b2_q24)

    # Ablation C: Without Party 0 Credit Target T (missing target horizon selector & facility amount)
    zero_target_q24 = np.zeros_like(eval_target_q24)
    joint_no_target_q24 = compute_joint_features_q24(zero_target_q24, eval_prompts_q24, eval_refs_q24)
    scores_no_target = _fixed_mlp_forward(joint_no_target_q24, w1_q24, b1_q24, w2_q24, b2_q24)

    if epsilon == "none":
        channel = {
            "mode": "exact_authorized_p0_reveal",
            "epsilon": None,
            "same_class_weight": 2**32,
            "each_other_class_weight": 0,
            "original_class_retention": 1.0,
            "each_other_class_probability": 0.0,
            "exact_privacy_parameter": "none (exact reveal_to(0))",
        }
    else:
        channel = analyze(epsilon)

    observations = []
    for idx, row in enumerate(evaluation):
        truth_class, truth_logic = _truth_logic_vector(row["facts"], row["query"])
        float_cls_idx = int(np.argmax(float_scores_all[idx, :4]))
        fixed_cls_idx = int(np.argmax(fixed_scores_all[idx, :4]))
        fixed_logic = factual_logic_q24(eval_joint_q24[idx:idx + 1], np.array([fixed_cls_idx]))[0].tolist()
        float_logic = factual_logic_q24(eval_joint_q24[idx:idx + 1], np.array([float_cls_idx]))[0].tolist()

        solo_cls_idx = int(np.argmax(scores_solo_p0[idx, :4]))
        solo_logic = factual_logic_q24(joint_solo_p0_q24[idx:idx + 1], np.array([solo_cls_idx]))[0].tolist()

        nosys_cls_idx = int(np.argmax(scores_no_sysprompt[idx, :4]))
        nosys_logic = factual_logic_q24(joint_no_sysprompt_q24[idx:idx + 1], np.array([nosys_cls_idx]))[0].tolist()

        notgt_cls_idx = int(np.argmax(scores_no_target[idx, :4]))
        notgt_logic = factual_logic_q24(joint_no_target_q24[idx:idx + 1], np.array([notgt_cls_idx]))[0].tolist()

        expected_idx = CLASSES.index(row["authored_class"])
        dp_prob = (
            channel["original_class_retention"]
            if fixed_cls_idx == expected_idx
            else channel["each_other_class_probability"]
        )
        observations.append({
            "case_id": row["case_id"],
            "group": row["group"],
            "authored_class": row["authored_class"],
            "authored_logic_bits": truth_logic,
            "authored_logic_codes": [LOGIC_CODES[m] for m, b in enumerate(truth_logic) if b],
            "synthetic_float_class": CLASSES[float_cls_idx],
            "synthetic_fixed_class": CLASSES[fixed_cls_idx],
            "synthetic_float_logic_bits": float_logic,
            "synthetic_fixed_logic_bits": fixed_logic,
            "synthetic_fixed_logic_codes": [LOGIC_CODES[m] for m, b in enumerate(fixed_logic) if b],
            "class_match": CLASSES[fixed_cls_idx] == row["authored_class"],
            "logic_exact_match": fixed_logic == truth_logic,
            "fixed_float_class_agreement": float_cls_idx == fixed_cls_idx,
            "fixed_float_logic_agreement": float_logic == fixed_logic,
            "expected_dp_correct_probability": dp_prob,
            "ablations": {
                "solo_p0_only_class": CLASSES[solo_cls_idx],
                "solo_p0_only_class_match": CLASSES[solo_cls_idx] == row["authored_class"],
                "solo_p0_only_logic_match": solo_logic == truth_logic,
                "no_system_prompts_class": CLASSES[nosys_cls_idx],
                "no_system_prompts_class_match": CLASSES[nosys_cls_idx] == row["authored_class"],
                "no_system_prompts_logic_match": nosys_logic == truth_logic,
                "no_target_alignment_class": CLASSES[notgt_cls_idx],
                "no_target_alignment_class_match": CLASSES[notgt_cls_idx] == row["authored_class"],
                "no_target_alignment_logic_match": notgt_logic == truth_logic,
            },
            "vault_audit": vault_audit_records[n_train + idx],
        })

    # Write per-party MP-SPDZ input files:
    # Party 0 inputs: target (CASES * 9), prompts[0] (CASES * 8), refs[0] (CASES * 28)
    # Party 1 inputs: prompts[1] (CASES * 8), refs[1] (CASES * 28)  [NO TARGET T]
    # Party 2 inputs: prompts[2] (CASES * 8), refs[2] (CASES * 28)  [NO TARGET T]
    hashes = {}
    party_input_counts = {}
    for party in range(3):
        data = output / f"party-{party}" / "Player-Data"
        data.mkdir(parents=True)
        path = data / f"Input-P{party}-0"
        values = []
        if party == 0:
            values.extend(int(x) for x in eval_target_q24.flat)
        values.extend(int(x) for x in eval_prompts_q24[party].flat)
        values.extend(int(x) for x in eval_refs_q24[party].flat)
        path.write_text("\n".join(map(str, values)) + "\n")
        hashes[path.relative_to(output).as_posix()] = sha(path.read_bytes())
        party_input_counts[str(party)] = len(values)

    def _summary_metrics(rows_subset: list[dict]) -> dict:
        n = len(rows_subset)
        return {
            "count": n,
            "full_mpc_decision_accuracy": sum(x["class_match"] for x in rows_subset) / n,
            "full_mpc_logic_exact_accuracy": sum(x["logic_exact_match"] for x in rows_subset) / n,
            "solo_p0_only_decision_accuracy": sum(x["ablations"]["solo_p0_only_class_match"] for x in rows_subset) / n,
            "solo_p0_only_logic_exact_accuracy": sum(x["ablations"]["solo_p0_only_logic_match"] for x in rows_subset) / n,
            "no_system_prompts_decision_accuracy": sum(x["ablations"]["no_system_prompts_class_match"] for x in rows_subset) / n,
            "no_system_prompts_logic_exact_accuracy": sum(x["ablations"]["no_system_prompts_logic_match"] for x in rows_subset) / n,
            "no_target_alignment_decision_accuracy": sum(x["ablations"]["no_target_alignment_class_match"] for x in rows_subset) / n,
            "no_target_alignment_logic_exact_accuracy": sum(x["ablations"]["no_target_alignment_logic_match"] for x in rows_subset) / n,
        }

    holdout_obs = [x for x in observations if x["group"] == "holdout"]
    authored_obs = [x for x in observations if x["group"] == "authored"]

    result = {
        "architecture": "secret-target-p0/secret-sysprompt-all3/secret-ref-all3/mpc-policy-horizon-fusion/p0-only-reveal",
        "synthetic_data_only": True,
        "checkpoint_revision": revision,
        "checkpoint_weight_files": checkpoint_weights,
        "model_card_sha256": checkpoint_files["README.md"]["sha256"],
        "original_parameter_sha256_before": original_before,
        "original_parameter_sha256_after": original_after,
        "weights_modified": False,
        "training_executed": True,
        "input_separation_enforced": {
            "credit_target_T_parties": [0],
            "system_prompt_S_parties": [0, 1, 2],
            "reference_data_R_parties": [0, 1, 2],
            "output_reveal_parties": [0],
            "party_scalar_counts": party_input_counts,
        },
        "system_prompt_audit": prompt_audit,
        "trained_module": {
            "layers": ["Linear(48,32)", "ReLU", "Linear(32,9)"],
            "parameter_count": int(w1.size + b1.size + w2.size + b2.size),
            "decision_classes": CLASSES,
            "logic_reason_codes": list(LOGIC_CODES),
            "training_examples": len(train),
            "holdout_examples": len(holdout),
            "authored_evaluation_examples": len(authored),
            "authored_used_in_training": False,
            "holdout_used_in_training": False,
            "train_decision_accuracy": train_cls_acc,
            "train_logic_exact_accuracy": train_log_exact,
            "logic_output_source": "secret factual features and selected class; learned logic logits are auxiliary only",
        },
        "evaluation_summary": {
            "all_36": _summary_metrics(observations),
            "holdout_32": _summary_metrics(holdout_obs),
            "authored_4": _summary_metrics(authored_obs),
        },
        "synthetic_corpus_sha256": sha(corpus_bytes),
        "cases": observations,
        "case_count": len(observations),
        "fraction_bits": 24,
        "inputs": hashes,
        "public_weights_sha256": sha((output / "public-weights.txt").read_bytes()),
        "dp_channel": channel,
        "model_load_and_setup_seconds": setup_seconds,
        "feature_extract_seconds": feature_seconds,
        "mlp_training_seconds": training_seconds,
        "elapsed_export_seconds": time.monotonic() - started,
        "framework": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "dtype": "float32",
            "attention": "eager",
        },
    }
    (output / "export-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--case", action="append", required=True)
    p.add_argument("--epsilon", default="none")
    a = p.parse_args()
    r = export(a.output, a.revision, a.case, a.epsilon)
    print(json.dumps({
        "cases": r["case_count"],
        "summary": r["evaluation_summary"],
        "seconds": r["elapsed_export_seconds"],
    }, indent=2))
