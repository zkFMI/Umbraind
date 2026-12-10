from __future__ import annotations

import os
import time
from functools import lru_cache

import numpy as np

from app.cases import INSTITUTIONS, get_case
from app.credit_observation import confidential_credit_view
from app.config import CLASS_LABELS, CLASS_NAMES, REASON_CODES
from app.evidence_eval import evaluate_evidence
from app.extract import (
    EXTRACT_INSTRUCTION,
    _source_spans,
    extract_case,
    heuristic_extract,
    parse_model_text,
    verify_facts,
)
from app.features import AMOUNT_UNIT, INSTRUMENT_CATALOG, pack_features, solo_decision
from app.gemma.compress import compress_hidden
from app.gemma.config import LOCAL_LAYERS
from app.gemma.evidence import BANK_IDS, evidence_text, joint_token_ids, local_token_ids
from app.gemma.full_mpc_cost import architecture_costs
from app.gemma.loader import load_gemma_270m, local_generate
from app.gemma.mpc_gemma import mpc_classify, mpc_transformer, output_logits
from app.gemma.official_joint import (
    load_official_joint,
    official_embed_ids,
    official_joint_ids,
    official_local_ids,
)
from app.gemma.plain import classify, embed_tokens, forward_tokens, transformer
from app.gemma.train import load_joint_gemma
from app.gemma_client import load_hosted
from app.mpc.confidential_credit_export import HORIZONS, LOGIC_CODES, SYSTEM_PROMPTS, reference_scalars
from app.mpc.official_spdz_export import _facts_payload
from app.mpc.engine import Q, SCALE, Engine, _mod, decode_array, encode_array
from app.oracle import decide, reason_codes
from app.schemas import BankFacts, Query
from app.usefulness import usefulness_report


def _fast_field_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bit-exact uint64 Mersenne multiplication mod Q = 2^61 - 1."""
    a_u = np.asarray(a, dtype=np.uint64)
    b_u = np.asarray(b, dtype=np.uint64)
    mask30 = np.uint64((1 << 30) - 1)
    mask31 = np.uint64((1 << 31) - 1)
    q_u = np.uint64(Q)
    a0 = a_u & mask30
    a1 = a_u >> np.uint64(30)
    b0 = b_u & mask30
    b1 = b_u >> np.uint64(30)
    p0 = a0 * b0
    p1 = a0 * b1 + a1 * b0
    p2 = a1 * b1
    t1 = ((p1 & mask31) << np.uint64(30)) + (p1 >> np.uint64(31))
    t2 = ((p2 & np.uint64(1)) << np.uint64(60)) + (p2 >> np.uint64(1))
    s = p0 + t1 + t2
    s = (s & q_u) + (s >> np.uint64(61))
    s = (s & q_u) + (s >> np.uint64(61))
    s = np.where(s >= q_u, s - q_u, s)
    return s.astype(np.int64)


class _BlasEngine(Engine):
    """Bit-exact hardware-BLAS accelerated 3-party secret-sharing Engine over Z_{2^61-1}."""

    def __post_init__(self) -> None:
        # Preserve the base engine's OS-backed sampling. A secret seed does
        # not make NumPy's statistical generator a cryptographic generator.
        super().__post_init__()

    def beaver_mul(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.broadcast_arrays(x, y)
        a = self.rng.integers(0, Q, size=x.shape[1:], dtype=np.int64)
        b = self.rng.integers(0, Q, size=y.shape[1:], dtype=np.int64)
        c = _fast_field_mul(a, b)
        a_s, b_s, c_s = self.share(a), self.share(b), self.share(c)
        eps = _mod(self.reconstruct(self.add(x, _mod(-a_s))))
        delta = _mod(self.reconstruct(self.add(y, _mod(-b_s))))
        self.triples_used += int(np.prod(x.shape[1:], dtype=np.int64))
        prod = c_s.astype(np.int64)
        prod = _mod(prod + _fast_field_mul(b_s, eps) + _fast_field_mul(a_s, delta))
        prod[0] = _mod(prod[0] + _fast_field_mul(eps, delta))
        return prod

    def affine_public(self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
        quantized = np.rint(np.asarray(weight, dtype=np.float64) * SCALE)
        if not np.isfinite(quantized).all() or (np.abs(quantized) >= 2**63).any():
            raise ValueError("Public weights cannot be represented as signed int64")
        w_f = quantized.T
        # Every partial dot product must fit the exact integer range of
        # float64, including any intermediate accumulation order in BLAS.
        bound = x.shape[-1] * ((1 << 21) - 1) * float(np.max(np.abs(w_f), initial=0))
        if bound >= 2**53:
            acc = np.asarray((np.asarray(x, dtype=object) @ quantized.astype(np.int64).T.astype(object)) % Q, dtype=np.int64)
            y = self.truncate(acc, SCALE)
            return self.add(y, encode_array(bias)) if bias is not None else y
        m21 = (1 << 21) - 1
        x0 = (x & m21).astype(np.float64)
        x1 = ((x >> 21) & m21).astype(np.float64)
        x2 = (x >> 42).astype(np.float64)
        p0 = _mod(np.rint(x0 @ w_f).astype(np.int64))
        p1 = _mod(np.rint(x1 @ w_f).astype(np.int64))
        p2 = _mod(np.rint(x2 @ w_f).astype(np.int64))
        t1 = ((p1 & ((1 << 40) - 1)) << 21) + (p1 >> 40)
        t2 = ((p2 & ((1 << 19) - 1)) << 42) + (p2 >> 19)
        acc = _mod(p0 + _mod(t1) + _mod(t2))
        y = self.truncate(acc, SCALE)
        if bias is not None:
            y = self.add(y, encode_array(bias))
        return y


@lru_cache(maxsize=1)
def _hosted():
    return load_hosted()


def _hex_preview(values: np.ndarray, take: int = 6) -> list[str]:
    return [f"0x{(int(v) & 0xFFFFFFFF):08x}" for v in np.asarray(values).reshape(-1)[:take]]


def _extract(case) -> tuple[list[BankFacts], str]:
    mode = os.getenv("UMBRA_EXTRACT", "local").strip().lower()
    if mode in {"hosted", "heuristic"}:
        hosted = _hosted() if mode == "hosted" else None
        if hosted and hosted.available:
            return extract_case(case, hosted)
        return extract_case(case, None)
    model, _, status = load_gemma_270m()
    if model is not None:
        facts: list[BankFacts] = []
        for bank_file in case.files:
            prompt = f"{EXTRACT_INSTRUCTION}\n\nInstitution: {bank_file.institution_id}\nTitle: {bank_file.title}\n\n{bank_file.body}\n"
            try:
                text = local_generate(prompt, max_new_tokens=420) or ""
                item = parse_model_text(bank_file.institution_id, text)
                item.verification = verify_facts(bank_file, item)
                if not item.source_spans:
                    item.source_spans = _source_spans(bank_file.body, item)
                facts.append(item)
            except Exception:
                facts.append(heuristic_extract(bank_file))
        return facts, status
    return extract_case(case, _hosted())


def _local_explanation(facts: BankFacts, decision: str, query: Query) -> str:
    own = "; ".join(facts.evidence) if facts.evidence else "Harbor's own file was used."
    mode = os.getenv("UMBRA_EXTRACT", "local").strip().lower()
    if mode not in {"hosted", "heuristic"}:
        prompt = (
            "Write a short underwriting note for Harbor only. Use Harbor's facts and "
            f"the authorised class `{decision}`. Do not mention other banks' documents.\n"
            f"Harbor facts: {evidence_text(facts, query)}\n"
        )
        generated = local_generate(prompt, max_new_tokens=120)
        if generated:
            return generated.split(prompt)[-1].strip() or generated.strip()
    if decision == "need_info":
        return (
            f"{own} The authorised joint result is that review cannot finish from "
            f"Harbor's ledger alone. Confirm the certainty of any inbound payment "
            f"that is meant to cover a horizon outflow before advancing the "
            f"JPY {query.facility_amount:,} facility. No counterparty contract was disclosed."
        )
    if decision == "inconsistency":
        return (
            f"{own} The authorised joint result is that the same instrument appears "
            "in more than one file. Harbor should stop and reconcile the pledge "
            "without receiving the other institutions' documents."
        )
    if decision == "infeasible":
        return (
            f"{own} The authorised joint result is that the request is not executable "
            "on the disclosed horizon, even after a confidential combination of "
            "the three files. Harbor was not shown the other ledgers."
        )
    return (
        f"{own} The authorised joint result is that the facility may continue "
        "review. Harbor still does not receive the other institutions' files."
    )


def _numeric_mpc_decision(pack) -> str:
    if pack.cash_net >= pack.facility_amount:
        return "continue"
    return "infeasible"


def _local_embedding(model, banks_item: BankFacts, query: Query, hf_model=None, tokenizer=None) -> np.ndarray:
    if hf_model is not None and tokenizer is not None and getattr(model, "source", "").startswith("official"):
        return official_embed_ids(hf_model, official_local_ids(tokenizer, banks_item, query))
    return embed_tokens(model, local_token_ids(banks_item, query))


def _share_local_embeddings(engine: Engine, model, banks: list[BankFacts], query: Query, hf_model=None, tokenizer=None) -> np.ndarray:
    ordered = {item.institution_id: item for item in banks}
    parts = []
    for name in BANK_IDS:
        local = _local_embedding(model, ordered[name], query, hf_model, tokenizer)
        parts.append(engine.share_encoded(local))
    return np.concatenate(parts, axis=1)


def _share_local_hidden(engine: Engine, model, banks: list[BankFacts], query: Query, hf_model=None, tokenizer=None) -> np.ndarray:
    ordered = {item.institution_id: item for item in banks}
    parts = []
    for name in BANK_IDS:
        hidden = transformer(model, _local_embedding(model, ordered[name], query, hf_model, tokenizer), 0, LOCAL_LAYERS)
        latent = compress_hidden(hidden, model.fusion_queries)
        parts.append(engine.share_encoded(latent))
    return np.concatenate(parts, axis=1)


def _official_decide(banks: list[BankFacts], query: Query) -> str:
    official_joint, hf_model, tokenizer, _ = load_official_joint()
    if official_joint is None or hf_model is None or tokenizer is None:
        raise RuntimeError("official joint is not available")
    hidden = transformer(official_joint, official_embed_ids(hf_model, official_joint_ids(tokenizer, banks, query)))
    return CLASS_NAMES[int(classify(official_joint, hidden).argmax())]


def _fusion_head(model):
    head = model.fusion_head if model.fusion_head is not None else model.head
    bias = model.fusion_head_bias if model.fusion_head_bias is not None else model.head_bias
    return head, bias


def _live_confidential_credit_mpc(facts: list[BankFacts], query: Query) -> dict:
    """Execute the 3-stream (T from P0, R_i and S_i from all 3) interaction gates over 3-party secret shares."""
    cc_started = time.perf_counter()
    if query.horizon_months not in HORIZONS:
        raise ValueError("Review horizon is not represented by this circuit")
    cc_engine = _BlasEngine()
    ordered = {item.institution_id: item for item in facts}

    # Stream 1: Credit Target T secret-shared ONLY by Party 0 (Harbor)
    t_vec = np.array(
        [query.facility_amount / AMOUNT_UNIT] + [1.0 if int(query.horizon_months) == h else 0.0 for h in HORIZONS],
        dtype=np.float64,
    )
    t_shares = cc_engine.share_encoded(t_vec)

    # Stream 2: Confidential System Prompt policy gates S_i secret-shared by all 3 parties
    s_gates = [
        np.array([1.0, 0.0, 0.0, 1.0 / 3.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0, 1.0 / 3.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0, 1.0 / 3.0], dtype=np.float64),
    ]
    s_shares = [cc_engine.share_encoded(g) for g in s_gates]
    g_sum = cc_engine.add(cc_engine.add(s_shares[0], s_shares[1]), s_shares[2])

    # Stream 3: Reference Data R_i secret-shared by all 3 parties (without receiving T)
    r_shares = []
    for name in BANK_IDS:
        b = ordered[name]
        base = reference_scalars(_facts_payload(b))
        balloon_h = [sum(o.amount for o in b.scheduled_outflows if (o.month_offset is None or 0 <= o.month_offset <= h) and o.kind == "balloon") / AMOUNT_UNIT for h in HORIZONS]
        r_vec = np.concatenate([base[:2], np.asarray(balloon_h), base[2:]])
        r_shares.append(cc_engine.share_encoded(r_vec))

    r_sum = cc_engine.add(cc_engine.add(r_shares[0], r_shares[1]), r_shares[2])
    # Secret-shared policy x horizon x reference interaction via Beaver triples
    res_deducted = cc_engine.mul_fp(g_sum[:, 0:1], r_sum[:, 1:2])
    cash_net = cc_engine.add(r_sum[:, 0:1], _mod(-res_deducted))
    h_sel = t_shares[:, 1:5]
    balloon_sel = cc_engine.mul_fp(g_sum[:, 1:2], cc_engine.mul_fp(h_sel, r_sum[:, 2:6]).sum(axis=-1, keepdims=True))
    out_sel = cc_engine.mul_fp(g_sum[:, 1:2], cc_engine.mul_fp(h_sel, r_sum[:, 6:10]).sum(axis=-1, keepdims=True))
    conf_sel = cc_engine.mul_fp(h_sel, r_sum[:, 10:14]).sum(axis=-1, keepdims=True)
    cond_sel = cc_engine.mul_fp(g_sum[:, 2:3], cc_engine.mul_fp(h_sel, r_sum[:, 14:18]).sum(axis=-1, keepdims=True))
    ovl_01 = cc_engine.mul_fp(r_shares[0][:, 18:26], r_shares[1][:, 18:26])
    ovl_02 = cc_engine.mul_fp(r_shares[0][:, 18:26], r_shares[2][:, 18:26])
    ovl_12 = cc_engine.mul_fp(r_shares[1][:, 18:26], r_shares[2][:, 18:26])
    ovl_sum = cc_engine.add(cc_engine.add(ovl_01, ovl_02), ovl_12).sum(axis=-1, keepdims=True)
    ovl_gated = cc_engine.mul_fp(g_sum[:, 3:4], ovl_sum)

    joint_summary_shares = np.concatenate([cash_net, balloon_sel, out_sel, conf_sel, cond_sel, ovl_gated], axis=-1)
    revealed_p0 = decode_array(cc_engine.reconstruct(joint_summary_shares, output=True))
    cc_ms = round((time.perf_counter() - cc_started) * 1000, 2)
    return {
        "online_ms": cc_ms,
        "stats": cc_engine.stats(),
        "reconstructed_p0_gates_m_jpy": [round(float(x), 3) for x in revealed_p0],
    }


@lru_cache(maxsize=8)
def _review(case_id: str) -> dict:
    case = get_case(case_id)
    started = time.perf_counter()
    facts, backend = _extract(case)
    pack = pack_features(facts, case.query)
    oracle_decision = decide(pack)
    official_joint, hf_model, tokenizer, official_status = load_official_joint()
    if official_joint is not None:
        model = official_joint
        official_attach = official_joint.source
        token_ids = official_joint_ids(tokenizer, facts, case.query)
        plain_hidden = transformer(model, official_embed_ids(hf_model, token_ids))
        plain_logits = classify(model, plain_hidden)
    else:
        model = load_joint_gemma()
        official_attach = official_status
        hf_model, tokenizer = None, None
        token_ids = joint_token_ids(facts, case.query)
        plain_logits = forward_tokens(model, token_ids)
    plain_class = CLASS_NAMES[int(plain_logits.argmax())]

    engine = _BlasEngine()
    preprocess = time.perf_counter()
    shared = _share_local_embeddings(engine, model, facts, case.query, hf_model, tokenizer)
    preprocess_ms = int((time.perf_counter() - preprocess) * 1000)
    online = time.perf_counter()
    hidden = mpc_transformer(engine, shared, model)
    mpc_logits = output_logits(engine, mpc_classify(engine, hidden, model))
    online_ms = int((time.perf_counter() - online) * 1000)
    mpc_class = CLASS_NAMES[int(np.argmax(mpc_logits))]
    fidelity = float(np.max(np.abs(plain_logits - mpc_logits)))

    fusion_engine = _BlasEngine()
    fusion_shared = _share_local_hidden(fusion_engine, model, facts, case.query, hf_model, tokenizer)
    fusion_hidden = mpc_transformer(fusion_engine, fusion_shared, model, LOCAL_LAYERS, None)
    fusion_weight, fusion_bias = _fusion_head(model)
    fusion_logits = output_logits(
        fusion_engine, mpc_classify(fusion_engine, fusion_hidden, model, head=fusion_weight, bias=fusion_bias)
    )
    fusion_class = CLASS_NAMES[int(np.argmax(fusion_logits))]
    local_latents = []
    for item in sorted(facts, key=lambda row: BANK_IDS.index(row.institution_id)):
        local_hidden = transformer(model, _local_embedding(model, item, case.query, hf_model, tokenizer), 0, LOCAL_LAYERS)
        local_latents.append(compress_hidden(local_hidden, model.fusion_queries))
    local_front = np.concatenate(local_latents, axis=0)
    fusion_plain = classify(
        model,
        transformer(model, local_front, LOCAL_LAYERS, None),
        head=fusion_weight,
        bias=fusion_bias,
    )

    solos = {item.institution_id: solo_decision(item, case.query) for item in facts}
    live_cc_mpc = _live_confidential_credit_mpc(facts, case.query)
    confidential_credit = confidential_credit_view(case, live_cc_mpc)
    # The interactive legacy model and its reasons must refer to the same
    # decision. The native observation above has its own recorded flags.
    display_codes = reason_codes(pack, mpc_class)
    logic_flags = [
        {"code": code, "active": int(code in display_codes), "description": REASON_CODES[code]}
        for code in LOGIC_CODES
    ]
    authorized = {
        "recipient": case.query.applicant_bank,
        "reveal_op": "local simulation; not native reveal_to(0)",
        "execution_mode": "legacy_model_simulation",
        "decision": mpc_class,
        "label": CLASS_LABELS[mpc_class],
        "reason_codes": display_codes,
        "reason_text": [REASON_CODES[c] for c in display_codes],
        "logic_flags": logic_flags,
        "message": {
            "continue": "The syndicate review may continue. No counterparty file or system prompt was released.",
            "need_info": "Review may continue only after confirmation of a material conditional inbound payment.",
            "inconsistency": "The same instrument appears in more than one institution's file. Stop and reconcile.",
            "infeasible": "The request is not executable on this horizon, even with a confidential joint view.",
        }[mpc_class],
        "local_explanation": _local_explanation(next(item for item in facts if item.institution_id == "harbor"), mpc_class, case.query),
        "query_locked": True,
        "free_form_api": False,
    }
    party_views = []
    party_input_labels = [
        "Credit Target [[T]] (9-dim) + Reference [[R_0]] (28-dim) + System Prompt [[S_0]] (8-dim); receives reveal_to(0)",
        "Reference [[R_1]] (28-dim) + System Prompt [[S_1]] (8-dim) ONLY (never sees T or output)",
        "Reference [[R_2]] (28-dim) + System Prompt [[S_2]] (8-dim) ONLY (never sees T or output)",
    ]
    for i in range(3):
        party_views.append(
            {
                "party": i,
                "name": f"Compute party {i + 1}",
                "sees": "legacy model simulation: additive embedding shares",
                "asymmetric_role": "Recorded native role: " + party_input_labels[i],
                "share_preview": _hex_preview(shared[i]),
                "documents": None,
                "facts": None,
                "reconstructable_alone": False,
            }
        )
    vaults = []
    for item, extracted in zip(case.files, facts):
        meta = INSTITUTIONS[item.institution_id]
        vaults.append(
            {
                "id": item.institution_id,
                "name": meta["name"],
                "role": meta["role"],
                "title": item.title,
                "document": item.body,
                "system_prompt": SYSTEM_PROMPTS.get(item.institution_id, ""),
                "inputs_credit_target": item.institution_id == "harbor",
                "inputs_reference_data": True,
                "inputs_system_prompt": True,
                "receives_reveal": item.institution_id == "harbor",
                "extraction": extracted.model_dump(),
                "evidence_text": evidence_text(extracted, case.query),
                "uncertainties": extracted.uncertainties,
                "source_spans": [span.model_dump() for span in extracted.source_spans],
                "verification": extracted.verification.model_dump(),
                "solo_decision": solos[item.institution_id],
                "left_the_vault": False,
            }
        )
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    payload = {
        "case_id": case.id,
        "title": case.title,
        "summary": case.summary,
        "theme": "BFSI: Intelligent Risk, Fraud & Financial Experiences",
        "query": case.query.model_dump(),
        "credit_target_owner": "harbor",
        "extractor": backend,
        "vaults": vaults,
        "sharing": {
            "scheme": "3-party additive shares over Z_{2^61-1}",
            "feature_dim": int(np.prod(shared.shape[1:])),
            "sequence": list(shared.shape[1:]),
            "parties": party_views,
            "dealer": "offline Beaver triples; one-time; not a trustless online step",
        },
        "methods": {
            "solo": {
                "label": "Each bank alone",
                "decisions": solos,
                "note": "No institution sees the interacting condition.",
            },
            "plaintext_pool": {
                "label": "Plaintext pool",
                "decision": oracle_decision,
                "label_text": CLASS_LABELS[oracle_decision],
                "note": "Correct, but every ledger and policy is copied to one desk. That is the thing Umbraind refuses to do.",
            },
            "numeric_mpc": {
                "label": "Balance-only MPC",
                "decision": _numeric_mpc_decision(pack),
                "label_text": CLASS_LABELS.get(_numeric_mpc_decision(pack), _numeric_mpc_decision(pack)),
                "note": "Secret-shares cash and sums it. Misses balloons, inspection conditions, and double pledges.",
            },
            "umbra": {
                "label": "Joint Gemma on secret-shared embeddings",
                "decision": mpc_class,
                "label_text": CLASS_LABELS[mpc_class],
                "plain_decision": plain_class,
                "fidelity_max_abs_logit_error": round(fidelity, 5),
                "stats": engine.stats(),
                "preprocess_ms": preprocess_ms,
                "online_ms": online_ms,
                "elapsed_ms": elapsed_ms,
                "note": "E_i = Embed(LocalGemma(D_i, q)); y = MPC[G(q, [[E_A]], [[E_B]], [[E_C]])]. One forward, classification head only.",
            },
            "umbra_fusion": {
                "label": "Local Gemma front, MPC fusion",
                "decision": fusion_class,
                "label_text": CLASS_LABELS[fusion_class],
                "plain_decision": CLASS_NAMES[int(fusion_plain.argmax())],
                "stats": fusion_engine.stats(),
                "note": "H_i = G_local(D_i, q) is compressed to 2 latent tokens in the vault. Only later layers run on shares. Hidden states are never sent in the clear.",
            },
            "umbraind_confidential_credit": {
                "label": "Recorded native confidential credit MPC",
                "execution_mode": "recorded_native",
                "decision": confidential_credit["decision"],
                "label_text": confidential_credit["label"],
                "logic_codes": [f["code"] for f in confidential_credit["logic_flags"] if f["active"]],
                "logic_flags": confidential_credit["logic_flags"],
                "note": ("Saved MP-SPDZ verdict and factual flags for these exact synthetic documents. "
                         "The web request does not rerun native MP-SPDZ or the frozen encoder."),
            },
        },
        "confidential_credit": confidential_credit,
        "usefulness": usefulness_report(
            expected=case.expected,
            applicant_solo=solos["harbor"],
            numeric=_numeric_mpc_decision(pack),
            pool=oracle_decision,
            joint=mpc_class,
        ),
        "evidence_eval": evaluate_evidence(
            model,
            facts,
            case.query,
            expected=case.expected,
            decide_fn=_official_decide if hf_model is not None and tokenizer is not None else None,
        ),
        "architectures": architecture_costs(),
        "authorized_output": authorized,
        "security": {
            "model": "semi-honest 3-party; public Gemma-shaped weights; secret activations",
            "not_claimed": [
                "Three independent operators. One process can host the message bus.",
                "Malicious security, input honesty, or freedom from output leakage through repeated queries.",
            ],
            "output_policy": "One case, one authorised decision, no free-form secret interrogation API.",
        },
    }
    payload["inspector"] = {
        "token_ids": token_ids,
        "plain_logits": [float(v) for v in plain_logits],
        "mpc_logits": [float(v) for v in mpc_logits],
        "fusion_logits": [float(v) for v in fusion_logits],
        "oracle": oracle_decision,
        "gemma_270m": official_status,
        "official_layers": official_attach,
        "pack": {
            "cash_net": pack.cash_net,
            "horizon_outflow": pack.horizon_outflow,
            "confirmed_inflow": pack.confirmed_inflow,
            "conditional_inflow": pack.conditional_inflow,
            "overlap": pack.instrument_overlap,
        },
    }
    return payload


def review_case(case_id: str, inspector: bool = False) -> dict:
    payload = dict(_review(case_id))
    if not inspector:
        payload.pop("inspector", None)
    return payload
