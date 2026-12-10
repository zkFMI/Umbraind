"""Web adapter for live native execution. Never substitutes a stored outcome."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import re

import httpx

from app.cases import get_case, INSTITUTIONS
from app.config import CLASS_LABELS, REASON_CODES
from app.features import pack_features, solo_decision
from app.oracle import decide
from app.mpc.confidential_credit_export import LOGIC_CODES, SYSTEM_PROMPTS
from app.mpc.official_spdz_export import _facts_payload, _query_payload


class NativeUnavailable(RuntimeError):
    pass


def review_case(case_id: str, inspector: bool = False) -> dict:
    case = get_case(case_id)
    url = os.environ.get("UMBRA_NATIVE_URL")
    if not url:
        raise NativeUnavailable("Native Gemma/MPC worker is not configured; no recorded result was returned")
    expected_input = hashlib.sha256(json.dumps({
        "query": _query_payload(case.query),
        "facts": [_facts_payload(case.file_for(b).fallback) for b in INSTITUTIONS],
        "prompts": SYSTEM_PROMPTS,
    }, sort_keys=True).encode()).hexdigest()
    try:
        response = httpx.post(url.rstrip("/")+"/review", json={"case_id": case_id}, timeout=600, trust_env=False)
        response.raise_for_status()
        native = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise NativeUnavailable("Live Gemma/MPC execution could not complete. Retry after the worker connection is restored.") from exc
    if (native.get("case_id") != case_id or native.get("executed_this_request") is not True
            or native.get("mode") != "live_frozen270m_native_mpc_integer_yen"
            or not re.fullmatch(r"umbraind-live-[0-9a-f]{32}", native.get("run_id", ""))
            or native.get("party_exit_codes") != [0, 0, 0] or native.get("foreign_output_count") != 0
            or native.get("input_fingerprint") != expected_input
            or native.get("checkpoint_revision") != "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
            or native.get("checkpoint_weight_sha256") != "700b710a9a99c295ed546647aa81cacf9f81f4c573ea2be613a0e2517a44afab"
            or native.get("decision") not in ("continue", "need_info", "inconsistency", "infeasible")
            or len(native.get("logic_bits", [])) != 5
            or any(type(x) is not int or x not in (0, 1) for x in native["logic_bits"])):
        raise NativeUnavailable("Native result is missing current-input execution evidence")
    # A local immutable receipt makes browser outputs inspectable after reload.
    evidence = Path(os.environ.get("UMBRA_LIVE_EVIDENCE", ".codex/project-memory/evidence/2026-10-16-live-web/requests"))
    evidence.mkdir(parents=True, exist_ok=True)
    with (evidence/(native["run_id"]+".json")).open("x") as stream:
        json.dump(native, stream, indent=2)
    facts = [case.file_for(b).fallback.model_copy(deep=True) for b in INSTITUTIONS]
    pack = pack_features(facts, case.query)
    plain = decide(pack)
    label = CLASS_LABELS[native["decision"]]
    flags = [{"code": code, "active": bit, "description": REASON_CODES[code]}
             for code, bit in zip(LOGIC_CODES, native["logic_bits"], strict=True)]
    vaults = []
    for index, bank in enumerate(INSTITUTIONS):
        file = case.file_for(bank)
        vaults.append({**INSTITUTIONS[bank], "institution_id": bank,
                       "title": file.title, "document": file.body, "system_prompt": SYSTEM_PROMPTS[bank],
                       "structured_reference": file.fallback.model_dump(),
                       "inputs_credit_target": index == 0, "inputs_reference_data": True,
                       "solo_decision": solo_decision(facts[index], case.query)})
    return {
        "case_id": case.id, "native": native, "vaults": vaults,
        "query": case.query.model_dump(),
        "methods": {
            "solo": {"label": "Each bank alone", "decisions": {f.institution_id: solo_decision(f, case.query) for f in facts}},
            "plaintext_pool": {"label": "Plaintext reference · comparison only", "decision": plain, "label_text": CLASS_LABELS[plain]},
            "umbraind_confidential_credit": {"label": "Live Gemma 270M + native MPC", "decision": native["decision"], "label_text": label},
        },
        "authorized_output": {
            "recipient": case.query.applicant_bank, "decision": native["decision"], "label": label,
            "execution_mode": native["mode"], "run_id": native["run_id"], "reveal_operation": "native reveal_to(0)",
            "message": "Computed for this request by the frozen Gemma encoder and three native MPC parties.",
            "logic_flags": flags, "reason_text": [f["description"] for f in flags if f["active"]],
            "local_explanation": "Only this verdict and the five reason bits were revealed by the native circuit, exclusively to Party 0. Currency sums and shortage comparisons use integer JPY.",
        },
        "comparison_matches": plain == native["decision"],
    }
