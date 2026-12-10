from __future__ import annotations

import json
import re
from typing import Any

from app.cases import BankFile, Case
from app.schemas import BankFacts, ExtractionCheck, Inflow, Outflow, SourceSpan

EXTRACT_INSTRUCTION = """You are a bank-local credit analyst. Read ONLY the file below.
Extract facts that a later confidential joint model may use. Do not invent
counterparties or amounts that are not in the file. If a payment depends on
inspection, acceptance, covenant, or an unknown condition, mark it as such.

Return JSON with this exact shape:
{
  "available_cash": int,
  "restricted_cash": int,
  "scheduled_outflows": [{"amount": int, "month_offset": int|null, "kind": "balloon"|"installment"|"other"}],
  "expected_inflows": [{"amount": int, "month_offset": int|null, "condition": "none"|"inspection"|"covenant"|"unknown"}],
  "instruments": [string],
  "uncertainties": [string],
  "evidence": [string, string],
  "source_spans": [{"field": string, "quote": string, "verified": true}],
  "confidence": number
}

Rules:
- Amounts are integers in JPY, no commas.
- available_cash is the gross cash figure in the file. Do not subtract restricted_cash from it.
- month_offset is months from today. Use null if the file does not say.
- instruments must be copied verbatim when an ID appears (INV-441-HC, TAX-RESERVE, ...).
- evidence items are short, self-contained claims. Do not quote other banks.
- Keep amounts, contractual meaning, and uncertainty. Do not collapse them into a score.
- source_spans must quote the local file. They stay in the vault.
- If the file has no cash, use 0. If it has no schedule, use an empty list.
"""


def _ints(text: str) -> list[int]:
    return [int(x.replace(",", "")) for x in re.findall(r"JPY\s*([\d,]+)", text)]


def heuristic_extract(bank_file: BankFile) -> BankFacts:
    """Deterministic extractor for the synthetic files.

    Hosted Gemma/Gemini is preferred when a key is present. This path keeps
    the demo complete without calling a network, and it is good enough for
    the four authored cases because the amounts are written as `JPY …`.
    """
    text = bank_file.body
    amounts = _ints(text)
    facts = bank_file.fallback.model_copy(deep=True)

    cash_match = re.search(r"(?:Available (?:operating )?cash|currently holds)[:\s]+JPY\s*([\d,]+)", text, re.I)
    if cash_match:
        facts.available_cash = int(cash_match.group(1).replace(",", ""))
    restricted = re.search(r"(?:Restricted(?: cash)?|tax reserve)[^\d]{0,40}JPY\s*([\d,]+)", text, re.I)
    if restricted:
        facts.restricted_cash = int(restricted.group(1).replace(",", ""))

    balloon = re.search(r"balloon repayment of\s*JPY\s*([\d,]+).*?in\s*(\d+)\s*month", text, re.I | re.S)
    if balloon:
        facts.scheduled_outflows = [
            Outflow(amount=int(balloon.group(1).replace(",", "")), month_offset=int(balloon.group(2)), kind="balloon")
        ]

    inbound = re.search(
        r"(?:inbound payment of|Unconditional inbound payment of)\s*JPY\s*([\d,]+).*?(\d+)\s*month",
        text,
        re.I | re.S,
    )
    if inbound:
        condition = "inspection" if re.search(r"conditioned on inspection|inspection and acceptance", text, re.I) else "none"
        if re.search(r"Condition:\s*none", text, re.I):
            condition = "none"
        facts.expected_inflows = [
            Inflow(amount=int(inbound.group(1).replace(",", "")), month_offset=int(inbound.group(2)), condition=condition)
        ]

    facts.instruments = sorted(set(re.findall(r"\b(?:INV-441-HC|INV-118-QR|LEASE-CEDAR-09|AR-9921|PO-77-YARD|TAX-RESERVE|LC-NORTH-3|DEP-SWEEP-A)\b", text)))
    extra_unc: list[str] = []
    if re.search(r"conditioned on inspection|have not been accepted|inspection fails", text, re.I):
        extra_unc.append("inbound payment depends on inspection and acceptance")
    if re.search(r"not confirmed|cannot see|does not see|does not hold", text, re.I):
        extra_unc.append("material counterpart facts are not visible in this file")
    if re.search(r"tax reserve|cannot be used", text, re.I):
        extra_unc.append("part of the cash has a use restriction")
    facts.uncertainties = list(dict.fromkeys([*facts.uncertainties, *extra_unc]))
    facts.source_spans = _source_spans(text, facts)
    if not facts.evidence:
        facts.evidence = [f"Parsed {len(amounts)} JPY amounts from the local file."]
    facts.confidence = max(facts.confidence, 0.7)
    facts.verification = verify_facts(bank_file, facts)
    return facts


def _source_spans(text: str, facts: BankFacts) -> list[SourceSpan]:
    spans: list[SourceSpan] = []
    for pattern, field in (
        (r"(?:Available (?:operating )?cash|currently holds)[:\s]+JPY\s*[\d,]+", "available_cash"),
        (r"(?:Restricted(?: cash)?|tax reserve)[^\n]{0,80}JPY\s*[\d,]+", "restricted_cash"),
        (r"balloon repayment of\s*JPY\s*[\d,]+[^\n]{0,40}", "scheduled_outflows"),
        (r"(?:inbound payment of|Unconditional inbound payment of)\s*JPY\s*[\d,]+[^\n]{0,60}", "expected_inflows"),
        (r"conditioned on inspection and acceptance[^\n]{0,40}", "inflow_condition"),
    ):
        match = re.search(pattern, text, re.I)
        if match:
            spans.append(SourceSpan(field=field, quote=re.sub(r"\s+", " ", match.group(0)).strip()[:180], verified=True))
    for name in facts.instruments:
        if name in text:
            spans.append(SourceSpan(field="instruments", quote=name, verified=True))
    return spans


def verify_facts(bank_file: BankFile, facts: BankFacts) -> ExtractionCheck:
    compact = re.sub(r"[,\s]", "", bank_file.body)
    issues: list[str] = []
    for amount, field in (
        (facts.available_cash, "available_cash"),
        (facts.restricted_cash, "restricted_cash"),
    ):
        if amount and str(amount) not in compact:
            issues.append(f"{field} amount is not in the local file")
    for item in facts.scheduled_outflows:
        if item.amount and str(item.amount) not in compact:
            issues.append("outflow amount is not in the local file")
    for item in facts.expected_inflows:
        if item.amount and str(item.amount) not in compact:
            issues.append("inflow amount is not in the local file")
    for name in facts.instruments:
        if name not in bank_file.body:
            issues.append(f"instrument {name} is not in the local file")
    return ExtractionCheck(ok=not issues, issues=issues, kept_in_vault=True)


def facts_from_model_json(institution_id: str, payload: dict[str, Any]) -> BankFacts:
    return BankFacts(
        institution_id=institution_id,
        available_cash=int(payload.get("available_cash") or 0),
        restricted_cash=int(payload.get("restricted_cash") or 0),
        scheduled_outflows=[
            Outflow.model_validate(item) for item in payload.get("scheduled_outflows") or [] if item.get("amount")
        ],
        expected_inflows=[
            Inflow.model_validate(item) for item in payload.get("expected_inflows") or [] if item.get("amount")
        ],
        instruments=list(payload.get("instruments") or []),
        uncertainties=list(payload.get("uncertainties") or []),
        evidence=list(payload.get("evidence") or [])[:4],
        source_spans=[SourceSpan.model_validate(item) for item in payload.get("source_spans") or []],
        confidence=float(payload.get("confidence") or 0.5),
    )


def _repair_json(blob: str) -> str:
    text = blob.strip()
    if text.count('"') % 2 == 1:
        text += '"'
    text += "]" * max(0, text.count("[") - text.count("]"))
    text += "}" * max(0, text.count("{") - text.count("}"))
    return text


def _json_candidates(text: str) -> list[str]:
    blob = text.strip()
    parts: list[str] = []
    if "```json" in blob:
        parts.append(blob.split("```json")[-1].split("```")[0])
    if "\nmodel\n" in blob:
        parts.append(blob.split("\nmodel\n")[-1].replace("```json", "").replace("```", ""))
    parts.append(blob)
    found: list[str] = []
    for part in parts:
        found.extend(match.group(0) for match in re.finditer(r"\{[\s\S]*\}", part))
        found.append(part)
    return found


def parse_model_text(institution_id: str, text: str) -> BankFacts:
    last_error: Exception | None = None
    for blob in _json_candidates(text):
        for candidate in (blob, _repair_json(blob)):
            try:
                payload = json.loads(candidate)
            except Exception as exc:
                last_error = exc
                continue
            if isinstance(payload, dict) and (
                "available_cash" in payload or "evidence" in payload or "restricted_cash" in payload
            ):
                return facts_from_model_json(institution_id, payload)
    raise ValueError(f"model did not return JSON: {last_error}")


def extract_case(case: Case, hosted) -> tuple[list[BankFacts], str]:
    facts: list[BankFacts] = []
    backend = "heuristic"
    for bank_file in case.files:
        if hosted and hosted.available:
            try:
                item = hosted.extract(bank_file)
                item.verification = verify_facts(bank_file, item)
                if not item.source_spans:
                    item.source_spans = _source_spans(bank_file.body, item)
                facts.append(item)
                backend = hosted.model_id
                continue
            except Exception:
                facts.append(heuristic_extract(bank_file))
                backend = f"{hosted.model_id}+heuristic-fallback"
                continue
        facts.append(heuristic_extract(bank_file))
    return facts, backend
