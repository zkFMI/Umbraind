from __future__ import annotations

from collections.abc import Callable

from app.config import CLASS_NAMES
from app.gemma.evidence import BANK_IDS, joint_token_ids
from app.gemma.plain import forward_tokens
from app.schemas import BankFacts, Inflow, Query

DecideFn = Callable[[list[BankFacts], Query], str]


def _benign(facts: BankFacts) -> BankFacts:
    """Replace a vault with locally healthy evidence.

    Zeroing a file is not the test. The question is whether the joint class
    still depends on that vault's distinctive condition.
    """
    replaced = facts.model_copy(deep=True)
    replaced.available_cash = 50_000_000
    replaced.restricted_cash = 0
    replaced.scheduled_outflows = []
    replaced.expected_inflows = [Inflow(amount=5_000_000, month_offset=1, condition="none")]
    replaced.instruments = []
    replaced.uncertainties = []
    replaced.evidence = ["locally healthy substitute"]
    replaced.source_spans = []
    return replaced


def _decide(model, banks: list[BankFacts], query: Query, decide_fn: DecideFn | None = None) -> str:
    if decide_fn is not None:
        return decide_fn(banks, query)
    logits = forward_tokens(model, joint_token_ids(banks, query))
    return CLASS_NAMES[int(logits.argmax())]


def _signals(banks: list[BankFacts]) -> tuple[list[str], list[str]]:
    names: list[str] = []
    holders: list[str] = []
    for facts in banks:
        if any(item.kind == "balloon" for item in facts.scheduled_outflows):
            names.append("balloon")
            holders.append(facts.institution_id)
        if any(item.condition != "none" for item in facts.expected_inflows):
            names.append("conditional_inflow")
            holders.append(facts.institution_id)
        if facts.instruments:
            names.append("instruments")
            holders.append(facts.institution_id)
        if facts.uncertainties:
            names.append("uncertainty")
            holders.append(facts.institution_id)
    return names, list(dict.fromkeys(holders))


def evaluate_evidence(
    model,
    banks: list[BankFacts],
    query: Query,
    expected: str | None = None,
    decide_fn: DecideFn | None = None,
) -> dict:
    """Score local evidence by whether the joint class depends on it.

    Fluency of a vault summary is not the metric. A combination of vault
    facts is necessary when replacing every distinctive file with a benign
    substitute changes the joint decision.
    """
    ordered = {item.institution_id: item for item in banks}
    stacked = [ordered[name] for name in BANK_IDS]
    full = _decide(model, stacked, query, decide_fn)
    dropped: dict[str, dict] = {}
    for name in BANK_IDS:
        ablated = [(_benign(ordered[bank]) if bank == name else ordered[bank]) for bank in BANK_IDS]
        pred = _decide(model, ablated, query, decide_fn)
        dropped[name] = {"decision": pred, "changes_joint": pred != full}
    all_benign = _decide(model, [_benign(ordered[name]) for name in BANK_IDS], query, decide_fn)
    signals, holders = _signals(stacked)
    return {
        "joint_from_evidence": full,
        "joint_succeeds": None if expected is None else full == expected,
        "bank_ablation": dropped,
        "all_benign_decision": all_benign,
        "combination_changes_joint": all_benign != full,
        "critical_signals": signals,
        "signal_banks": holders,
        "necessary_banks": holders if all_benign != full else [name for name, row in dropped.items() if row["changes_joint"]],
        "note": "Local evidence is scored by joint-class change when distinctive vault facts are removed, not by summary fluency.",
    }
