from __future__ import annotations

from dataclasses import dataclass, field

from app.config import FEATURE_DIM, FEATURE_DIM_PER_BANK, N_BANKS
from app.schemas import BankFacts, Query

INSTRUMENT_CATALOG = [
    "INV-441-HC",
    "INV-118-QR",
    "LEASE-CEDAR-09",
    "AR-9921",
    "PO-77-YARD",
    "TAX-RESERVE",
    "LC-NORTH-3",
    "DEP-SWEEP-A",
]
HORIZON_DEFAULT = 3
AMOUNT_UNIT = 40_000_000.0


@dataclass
class FeaturePack:
    vector: list[float]
    cash_net: int
    horizon_outflow: int
    confirmed_inflow: int
    conditional_inflow: int
    facility_amount: int
    instrument_overlap: bool
    bank_cash_net: dict[str, int] = field(default_factory=dict)
    instrument_hits: dict[str, list[str]] = field(default_factory=dict)


def _horizon_outflow(facts: BankFacts, horizon: int) -> int:
    total = 0
    for item in facts.scheduled_outflows:
        if item.month_offset is None or 0 <= item.month_offset <= horizon:
            total += item.amount
    return total


def inflow_bucket(month_offset: int | None, condition: str, horizon: int) -> str | None:
    """Classify expected receipts for one forward-looking funding horizon."""
    if month_offset is not None and not 0 <= month_offset <= horizon:
        return None
    if month_offset is None or condition != "none":
        return "conditional"
    return "confirmed"


def _inflows(facts: BankFacts, horizon: int) -> tuple[int, int]:
    confirmed = 0
    conditional = 0
    for item in facts.expected_inflows:
        bucket = inflow_bucket(item.month_offset, item.condition, horizon)
        if bucket == "conditional":
            conditional += item.amount
        elif bucket == "confirmed":
            confirmed += item.amount
    return confirmed, conditional


def _instrument_bits(facts: BankFacts) -> list[float]:
    bits = [0.0] * len(INSTRUMENT_CATALOG)
    for name in facts.instruments:
        if name in INSTRUMENT_CATALOG:
            bits[INSTRUMENT_CATALOG.index(name)] = 1.0
    return bits


def _bank_vector(facts: BankFacts, query: Query) -> list[float]:
    cash_net = facts.available_cash - facts.restricted_cash
    outflow = _horizon_outflow(facts, query.horizon_months)
    confirmed, conditional = _inflows(facts, query.horizon_months)
    numeric = [
        cash_net / AMOUNT_UNIT,
        facts.restricted_cash / AMOUNT_UNIT,
        outflow / AMOUNT_UNIT,
        confirmed / AMOUNT_UNIT,
        conditional / AMOUNT_UNIT,
        1.0 if any(i.condition != "none" for i in facts.expected_inflows) else 0.0,
        1.0 if facts.uncertainties else 0.0,
        query.facility_amount / AMOUNT_UNIT,
    ]
    bits = _instrument_bits(facts)
    # 8 numeric + 8 instrument bits = 16. Pad to FEATURE_DIM_PER_BANK with
    # a tiny evidence sketch so unused slots stay defined.
    sketch = [0.0] * (FEATURE_DIM_PER_BANK - len(numeric) - len(bits))
    if facts.evidence:
        seed = sum(ord(ch) for ch in " ".join(facts.evidence)[:80])
        for i in range(len(sketch)):
            sketch[i] = ((seed >> (i * 3)) & 7) / 10.0
    return numeric + bits + sketch


def pack_features(banks: list[BankFacts], query: Query) -> FeaturePack:
    ordered = list(banks)
    if len(ordered) != N_BANKS:
        raise ValueError(f"expected {N_BANKS} banks")
    vector: list[float] = []
    cash_net = 0
    outflow = 0
    confirmed = 0
    conditional = 0
    bank_cash: dict[str, int] = {}
    hits: dict[str, list[str]] = {}
    for facts in ordered:
        vector.extend(_bank_vector(facts, query))
        local_cash = facts.available_cash - facts.restricted_cash
        bank_cash[facts.institution_id] = local_cash
        cash_net += local_cash
        outflow += _horizon_outflow(facts, query.horizon_months)
        conf, cond = _inflows(facts, query.horizon_months)
        confirmed += conf
        conditional += cond
        # Repeated mentions inside one bank are one owner, not a second pledge.
        for name in dict.fromkeys(facts.instruments):
            hits.setdefault(name, []).append(facts.institution_id)
    overlap = any(len(owners) > 1 for owners in hits.values())
    if len(vector) != FEATURE_DIM:
        raise ValueError(f"feature dim {len(vector)} != {FEATURE_DIM}")
    return FeaturePack(
        vector=vector,
        cash_net=cash_net,
        horizon_outflow=outflow,
        confirmed_inflow=confirmed,
        conditional_inflow=conditional,
        facility_amount=query.facility_amount,
        instrument_overlap=overlap,
        bank_cash_net=bank_cash,
        instrument_hits=hits,
    )


def solo_decision(facts: BankFacts, query: Query) -> str:
    cash = facts.available_cash - facts.restricted_cash
    outflow = _horizon_outflow(facts, query.horizon_months)
    confirmed, conditional = _inflows(facts, query.horizon_months)
    if outflow == 0 and confirmed == 0 and conditional == 0 and cash >= query.facility_amount:
        return "continue"
    if outflow > cash + confirmed:
        return "caution"
    if conditional and cash + confirmed < query.facility_amount + outflow:
        return "caution"
    if cash + confirmed >= query.facility_amount + outflow:
        return "continue"
    if cash == 0 and outflow == 0 and confirmed == 0 and conditional == 0:
        return "insufficient_view"
    return "insufficient_view"
