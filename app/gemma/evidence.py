from __future__ import annotations

from app.features import INSTRUMENT_CATALOG
from app.gemma.config import N_BANKS, TOKENS_PER_BANK
from app.schemas import BankFacts, Query

BANK_IDS = ("harbor", "northbridge", "cedar")

SPECIAL = ["<pad>", "<bos>", "<sep>", "<query>"]
BANKS = [f"<bank:{name}>" for name in BANK_IDS]
BINS = [f"<bin:{i}>" for i in range(16)]
KINDS = ["<cash>", "<restrict>", "<out>", "<in>", "<facility>"]
CONDS = ["<cond:none>", "<cond:inspection>", "<cond:covenant>", "<cond:unknown>"]
OUTKINDS = ["<out:none>", "<out:balloon>", "<out:installment>", "<out:other>"]
FLAGS = ["<unc:yes>", "<unc:no>", "<overlap:yes>", "<overlap:no>"]
INST = [f"<inst:{name}>" for name in INSTRUMENT_CATALOG]
MONTHS = [f"<m:{i}>" for i in range(0, 13)] + ["<m:na>"]

VOCAB = SPECIAL + BANKS + BINS + KINDS + CONDS + OUTKINDS + FLAGS + INST + MONTHS
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}
PAD_ID = TOKEN_TO_ID["<pad>"]


def amount_bin(amount: int) -> str:
    millions = max(0, amount) / 1_000_000.0
    return f"<bin:{min(15, int(millions // 4))}>"


def _pad(tokens: list[int], length: int) -> list[int]:
    tokens = tokens[:length]
    return tokens + [PAD_ID] * (length - len(tokens))


def facts_to_tokens(facts: BankFacts, query: Query) -> list[int]:
    out = facts.scheduled_outflows[0] if facts.scheduled_outflows else None
    inn = facts.expected_inflows[0] if facts.expected_inflows else None
    tokens = [
        TOKEN_TO_ID.get(f"<bank:{facts.institution_id}>", PAD_ID),
        TOKEN_TO_ID["<cash>"],
        TOKEN_TO_ID[amount_bin(facts.available_cash - facts.restricted_cash)],
        TOKEN_TO_ID["<restrict>"],
        TOKEN_TO_ID[amount_bin(facts.restricted_cash)],
        TOKEN_TO_ID[f"<out:{out.kind}>" if out else "<out:none>"],
        TOKEN_TO_ID[amount_bin(out.amount if out else 0)],
        TOKEN_TO_ID[f"<m:{out.month_offset}>" if out and out.month_offset is not None else "<m:na>"],
    ]
    extra = [
        TOKEN_TO_ID[f"<cond:{inn.condition}>" if inn else "<cond:none>"],
        TOKEN_TO_ID[amount_bin(inn.amount if inn else 0)],
        TOKEN_TO_ID["<unc:yes>" if facts.uncertainties else "<unc:no>"],
        TOKEN_TO_ID["<facility>"],
        TOKEN_TO_ID[amount_bin(query.facility_amount)],
    ]
    inst = [TOKEN_TO_ID[f"<inst:{name}>"] for name in facts.instruments if f"<inst:{name}>" in TOKEN_TO_ID]
    return _pad(tokens[:4] + extra[:2] + inst[:1] + extra[2:3], TOKENS_PER_BANK)


def evidence_text(facts: BankFacts, query: Query) -> str:
    out = facts.scheduled_outflows[0] if facts.scheduled_outflows else None
    inn = facts.expected_inflows[0] if facts.expected_inflows else None
    lines = [
        f"Institution {facts.institution_id}.",
        f"Available cash {facts.available_cash} yen, restricted {facts.restricted_cash} yen.",
    ]
    if out:
        lines.append(f"Scheduled {out.kind} outflow {out.amount} yen in {out.month_offset} months.")
    if inn:
        lines.append(f"Expected inflow {inn.amount} yen, condition {inn.condition}.")
    if facts.instruments:
        lines.append("Instruments: " + ", ".join(facts.instruments) + ".")
    if facts.uncertainties:
        lines.append("Uncertainties: " + ", ".join(facts.uncertainties) + ".")
    if facts.evidence:
        lines.extend(facts.evidence)
    lines.append(f"Applicant query: {query.purpose} Facility {query.facility_amount} yen.")
    return " ".join(lines)


def joint_token_ids(banks: list[BankFacts], query: Query) -> list[int]:
    ordered = {item.institution_id: item for item in banks}
    tokens: list[int] = []
    for name in BANK_IDS:
        tokens.extend(facts_to_tokens(ordered[name], query))
    if len(tokens) != TOKENS_PER_BANK * N_BANKS:
        raise ValueError("joint token length")
    return tokens


def local_token_ids(facts: BankFacts, query: Query) -> list[int]:
    return facts_to_tokens(facts, query)
