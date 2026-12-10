from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FIELD_MODULUS = 2**61 - 1
FIXED_POINT_SCALE = 10_000
N_PARTIES = 3
FEATURE_DIM_PER_BANK = 20
N_BANKS = 3
FEATURE_DIM = FEATURE_DIM_PER_BANK * N_BANKS
HIDDEN_DIM = 32
N_CLASSES = 4

CLASS_NAMES = ("continue", "need_info", "inconsistency", "infeasible")
CLASS_LABELS = {
    "continue": "Continue review",
    "need_info": "Confirmation required",
    "inconsistency": "Inconsistency found",
    "infeasible": "Not executable as requested",
}

REASON_CODES = {
    "conditional_inflow_material": "A material inbound payment is conditional.",
    "balloon_in_horizon": "A large contractual outflow falls inside the review horizon.",
    "instrument_overlap": "The same instrument appears to be pledged in more than one file.",
    "liquidity_gap_if_condition_fails": "If the conditional inbound payment does not land, cash does not cover the horizon.",
    "liquidity_gap_unconditional": "Even treating every inbound payment as certain, cash does not cover the horizon.",
    "solo_view_incomplete": "A single institution cannot see the interacting conditions.",
}

HOSTED_MODEL_CANDIDATES = [
    value
    for value in (
        os.getenv("UMBRA_MODEL", "").strip(),
        "gemma-4-e2b-it",
        "gemma-4-e4b-it",
        "gemma-4-31b-it",
        "gemma-3-12b-it",
        "gemma-3-27b-it",
        "gemma-3-4b-it",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    )
    if value
]


def api_key() -> str:
    return (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )


def use_hosted() -> bool:
    flag = os.getenv("UMBRA_USE_HOSTED", "1").strip().lower()
    return flag not in {"0", "false", "no"} and bool(api_key())
