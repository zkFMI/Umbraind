from __future__ import annotations

from app.config import CLASS_NAMES
from app.features import FeaturePack


def decide(pack: FeaturePack) -> str:
    cash_net = pack.cash_net
    balloon = pack.horizon_outflow
    confirmed = pack.confirmed_inflow
    conditional = pack.conditional_inflow
    facility = pack.facility_amount
    need = balloon + facility

    if pack.instrument_overlap:
        return "inconsistency"
    if cash_net + confirmed + conditional < need:
        return "infeasible"
    if cash_net + confirmed < need and conditional > 0:
        return "need_info"
    return "continue"


def reason_codes(pack: FeaturePack, decision: str) -> list[str]:
    codes: list[str] = []
    if pack.horizon_outflow > 0:
        codes.append("balloon_in_horizon")
    if pack.conditional_inflow > 0:
        codes.append("conditional_inflow_material")
    if pack.instrument_overlap:
        codes.append("instrument_overlap")
    if decision == "need_info":
        codes.append("liquidity_gap_if_condition_fails")
        codes.append("solo_view_incomplete")
    if decision == "infeasible":
        codes.append("liquidity_gap_unconditional")
    return codes


def class_index(name: str) -> int:
    return CLASS_NAMES.index(name)
