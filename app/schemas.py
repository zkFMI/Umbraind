from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DecisionClass = Literal["continue", "need_info", "inconsistency", "infeasible", "caution", "insufficient_view"]


class Inflow(BaseModel):
    amount: int = 0
    month_offset: int | None = None
    condition: Literal["none", "inspection", "covenant", "unknown"] = "none"


class Outflow(BaseModel):
    amount: int = 0
    month_offset: int | None = None
    kind: Literal["balloon", "installment", "other"] = "other"


class SourceSpan(BaseModel):
    field: str
    quote: str
    verified: bool = True


class ExtractionCheck(BaseModel):
    ok: bool = True
    issues: list[str] = Field(default_factory=list)
    kept_in_vault: bool = True


class BankFacts(BaseModel):
    institution_id: str
    available_cash: int = 0
    restricted_cash: int = 0
    scheduled_outflows: list[Outflow] = Field(default_factory=list)
    expected_inflows: list[Inflow] = Field(default_factory=list)
    instruments: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    source_spans: list[SourceSpan] = Field(default_factory=list)
    verification: ExtractionCheck = Field(default_factory=ExtractionCheck)
    confidence: float = 0.5


class Query(BaseModel):
    applicant_bank: str
    subject: str
    facility_amount: int
    horizon_months: int = 3
    purpose: str


class ReviewRequest(BaseModel):
    case_id: str
    inspector: bool = False
    recipient: str | None = None
    question: str | None = None
