from __future__ import annotations

from dataclasses import dataclass, field

from app.schemas import BankFacts, Inflow, Outflow, Query

INSTITUTIONS = {
    "harbor": {
        "id": "harbor",
        "name": "Harbor Commercial Bank",
        "role": "Applicant bank · operating accounts",
        "short": "Harbor",
    },
    "northbridge": {
        "id": "northbridge",
        "name": "Northbridge Capital",
        "role": "Term lender",
        "short": "Northbridge",
    },
    "cedar": {
        "id": "cedar",
        "name": "Cedar Equipment Finance",
        "role": "Lessor / trade finance",
        "short": "Cedar",
    },
}


@dataclass
class BankFile:
    institution_id: str
    title: str
    body: str
    fallback: BankFacts


@dataclass
class Case:
    id: str
    title: str
    summary: str
    query: Query
    files: list[BankFile] = field(default_factory=list)
    expected: str = "need_info"

    def file_for(self, institution_id: str) -> BankFile:
        for item in self.files:
            if item.institution_id == institution_id:
                return item
        raise KeyError(institution_id)

    def fallback_facts(self) -> list[BankFacts]:
        return [item.fallback for item in self.files]


def _harbor_horizon() -> BankFile:
    return BankFile(
        institution_id="harbor",
        title="Operating account memorandum — Horizon Craft Co.",
        body="""INTERNAL — HARBOR COMMERCIAL BANK
Subject: Horizon Craft Co.  ·  short-term facility request

The operating account currently holds JPY 42,000,000. Day-to-day supplier
payments and payroll clear without strain. Of that balance, JPY 8,000,000
is a tax reserve and cannot be used for new lending or discretionary
sweeps (instrument TAX-RESERVE).

The company has asked Harbor to consider a JPY 15,000,000 working-capital
facility over the next three months. From Harbor's own ledger, the
request looks routine: available cash after the reserve is JPY 34,000,000,
and there is no Harbor-booked balloon inside the horizon.

Harbor does not hold the term-loan contract and does not see the trade
receivable that management described as "already as good as cash".
""",
        fallback=BankFacts(
            institution_id="harbor",
            available_cash=42_000_000,
            restricted_cash=8_000_000,
            instruments=["TAX-RESERVE"],
            uncertainties=["no_view_of_term_loan_or_receivable"],
            evidence=[
                "Operating cash JPY 42,000,000 with an 8,000,000 tax reserve.",
                "No Harbor-booked balloon inside three months.",
            ],
            confidence=0.86,
        ),
    )


def _northbridge_horizon() -> BankFile:
    return BankFile(
        institution_id="northbridge",
        title="Term loan schedule — Horizon Craft Co.",
        body="""INTERNAL — NORTHBRIDGE CAPITAL
Facility: senior term loan  ·  Horizon Craft Co.

Amortisation is interest-only through month 11. A balloon repayment of
JPY 38,000,000 is due in 2 months. There is no contractual grace on that
date. Northbridge does not hold the operating account and cannot see
whether a matching inbound payment has already cleared.

Related instrument on file: LC-NORTH-3. The borrower mentioned a yard
delivery that would "cover the balloon". That delivery is not a
Northbridge asset and is not confirmed here.
""",
        fallback=BankFacts(
            institution_id="northbridge",
            scheduled_outflows=[Outflow(amount=38_000_000, month_offset=2, kind="balloon")],
            instruments=["LC-NORTH-3"],
            uncertainties=["balloon_cover_unconfirmed"],
            evidence=[
                "Balloon repayment JPY 38,000,000 due in 2 months.",
                "No grace. Operating cash is not visible to Northbridge.",
            ],
            confidence=0.9,
        ),
    )


def _cedar_horizon() -> BankFile:
    return BankFile(
        institution_id="cedar",
        title="Receivable note — Horizon Craft Co.",
        body="""INTERNAL — CEDAR EQUIPMENT FINANCE
Counterparty: Horizon Craft Co.  ·  yard delivery

Cedar is expecting an inbound payment of JPY 36,000,000 in about two
months. Payment is conditioned on inspection and acceptance at the yard.
The goods have shipped; they have not been accepted. If inspection fails
or is delayed, the inbound payment does not become due.

Instrument on Cedar's book: PO-77-YARD. Cedar does not see Harbor's
cash or Northbridge's term-loan calendar.
""",
        fallback=BankFacts(
            institution_id="cedar",
            expected_inflows=[
                Inflow(amount=36_000_000, month_offset=2, condition="inspection"),
            ],
            instruments=["PO-77-YARD"],
            uncertainties=["inspection_pending"],
            evidence=[
                "JPY 36,000,000 inbound is conditioned on yard inspection.",
                "Goods shipped; acceptance has not occurred.",
            ],
            confidence=0.84,
        ),
    )


def _case_horizon() -> Case:
    return Case(
        id="horizon-balloon",
        title="Horizon Craft — balloon meets a conditional inbound",
        summary="Each file looks locally defensible. Together, a two-month balloon and an unaccepted delivery collide.",
        query=Query(
            applicant_bank="harbor",
            subject="Horizon Craft Co.",
            facility_amount=15_000_000,
            horizon_months=3,
            purpose="Short-term working-capital facility. Harbor is the applicant bank.",
        ),
        files=[_harbor_horizon(), _northbridge_horizon(), _cedar_horizon()],
        expected="need_info",
    )


def _case_clear() -> Case:
    return Case(
        id="clear-water",
        title="Clearwater Metals — no hidden interaction",
        summary="Cash, schedule, and inbound payment do not interact. A joint review should continue.",
        query=Query(
            applicant_bank="harbor",
            subject="Clearwater Metals Ltd.",
            facility_amount=12_000_000,
            horizon_months=3,
            purpose="Seasonal inventory facility.",
        ),
        files=[
            BankFile(
                institution_id="harbor",
                title="Operating account — Clearwater Metals Ltd.",
                body="""INTERNAL — HARBOR COMMERCIAL BANK
Available operating cash: JPY 55,000,000. Restricted cash: JPY 0.
No Harbor-booked repayment inside three months. Instrument DEP-SWEEP-A.
""",
                fallback=BankFacts(
                    institution_id="harbor",
                    available_cash=55_000_000,
                    instruments=["DEP-SWEEP-A"],
                    evidence=["Unrestricted cash JPY 55,000,000."],
                    confidence=0.92,
                ),
            ),
            BankFile(
                institution_id="northbridge",
                title="Term loan — Clearwater Metals Ltd.",
                body="""INTERNAL — NORTHBRIDGE CAPITAL
Next contractual outflow is an installment of JPY 4,000,000 in 6 months,
outside the three-month horizon. Instrument LC-NORTH-3.
""",
                fallback=BankFacts(
                    institution_id="northbridge",
                    scheduled_outflows=[Outflow(amount=4_000_000, month_offset=6, kind="installment")],
                    instruments=["LC-NORTH-3"],
                    evidence=["Next installment is outside the review horizon."],
                    confidence=0.88,
                ),
            ),
            BankFile(
                institution_id="cedar",
                title="Receivable — Clearwater Metals Ltd.",
                body="""INTERNAL — CEDAR EQUIPMENT FINANCE
Unconditional inbound payment of JPY 9,000,000 is due in 1 month.
Condition: none. Instrument LEASE-CEDAR-09.
""",
                fallback=BankFacts(
                    institution_id="cedar",
                    expected_inflows=[Inflow(amount=9_000_000, month_offset=1, condition="none")],
                    instruments=["LEASE-CEDAR-09"],
                    evidence=["Unconditional inbound JPY 9,000,000 in one month."],
                    confidence=0.9,
                ),
            ),
        ],
        expected="continue",
    )


def _case_double() -> Case:
    return Case(
        id="double-pledge",
        title="Quarry Line — the same invoice in two files",
        summary="Two institutions appear to rely on one receivable. The joint review should stop on inconsistency.",
        query=Query(
            applicant_bank="harbor",
            subject="Quarry Line Inc.",
            facility_amount=10_000_000,
            horizon_months=3,
            purpose="Bridge facility against trade receivables.",
        ),
        files=[
            BankFile(
                institution_id="harbor",
                title="Pledge memo — Quarry Line Inc.",
                body="""INTERNAL — HARBOR COMMERCIAL BANK
Available cash: JPY 18,000,000. Restricted cash: JPY 0.
Harbor has taken invoice INV-441-HC as support for this request.
""",
                fallback=BankFacts(
                    institution_id="harbor",
                    available_cash=18_000_000,
                    instruments=["INV-441-HC"],
                    evidence=["Harbor booked invoice INV-441-HC as support."],
                    confidence=0.87,
                ),
            ),
            BankFile(
                institution_id="northbridge",
                title="Assignment notice — Quarry Line Inc.",
                body="""INTERNAL — NORTHBRIDGE CAPITAL
No balloon inside the horizon. Northbridge's file also lists invoice
INV-441-HC as assigned collateral for an existing revolver.
""",
                fallback=BankFacts(
                    institution_id="northbridge",
                    instruments=["INV-441-HC"],
                    evidence=["Northbridge already holds an assignment of INV-441-HC."],
                    confidence=0.91,
                ),
            ),
            BankFile(
                institution_id="cedar",
                title="Lease file — Quarry Line Inc.",
                body="""INTERNAL — CEDAR EQUIPMENT FINANCE
Cedar has a performing lease. Expected inbound JPY 3,000,000 in 2 months,
condition none. Instrument LEASE-CEDAR-09. Cedar does not hold INV-441-HC.
""",
                fallback=BankFacts(
                    institution_id="cedar",
                    expected_inflows=[Inflow(amount=3_000_000, month_offset=2, condition="none")],
                    instruments=["LEASE-CEDAR-09"],
                    evidence=["Performing lease; no shared invoice."],
                    confidence=0.8,
                ),
            ),
        ],
        expected="inconsistency",
    )


def _case_dry() -> Case:
    return Case(
        id="dry-well",
        title="Dry Well Foods — the request is not executable",
        summary="Even if every file is pooled, cash and inbound payments cannot cover the balloon plus the new facility.",
        query=Query(
            applicant_bank="harbor",
            subject="Dry Well Foods K.K.",
            facility_amount=20_000_000,
            horizon_months=3,
            purpose="Emergency working-capital request.",
        ),
        files=[
            BankFile(
                institution_id="harbor",
                title="Operating account — Dry Well Foods K.K.",
                body="""INTERNAL — HARBOR COMMERCIAL BANK
Available cash: JPY 6,000,000. Restricted cash: JPY 1,000,000.
Instrument DEP-SWEEP-A.
""",
                fallback=BankFacts(
                    institution_id="harbor",
                    available_cash=6_000_000,
                    restricted_cash=1_000_000,
                    instruments=["DEP-SWEEP-A"],
                    evidence=["Thin operating cash after a small reserve."],
                    confidence=0.89,
                ),
            ),
            BankFile(
                institution_id="northbridge",
                title="Term loan — Dry Well Foods K.K.",
                body="""INTERNAL — NORTHBRIDGE CAPITAL
Balloon repayment of JPY 40,000,000 due in 1 month. Instrument LC-NORTH-3.
""",
                fallback=BankFacts(
                    institution_id="northbridge",
                    scheduled_outflows=[Outflow(amount=40_000_000, month_offset=1, kind="balloon")],
                    instruments=["LC-NORTH-3"],
                    evidence=["Balloon JPY 40,000,000 in one month."],
                    confidence=0.93,
                ),
            ),
            BankFile(
                institution_id="cedar",
                title="Receivable — Dry Well Foods K.K.",
                body="""INTERNAL — CEDAR EQUIPMENT FINANCE
Unconditional inbound payment of JPY 8,000,000 due in 1 month.
Instrument AR-9921.
""",
                fallback=BankFacts(
                    institution_id="cedar",
                    expected_inflows=[Inflow(amount=8_000_000, month_offset=1, condition="none")],
                    instruments=["AR-9921"],
                    evidence=["Confirmed inbound JPY 8,000,000 cannot cover the balloon."],
                    confidence=0.85,
                ),
            ),
        ],
        expected="infeasible",
    )


def _case_yen(suffix: str, facility: int, expected: str, cash_yen: int = 1_000_000) -> Case:
    """Public, fixed-purpose accounting examples; never a query into real ledgers."""
    files = []
    for bank in INSTITUTIONS:
        cash = cash_yen if bank == "harbor" else 0
        files.append(BankFile(
            institution_id=bank, title=f"Synthetic yen boundary — {bank}",
            body=f"PUBLIC SYNTHETIC LEDGER — {bank.upper()}\nAvailable cash: JPY {cash:,}. Restricted cash: JPY 0.\nNo scheduled outflows or expected inflows. No pledged instruments.",
            fallback=BankFacts(institution_id=bank, available_cash=cash,
                               evidence=[f"Available cash JPY {cash:,}; no other movements."], confidence=1.0),
        ))
    return Case(id=f"yen-{suffix}", title=f"Yen boundary — {suffix}",
                summary=f"Cash JPY {cash_yen:,}; fixed facility JPY {facility:,}. Exact integer-yen comparison.",
                query=Query(applicant_bank="harbor", subject="Yen Precision Co.", facility_amount=facility,
                            horizon_months=3, purpose="Fixed synthetic facility review at the one-yen boundary."),
                files=files, expected=expected)


CASES = {
    case.id: case
    for case in (_case_horizon(), _case_clear(), _case_double(), _case_dry(),
                 _case_yen("equal", 1_000_000, "continue"),
                 _case_yen("short-by-one", 1_000_001, "infeasible"),
                 _case_yen("surplus-one", 999_999, "continue"),
                 _case_yen("same-q24-bin", 1_000_002, "infeasible", cash_yen=1_000_001))
}


def list_cases() -> list[dict]:
    return [
        {
            "id": case.id,
            "title": case.title,
            "summary": case.summary,
            "subject": case.query.subject,
            "facility_amount": case.query.facility_amount,
            "expected": case.expected,
        }
        for case in CASES.values()
    ]


def get_case(case_id: str) -> Case:
    if case_id not in CASES:
        raise KeyError(case_id)
    return CASES[case_id]
