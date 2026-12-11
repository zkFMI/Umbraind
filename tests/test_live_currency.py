from copy import deepcopy
import pytest
from app.cases import get_case
from app.mpc.confidential_live import reference_yen
from app.features import pack_features
from app.oracle import decide


def test_one_yen_survives_currency_input_and_schedule_aggregation():
    facts = {
        "available_cash": 9_007_199_254_740_993, "restricted_cash": 1,
        "scheduled_outflows": [{"amount": 1, "month_offset": None}, {"amount": 2, "month_offset": 2}],
        "expected_inflows": [{"amount": 1, "month_offset": None, "condition": "none"},
                             {"amount": 3, "month_offset": 3, "condition": "inspection"}],
    }
    assert reference_yen(facts) == [9_007_199_254_740_993, 1, 1, 3, 3, 3, 0, 0, 0, 0, 1, 1, 4, 4]
    broken = deepcopy(facts)
    broken["available_cash"] = 1.5
    with pytest.raises(ValueError, match="integer"):
        reference_yen(broken)


def test_fixed_public_boundary_cases_are_consistent_with_shown_exact_amounts():
    for name, amount, expected in (("equal", 1_000_000, "continue"),
                                   ("short-by-one", 1_000_001, "infeasible"),
                                   ("surplus-one", 999_999, "continue")):
        case = get_case("yen-"+name)
        assert case.query.facility_amount == amount
        assert decide(pack_features(case.fallback_facts(), case.query)) == expected


def test_one_yen_shortage_that_used_to_share_the_same_q24_bin():
    case = get_case("yen-same-q24-bin")
    cash = case.file_for("harbor").fallback.available_cash
    facility = case.query.facility_amount
    assert (cash, facility) == (1_000_001, 1_000_002)
    assert round(cash * 2**24 / 40_000_000) == round(facility * 2**24 / 40_000_000) == 419431
    assert decide(pack_features(case.fallback_facts(), case.query)) == "infeasible"

@pytest.mark.parametrize(("month", "classification", "confirmed", "conditional"), [
    (None, "need_info", 0, 10), (-1, "infeasible", 0, 0),
    (0, "continue", 10, 0), (3, "continue", 10, 0), (4, "infeasible", 0, 0),
])
def test_expected_receipts_require_a_date_within_the_horizon(month, classification, confirmed, conditional):
    from app.features import AMOUNT_UNIT
    from app.mpc.confidential_credit_export import HORIZONS, reference_scalars
    from app.schemas import BankFacts, Inflow, Query

    facts = BankFacts(institution_id="harbor", expected_inflows=[Inflow(amount=10, month_offset=month)])
    query = Query(applicant_bank="harbor", subject="term loan", facility_amount=10, horizon_months=3, purpose="refinancing")
    banks = [facts, BankFacts(institution_id="northbridge"), BankFacts(institution_id="cedar")]
    pack = pack_features(banks, query)
    assert (pack.confirmed_inflow, pack.conditional_inflow, decide(pack)) == (confirmed, conditional, classification)
    h = HORIZONS.index(query.horizon_months)
    facts = facts.model_dump()
    yen = reference_yen(facts)
    scalars = reference_scalars(facts)
    assert (yen[6+h], yen[10+h]) == (confirmed, conditional)
    assert (scalars[6+h], scalars[10+h]) == pytest.approx((confirmed/AMOUNT_UNIT, conditional/AMOUNT_UNIT))
