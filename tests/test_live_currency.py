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
    assert reference_yen(facts) == [9_007_199_254_740_993, 1, 1, 3, 3, 3, 1, 1, 1, 1, 0, 0, 3, 3]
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
