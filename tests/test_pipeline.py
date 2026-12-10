from app.cases import CASES
from app.features import pack_features
from app.oracle import decide
from app.pipeline import review_case


def test_authored_oracle_labels():
    expected = {
        "horizon-balloon": "need_info",
        "clear-water": "continue",
        "double-pledge": "inconsistency",
        "dry-well": "infeasible",
    }
    for case_id, label in expected.items():
        case = CASES[case_id]
        pack = pack_features(case.fallback_facts(), case.query)
        assert decide(pack) == label


def test_horizon_numeric_mpc_is_too_shallow():
    result = review_case("horizon-balloon", inspector=True)
    assert result["methods"]["solo"]["decisions"]["harbor"] == "continue"
    assert result["methods"]["numeric_mpc"]["decision"] == "continue"
    assert result["methods"]["plaintext_pool"]["decision"] == "need_info"
    assert result["methods"]["umbra"]["decision"] == "need_info"
    assert result["authorized_output"]["recipient"] == "harbor"
    assert result["inspector"]["pack"]["conditional_inflow"] == 36_000_000


def test_all_cases_match_oracle():
    for case_id, case in CASES.items():
        if case_id.startswith("yen-"):
            continue  # These exercise the new native integer-yen path, not this historical baseline.
        result = review_case(case_id)
        assert result["methods"]["umbra"]["decision"] == case.expected
        assert result["methods"]["umbra"]["plain_decision"] == case.expected


def test_parties_do_not_receive_documents():
    result = review_case("horizon-balloon")
    for party in result["sharing"]["parties"]:
        assert party["documents"] is None
        assert party["facts"] is None
        assert party["reconstructable_alone"] is False
