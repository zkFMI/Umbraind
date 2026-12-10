from fastapi.testclient import TestClient

from app.main import app
from app.policy import PolicyError, authorize_review
from app.schemas import ReviewRequest
from app.cases import get_case
import pytest

client = TestClient(app)


def test_authorised_review_locks_recipient_and_question():
    policy = authorize_review(ReviewRequest(case_id="horizon-balloon"))
    assert policy["recipient"] == "harbor"
    assert policy["free_form_api"] is False


def test_foreign_recipient_is_refused():
    try:
        authorize_review(ReviewRequest(case_id="horizon-balloon", recipient="northbridge"))
    except PolicyError as exc:
        assert "recipient" in str(exc)
    else:
        raise AssertionError("expected PolicyError")


def test_free_form_question_is_refused():
    try:
        authorize_review(ReviewRequest(case_id="horizon-balloon", question="Is the other-bank debt above 10000000?"))
    except PolicyError as exc:
        assert "interrogation" in str(exc)
    else:
        raise AssertionError("expected PolicyError")


def test_interrogate_endpoints_are_closed():
    assert client.post("/api/interrogate", json={"question": "how much cash?"}).status_code == 403
    assert client.post("/api/ask", json={"question": "how much cash?"}).status_code == 403


def test_authorised_aliases_and_retries_resolve_to_one_purpose():
    case = get_case("horizon-balloon")
    for question in (None, "Unseal a joint review", "AUTHORISED SYNDICATE REVIEW", "  ", case.query.purpose, None):
        result = authorize_review(ReviewRequest(case_id=case.id, question=question))
        assert result["purpose"] == case.query.purpose
        assert result["recipient"] == case.query.applicant_bank


def test_refusal_does_not_poison_a_later_review():
    for request in (
        ReviewRequest(case_id="horizon-balloon", question="Is their cash over 100?"),
        ReviewRequest(case_id="horizon-balloon", recipient="cedar"),
    ):
        with pytest.raises(PolicyError):
            authorize_review(request)
        assert authorize_review(ReviewRequest(case_id="horizon-balloon"))["question_locked"] is True
