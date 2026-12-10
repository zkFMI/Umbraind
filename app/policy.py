from __future__ import annotations

from app.cases import CASES, get_case
from app.schemas import ReviewRequest


class PolicyError(ValueError):
    """Authorised-output policy refusal. Not a model failure."""

    status_code = 403


def _authorised_questions(case) -> set[str]:
    return {
        "",
        case.query.purpose.strip().lower(),
        "authorised syndicate review",
        "unseal a joint review",
    }


def authorize_review(request: ReviewRequest) -> dict:
    """Bind the review to one case, one purpose, one recipient.

    Repeated binary questions such as 'is the other-bank debt above X'
    are refused. Re-running the same authorised review is allowed.
    """
    if request.case_id not in CASES:
        raise PolicyError("unknown case; reviews are bound to authored syndicate files only")
    case = get_case(request.case_id)
    recipient = request.recipient or case.query.applicant_bank
    if recipient != case.query.applicant_bank:
        raise PolicyError("recipient is fixed to the applicant bank for this case")
    question = (request.question or case.query.purpose).strip()
    if question.lower() not in _authorised_questions(case):
        raise PolicyError("free-form secret interrogation is refused")
    # All accepted phrases resolve to the authored purpose below. Tracking their
    # spelling as different questions permanently poisoned later valid requests.
    # The allowlist itself locks the question, including across worker restarts.
    return {
        "case_id": case.id,
        "recipient": recipient,
        "purpose": case.query.purpose,
        "subject": case.query.subject,
        "facility_amount": case.query.facility_amount,
        "horizon_months": case.query.horizon_months,
        "question_locked": True,
        "max_distinct_questions": 1,
        "free_form_api": False,
    }


def refuse_interrogation_message() -> str:
    return (
        "Umbraind does not offer a free-form secret interrogation API. "
        "One case, one authorised syndicate question, one recipient."
    )
