"""Declared policy types must not depend on institution identity or cosine noise."""
import pytest

from app.mpc.confidential_credit_export import SYSTEM_PROMPTS
from app.mpc.open_model_export import declared_policy_domain


def test_declared_domains_and_institution_rename():
    assert [declared_policy_domain(text) for text in SYSTEM_PROMPTS.values()] == [0, 1, 2]
    text = SYSTEM_PROMPTS["harbor"].replace("HARBOR COMMERCIAL BANK", "UNRELATED OWNER")
    assert declared_policy_domain(text) == 0
    text = text.replace("Operating Cash & Restricted Reserves.",
                        "Scheduled Term Outflows & Balloon Maturities.")
    assert declared_policy_domain(text) == 1


@pytest.mark.parametrize("text", ["No declared field", "Domain: Unknown.",
    "Domain: Operating Cash & Restricted Reserves.\nDomain: Scheduled Term Outflows & Balloon Maturities."])
def test_ambiguous_or_unknown_domains_are_not_guessed(text):
    with pytest.raises(ValueError):
        declared_policy_domain(text)
