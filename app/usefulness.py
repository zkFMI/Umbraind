from __future__ import annotations


def usefulness_report(
    *,
    expected: str,
    applicant_solo: str,
    numeric: str,
    pool: str,
    joint: str,
) -> dict:
    """Joint usefulness, separate from MPC fidelity and protocol cost.

    Synthetic cases only. This does not claim real-world credit accuracy.
    """
    requires = expected in {"need_info", "inconsistency"} or pool != applicant_solo
    return {
        "requires_cross_institution": requires,
        "applicant_solo": applicant_solo,
        "numeric_mpc": numeric,
        "plaintext_pool": pool,
        "confidential_joint": joint,
        "joint_matches_pool": joint == pool,
        "joint_beats_applicant_solo": joint == pool and applicant_solo != pool,
        "joint_beats_numeric": joint == pool and numeric != pool,
        "useful": joint == pool and (applicant_solo != pool or numeric != pool),
        "disclaimer": "Synthetic cases only. Not a claim of real-world credit accuracy.",
    }
