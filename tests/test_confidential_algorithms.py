import numpy as np
import pytest
from copy import deepcopy

from app.cases import get_case
from app.features import AMOUNT_UNIT, pack_features
from app.mpc.confidential_credit_export import (
    F, HORIZONS, reference_scalars, compute_joint_features_q24, factual_logic_q24, export,
)
from app.mpc.official_spdz_export import _facts_payload
from app.mpc.engine import Engine, Q, SCALE, encode_array
from app.mpc.randomness import SecureRandom
from app.pipeline import _BlasEngine, _fast_field_mul, _live_confidential_credit_mpc
from app.schemas import BankFacts, Inflow, Outflow


def aligned_features(cash, facility, conditional=0):
    target = np.zeros((1, 9), dtype=np.int64)
    target[0, 0] = round(facility / AMOUNT_UNIT * F)
    target[0, 3] = F  # 3-month horizon
    prompts = [np.zeros((1, 8), dtype=np.int64) for _ in range(3)]
    refs = [np.zeros((1, 28), dtype=np.int64) for _ in range(3)]
    for p in range(3):
        prompts[p][0, p] = F
        prompts[p][0, 3] = round(F / 3)
    refs[0][0, 0] = round(cash / AMOUNT_UNIT * F)
    refs[2][0, 12] = round(conditional / AMOUNT_UNIT * F)
    return compute_joint_features_q24(target, prompts, refs)


def test_small_cash_gap_is_not_rounded_into_the_old_4000_yen_deadband():
    short = aligned_features(1_000_000, 1_001_000)
    surplus = aligned_features(1_001_000, 1_000_000)
    equal = aligned_features(1_000_000, 1_000_000)
    assert short[0, 13:15].tolist() == [F, F]
    assert surplus[0, 13:15].tolist() == [0, 0]
    assert equal[0, 13:15].tolist() == [0, 0]


def test_small_real_conditional_inflow_is_present():
    joint = aligned_features(1_000_000, 1_001_000, conditional=2_000)
    assert factual_logic_q24(joint, np.array([1])).tolist() == [[0, 1, 0, 1, 0]]


def test_no_conditional_inflow_cannot_be_explained_by_training_correlation():
    joint = aligned_features(2_000_000, 1_000_000)
    joint[0, 12] = F  # a collateral overlap, no inbound payment
    assert factual_logic_q24(joint, np.array([2])).tolist() == [[0, 0, 1, 0, 0]]


def test_encoder_horizon_and_condition_match_schema():
    facts = BankFacts(institution_id="harbor", scheduled_outflows=[
        Outflow(amount=7, month_offset=None), Outflow(amount=11, month_offset=-1),
        Outflow(amount=13, month_offset=7),
    ], expected_inflows=[
        Inflow(amount=17, month_offset=None, condition="none"),
        Inflow(amount=19, month_offset=1, condition="inspection"),
        Inflow(amount=23, month_offset=7, condition="none"),
    ])
    scalar = reference_scalars(_facts_payload(facts)) * AMOUNT_UNIT
    np.testing.assert_allclose(scalar[2:6], [7] * 4)
    np.testing.assert_allclose(scalar[6:10], [0] * 4)
    np.testing.assert_allclose(scalar[10:14], [36] * 4)


def test_unrepresentable_collateral_is_not_silently_discarded():
    facts = BankFacts(institution_id="harbor", instruments=["NOT-IN-DECLARED-VOCABULARY"])
    with pytest.raises(ValueError, match="vocabulary"):
        reference_scalars(_facts_payload(facts))


def test_repeat_mention_in_one_bank_is_not_cross_institution_overlap():
    case = get_case("clear-water")
    facts = deepcopy(case.fallback_facts())
    for b in facts:
        b.instruments = []
    facts[0].instruments = ["AR-9921", "AR-9921"]
    assert not pack_features(facts, case.query).instrument_overlap
    facts[1].instruments = ["AR-9921"]
    assert pack_features(facts, case.query).instrument_overlap


def test_exact_logic_cannot_be_mislabeled_as_output_dp(tmp_path):
    with pytest.raises(ValueError, match="exact reason flags"):
        export(tmp_path / "must-not-start", "unused", [], "3")
    assert not (tmp_path / "must-not-start").exists()


def test_fast_engine_preserves_os_entropy_without_explicit_test_seed():
    assert isinstance(_BlasEngine().rng, SecureRandom)


def test_fast_field_product_matches_exact_modular_integer_arithmetic():
    rng = np.random.default_rng(20261016)
    a = np.concatenate(([0, 1, Q - 1], rng.integers(0, Q, 1000, dtype=np.int64)))
    b = np.concatenate(([Q - 1, Q - 1, Q - 1], rng.integers(0, Q, 1000, dtype=np.int64)))
    exact = np.array([int(x) * int(y) % Q for x, y in zip(a, b)], dtype=np.int64)
    np.testing.assert_array_equal(_fast_field_mul(a, b), exact)


def test_unsafe_blas_integer_range_uses_exact_same_matrix_product():
    rng = np.random.default_rng(20261016)
    shares = rng.integers(0, Q, (3, 2, 640), dtype=np.int64)
    weights = rng.normal(0, 1_000_000, (4, 640))
    wq = np.rint(weights * SCALE).astype(np.int64)
    exact = np.asarray((shares.astype(object) @ wq.T.astype(object)) % Q, dtype=np.int64)
    base, fast = Engine(seed=3), _BlasEngine(seed=3)
    np.testing.assert_array_equal(base.reconstruct(base.truncate(exact)),
                                  fast.reconstruct(fast.affine_public(shares, weights)))


def test_live_reference_classifies_unspecified_month_as_conditional_inflow():
    case = get_case("clear-water")
    facts = deepcopy(case.fallback_facts())
    facts[0].expected_inflows = []
    baseline = _live_confidential_credit_mpc(facts, case.query)["reconstructed_p0_gates_m_jpy"]
    facts[0].expected_inflows = [Inflow(amount=4_000_000, month_offset=None, condition="none")]
    result = _live_confidential_credit_mpc(facts, case.query)
    # This is the legacy 1-process fixed-point demo, not native MP-SPDZ.
    summary = result["reconstructed_p0_gates_m_jpy"]
    assert abs(summary[3] - baseline[3]) < 0.01
    assert summary[4] - baseline[4] > 0.09
