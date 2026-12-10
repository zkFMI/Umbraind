from app.cases import CASES
from app.evidence_eval import evaluate_evidence
from app.extract import heuristic_extract
from app.gemma.compress import compress_hidden
from app.gemma.full_mpc_cost import architecture_costs
from app.gemma.train import load_joint_gemma
from app.usefulness import usefulness_report


def test_horizon_source_spans_stay_with_the_file():
    case = CASES["horizon-balloon"]
    cedar = heuristic_extract(case.file_for("cedar"))
    assert cedar.verification.ok is True
    assert cedar.verification.kept_in_vault is True
    assert any(span.field == "inflow_condition" for span in cedar.source_spans)
    assert "inspection" in " ".join(cedar.uncertainties)


def test_evidence_is_scored_by_joint_ablation():
    case = CASES["horizon-balloon"]
    report = evaluate_evidence(load_joint_gemma(), case.fallback_facts(), case.query, expected="need_info")
    assert report["joint_from_evidence"] == "need_info"
    assert report["joint_succeeds"] is True
    assert report["combination_changes_joint"] is True
    assert set(report["signal_banks"]) >= {"northbridge", "cedar"}


def test_usefulness_separates_from_cost():
    report = usefulness_report(
        expected="need_info",
        applicant_solo="continue",
        numeric="continue",
        pool="need_info",
        joint="need_info",
    )
    assert report["joint_matches_pool"] is True
    assert report["joint_beats_applicant_solo"] is True
    assert report["joint_beats_numeric"] is True


def test_fusion_compresses_to_two_latents():
    hidden = load_joint_gemma().embed[:8]
    latent = compress_hidden(hidden, None)
    assert latent.shape == (2, hidden.shape[1])


def test_full_document_mpc_is_cost_verified_not_executed():
    costs = architecture_costs()
    full = costs["full_document_gemma_under_mpc"]
    joint = costs["local_embed_then_joint_gemma"]
    assert full["executed"] is False
    assert full["estimated_online_ms"] > joint["estimated_online_ms"]
    assert "multi-hour" in full["note"]
