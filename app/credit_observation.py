"""Read a public synthetic native observation; never pretend to execute it live."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from app.mpc.confidential_credit_export import LOGIC_CODES
from app.mpc.official_spdz_export import _canonical_json
from app.config import CLASS_LABELS, REASON_CODES

OBSERVATION = Path(__file__).parent / "data/confidential-credit-observation.json"
OBSERVATION_SHA256 = "eb97707e6b1a8cfcb6bf8e270b23b35c3031e7f0c6834f6568e6fffca78858a1"


@lru_cache(maxsize=1)
def load_observation() -> dict:
    data = OBSERVATION.read_bytes()
    if hashlib.sha256(data).hexdigest() != OBSERVATION_SHA256:
        raise RuntimeError("Recorded native observation changed; do not substitute an oracle result")
    result = json.loads(data)
    if result["mode"] != "recorded_native" or result["synthetic_only"] is not True:
        raise RuntimeError("Only the declared synthetic native observation is supported")
    return result


def confidential_credit_view(case, live_alignment: dict) -> dict:
    record = load_observation()
    row = record["cases"][case.id]
    identity = _canonical_json({"query": case.query.model_dump(),
                               "files": [(f.institution_id, f.body) for f in case.files]})
    if hashlib.sha256(identity.encode()).hexdigest() != row["case_document_sha256"]:
        raise RuntimeError("Recorded result does not match this case's documents and query")
    summary, benchmark = record["evaluation_summary"]["all_36"], record["benchmark"]
    n = summary["count"]

    def percentage(value):
        return f"{100 * value:.1f}% ({round(n * value)}/{n})"

    ablations = {}
    for name, label in (("solo_p0_only", "Solo P0 only"),
                        ("no_system_prompts", "No system prompts"),
                        ("no_target_alignment", "No target alignment")):
        ablations[name] = {
            "label": label, "decision": row["ablations"][name + "_class"],
            "matches_expected": row["ablations"][name + "_class_match"],
            "execution_mode": "recorded_plaintext_fixed_reference_ablation",
            "unseen_36_decision_acc": percentage(summary[name + "_decision_accuracy"]),
            "unseen_36_logic_acc": percentage(summary[name + "_logic_exact_accuracy"]),
        }
    ablations["full_confidential_credit_mpc"] = {
        "label": "Recorded native MP-SPDZ", "decision": row["released_class"],
        "matches_expected": row["released_class_match"],
        "unseen_36_decision_acc": percentage(summary["full_mpc_decision_accuracy"]),
        "unseen_36_logic_acc": percentage(summary["full_mpc_logic_exact_accuracy"]),
    }
    streams = {
        "credit_target_T": {"input_by": ["harbor"], "dim": 9, "foreign_parties_see_T": False},
        "reference_data_R": {"input_by": ["harbor", "northbridge", "cedar"], "dim_per_party": 28},
        "system_prompts_S": {"input_by": ["harbor", "northbridge", "cedar"], "dim_per_party": 8},
        "exclusive_reveal": {"revealed_to": ["harbor"], "other_parties_receive_output": False},
    }
    return {
        "architecture": "secret-target-p0/secret-sysprompt-all3/secret-ref-all3/p0-only-reveal",
        "execution_mode": "recorded_native", "executed_this_request": False,
        "experiment_id": record["experiment_id"], "receipt_sha256": record["receipt_sha256"],
        "cohort_note": record["cohort_note"], "streams": streams,
        "decision": row["released_class"], "label": CLASS_LABELS[row["released_class"]],
        "logic_flags": [{"code": code, "active": int(bit), "description": REASON_CODES[code]}
                        for code, bit in zip(LOGIC_CODES, row["released_logic_bits"], strict=True)],
        "ablations": ablations,
        "live_mpc_execution": {"execution_mode": "local_alignment_simulation_only",
                               "used_for_native_verdict": False,
                               "online_ms": live_alignment["online_ms"], "stats": live_alignment["stats"]},
        "spdz_benchmark": {
            "execution_mode": "recorded_native", "protocol": "MP-SPDZ sy-rep-ring-party.x -R128",
            "compile_seconds": benchmark["compile_seconds"],
            "native_online_seconds_36_cases": benchmark["native_seconds_36_cases"],
            "per_case_ms": benchmark["native_seconds_36_cases"] * 1000 / n,
            "global_data_sent_mb": benchmark["global_data_sent_mb"],
            "party_1_and_2_output_lines": benchmark["foreign_party_output_lines"],
        },
    }
