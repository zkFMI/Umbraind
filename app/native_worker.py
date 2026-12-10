"""Private loopback-only worker on the existing host with Gemma and MP-SPDZ."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import uuid
import time
import os

from fastapi import FastAPI, HTTPException
from app.cases import get_case
from app.schemas import ReviewRequest
from app.mpc.spdz_trial import execute, digest, STAGE

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Umbraind native worker")
lock = threading.Lock()
IMAGE = "sha256:9f6282843e7633e5cee0c5949deca713712a319d17a900af4d0d8aefeb976287"
REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"


@app.get("/health")
def health():
    return {"mode": "live_frozen270m_native_mpc_integer_yen", "busy": lock.locked(), "checkpoint_revision": REVISION,
            "runtime_backend": os.environ.get("UMBRA_MPC_BACKEND", "docker"),
            "cloud_revision": os.environ.get("K_REVISION")}


@app.post("/review")
def review(request: ReviewRequest):
    from app.policy import authorize_review, PolicyError
    try:
        authorize_review(request)
        case = get_case(request.case_id)
    except (KeyError, PolicyError) as exc:
        raise HTTPException(403, "Unapproved case or recipient") from exc
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A native review is still running; retry when it finishes")
    started = time.monotonic()
    try:
        run_id = "umbraind-live-"+uuid.uuid4().hex
        contract = ROOT/"mp-spdz-live-credit-contract.json"
        source_names = ["app/native_worker.py", "app/mpc/spdz_trial.py", "app/mpc/confidential_live.py",
                        "app/mpc/gemma_confidential_credit_yen.mpc", "app/mpc/confidential_credit_export.py",
                        "app/mpc/official_spdz_export.py", "app/mpc/learned_fusion_export.py",
                        "app/mpc/split_head_export.py", "app/mpc/gemma_numerics.py",
                        "app/cases.py", "app/schemas.py", "app/features.py", "app/oracle.py", "app/policy.py",
                        "app/data/confidential-credit-live/source.json", "app/data/confidential-credit-live/train.json",
                        "app/data/confidential-credit-live/public-weights.txt"]
        backend = os.environ.get("UMBRA_MPC_BACKEND", "docker")
        if backend == "native-processes":
            source_names += ["app/mpc/native_process_runtime.py", "app/cloud_evidence.py", "app/cloud_entrypoint.py"]
        manifest = {
            "experiment_id": run_id, "contract_file": contract.name,
            "contract_id": json.loads(contract.read_text())["contract_id"], "contract_sha256": digest(contract),
            "closed_plan": [STAGE], "rough_command": "internal:gemma-confidential-credit",
            "architecture": "secret-target-ref-sysprompt-p0-reveal", "live_credit_case": case.id,
            "runtime_backend": backend,
            "case_ids": [case.id], "checkpoint_revision": REVISION, "image_id": IMAGE,
            "python": str(Path(__import__('sys').executable)),
            "source_sha256": {name: digest(ROOT/name) for name in source_names},
            "bottleneck": "Recorded Web responses and sub-yen-loss in Q24 monetary inputs",
            "causal_hypothesis": "Real current Gemma encodings plus exact secret integer flags preserve one-yen differences",
            "single_change": "Live integer-yen serving candidate; original Gemma and learned fusion weights fixed",
            "baseline": "Previous Web used a legacy simulation plus a recorded native observation",
            "population": [case.id], "point_prediction": 1.0,
            "predicted_wall_seconds": 8,
            "promotion": "smoke_only, no generalization or deployment adoption inference",
            "rejection": "No metric adoption gate; no silent fallback on execution failure",
        }
        requests = ROOT/"requests"
        requests.mkdir(exist_ok=True)
        path = requests/(run_id+".json")
        path.write_text(json.dumps(manifest, indent=2))
        receipt = execute(ROOT, path)
        if receipt["verdict"] != "smoke_only":
            print(json.dumps({"event": "native_review_failed", "run_id": run_id,
                              "cloud_revision": os.environ.get("K_REVISION"),
                              "error": receipt.get("error"), "stage": receipt.get("earliest_unresolved_gate")}), flush=True)
            from app.cloud_evidence import persist
            persist(ROOT, run_id)
            raise HTTPException(503, f"Native run {run_id} could not complete; evidence retained")
        exported = receipt["export"]
        observation = receipt["confidential_credit_observations"][0]
        benchmarks = receipt["native_benchmarks"]
        result = {
            "run_id": run_id, "mode": "live_frozen270m_native_mpc_integer_yen",
            "runtime_backend": backend, "cloud_revision": os.environ.get("K_REVISION"),
            "executed_this_request": True, "case_id": case.id,
            "decision": observation["released_class"], "logic_bits": observation["released_logic_bits"],
            "logic_codes": observation["released_logic_codes"],
            "checkpoint_revision": REVISION, "checkpoint_weight_sha256": exported["checkpoint_weight_sha256"],
            "weights_modified": exported["weights_modified"],
            "gemma_forward_calls": exported["gemma_forward_calls_this_request"],
            "input_fingerprint": exported["input_fingerprint"],
            "currency": "integer JPY; exact sums and comparisons in sint; neural continuous features use Q24",
            "gemma_seconds": exported["gemma_and_export_seconds"],
            "native_seconds": max(v["time_seconds_including_preprocessing"] for v in benchmarks.values()),
            "global_data_sent_mb": benchmarks["0"]["global_data_sent_MB"],
            "phase_seconds": receipt["phase_seconds"], "wall_seconds": time.monotonic()-started,
            "party_exit_codes": receipt["party_exit_codes"], "foreign_output_count": 0,
            "reference_encoders": exported["reference_encoders"],
            "contract_id": receipt["contract_id"], "contract_sha256": receipt["contract_sha256"],
            "manifest_sha256": receipt["manifest_sha256"], "receipt_sha256": digest(ROOT/"runs"/run_id/"receipt.json"),
        }
        (ROOT/"runs"/run_id/"web-result.json").write_text(json.dumps(result, indent=2))
        from app.cloud_evidence import persist
        result["evidence_uri"] = persist(ROOT, run_id)
        print(json.dumps({"event": "native_review_completed", "run_id": run_id, "case_id": case.id,
                          "cloud_revision": result["cloud_revision"], "checkpoint_revision": REVISION,
                          "gemma_forward_calls": result["gemma_forward_calls"], "decision": result["decision"],
                          "logic_bits": result["logic_bits"], "receipt_sha256": result["receipt_sha256"],
                          "evidence_uri": result["evidence_uri"]}), flush=True)
        return result
    finally:
        lock.release()
