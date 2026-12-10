"""Recheck a circuit change using immutable synthetic encoder inputs/weights.

This does not rerun, retrain, or substitute the frozen Gemma encoder. Parent
receipt and every reused input are verified before copying to the new trial.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import time

import numpy as np

from app.mpc.confidential_credit_export import (
    F, TARGET_DIM, PROMPT_DIM, REF_DIM, JOINT_DIM, HIDDEN_DIM, OUT_DIM,
    CLASSES, LOGIC_CODES, sha, compute_joint_features_q24, _fixed_mlp_forward,
    factual_logic_q24,
)


def prepare(root: Path, output: Path, manifest: dict) -> dict:
    started = time.monotonic()
    source = root / manifest["reuse_confidential_source"]
    parent_bytes = (source / "receipt.json").read_bytes()
    if sha(parent_bytes) != manifest["parent_receipt_sha256"]:
        raise RuntimeError("Parent confidential receipt changed")
    parent = json.loads(parent_bytes)
    old = parent["export"]
    if (old.get("synthetic_data_only") is not True or parent["verdict"] != "smoke_only"
            or old["checkpoint_revision"] != manifest["checkpoint_revision"]
            or old["dp_channel"]["each_other_class_weight"] != 0):
        raise RuntimeError("Recheck requires exact, synthetic pinned-checkpoint parent")
    bundle = output / "bundle"
    bundle.mkdir()
    files = {**old["inputs"], "public-weights.txt": old["public_weights_sha256"],
             "synthetic-corpus.json": old["synthetic_corpus_sha256"]}
    for relative, expected in files.items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise RuntimeError("Invalid parent artifact path")
        raw = (source / "bundle" / relative).read_bytes()
        if sha(raw) != expected:
            raise RuntimeError(f"Parent artifact changed: {relative}")
        destination = bundle / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    count = old["case_count"]
    prompts, refs = [], []
    for party in range(3):
        values = np.array([int(v) for v in (bundle / f"party-{party}/Player-Data/Input-P{party}-0").read_text().split()], dtype=np.int64)
        expected = count * (PROMPT_DIM + REF_DIM + (TARGET_DIM if party == 0 else 0))
        if len(values) != expected:
            raise RuntimeError("Parent input layout changed")
        offset = 0
        if party == 0:
            target = values[:count * TARGET_DIM].reshape(count, TARGET_DIM)
            offset = count * TARGET_DIM
        prompts.append(values[offset:offset + count * PROMPT_DIM].reshape(count, PROMPT_DIM))
        refs.append(values[offset + count * PROMPT_DIM:].reshape(count, REF_DIM))
    weights = np.array([int(v) for v in (bundle / "public-weights.txt").read_text().split()], dtype=np.int64)
    counts = [HIDDEN_DIM * JOINT_DIM, HIDDEN_DIM, OUT_DIM * HIDDEN_DIM, OUT_DIM]
    if len(weights) != sum(counts):
        raise RuntimeError("Parent learned weight layout changed")
    w1, b1, w2, b2 = np.split(weights, np.cumsum(counts)[:-1])
    w1, w2 = w1.reshape(HIDDEN_DIM, JOINT_DIM), w2.reshape(OUT_DIM, HIDDEN_DIM)
    fixture = None
    if manifest.get("boundary_fixture"):
        raw = (root / manifest["boundary_fixture"]).read_bytes()
        if sha(raw) != manifest["boundary_fixture_sha256"]:
            raise RuntimeError("Sealed synthetic boundary fixture changed")
        fixture = json.loads(raw)
        if fixture.get("public_synthetic") is not True or len(fixture["cases"]) != 3:
            raise RuntimeError("Expected the declared three boundary regressions")
        count = 3
        target = np.array([r["target_q24"] for r in fixture["cases"]], dtype=np.int64)
        prompts = [np.array([r["prompts_q24"][p] for r in fixture["cases"]], dtype=np.int64) for p in range(3)]
        refs = [np.array([r["refs_q24"][p] for r in fixture["cases"]], dtype=np.int64) for p in range(3)]
        if target.shape != (3, TARGET_DIM) or any(p.shape != (3, PROMPT_DIM) for p in prompts) or any(r.shape != (3, REF_DIM) for r in refs):
            raise RuntimeError("Boundary fixture input dimensions changed")
    joint = compute_joint_features_q24(target, prompts, refs)
    scores = _fixed_mlp_forward(joint, w1, b1, w2, b2)
    winners = scores[:, :4].argmax(1)
    logic = factual_logic_q24(joint, winners)
    zero_ref, zero_prompt = np.zeros_like(refs[0]), np.zeros_like(prompts[0])
    neutral = np.zeros_like(prompts[0]); neutral[:, 1] = F
    ablated = {
        "solo_p0_only": compute_joint_features_q24(target, [prompts[0], zero_prompt, zero_prompt], [refs[0], zero_ref, zero_ref]),
        "no_system_prompts": compute_joint_features_q24(target, [zero_prompt, neutral, zero_prompt], refs),
        "no_target_alignment": compute_joint_features_q24(np.zeros_like(target), prompts, refs),
    }
    ablation_outputs = {}
    for name, vector in ablated.items():
        cls = _fixed_mlp_forward(vector, w1, b1, w2, b2)[:, :4].argmax(1)
        ablation_outputs[name] = (cls, factual_logic_q24(vector, cls))
    result = copy.deepcopy(old)
    if fixture is not None:
        result.update(case_count=count, validation_scope="handcrafted native Q24 boundary regressions; no Gemma forward or generalization claim",
                      cases=[{"case_id":r["case_id"], "group":"native_regression",
                              "authored_class":r["expected_class"], "authored_logic_bits":r["expected_logic_bits"],
                              "synthetic_fixed_class":None,"synthetic_fixed_logic_bits":None,"ablations":{}}
                             for r in fixture["cases"]])
        result["inputs"] = {}
        for party in range(3):
            values = [*(target.flat if party == 0 else []), *prompts[party].flat, *refs[party].flat]
            path = bundle / f"party-{party}/Player-Data/Input-P{party}-0"
            path.write_text("\n".join(str(int(v)) for v in values) + "\n")
            result["inputs"][path.relative_to(bundle).as_posix()] = sha(path.read_bytes())
        result["input_separation_enforced"]["party_scalar_counts"] = {"0":135,"1":108,"2":108}
    for i, row in enumerate(result["cases"]):
        row["parent_fixed_class"] = row["synthetic_fixed_class"]
        row["parent_fixed_logic_bits"] = row["synthetic_fixed_logic_bits"]
        row["synthetic_fixed_class"] = CLASSES[int(winners[i])]
        row["synthetic_fixed_logic_bits"] = logic[i].tolist()
        row["synthetic_fixed_logic_codes"] = [code for code, bit in zip(LOGIC_CODES, logic[i], strict=True) if bit]
        row["class_match"] = row["synthetic_fixed_class"] == row["authored_class"]
        row["logic_exact_match"] = row["synthetic_fixed_logic_bits"] == row["authored_logic_bits"]
        row["expected_dp_correct_probability"] = float(row["class_match"])
        # No new float forward was executed in this reuse trial.
        for name in ("synthetic_float_class", "synthetic_float_logic_bits", "fixed_float_class_agreement", "fixed_float_logic_agreement"):
            row.pop(name, None)
        for name, (cls, bits) in ablation_outputs.items():
            row["ablations"][name + "_class"] = CLASSES[int(cls[i])]
            row["ablations"][name + "_class_match"] = CLASSES[int(cls[i])] == row["authored_class"]
            row["ablations"][name + "_logic_match"] = bits[i].tolist() == row["authored_logic_bits"]
    summary = {}
    for name, rows in ((("all_36" if count == 36 else "all_cases"), result["cases"]), ("holdout_32", [r for r in result["cases"] if r["group"] == "holdout"]), ("authored_4", [r for r in result["cases"] if r["group"] == "authored"])):
        if not rows:
            continue
        summary[name] = {"count": len(rows),
                         "full_mpc_decision_accuracy": sum(r["class_match"] for r in rows) / len(rows),
                         "full_mpc_logic_exact_accuracy": sum(r["logic_exact_match"] for r in rows) / len(rows)}
        for method in ablation_outputs:
            for metric in ("class", "logic"):
                key = method + ("_decision_accuracy" if metric == "class" else "_logic_exact_accuracy")
                summary[name][key] = sum(r["ablations"][method + "_" + metric + "_match"] for r in rows) / len(rows)
    result.update(evaluation_summary=summary, training_executed=False,
                  encoder_executed_this_trial=False, learned_weights_reused_unchanged=True,
                  parent_receipt_sha256=manifest["parent_receipt_sha256"],
                  feature_extract_seconds=0, mlp_training_seconds=0, model_load_and_setup_seconds=0,
                  elapsed_export_seconds=time.monotonic() - started)
    result["trained_module"]["logic_output_source"] = "secret factual features and selected class; auxiliary learned logic logits not released"
    (bundle / "export-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    shutil.copy2(source / "receipt.json", output / "parent-receipt.json")
    return result
