"""Synthetic owner-local Gemma front ends for the sealed head-fusion candidate.

The audit artifact contains synthetic reference values. It is not a recipient
response and must never be used as a private-data production export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from app.cases import get_case
from app.extract import heuristic_extract
from app.mpc.official_spdz_export import (
    MODEL_ID, OWNER_BANKS, DECISIONS, PUBLIC_PREFIX, PUBLIC_SUFFIX,
    PUBLIC_DECISION_RULES, _candidate_token_ids, _canonical_json,
    _checkpoint_manifest, _facts_payload, _query_payload, _validate_config,
)


def owner_prompt(facts: dict | str, query: dict, verbalizer: str = "letters") -> str:
    prefix, rules, suffix = PUBLIC_PREFIX, PUBLIC_DECISION_RULES, PUBLIC_SUFFIX
    if verbalizer == "semantic":
        for letter, word in zip("ABCD", ("Yes", "Maybe", "Conflict", "No"), strict=True):
            prefix = prefix.replace(letter + "=", word + "=")
            rules = rules.replace("answer " + letter, "answer " + word)
        suffix = "\n\nRespond with exactly one word: Yes, Maybe, Conflict, or No.\nOne-word response:\n"
    elif verbalizer != "letters":
        raise ValueError("Unknown declared verbalizer")
    return (prefix + rules
            + "Only this institution's records are available locally.\n"
            + "Institution facts: " + _canonical_json(facts)
            + "\nApplicant query: " + _canonical_json(query) + suffix)


def export(output: Path, revision: str, case_ids: list[str], epsilon: str, calibration: str = "none", verbalizer: str = "letters") -> dict:
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from tools.split_privacy_metrics import analyze

    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = Path(snapshot_download(MODEL_ID, revision=revision, local_files_only=True))
    if snapshot.name != revision:
        raise RuntimeError("Pinned original checkpoint unavailable; no fallback")
    checkpoint_files, checkpoint_weights = _checkpoint_manifest(snapshot)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval()
    _validate_config(model)
    words = ("A", "B", "C", "D") if verbalizer == "letters" else ("Yes", "Maybe", "Conflict", "No")
    if verbalizer == "letters":
        candidates = _candidate_token_ids(tokenizer)
    else:
        encoded_words = [tokenizer.encode(word, add_special_tokens=False) for word in words]
        if any(len(ids) != 1 for ids in encoded_words):
            raise RuntimeError("Semantic verbalizers must each be one original tokenizer token")
        candidates = [ids[0] for ids in encoded_words]
        if any(tokenizer.decode([i]) != word for i, word in zip(candidates, words, strict=True)):
            raise RuntimeError("Semantic token identity mismatch")
    weights = model.lm_head.weight.detach()[candidates].cpu().numpy()
    head = np.rint(weights.astype(np.float64) * 2**24).astype(np.int64)
    (output / "public-weights.txt").write_text("\n".join(map(str, head.flat)) + "\n")
    inputs = [[] for _ in OWNER_BANKS]
    observations = []
    channel = analyze(epsilon)
    if calibration not in ("none", "contextual"):
        raise ValueError("Unknown declared score calibration")
    public_offsets = []
    load_seconds = time.monotonic() - started
    for case_id in case_ids:
        case = get_case(case_id)
        query = _query_payload(case.query)
        fronts = []
        quantized = []
        for party, bank in enumerate(OWNER_BANKS):
            # This callable receives exactly one owner's extracted facts and
            # the public query. No other bank's prompt/hidden is an argument.
            facts = _facts_payload(heuristic_extract(case.file_for(bank)))
            body = owner_prompt(facts, query, verbalizer)
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            front_started = time.monotonic()
            with torch.inference_mode():
                # Official core includes all18 original layers and final norm.
                hidden = model.model(**encoded, use_cache=False).last_hidden_state[0, -1]
                local_logits = model.lm_head(hidden)[candidates]
            front_seconds = time.monotonic() - front_started
            values = hidden.cpu().numpy()
            if values.shape != (640,) or not np.isfinite(values).all():
                raise RuntimeError("Invalid official owner-local hidden")
            fixed = np.rint(values.astype(np.float64) * 2**24).astype(np.int64)
            inputs[party].extend(map(int, fixed))
            quantized.append(fixed)
            fronts.append({"owner": bank, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                           "tokens": int(encoded.input_ids.shape[1]), "seconds": front_seconds,
                           "synthetic_local_logits_abcd": local_logits.tolist()})
        # Python integers avoid int64 overflow in the exact fixed-point oracle.
        fused = [sum(int(quantized[p][k]) * int(head[j, k])
                     for p in range(3) for k in range(640)) for j in range(4)]
        fixed_winner = max(range(4), key=fused.__getitem__)
        float_logits = [sum(f["synthetic_local_logits_abcd"][j] for f in fronts) for j in range(4)]
        uncalibrated = DECISIONS[fixed_winner][1]
        calibration_details = None
        if calibration == "contextual":
            # Zhao et al. ICML2021: average probabilities of3 public content-
            # free inputs. log(p / p_null) = logit - log(p_null) + constant.
            # Nothing here receives another bank's private facts or labels.
            probabilities = []
            for dummy in ("N/A", "[MASK]", ""):
                body = owner_prompt(dummy, query, verbalizer)
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
                )
                encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
                with torch.inference_mode():
                    null_hidden = model.model(**encoded, use_cache=False).last_hidden_state[0, -1]
                    null_logits = model.lm_head(null_hidden)[candidates].double()
                    probabilities.append(torch.softmax(null_logits, dim=0))
            log_prior = torch.stack(probabilities).mean(dim=0).log().tolist()
            offsets = [round(3 * x * 2**48) for x in log_prior]
            public_offsets.extend(offsets)
            fused = [value - offsets[j] for j, value in enumerate(fused)]
            float_logits = [value - 3 * log_prior[j] for j, value in enumerate(float_logits)]
            fixed_winner = max(range(4), key=fused.__getitem__)
            calibration_details = {"method": "content-free probability prior correction",
                                   "public_inputs": ["N/A", "[MASK]", ""],
                                   "public_query_only": True, "labels_used_for_calibration": False,
                                   "log_prior_abcd": log_prior, "public_offsets_q48": offsets}
        float_winner = max(range(4), key=float_logits.__getitem__)
        expected_index = [name for _, name in DECISIONS].index(case.expected)
        correct_probability = (channel["original_class_retention"] if fixed_winner == expected_index
                               else channel["each_other_class_probability"])
        observations.append({"case_id": case_id, "authored_class": case.expected,
                             "synthetic_float_fused_class": DECISIONS[float_winner][1],
                             "synthetic_fixed_fused_class": DECISIONS[fixed_winner][1],
                             "uncalibrated_class": uncalibrated,
                             "calibration": calibration_details,
                             "fixed_float_agreement": fixed_winner == float_winner,
                             "expected_dp_correct_probability": correct_probability,
                             "fronts": fronts})
    if public_offsets:
        with (output / "public-weights.txt").open("a") as stream:
            stream.write("\n".join(map(str, public_offsets)) + "\n")
    hashes = {}
    for party, values in enumerate(inputs):
        data = output / f"party-{party}" / "Player-Data"
        data.mkdir(parents=True)
        path = data / f"Input-P{party}-0"
        path.write_text("\n".join(map(str, values)) + "\n")
        hashes[path.relative_to(output).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {"architecture": "owner-local18-and-finalnorm/secret-sum/original-public-head/argmax/secret-RR",
              "synthetic_data_only": True, "checkpoint_revision": revision,
              "checkpoint_weight_files": checkpoint_weights,
              "model_card_sha256": checkpoint_files["README.md"]["sha256"],
              "weights_modified": False, "training_executed": False,
              "score_calibration": calibration,
              "verbalizer": verbalizer,
              "original_head_rows": [{"class": decision[1], "word": word, "token_id": token}
                                     for decision, word, token in zip(DECISIONS, words, candidates, strict=True)],
              "calibration_source": "https://proceedings.mlr.press/v139/zhao21c.html" if calibration != "none" else None,
              "cases": observations, "case_count": len(case_ids), "hidden_width": 640,
              "fraction_bits": 24, "inputs": hashes,
              "public_weights_sha256": hashlib.sha256((output / "public-weights.txt").read_bytes()).hexdigest(),
              "dp_channel": channel, "epsilon_is_research_example_not_adoption": True,
              "fronts_sequential_same_process": True, "independent_operators_verified": False,
              "model_load_and_setup_seconds": load_seconds,
              "elapsed_export_seconds": time.monotonic() - started,
              "framework": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "device": "cpu", "dtype": "float32", "attention": "eager"},
              "recipient_response_excludes_this_synthetic_audit": True}
    (output / "export-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--case", action="append", required=True)
    p.add_argument("--epsilon", required=True)
    p.add_argument("--calibration", choices=("none", "contextual"), default="none")
    p.add_argument("--verbalizer", choices=("letters", "semantic"), default="letters")
    a = p.parse_args()
    r = export(a.output, a.revision, a.case, a.epsilon, a.calibration, a.verbalizer)
    print(json.dumps({"cases": r["case_count"], "seconds": r["elapsed_export_seconds"],
                      "synthetic_data_only": True}))
