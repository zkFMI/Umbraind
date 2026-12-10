"""Recorded-outcome diagnostic: official IT wrapper only, never MPC acceptance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from app.cases import get_case
from app.extract import heuristic_extract
from app.mpc.official_spdz_export import (
    DECISIONS, _candidate_token_ids, _digest, _prompt_segments,
    _resolve_snapshot, _tokenize_segments, _validate_config,
)


def probe(parent_path: Path, revision: str) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    parent = json.loads(parent_path.read_text())
    baseline = parent["export"]
    if parent["verdict"] != "rejected" or baseline["checkpoint_revision"] != revision:
        raise RuntimeError("Reference diagnostic requires the unchanged rejected original checkpoint")
    snapshot, actual_revision = _resolve_snapshot()
    if actual_revision != revision:
        raise RuntimeError("Cached checkpoint revision changed")
    for name, entry in baseline["checkpoint_weight_files"].items():
        if _digest(snapshot / name) != entry["sha256"]:
            raise RuntimeError(f"Checkpoint weight bytes changed: {name}")
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    candidates = _candidate_token_ids(tokenizer)
    case = get_case(baseline["case_id"])
    facts = [heuristic_extract(item) for item in case.files]
    segments = _prompt_segments({item.institution_id: item for item in facts}, case.query)
    _, raw = _tokenize_segments(tokenizer, segments)
    if raw["input_ids"] != baseline["input_ids"] or case.expected != baseline["expected_class"]:
        raise RuntimeError("Diagnostic body, raw input or authored label changed")

    body = "".join(segments)
    messages = [{"role": "user", "content": body}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # The pinned provider template applies Jinja `trim` to message content.
    # Keep the original message bytes; account only for that boundary whitespace.
    trimmed_body = body.strip()
    if rendered.count(trimmed_body) != 1 or not rendered.startswith(tokenizer.bos_token):
        raise RuntimeError("Official template must retain the body modulo its boundary trim and start with BOS")
    start = rendered.index(trimmed_body)
    prefix = rendered[len(tokenizer.bos_token):start]
    suffix = rendered[start + len(trimmed_body):]
    trimmed_segments = [segments[0].lstrip(), segments[1], segments[2].rstrip()]
    if "".join(trimmed_segments) != trimmed_body:
        raise RuntimeError("Provider trim must affect only outer public whitespace")
    _, chat = _tokenize_segments(tokenizer, [prefix + trimmed_segments[0], trimmed_segments[1], trimmed_segments[2] + suffix])
    official_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True,
    )["input_ids"]
    if chat["input_ids"] != list(official_ids):
        raise RuntimeError("Owner-split chat IDs differ from official apply_chat_template")

    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval()
    _validate_config(model)
    results = []
    for mode, layout in [("raw", raw), ("official_chat_template", chat)]:
        ids = torch.tensor([layout["input_ids"]], dtype=torch.long)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           use_cache=False, logits_to_keep=1).logits[0, -1, candidates]
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite official reference logits")
        values = logits.tolist()
        winner = int(logits.argmax())
        results.append({"mode": mode, "class": DECISIONS[winner][1], "letter": DECISIONS[winner][0],
                        "authored_match": DECISIONS[winner][1] == case.expected,
                        "logits_abcd": values, "input_ids": layout["input_ids"],
                        "party_lengths": [s["token_length"] for s in layout["segments"]],
                        "owner_boundaries_verified": True})
    if results[0]["class"] != baseline["reference_class"]:
        raise RuntimeError("Raw diagnostic did not reproduce the recorded official class")
    return {"diagnostic": "official_chat_format", "mpc_executed": False, "public_synthetic_only": True,
            "case_id": case.id, "checkpoint_revision": revision, "expected_class": case.expected,
            "parent_receipt_sha256": _digest(parent_path), "weights_modified": False,
            "prompt_body_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "provider_trimmed_body_sha256": hashlib.sha256(trimmed_body.encode()).hexdigest(),
            "provider_boundary_trim": {"leading_chars": len(body) - len(body.lstrip()),
                                       "trailing_chars": len(body) - len(body.rstrip())},
            "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            "public_wrapper_prefix": prefix, "public_wrapper_suffix": suffix,
            "public_wrapper_owners": {"prefix_and_bos": 0, "suffix": 2},
            "results": results, "framework": {"torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": "float32", "device": "cpu", "attention": "eager"},
            "elapsed_seconds": time.monotonic() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    result = probe(args.parent, args.revision)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"case": result["case_id"], "expected": result["expected_class"],
                      "results": [{k: row[k] for k in ("mode", "class", "authored_match", "party_lengths")}
                                  for row in result["results"]], "mpc_executed": False}))
