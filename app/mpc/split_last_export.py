"""Original17 local layers -> all padded hidden tokens -> original final layer.

Only the last final-layer output is live. The float reference uses the official
decoder layer, not a custom neural operator. Synthetic audits are not responses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from app.cases import get_case
from app.extract import heuristic_extract
from app.mpc.official_spdz_export import (
    MODEL_ID, OWNER_BANKS, DECISIONS, _candidate_token_ids, _checkpoint_manifest,
    _facts_payload, _query_payload, _validate_config, _weight_tensors,
)
from app.mpc.split_head_export import owner_prompt


def export(output: Path, revision: str, case_ids: list[str], epsilon: str, slots: int = 512) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download
    from tools.split_privacy_metrics import analyze

    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = Path(snapshot_download(MODEL_ID, revision=revision, local_files_only=True))
    if snapshot.name != revision:
        raise RuntimeError("Wrong original checkpoint")
    files, weight_files = _checkpoint_manifest(snapshot)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval()
    _validate_config(model)
    core = model.model
    candidates = _candidate_token_ids(tokenizer)
    channel = analyze(epsilon)
    one_weights = output / "one-case-weights.txt"
    layout = []
    with one_weights.open("w") as stream:
        for name, tensor, add_one in _weight_tensors(model, candidates, torch):
            if not (name.startswith("layers.17.") or name.startswith("final_norm") or name.startswith("lm_head")):
                continue
            values = tensor.detach().cpu().numpy().astype(np.float32)
            if add_one:
                values = values + np.float32(1)
            quantized = np.rint(values.astype(np.float64) * 2**24).astype(np.int64)
            np.savetxt(stream, quantized.reshape(-1), fmt="%d")
            layout.append({"name": name, "shape": list(values.shape), "elements": int(values.size)})
    # The runtime loop reads the same unchanged last-layer weights per case.
    with (output / "public-weights.txt").open("wb") as dest:
        for _ in case_ids:
            with one_weights.open("rb") as source:
                shutil.copyfileobj(source, dest)
    one_weights.unlink()
    inputs = [[] for _ in OWNER_BANKS]
    observations = []
    captured = []

    class PrefixComplete(Exception):
        pass

    def capture_prefix(module, args):
        captured.append(args[0].detach().clone())
        raise PrefixComplete

    for case_id in case_ids:
        case = get_case(case_id)
        hiddens, masks, fronts = [], [], []
        for party, bank in enumerate(OWNER_BANKS):
            facts = _facts_payload(heuristic_extract(case.file_for(bank)))
            body = owner_prompt(facts, _query_payload(case.query))
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            length = int(encoded.input_ids.shape[1])
            if not 1 <= length <= slots:
                raise RuntimeError(f"Full owner prompt needs {length} positions; no truncation permitted")
            front_started = time.monotonic()
            hook = core.layers[17].register_forward_pre_hook(capture_prefix)
            try:
                with torch.inference_mode():
                    try:
                        core(**encoded, use_cache=False)
                    except PrefixComplete:
                        pass
                    else:
                        raise RuntimeError("Official prefix hook did not run")
            finally:
                hook.remove()
            if len(captured) != 1:
                raise RuntimeError("Unexpected prefix capture count")
            raw = captured.pop()[0]
            if raw.shape != (length, 640) or not torch.isfinite(raw).all():
                raise RuntimeError("Invalid complete prefix hidden")
            padded = torch.zeros((slots, 640), dtype=torch.float32)
            padded[-length:] = raw
            valid = torch.zeros(slots, dtype=torch.int64)
            valid[-length:] = 1
            fixed = np.rint(padded.numpy().astype(np.float64) * 2**24).astype(np.int64)
            # Secret input order per case: full padded hidden, then valid bits.
            inputs[party].extend(map(int, fixed.flat))
            inputs[party].extend(map(int, valid.tolist()))
            hiddens.append(torch.tensor(fixed.astype(np.float64) / 2**24, dtype=torch.float32))
            masks.append(valid)
            fronts.append({"owner": bank, "tokens": length, "shared_slots": slots,
                           "seconds": time.monotonic() - front_started,
                           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
        # Full official final layer on ALL3*slots positions. This reference
        # computes dead rows too; the MPC evaluates only the live final row.
        h = torch.cat(hiddens).unsqueeze(0)
        valid = torch.cat(masks)
        positions = torch.arange(3 * slots).unsqueeze(0)
        attention_mask = torch.zeros((1, 1, 3 * slots, 3 * slots), dtype=torch.float32)
        forbidden = torch.triu(torch.ones((3 * slots, 3 * slots), dtype=torch.bool), diagonal=1)
        forbidden |= ~valid.bool().unsqueeze(0)
        attention_mask.masked_fill_(forbidden, torch.finfo(torch.float32).min)
        ref_started = time.monotonic()
        with torch.inference_mode():
            rotary = core.rotary_emb(h, positions, "full_attention")
            final = core.layers[17](h, position_embeddings=rotary,
                                    attention_mask=attention_mask, position_ids=positions,
                                    past_key_values=None)
            selected = model.lm_head(core.norm(final[:, -1]))[0, candidates]
        if not torch.isfinite(selected).all():
            raise RuntimeError("Nonfinite original final-layer reference")
        winner = int(selected.argmax())
        actual = DECISIONS[winner][1]
        probability = (channel["original_class_retention"] if actual == case.expected
                       else channel["each_other_class_probability"])
        observations.append({"case_id": case_id, "authored_class": case.expected,
                             "synthetic_float_fused_class": actual,
                             "synthetic_reference_logits_abcd": selected.tolist(),
                             "expected_dp_correct_probability": probability,
                             "fronts": fronts, "reference_seconds": time.monotonic() - ref_started})
    hashes = {}
    for party, values in enumerate(inputs):
        data = output / f"party-{party}" / "Player-Data"
        data.mkdir(parents=True)
        path = data / f"Input-P{party}-0"
        path.write_text("\n".join(map(str, values)) + "\n")
        hashes[path.relative_to(output).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {"architecture": "owner-local17/full-token-secret-final-layer/live-last-row/outputRR",
              "synthetic_data_only": True, "checkpoint_revision": revision,
              "checkpoint_weight_files": weight_files, "model_card_sha256": files["README.md"]["sha256"],
              "weights_modified": False, "training_executed": False, "case_count": len(case_ids),
              "cases": observations, "inputs": hashes, "fraction_bits": 24,
              "public_weights_sha256": hashlib.sha256((output / "public-weights.txt").read_bytes()).hexdigest(),
              "weight_layout": layout, "slots_per_owner": slots, "party_lengths": [slots] * 3,
              "sequence_length": slots * 3, "no_input_tokens_discarded": True,
              "secret_valid_mask": True, "final_positions": "fixed padded bank frames; right-aligned per owner",
              "dp_channel": channel, "epsilon_is_research_example_not_adoption": True,
              "fronts_sequential_same_process": True, "independent_operators_verified": False,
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
    p.add_argument("--slots", type=int, default=512)
    a = p.parse_args()
    print(json.dumps({"cases": export(a.output, a.revision, a.case, a.epsilon, a.slots)["case_count"]}))
