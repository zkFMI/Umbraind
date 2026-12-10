"""First whole synthetic trial: frozen original Gemma + a learned public MLP.

Audit data and unrandomized references are synthetic-only research artifacts,
never recipient responses. The training corpus excludes authored evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from app.cases import get_case
from app.extract import heuristic_extract
from app.features import INSTRUMENT_CATALOG, pack_features
from app.oracle import decide
from app.schemas import BankFacts, Inflow, Outflow, Query
from app.mpc.official_spdz_export import (
    MODEL_ID, OWNER_BANKS, DECISIONS, _candidate_token_ids, _canonical_json,
    _checkpoint_manifest, _facts_payload, _query_payload, _validate_config,
)
from app.mpc.split_head_export import owner_prompt

CLASSES = [name for _, name in DECISIONS]
F = 2**24


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate(seed: int, count: int, group: str) -> list[dict]:
    """Balanced rejection sample; truth is the existing aggregate oracle.

    Amounts, horizons, owners and collateral identities vary independently.
    No expected class or cohort index is put in an owner prompt.
    """
    rng = random.Random(seed)
    buckets = {label: [] for label in CLASSES}
    for _ in range(100000):
        subject = f"Synthetic company {rng.getrandbits(48):012x}"
        horizon = rng.choice((1, 2, 3, 6))
        query = Query(applicant_bank="harbor", subject=subject,
                      facility_amount=rng.randrange(1, 31) * 1000000,
                      horizon_months=horizon, purpose="Working capital review")
        banks = []
        chosen = rng.sample(INSTRUMENT_CATALOG, 3)
        if rng.random() < 0.22:
            a, b = rng.sample(range(3), 2)
            chosen[b] = chosen[a]
        for i, bank in enumerate(OWNER_BANKS):
            cash = rng.randrange(0, 61) * 1000000
            restricted = rng.randrange(0, cash // 1000000 + 1) * 250000
            banks.append(BankFacts(
                institution_id=bank, available_cash=cash, restricted_cash=restricted,
                scheduled_outflows=[Outflow(amount=rng.randrange(0, 61) * 1000000,
                                            month_offset=rng.choice((1, horizon, horizon + 1)),
                                            kind=rng.choice(("balloon", "installment", "other")))],
                expected_inflows=[
                    Inflow(amount=rng.randrange(0, 41) * 1000000,
                           month_offset=rng.choice((1, horizon, horizon + 1)), condition="none"),
                    Inflow(amount=rng.randrange(0, 91) * 1000000,
                           month_offset=rng.choice((1, horizon, horizon + 1)),
                           condition=rng.choice(("inspection", "covenant", "unknown"))),
                ], instruments=[chosen[i]], confidence=0.95,
                evidence=["Synthetic structured bank ledger; generated directly, not document extraction."],
            ))
        label = decide(pack_features(banks, query))
        if len(buckets[label]) < count // 4:
            buckets[label].append({"group": group, "query": _query_payload(query),
                                   "facts": [_facts_payload(b) for b in banks], "authored_class": label})
        if all(len(values) == count // 4 for values in buckets.values()):
            rows = [row for values in buckets.values() for row in values]
            rng.shuffle(rows)
            for i, row in enumerate(rows):
                row["case_id"] = f"{group}-{i:03d}"
            return rows
    raise RuntimeError("Synthetic balanced rejection sampler exhausted")


def state_digest(model) -> str:
    result = hashlib.sha256()
    for name, value in model.named_parameters():
        result.update(name.encode())
        result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def export(output: Path, revision: str, case_ids: list[str], epsilon: str) -> dict:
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
    torch.manual_seed(20261015)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval().requires_grad_(False)
    _validate_config(model)
    original_before = state_digest(model)
    candidates = _candidate_token_ids(tokenizer)
    original_head = model.lm_head.weight.detach()[candidates].cpu().numpy().astype(np.float64)
    train = generate(2026101501, 64, "train")
    holdout = generate(2026101502, 32, "holdout")
    authored = []
    for case_id in case_ids:
        case = get_case(case_id)
        authored.append({"case_id": case_id, "group": "authored",
                         "query": _query_payload(case.query), "authored_class": case.expected,
                         "facts": [_facts_payload(heuristic_extract(case.file_for(bank))) for bank in OWNER_BANKS]})
    def identity(row):
        return sha(_canonical_json({"query": row["query"], "facts": row["facts"]}).encode())
    training_ids = {identity(row) for row in train}
    evaluation = holdout + authored
    evaluation_ids = {identity(row) for row in evaluation}
    if len(training_ids) != len(train) or len(evaluation_ids) != len(evaluation) or training_ids & evaluation_ids:
        raise RuntimeError("Training/evaluation duplicate or overlap")
    corpus = {"train": train, "holdout": holdout, "authored": authored,
              "seeds": {"train": 2026101501, "holdout": 2026101502},
              "truth_provider": "existing app.oracle.decide on generated structured facts; authored labels unchanged",
              "authored_evaluation_used_for_training": False}
    corpus_bytes = (json.dumps(corpus, indent=2) + "\n").encode()
    (output / "synthetic-corpus.json").write_bytes(corpus_bytes)
    setup_seconds = time.monotonic() - started
    feature_started = time.monotonic()
    features, owner_records = [], []
    for row in train + evaluation:
        owners, records = [], []
        for bank, facts in zip(OWNER_BANKS, row["facts"], strict=True):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": owner_prompt(facts, row["query"])}],
                tokenize=False, add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            tick = time.monotonic()
            with torch.inference_mode():
                hidden = model.model(**encoded, use_cache=False).last_hidden_state[0, -1]
            values = hidden.cpu().numpy().astype(np.float64)
            if values.shape != (640,) or not np.isfinite(values).all():
                raise RuntimeError("Non-finite original owner-local representation")
            owners.append(values)
            records.append({"owner": bank, "tokens": int(encoded.input_ids.shape[1]),
                            "prompt_sha256": sha(prompt.encode()), "seconds": time.monotonic() - tick})
        features.append(np.concatenate(owners))
        owner_records.append(records)
    feature_seconds = time.monotonic() - feature_started
    x = np.stack(features)
    xtrain = torch.tensor(x[:len(train)], dtype=torch.float32)
    labels = torch.tensor([CLASSES.index(row["authored_class"]) for row in train])
    # Statistics use TRAINING INPUTS ONLY. Folding normalization into the new
    # learned layer leaves every original Gemma parameter untouched.
    mean = xtrain.mean(0)
    std = xtrain.std(0, unbiased=False).clamp_min(0.05)
    ztrain = (xtrain - mean) / std
    fusion = torch.nn.Sequential(torch.nn.Linear(1920, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=0.003, weight_decay=0.01)
    generator = torch.Generator().manual_seed(2026101503)
    train_started = time.monotonic()
    training_trace = []
    fusion.train()
    for epoch in range(100):
        order = torch.randperm(len(train), generator=generator)
        losses = []
        for indices in order.split(16):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(fusion(ztrain[indices]), labels[indices])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch in (0, 24, 49, 74, 99):
            training_trace.append({"epoch": epoch + 1, "mean_training_loss": sum(losses) / len(losses)})
    fusion.eval()
    with torch.no_grad():
        train_accuracy = float((fusion(ztrain).argmax(1) == labels).float().mean())
    train_seconds = time.monotonic() - train_started
    w1 = fusion[0].weight.detach().double().numpy() / std.double().numpy()
    b1 = fusion[0].bias.detach().double().numpy() - w1 @ mean.double().numpy()
    w2 = fusion[2].weight.detach().double().numpy()
    b2 = fusion[2].bias.detach().double().numpy()
    params = (w1, b1, w2, b2)
    fixed_params = [np.rint(value * F).astype(np.int64) for value in params]
    public = output / "public-weights.txt"
    public.write_text("\n".join(str(int(v)) for value in fixed_params for v in value.flat) + "\n")
    np.savez(output / "learned-fusion.npz", w1=w1, b1=b1, w2=w2, b2=b2)
    channel = analyze(epsilon)
    inputs = [[] for _ in OWNER_BANKS]
    observations = []
    for index, row in enumerate(evaluation, start=len(train)):
        values = x[index]
        fixed = np.rint(values * F).astype(np.int64)
        for party in range(3):
            inputs[party].extend(map(int, fixed[party * 640:(party + 1) * 640]))
        logits = w2 @ np.maximum(w1 @ values + b1, 0) + b2
        # Independent integer emulation of the deterministic floor ideal.
        # MP-SPDZ uses secure probabilistic truncation, so this reference does
        # not establish native class fidelity near ties; true native class is
        # never opened. Values and margins remain synthetic audit only.
        w1q, b1q, w2q, b2q = fixed_params
        first = [max(0, sum(int(a) * int(b) for a, b in zip(weights, fixed)) // F + int(bias))
                 for weights, bias in zip(w1q, b1q, strict=True)]
        scores = [sum(int(a) * int(b) for a, b in zip(weights, first)) // F + int(bias)
                  for weights, bias in zip(w2q, b2q, strict=True)]
        fixed_winner = max(range(4), key=scores.__getitem__)
        float_winner = int(logits.argmax())
        baseline = original_head @ values.reshape(3, 640).sum(0)
        baseline_winner = int(baseline.argmax())
        truth = CLASSES.index(row["authored_class"])
        observations.append({"case_id": row["case_id"], "group": row["group"],
                             "authored_class": row["authored_class"],
                             "synthetic_float_fused_class": CLASSES[float_winner],
                             "synthetic_fixed_fused_class": CLASSES[fixed_winner],
                             "fixed_float_agreement": fixed_winner == float_winner,
                             "baseline_original_head_class": CLASSES[baseline_winner],
                             "baseline_match": baseline_winner == truth,
                             "synthetic_logits": logits.tolist(),
                             "fixed_top_two_margin": (sorted(scores)[-1] - sorted(scores)[-2]) / F,
                             "expected_dp_correct_probability": channel["original_class_retention"] if fixed_winner == truth else channel["each_other_class_probability"],
                             "baseline_expected_dp_correct_probability": channel["original_class_retention"] if baseline_winner == truth else channel["each_other_class_probability"],
                             "fronts": owner_records[index]})
    if original_before != state_digest(model) or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Original Gemma parameters changed")
    hashes = {}
    for party, values in enumerate(inputs):
        data = output / f"party-{party}" / "Player-Data"
        data.mkdir(parents=True)
        path = data / f"Input-P{party}-0"
        path.write_text("\n".join(map(str, values)) + "\n")
        hashes[path.relative_to(output).as_posix()] = sha(path.read_bytes())
    result = {"architecture": "owner-local18-and-finalnorm/secret-concat/public-learned-MLP1920-32-4/argmax/secret-RR",
              "synthetic_data_only": True, "checkpoint_revision": revision,
              "checkpoint_weight_files": checkpoint_weights, "model_card_sha256": checkpoint_files["README.md"]["sha256"],
              "gemma_weights_modified": False, "original_parameter_sha256_before_and_after": original_before,
              "training_executed": True, "trained_parameters": sum(p.numel() for p in fusion.parameters()),
              "training_population": {"n": len(train), "balanced_per_class": 16, "seed": 2026101501},
              "evaluation_population": {"holdout_n": len(holdout), "authored_n": len(authored), "seed": 2026101502},
              "synthetic_corpus_sha256": sha(corpus_bytes), "train_evaluation_disjoint": True,
              "training_input_standardization_folded_into_new_layer": True,
              "hyperparameters": {"epochs": 100, "batch_size": 16, "optimizer": "AdamW", "lr": 0.003, "weight_decay": 0.01},
              "training_trace": training_trace, "training_accuracy": train_accuracy,
              "training_seconds": train_seconds, "owner_feature_seconds": feature_seconds,
              "cases": observations, "case_count": len(evaluation), "hidden_width": 640,
              "fraction_bits": 24, "inputs": hashes, "public_weights_sha256": sha(public.read_bytes()),
              "learned_weights_sha256": sha((output / "learned-fusion.npz").read_bytes()),
              "dp_channel": channel, "epsilon_is_research_example_not_adoption": True,
              "expected_dp_probabilities_are_synthetic_reference_not_native_fidelity": True,
              "fronts_sequential_same_process": True, "independent_operators_verified": False,
              "public_fusion_trained_on_public_synthetic_only": True,
              "model_load_and_setup_seconds": setup_seconds, "elapsed_export_seconds": time.monotonic() - started,
              "framework": {"torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu", "dtype": "float32", "attention": "eager"},
              "recipient_response_excludes_this_synthetic_audit": True}
    (output / "export-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--epsilon", required=True)
    args = parser.parse_args()
    result = export(args.output, args.revision, args.case, args.epsilon)
    print(json.dumps({"cases": result["case_count"], "seconds": result["elapsed_export_seconds"], "synthetic_data_only": True}))
