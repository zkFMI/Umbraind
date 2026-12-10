"""Exact finite-output DP channel analysis; no model or attack experiment.

This is a reference mechanism, not a production privacy accountant or an
upper bound on the utility of every possible DP mechanism.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


def analyze(epsilon: str, bits: int = 32) -> dict:
    total = 1 << bits
    with localcontext() as ctx:
        ctx.prec = 100
        target = Decimal(epsilon)
        other = int((Decimal(total) / (target.exp() + 3)).to_integral_value(rounding=ROUND_CEILING))
    same = total - 3 * other
    if not 0 < other <= same:
        raise ValueError("The finite channel requires positive symmetric weights")
    p, q = Fraction(same, total), Fraction(other, total)
    matrix = [[p if i == j else q for j in range(4)] for i in range(4)]
    ratio = Fraction(same, other)
    # Enumerate all16 database-output-class pairs and15 nonempty output events.
    # Any deterministic classifier factors through one of these four classes,
    # so this covers its output channel without assuming a raw-data sensitivity.
    event_checks = 0
    for a in range(4):
        assert sum(matrix[a]) == 1
        for b in range(4):
            for event in range(1, 16):
                pa = sum(matrix[a][j] for j in range(4) if event & (1 << j))
                pb = sum(matrix[b][j] for j in range(4) if event & (1 << j))
                assert pa <= ratio * pb
                event_checks += 1
    tv = p - q
    capacity = 2 + float(p) * math.log2(float(p)) + 3 * float(q) * math.log2(float(q))
    return {
        "requested_epsilon_for_grid": float(target),
        "exact_privacy_parameter": f"log({same}/{other})",
        "epsilon_display": math.log(float(ratio)),
        "ideal_mechanism_delta": 0,
        "random_bits": bits,
        "same_class_weight": same,
        "each_other_class_weight": other,
        "uniform_integer_denominator": total,
        "original_class_retention": float(p),
        "each_other_class_probability": float(q),
        "neighbor_class_total_variation": float(tv),
        "equal_prior_binary_neighbor_optimal_success": float((1 + tv) / 2),
        "symmetric_channel_capacity_bits": max(0.0, capacity),
        "fresh_releases_10_basic_composition_epsilon": 10 * math.log(float(ratio)),
        "all_nonempty_event_checks": event_checks,
        "exact_transition_probabilities": [[str(x) for x in row] for row in matrix],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {
        "analysis": "Exact finite-channel analysis of a candidate MPC-internal four-class randomized response",
        "protected_unit": "Replacement of one institution's entire input for the fixed target case; other inputs, participants and padded shapes fixed",
        "model_executed": False,
        "mpc_executed": False,
        "empirical_attack_executed": False,
        "deployment_executed": False,
        "budget_or_adoption_threshold_selected": False,
        "protection_boundary": "Only randomized class released; true class, logits, local hidden and random coins remain secret",
        "limitations": [
            "An ideal output-mechanism proof is not proof of a deployed MPC implementation or its metadata protection",
            "Original-class retention is not ground-truth accuracy",
            "Capacity is the output channel's information bound, not a claim about unpadded transcripts or timing",
            "This reference mechanism is not an upper bound on other DP mechanisms' utility",
            "No finite epsilon claim for a deterministic classifier that changes class on adjacent inputs",
            "Fresh releases compose; repeated fresh noise cannot be treated as free postprocessing",
        ],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "grid": [analyze(x) for x in ("0", "0.5", "1", "2", "3", "5")],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps([{k: row[k] for k in ("epsilon_display", "original_class_retention", "equal_prior_binary_neighbor_optimal_success", "symmetric_channel_capacity_bits")} for row in result["grid"]], indent=2))


if __name__ == "__main__":
    main()
