"""Export the current Gemma-derived graph, with one private input per owner."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from app.cases import get_case
from app.config import CLASS_NAMES
from app.extract import heuristic_extract
from app.gemma.compress import compress_hidden
from app.gemma.config import LOCAL_LAYERS
from app.gemma.evidence import BANK_IDS
from app.gemma.official_joint import load_official_joint, official_embed_ids, official_local_ids
from app.gemma.plain import classify, transformer

FRACTION_BITS = 24
WEIGHT_NAMES = ("q", "k", "v", "o", "gate", "up", "down", "q_norm", "k_norm", "attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(output: Path, case_id: str, mode: str, compute_parties: int = 7) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    case = get_case(case_id)
    model, embeddings, tokenizer, status = load_official_joint()
    if model is None or not model.source.startswith("official:"):
        raise RuntimeError(f"Official Gemma weights required; no model fallback: {status}")
    # The existing synthetic extractor is explicit; this is no claim of a
    # locally generated Gemma evidence summary.
    facts = {item.institution_id: heuristic_extract(item) for item in case.files}
    parts = []
    for party, bank in enumerate(BANK_IDS):
        hidden = official_embed_ids(embeddings, official_local_ids(tokenizer, facts[bank], case.query))
        if mode == "fusion":
            hidden = compress_hidden(transformer(model, hidden, 0, LOCAL_LAYERS), model.fusion_queries)
        parts.append(hidden)
        folder = output / f"party-{party}" / "Player-Data"
        folder.mkdir(parents=True)
        np.savetxt(folder / f"Input-P{party}-0", hidden.reshape(-1), fmt="%.17g")
    for party in range(3, compute_parties):
        (output / f"party-{party}" / "Player-Data").mkdir(parents=True)
    start = LOCAL_LAYERS if mode == "fusion" else 0
    head = model.fusion_head if mode == "fusion" else model.head
    bias = model.fusion_head_bias if mode == "fusion" else model.head_bias
    if head is None or bias is None:
        raise RuntimeError("The matching trained head is required")
    reference = classify(model, transformer(model, np.concatenate(parts), start), head=head, bias=bias)
    if not np.isfinite(reference).all():
        raise RuntimeError("Non-finite plaintext reference")
    public_path = output / "public-weights.txt"
    weight_hash = hashlib.sha256()
    with public_path.open("w") as stream:
        arrays = [np.asarray([model.residual_scale])]
        for layer in model.layers[start:]:
            arrays.extend(np.asarray(getattr(layer, name)) for name in WEIGHT_NAMES)
        arrays.extend((model.final_norm, head, bias))
        for array in arrays:
            if not np.isfinite(array).all():
                raise RuntimeError("Non-finite model weights")
            weight_hash.update(np.asarray(array, dtype="<f8").tobytes())
            encoded = np.rint(array.reshape(-1) * 2**FRACTION_BITS).astype(np.int64)
            np.savetxt(stream, encoded, fmt="%d")
    receipt = {
        "case_id": case_id, "mode": mode, "model_source": model.source,
        "weights_modified": True, "extractor": "heuristic",
        "sequence_length": sum(len(part) for part in parts),
        "start_layer": start, "mpc_layers": len(model.layers[start:]),
        "reference_class": CLASS_NAMES[int(reference.argmax())],
        "expected_class": case.expected, "fraction_bits": FRACTION_BITS,
        "float_weights_sha256": weight_hash.hexdigest(),
        "public_weights_sha256": digest(public_path),
        "inputs": {str(p.relative_to(output)): digest(p) for p in sorted(output.glob("party-*/Player-Data/Input-*"))},
        "private_output_party": 0, "compute_parties": compute_parties,
    }
    (output / "export-receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", default="horizon-balloon")
    parser.add_argument("--mode", choices=("fusion", "joint"), default="fusion")
    parser.add_argument("--compute-parties", type=int, choices=(3, 7), default=7)
    args = parser.parse_args()
    print(json.dumps(export(args.output, args.case, args.mode, args.compute_parties), indent=2))
