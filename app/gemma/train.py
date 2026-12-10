from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.cases import CASES
from app.config import CLASS_NAMES
from app.features import pack_features
from app.gemma.compress import compress_batch
from app.gemma.config import TOKENS_PER_BANK
from app.gemma.evidence import joint_token_ids
from app.gemma.plain import classify, embed_tokens, forward_tokens
from app.gemma.weights import JointGemma, empty_joint, tiny_layers
from app.oracle import class_index, decide
from app.schemas import BankFacts, Inflow, Outflow, Query

WEIGHTS_PATH = Path(__file__).resolve().parent / "joint_gemma.json"
LAYER_SEED = 21


def _authored() -> list[tuple[list[int], int]]:
    rows = []
    for case in CASES.values():
        ids = joint_token_ids(case.fallback_facts(), case.query)
        pack = pack_features(case.fallback_facts(), case.query)
        rows.append((ids, class_index(decide(pack))))
    return rows


def _sample(rng: np.random.Generator) -> tuple[list[BankFacts], Query]:
    mode = rng.choice(["continue", "need_info", "inconsistency", "infeasible", "need_info", "continue"])
    facility = int(rng.choice([10, 12, 15, 20])) * 1_000_000
    query = Query(
        applicant_bank="harbor",
        subject="synthetic",
        facility_amount=facility,
        purpose="synthetic review",
    )
    banks = []
    for bank_id in ("harbor", "northbridge", "cedar"):
        facts = BankFacts(institution_id=bank_id)
        if mode == "continue":
            facts.available_cash = 40_000_000 + (0 if bank_id != "harbor" else 10_000_000)
            if bank_id == "cedar":
                facts.expected_inflows = [Inflow(amount=8_000_000, month_offset=1, condition="none")]
        elif mode == "need_info":
            if bank_id == "harbor":
                facts.available_cash, facts.restricted_cash = 42_000_000, 8_000_000
            elif bank_id == "northbridge":
                facts.scheduled_outflows = [Outflow(amount=38_000_000, month_offset=2, kind="balloon")]
            else:
                facts.expected_inflows = [Inflow(amount=36_000_000, month_offset=2, condition="inspection")]
        elif mode == "infeasible":
            facts.available_cash = 4_000_000
            if bank_id == "northbridge":
                facts.scheduled_outflows = [Outflow(amount=40_000_000, month_offset=1, kind="balloon")]
            if bank_id == "cedar":
                facts.expected_inflows = [Inflow(amount=5_000_000, month_offset=1, condition="none")]
        elif mode == "inconsistency":
            facts.available_cash = 18_000_000
            facts.instruments = ["INV-441-HC"] if bank_id != "cedar" else ["LEASE-CEDAR-09"]
        else:
            facts.available_cash = int(rng.integers(0, 50)) * 1_000_000
            if rng.random() < 0.35:
                facts.scheduled_outflows = [Outflow(amount=int(rng.integers(1, 40)) * 1_000_000, month_offset=int(rng.integers(1, 4)), kind="balloon")]
            if rng.random() < 0.35:
                cond = rng.choice(["none", "inspection"])
                facts.expected_inflows = [Inflow(amount=int(rng.integers(1, 30)) * 1_000_000, month_offset=2, condition=cond)]
        banks.append(facts)
    return banks, query


def _dataset(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    xs: list[list[int]] = []
    ys: list[int] = []
    for ids, label in _authored():
        for _ in range(120):
            xs.append(ids)
            ys.append(label)
    for _ in range(n):
        banks, query = _sample(rng)
        xs.append(joint_token_ids(banks, query))
        ys.append(class_index(decide(pack_features(banks, query))))
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_and_save(path: Path | None = None, steps: int = 500) -> JointGemma:
    rng = np.random.default_rng(LAYER_SEED)
    model = empty_joint(rng)
    tokens, labels = _dataset(800, rng)
    lr = 0.08
    for step in range(steps):
        hidden = model.embed[tokens]
        pooled = hidden.mean(axis=1)
        scale = np.sqrt(np.mean(np.square(pooled), axis=-1, keepdims=True) + 1e-6)
        pooled_n = pooled / scale
        logits = pooled_n @ model.head.T + model.head_bias
        probs = _softmax(logits)
        onehot = np.zeros_like(probs)
        onehot[np.arange(len(labels)), labels] = 1.0
        dlogits = (probs - onehot) / len(labels)
        model.head -= lr * (dlogits.T @ pooled_n)
        model.head_bias -= lr * dlogits.sum(axis=0)
        dpool = (dlogits @ model.head) / scale
        dembed = np.repeat(dpool[:, None, :] / tokens.shape[1], tokens.shape[1], axis=1)
        np.add.at(model.embed, tokens.reshape(-1), -lr * dembed.reshape(-1, model.embed.shape[1]))
        if step == 140:
            lr = 0.03
    pooled = model.embed[tokens].mean(axis=1)
    pooled = pooled / np.sqrt(np.mean(np.square(pooled), axis=-1, keepdims=True) + 1e-6)
    acc = float(((pooled @ model.head.T + model.head_bias).argmax(axis=1) == labels).mean())
    authored_ok = 0
    for ids, label in _authored():
        pooled = model.embed[np.asarray(ids)].mean(axis=0)
        pooled = pooled / np.sqrt(np.mean(np.square(pooled)) + 1e-6)
        authored_ok += int((pooled @ model.head.T + model.head_bias).argmax() == label)
    if authored_ok < 4 or acc < 0.8:
        raise RuntimeError(f"joint Gemma head accuracy too low: acc={acc:.3f} authored={authored_ok}/4")
    dest = path or WEIGHTS_PATH
    dest.write_text(json.dumps(model.to_jsonable()))
    return model


def _fusion_logits(model: JointGemma, token_ids: list[int]) -> np.ndarray:
    hidden = embed_tokens(model, token_ids)
    parts = []
    for bank in range(3):
        local = hidden[bank * TOKENS_PER_BANK : (bank + 1) * TOKENS_PER_BANK]
        parts.append(compress_hidden_row(local, model.fusion_queries))
    latent = np.concatenate(parts, axis=0)
    return classify(model, latent, head=model.fusion_head, bias=model.fusion_head_bias)


def compress_hidden_row(hidden: np.ndarray, queries: np.ndarray | None) -> np.ndarray:
    from app.gemma.compress import compress_hidden

    return compress_hidden(hidden, queries)


def train_fusion(model: JointGemma, steps: int = 400) -> JointGemma:
    """Train the fusion head on vault-local compressed latents.

    Each bank compresses eight hidden tokens to two mean latents inside the
    vault. The fusion head is trained for that split and is not assumed to
    be identical to the joint-embedding head.
    """
    rng = np.random.default_rng(LAYER_SEED + 7)
    tokens, labels = _dataset(400, rng)
    hidden = model.embed[tokens]
    parts = [
        compress_batch(hidden[:, i * TOKENS_PER_BANK : (i + 1) * TOKENS_PER_BANK, :], None)
        for i in range(3)
    ]
    latent = np.concatenate(parts, axis=1)
    head = model.head.copy()
    bias = model.head_bias.copy()
    lr = 0.06
    for step in range(steps):
        pooled = latent.mean(axis=1)
        scale = np.sqrt(np.mean(np.square(pooled), axis=-1, keepdims=True) + 1e-6)
        pooled_n = pooled / scale
        logits = pooled_n @ head.T + bias
        probs = _softmax(logits)
        onehot = np.zeros_like(probs)
        onehot[np.arange(len(labels)), labels] = 1.0
        dlogits = (probs - onehot) / len(labels)
        head -= lr * (dlogits.T @ pooled_n)
        bias -= lr * dlogits.sum(axis=0)
        if step == 160:
            lr = 0.025
    model.fusion_queries = None
    model.fusion_head = head
    model.fusion_head_bias = bias
    authored_ok = sum(int(_fusion_logits(model, ids).argmax() == label) for ids, label in _authored())
    if authored_ok < 4:
        model.fusion_head = model.head.copy()
        model.fusion_head_bias = model.head_bias.copy()
        authored_ok = sum(int(_fusion_logits(model, ids).argmax() == label) for ids, label in _authored())
        if authored_ok < 4:
            raise RuntimeError(f"fusion head failed authored cases: {authored_ok}/4")
    WEIGHTS_PATH.write_text(json.dumps(model.to_jsonable()))
    return model


def load_joint_gemma() -> JointGemma:
    rng = np.random.default_rng(LAYER_SEED)
    layers = tiny_layers(rng)
    if not WEIGHTS_PATH.exists():
        model = train_and_save()
        model.layers = layers
        return train_fusion(model)
    model = JointGemma.from_jsonable(json.loads(WEIGHTS_PATH.read_text()), layers)
    if model.fusion_head is None:
        train_fusion(model)
    return model


def main() -> None:
    model = train_and_save()
    model.layers = tiny_layers(np.random.default_rng(LAYER_SEED))
    train_fusion(model)
    print(f"saved {WEIGHTS_PATH} source={model.source} classes={CLASS_NAMES}")


if __name__ == "__main__":
    main()
