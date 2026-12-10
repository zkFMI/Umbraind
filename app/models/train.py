from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.config import CLASS_NAMES, FEATURE_DIM, HIDDEN_DIM, N_CLASSES
from app.features import AMOUNT_UNIT, INSTRUMENT_CATALOG, FeaturePack
from app.mpc.nn import JointNet
from app.oracle import class_index, decide

WEIGHTS_PATH = Path(__file__).resolve().parent / "joint_weights.json"

RNG_SEED = 21


def _sample_pack(rng: np.random.Generator) -> FeaturePack:
    """Random but structured syndicate features, labelled by the oracle."""
    banks = []
    cash_net = 0
    outflow = 0
    confirmed = 0
    conditional = 0
    hits: dict[str, list[str]] = {}
    vector: list[float] = []
    facility = int(rng.choice([10, 12, 15, 20, 25])) * 1_000_000
    mode = rng.choice(["continue", "need_info", "inconsistency", "infeasible", "mixed"])

    for bank_i, bank_id in enumerate(("harbor", "northbridge", "cedar")):
        avail = int(rng.integers(0, 60)) * 1_000_000
        restricted = int(rng.integers(0, 8)) * 1_000_000
        if restricted > avail:
            restricted = 0
        local_out = 0
        local_conf = 0
        local_cond = 0
        instruments: list[str] = []

        if mode == "continue":
            avail = 40_000_000 + bank_i * 5_000_000
            restricted = 0
            if bank_id == "northbridge":
                local_out = 0
            if bank_id == "cedar":
                local_conf = 8_000_000
        elif mode == "need_info":
            if bank_id == "harbor":
                avail, restricted = 42_000_000, 8_000_000
            elif bank_id == "northbridge":
                avail, restricted, local_out = 0, 0, 38_000_000
            else:
                avail, restricted, local_cond = 0, 0, 36_000_000
        elif mode == "infeasible":
            avail = 4_000_000
            restricted = 1_000_000
            if bank_id == "northbridge":
                local_out = 40_000_000
            if bank_id == "cedar":
                local_conf = 5_000_000
        elif mode == "inconsistency":
            instruments = ["INV-441-HC"] if bank_id in {"harbor", "northbridge"} else ["LEASE-CEDAR-09"]
        else:
            local_out = int(rng.integers(0, 40)) * 1_000_000 if rng.random() < 0.4 else 0
            local_conf = int(rng.integers(0, 20)) * 1_000_000 if rng.random() < 0.3 else 0
            local_cond = int(rng.integers(0, 30)) * 1_000_000 if rng.random() < 0.3 else 0
            if rng.random() < 0.2:
                instruments = [INSTRUMENT_CATALOG[int(rng.integers(0, len(INSTRUMENT_CATALOG)))]]

        if instruments:
            for name in instruments:
                hits.setdefault(name, []).append(bank_id)

        local_cash = avail - restricted
        cash_net += local_cash
        outflow += local_out
        confirmed += local_conf
        conditional += local_cond
        numeric = [
            local_cash / AMOUNT_UNIT,
            restricted / AMOUNT_UNIT,
            local_out / AMOUNT_UNIT,
            local_conf / AMOUNT_UNIT,
            local_cond / AMOUNT_UNIT,
            1.0 if local_cond else 0.0,
            0.0,
            facility / AMOUNT_UNIT,
        ]
        bits = [1.0 if name in instruments else 0.0 for name in INSTRUMENT_CATALOG]
        vector.extend(numeric + bits + [0.0, 0.0, 0.0, 0.0])
        banks.append(bank_id)

    pack = FeaturePack(
        vector=vector,
        cash_net=cash_net,
        horizon_outflow=outflow,
        confirmed_inflow=confirmed,
        conditional_inflow=conditional,
        facility_amount=facility,
        instrument_overlap=any(len(v) > 1 for v in hits.values()),
    )
    return pack


def _authored_rows() -> tuple[list[list[float]], list[int]]:
    from app.cases import CASES
    from app.features import pack_features

    xs: list[list[float]] = []
    ys: list[int] = []
    for case in CASES.values():
        pack = pack_features(case.fallback_facts(), case.query)
        xs.append(pack.vector)
        ys.append(class_index(decide(pack)))
    return xs, ys


def _dataset(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    authored_x, authored_y = _authored_rows()
    for row, label in zip(authored_x, authored_y):
        for _ in range(40):
            xs.append(row)
            ys.append(label)
    for _ in range(n):
        pack = _sample_pack(rng)
        xs.append(pack.vector)
        ys.append(class_index(decide(pack)))
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_and_save(path: Path | None = None, steps: int = 400) -> JointNet:
    rng = np.random.default_rng(RNG_SEED)
    x, y = _dataset(1600, rng)
    net = JointNet.random(rng)
    lr = 0.03
    for step in range(steps):
        logits = net.forward_plain(x)
        probs = _softmax(logits)
        onehot = np.zeros((len(y), N_CLASSES))
        onehot[np.arange(len(y)), y] = 1.0
        dlogits = (probs - onehot) / len(y)
        hidden = np.square(x @ net.w1.T + net.b1)
        net.w2 -= lr * (dlogits.T @ hidden)
        net.b2 -= lr * dlogits.sum(axis=0)
        dhidden = dlogits @ net.w2
        dpre = dhidden * 2.0 * (x @ net.w1.T + net.b1)
        net.w1 -= lr * (dpre.T @ x)
        net.b1 -= lr * dpre.sum(axis=0)
        if step == 200:
            lr = 0.01

    pred = net.forward_plain(x).argmax(axis=1)
    acc = float((pred == y).mean())
    if acc < 0.92:
        raise RuntimeError(f"joint net accuracy too low: {acc:.3f}")

    dest = path or WEIGHTS_PATH
    dest.write_text(json.dumps(net.to_json()))
    return net


def main() -> None:
    net = train_and_save()
    rng = np.random.default_rng(7)
    x, y = _dataset(400, rng)
    acc = float((net.forward_plain(x).argmax(axis=1) == y).mean())
    print(f"saved {WEIGHTS_PATH}  holdout_acc={acc:.3f}  dim={FEATURE_DIM}x{HIDDEN_DIM}x{N_CLASSES}")
    print("classes", CLASS_NAMES)


if __name__ == "__main__":
    main()
