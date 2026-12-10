from __future__ import annotations

from dataclasses import dataclass, field
from random import Random, SystemRandom

from app.config import N_PARTIES
from app.mpc.beaver import TripleDealer
from app.mpc.field import Q, SCALE, decode, mod
from app.mpc.sharing import SharedInt, SharedVec


@dataclass
class OpenEvent:
    kind: str
    label: str
    value: int | None = None


@dataclass
class MPCRuntime:
    seed: int | None = None
    opened_masks: int = 0
    reconstructed_outputs: int = 0
    transcript: list[OpenEvent] = field(default_factory=list)
    dealer: TripleDealer = field(init=False)
    rng: Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = SystemRandom() if self.seed is None else Random(self.seed)
        self.dealer = TripleDealer(
            SystemRandom() if self.seed is None else Random(self.rng.randrange(1 << 30))
        )

    def open_mask(self, secret: SharedInt, label: str) -> int:
        value = secret.reconstruct() % Q
        self.opened_masks += 1
        self.transcript.append(OpenEvent("mask", label, value))
        return value

    def output(self, secret: SharedInt, label: str) -> int:
        value = secret.reconstruct()
        self.reconstructed_outputs += 1
        self.transcript.append(OpenEvent("output", label, value))
        return value

    def output_decoded(self, secret: SharedInt, label: str) -> float:
        return decode(self.output(secret, label))

    def add(self, x: SharedInt, y: SharedInt | int, label: str = "") -> SharedInt:
        return x.add(y, label)

    def sub(self, x: SharedInt, y: SharedInt | int, label: str = "") -> SharedInt:
        return x.sub(y, label)

    def mul(self, x: SharedInt, y: SharedInt, label: str = "") -> SharedInt:
        triple = self.dealer.next()
        epsilon = self.open_mask(x.sub(triple.a), f"{label}.eps")
        delta = self.open_mask(y.sub(triple.b), f"{label}.del")
        shares = []
        for i in range(N_PARTIES):
            value = triple.c.shares[i] + epsilon * triple.b.shares[i] + delta * triple.a.shares[i]
            if i == 0:
                value += epsilon * delta
            shares.append(mod(value))
        return SharedInt(shares, label)

    def square(self, x: SharedInt, label: str = "") -> SharedInt:
        return self.mul(x, x, label or f"{x.label}.sq")

    def truncate(self, x: SharedInt, scale: int = SCALE, label: str = "") -> SharedInt:
        """Signed truncate with a bound-aware mask so x+r does not wrap Q.

        |x| must stay well below 2^32, which holds for this miniature net.
        floor((x+r)/s) - floor(r/s) may differ from floor(x/s) by 1.
        """
        from app.mpc.sharing import share_int

        bound = 2**32
        r = self.rng.randrange(bound)
        r_share = share_int(r, self.rng, f"{label}.r")
        r_trunc = share_int(r // scale, self.rng, f"{label}.rt")
        opened = self.open_mask(x.add(r_share), f"{label}.trunc")
        rec = opened if opened < Q // 2 else opened - Q
        public = rec // scale
        return r_trunc.mul_public(-1).add(public, label)

    def mul_fp(self, x: SharedInt, y: SharedInt, label: str = "") -> SharedInt:
        return self.truncate(self.mul(x, y, label), SCALE, f"{label}.fp")

    def square_fp(self, x: SharedInt, label: str = "") -> SharedInt:
        return self.mul_fp(x, x, label)

    def matvec_public(self, weights: list[list[float]], vec: SharedVec, label: str = "") -> SharedVec:
        """Compute [Wx] when W is public and x is shared. No triples needed."""
        columns: list[SharedInt] = []
        for i, row in enumerate(weights):
            acc = SharedInt([0] * N_PARTIES, f"{label}[{i}]")
            for j, weight in enumerate(row):
                encoded = int(round(weight * SCALE))
                acc = acc.add(vec.columns[j].mul_public(encoded))
            columns.append(self.truncate(acc, SCALE, f"{label}[{i}].scale"))
        return SharedVec(columns, label)

    def add_public_bias(self, vec: SharedVec, bias: list[float], label: str = "") -> SharedVec:
        from app.mpc.field import encode

        columns = [
            col.add(encode(b), f"{label}[{i}]")
            for i, (col, b) in enumerate(zip(vec.columns, bias))
        ]
        return SharedVec(columns, label)

    def square_vec_fp(self, vec: SharedVec, label: str = "") -> SharedVec:
        return SharedVec(
            [self.square_fp(col, f"{label}[{i}]") for i, col in enumerate(vec.columns)],
            label,
        )

    def stats(self) -> dict[str, int]:
        return {
            "triples_used": self.dealer.issued,
            "opened_masks": self.opened_masks,
            "reconstructed_outputs": self.reconstructed_outputs,
        }
