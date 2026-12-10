from __future__ import annotations

from dataclasses import dataclass, field
from random import Random

from app.config import N_PARTIES
from app.mpc.field import Q, decode, encode, mod, signed


@dataclass
class SharedInt:
    shares: list[int]
    label: str = ""

    def __post_init__(self) -> None:
        if len(self.shares) != N_PARTIES:
            raise ValueError(f"expected {N_PARTIES} shares")
        self.shares = [mod(s) for s in self.shares]

    def add(self, other: SharedInt | int, label: str = "") -> SharedInt:
        if isinstance(other, SharedInt):
            shares = [mod(a + b) for a, b in zip(self.shares, other.shares)]
        else:
            shares = list(self.shares)
            shares[0] = mod(shares[0] + int(other))
        return SharedInt(shares, label or self.label)

    def sub(self, other: SharedInt | int, label: str = "") -> SharedInt:
        if isinstance(other, SharedInt):
            return self.add(SharedInt([-s for s in other.shares], other.label), label)
        return self.add(-int(other), label)

    def add_public_local(self, public: int) -> SharedInt:
        return self.add(public)

    def mul_public(self, public: int, label: str = "") -> SharedInt:
        return SharedInt([mod(s * int(public)) for s in self.shares], label or self.label)

    def reconstruct(self) -> int:
        return signed(sum(self.shares))


@dataclass
class SharedVec:
    columns: list[SharedInt]
    label: str = ""

    @property
    def dim(self) -> int:
        return len(self.columns)

    def party_row(self, party: int) -> list[int]:
        return [col.shares[party] for col in self.columns]

    def reconstruct(self) -> list[int]:
        return [col.reconstruct() for col in self.columns]

    def reconstruct_decoded(self) -> list[float]:
        return [decode(v) for v in self.reconstruct()]


def share_int(secret: int, rng: Random, label: str = "") -> SharedInt:
    shares = [rng.randrange(Q) for _ in range(N_PARTIES - 1)]
    last = mod(int(secret) - sum(shares))
    shares.append(last)
    return SharedInt(shares, label)


def share_encoded(secret: float, rng: Random, label: str = "") -> SharedInt:
    return share_int(encode(secret), rng, label)


def share_vec(values: list[int], rng: Random, label: str = "") -> SharedVec:
    return SharedVec(
        [share_int(v, rng, f"{label}[{i}]") for i, v in enumerate(values)],
        label,
    )


def share_encoded_vec(values: list[float], rng: Random, label: str = "") -> SharedVec:
    return share_vec([encode(v) for v in values], rng, label)
