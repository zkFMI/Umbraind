from __future__ import annotations

from dataclasses import dataclass
from random import Random, SystemRandom

from app.mpc.field import Q, mod
from app.mpc.sharing import SharedInt, share_int


@dataclass
class BeaverTriple:
    a: SharedInt
    b: SharedInt
    c: SharedInt


class TripleDealer:
    """Offline dealer that mints one-time Beaver triples.

    This is an explicit trust assumption: whoever generates (a, b, ab)
    must not also hold every share of the online secrets. The UI treats
    triple generation as preprocessing, not as a trustless online step.
    """

    def __init__(self, rng: Random | None = None) -> None:
        self.rng = rng if rng is not None else SystemRandom()
        self.issued = 0

    def next(self) -> BeaverTriple:
        a = self.rng.randrange(Q)
        b = self.rng.randrange(Q)
        c = mod(a * b)
        self.issued += 1
        return BeaverTriple(
            a=share_int(a, self.rng, "triple.a"),
            b=share_int(b, self.rng, "triple.b"),
            c=share_int(c, self.rng, "triple.c"),
        )

    def random_pair(self, scale: int) -> tuple[SharedInt, SharedInt]:
        r = self.rng.randrange(Q)
        return share_int(r, self.rng, "mask.r"), share_int(r // scale, self.rng, "mask.r_trunc")
