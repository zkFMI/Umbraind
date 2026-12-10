from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.config import FIELD_MODULUS, FIXED_POINT_SCALE, N_PARTIES
from app.mpc.parties import MessageBus
from app.mpc.randomness import SecureRandom

Q = FIELD_MODULUS
SCALE = FIXED_POINT_SCALE
P = N_PARTIES


def _mod(values: np.ndarray) -> np.ndarray:
    return np.mod(values, Q).astype(np.int64, copy=False)


def signed_field(values: np.ndarray) -> np.ndarray:
    values = _mod(values)
    return np.where(values > Q // 2, values - Q, values).astype(np.int64)


def encode_array(values: np.ndarray) -> np.ndarray:
    return _mod(np.rint(np.asarray(values, dtype=np.float64) * SCALE).astype(np.int64))


def decode_array(values: np.ndarray) -> np.ndarray:
    return signed_field(values).astype(np.float64) / SCALE


def field_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    left, right = np.broadcast_arrays(np.asarray(a, dtype=object), np.asarray(b, dtype=object))
    return np.mod(left * right, Q).astype(np.int64)


_SHIFT = 30
_MASK = (1 << 30) - 1
_POW = (1 << 30) % Q


def mul_small_public(x: np.ndarray, w: np.ndarray | int) -> np.ndarray:
    """Multiply field shares by a small public integer.

    Q = 2^61-1, so 2^61 ≡ 1 (mod Q). A 30-bit split stays inside int64
    when |w| is a fixed-point weight, not a full field element.
    """
    x = np.asarray(x, dtype=np.int64)
    w = np.asarray(w, dtype=np.int64)
    sign = np.ones_like(w, dtype=np.int64)
    sign = np.where(w < 0, -1, sign)
    wabs = np.abs(w)
    lo = x & _MASK
    hi = x >> _SHIFT
    u = hi * wabs
    ul = u & ((1 << 31) - 1)
    uh = u >> 31
    high_part = uh + (ul << 30)
    prod = _mod(high_part + lo * wabs)
    return np.where(sign < 0, _mod(-prod), prod)


@dataclass
class Engine:
    seed: int | None = None
    bus: MessageBus = field(default_factory=MessageBus)
    opened_masks: int = 0
    reconstructed_outputs: int = 0
    triples_used: int = 0
    opened_elements: int = 0
    comm_bytes: int = 0

    def __post_init__(self) -> None:
        # Explicit seeds are for reproducible development checks only.
        self.rng = SecureRandom() if self.seed is None else np.random.default_rng(self.seed)

    def share(self, secret: np.ndarray) -> np.ndarray:
        secret = _mod(np.asarray(secret, dtype=np.int64))
        noise = self.rng.integers(0, Q, size=(P - 1, *secret.shape), dtype=np.int64)
        last = _mod(secret - noise.sum(axis=0))
        return np.concatenate([noise, last[None, ...]], axis=0)

    def share_encoded(self, values: np.ndarray) -> np.ndarray:
        return self.share(encode_array(values))

    def reconstruct(self, shares: np.ndarray, output: bool = False) -> np.ndarray:
        value = signed_field(shares.sum(axis=0))
        n = int(np.prod(shares.shape[1:], dtype=np.int64))
        self.bus.broadcast_open(shares)
        self.comm_bytes += n * 8 * (P - 1)
        if output:
            self.reconstructed_outputs += n
        else:
            self.opened_masks += 1
            self.opened_elements += n
        return value

    def add(self, x: np.ndarray, y: np.ndarray | int) -> np.ndarray:
        if isinstance(y, np.ndarray) and y.shape[:1] == (P,) and y.ndim == x.ndim:
            return _mod(x + y)
        public = np.zeros_like(x)
        public[0] = _mod(np.broadcast_to(np.asarray(y, dtype=np.int64), x.shape[1:]))
        return _mod(x + public)

    def mul_public(self, x: np.ndarray, public: np.ndarray | int | float) -> np.ndarray:
        factor = np.asarray(public)
        if np.issubdtype(factor.dtype, np.floating):
            encoded = np.rint(factor.astype(np.float64) * SCALE).astype(np.int64)
            return self.truncate(mul_small_public(x, encoded), SCALE)
        return mul_small_public(x, factor)

    def beaver_mul(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.broadcast_arrays(x, y)
        a = self.rng.integers(0, Q, size=x.shape[1:], dtype=np.int64)
        b = self.rng.integers(0, Q, size=y.shape[1:], dtype=np.int64)
        c = field_mul(a, b)
        a_s, b_s, c_s = self.share(a), self.share(b), self.share(c)
        eps = _mod(self.reconstruct(self.add(x, _mod(-a_s))))
        delta = _mod(self.reconstruct(self.add(y, _mod(-b_s))))
        self.triples_used += int(np.prod(x.shape[1:], dtype=np.int64))
        prod = c_s.astype(np.int64)
        prod = _mod(prod + field_mul(b_s, eps) + field_mul(a_s, delta))
        prod[0] = _mod(prod[0] + field_mul(eps, delta))
        return prod

    def truncate(self, x: np.ndarray, scale: int = SCALE) -> np.ndarray:
        bound = 2**32
        r = self.rng.integers(0, bound, size=x.shape[1:], dtype=np.int64)
        opened = self.reconstruct(self.add(x, self.share(r)))
        public = opened // scale
        return self.add(self.share(public), _mod(-self.share(r // scale)))

    def mul_fp(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.truncate(self.beaver_mul(x, y), SCALE)

    def square_fp(self, x: np.ndarray) -> np.ndarray:
        return self.mul_fp(x, x)

    def affine_public(self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
        """y = x @ W.T + b with public W, shared x. x is (P, seq, in)."""
        w_enc = np.rint(np.asarray(weight, dtype=np.float64) * SCALE).astype(np.int64)
        acc = np.zeros((*x.shape[:-1], w_enc.shape[0]), dtype=np.int64)
        for index in range(x.shape[-1]):
            acc = _mod(acc + mul_small_public(x[..., index, None], w_enc[:, index]))
        y = self.truncate(acc, SCALE)
        if bias is not None:
            y = self.add(y, encode_array(bias))
        return y

    def inv_sqrt(self, x: np.ndarray, steps: int = 6) -> np.ndarray:
        y = self.share_encoded(np.ones(x.shape[1:], dtype=np.float64))
        three = encode_array(np.full(x.shape[1:], 3.0))
        for _ in range(steps):
            y2 = self.square_fp(y)
            inner = self.add(self.share(three), _mod(-self.mul_fp(x, y2)))
            y = self.mul_public(self.mul_fp(y, inner), 0.5)
        return y

    def reciprocal(self, x: np.ndarray, steps: int = 8, init: float = 0.05) -> np.ndarray:
        y = self.share_encoded(np.full(x.shape[1:], init, dtype=np.float64))
        two = encode_array(np.full(x.shape[1:], 2.0))
        for _ in range(steps):
            y = self.mul_fp(y, self.add(self.share(two), _mod(-self.mul_fp(x, y))))
        return y

    def rms_norm(self, x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
        mean_sq = self.mul_public(self.square_fp(x).sum(axis=-1, keepdims=True), 1.0 / x.shape[-1])
        mean_sq = self.add(mean_sq, encode_array(np.full(mean_sq.shape[1:], eps)))
        inv = self.inv_sqrt(mean_sq)
        normed = self.mul_fp(x, inv)
        return self.mul_public(normed, weight)

    def gelu_tanh(self, x: np.ndarray) -> np.ndarray:
        x3 = self.mul_fp(self.square_fp(x), x)
        inner = self.add(self.mul_public(x, 0.79788456), self.mul_public(x3, 0.79788456 * 0.044715))
        t2 = self.square_fp(inner)
        t3 = self.mul_fp(t2, inner)
        tanh = self.add(inner, _mod(-self.mul_public(t3, 1.0 / 3.0)))
        one = self.share_encoded(np.ones(x.shape[1:], dtype=np.float64))
        return self.mul_fp(self.mul_public(x, 0.5), self.add(one, tanh))

    def softmax(self, scores: np.ndarray) -> np.ndarray:
        # scores: (P, heads, seq_q, seq_k)
        s2 = self.square_fp(scores)
        s3 = self.mul_fp(s2, scores)
        exps = self.add(self.share_encoded(np.ones(scores.shape[1:])), self.add(scores, self.mul_public(s2, 0.5)))
        exps = self.add(exps, self.mul_public(s3, 1.0 / 6.0))
        total = exps.sum(axis=-1, keepdims=True)
        return self.mul_fp(exps, self.reciprocal(total, init=1.0 / max(scores.shape[-1], 1)))

    def stats(self) -> dict[str, int | float]:
        return {
            "triples_used": self.triples_used,
            "opened_masks": self.opened_masks,
            "opened_elements": self.opened_elements,
            "reconstructed_outputs": self.reconstructed_outputs,
            "comm_bytes": self.comm_bytes,
            "comm_mb": round(self.comm_bytes / (1024 * 1024), 4),
            "messages": self.bus.messages,
        }
