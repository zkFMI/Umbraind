"""OS-backed, unbiased integer sampling for the protocol demonstration.

Adapted from zkFMI/zkpi's FieldElement::random (wire.rs): draw OS bytes,
mask to the domain bit width, and reject values outside the domain.
Copyright (c) 2026 Shumpei Kobayashi. MIT; see docs/third-party/zkpi-LICENSE.
Source revision and byte hashes are recorded in docs/ZKFMI_REUSE.md.
"""

from math import prod
from secrets import token_bytes

import numpy as np


class SecureRandom:
    def integers(self, low: int, high: int, *, size: tuple[int, ...], dtype=np.int64) -> np.ndarray:
        """Sample [low, high) without modulo bias; entropy failures propagate."""
        if dtype != np.int64 or not 0 <= low < high <= np.iinfo(np.int64).max:
            raise ValueError("expected a nonnegative int64 interval")
        count = prod(size)
        span = high - low
        mask = (1 << (span - 1).bit_length()) - 1
        result = np.empty(count, dtype=np.int64)
        offset = 0
        while offset < count:
            # NumPy only converts and filters bytes; it never generates entropy.
            draws = np.frombuffer(token_bytes((count - offset) * 8), dtype="<u8") & mask
            accepted = draws[draws < span].astype(np.int64)
            result[offset:offset + accepted.size] = accepted + low
            offset += accepted.size
        return result.reshape(size)
