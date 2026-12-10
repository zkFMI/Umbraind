from __future__ import annotations

from app.config import FIELD_MODULUS, FIXED_POINT_SCALE

Q = FIELD_MODULUS
SCALE = FIXED_POINT_SCALE


def mod(value: int) -> int:
    return int(value) % Q


def signed(value: int) -> int:
    value = mod(value)
    return value - Q if value > Q // 2 else value


def encode(value: float) -> int:
    return mod(int(round(float(value) * SCALE)))


def decode(value: int) -> float:
    return signed(value) / SCALE


def encode_many(values: list[float]) -> list[int]:
    return [encode(v) for v in values]


def decode_many(values: list[int]) -> list[float]:
    return [decode(v) for v in values]
