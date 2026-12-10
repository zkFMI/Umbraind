from random import Random

import numpy as np
import pytest

from app.mpc.field import Q, decode, encode
from app.mpc.runtime import MPCRuntime
from app.mpc.sharing import share_encoded, share_int
from app.mpc.engine import Engine, signed_field
from app.mpc.randomness import SecureRandom
from app.mpc import randomness


def test_reconstruct_sum():
    rng = Random(1)
    secret = 42_000_000
    shared = share_int(secret, rng, "cash")
    assert shared.reconstruct() == secret
    assert all(0 <= s < Q for s in shared.shares)


def test_single_share_is_not_the_secret():
    rng = Random(2)
    shared = share_int(123456, rng)
    assert shared.shares[0] != 123456
    assert shared.shares[1] != 123456


def test_beaver_multiply():
    runtime = MPCRuntime(seed=3)
    x = share_int(17, runtime.rng)
    y = share_int(23, runtime.rng)
    z = runtime.mul(x, y, "xy")
    assert z.reconstruct() % Q == (17 * 23) % Q
    assert runtime.dealer.issued == 1


def test_fixed_point_square():
    runtime = MPCRuntime(seed=4)
    x = share_encoded(1.5, runtime.rng)
    y = runtime.square_fp(x, "sq")
    assert abs(decode(y.reconstruct()) - 2.25) < 0.01


def test_fixed_point_negative_truncate():
    runtime = MPCRuntime(seed=5)
    x = share_encoded(-1.25, runtime.rng)
    y = runtime.mul_fp(x, share_encoded(2.0, runtime.rng), "neg")
    assert abs(decode(y.reconstruct()) + 2.5) < 0.01


def test_os_sampler_rejects_out_of_domain_words(monkeypatch):
    # For [0, 7), the masked 7 must be discarded, not mapped to zero.
    batches = iter((np.array([7, 6], dtype="<u8").tobytes(), np.array([4], dtype="<u8").tobytes()))
    monkeypatch.setattr(randomness, "token_bytes", lambda count: next(batches))
    assert SecureRandom().integers(0, 7, size=(2,)).tolist() == [6, 4]


def test_entropy_failure_never_falls_back(monkeypatch):
    def unavailable(count):
        raise OSError("entropy unavailable")
    monkeypatch.setattr(randomness, "token_bytes", unavailable)
    with pytest.raises(OSError, match="entropy unavailable"):
        Engine().share(np.array([42], dtype=np.int64))


def test_public_case_seed_no_longer_recovers_a_default_share():
    secret = np.array([17, 230, 987654], dtype=np.int64)
    engine = Engine()
    shares = engine.share(secret)
    old_seed = 11 + sum(map(ord, "horizon-balloon"))
    predictable = np.random.default_rng(old_seed).integers(0, Q, size=(2, 3), dtype=np.int64)
    assert not np.array_equal(signed_field(shares[2] + predictable.sum(axis=0)), secret)
    assert np.array_equal(engine.reconstruct(shares, output=True), secret)
    assert not np.array_equal(shares, Engine().share(secret))


def test_secure_default_beaver_product_preserves_arithmetic():
    engine = Engine()
    x = np.array([17, 0, -23], dtype=np.int64)
    y = np.array([23, -19, 17], dtype=np.int64)
    product = engine.beaver_mul(engine.share(x), engine.share(y))
    assert np.array_equal(engine.reconstruct(product, output=True), x * y)
