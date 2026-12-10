from __future__ import annotations

import numpy as np

from app.gemma.config import LATENT_PER_BANK


def compress_hidden(hidden: np.ndarray, queries: np.ndarray | None = None) -> np.ndarray:
    """Compress vault-local hidden tokens to a short latent sequence.

    Compression stays in the vault. Only the latent tokens are shared.
    """
    if hidden.ndim != 2:
        raise ValueError("compress_hidden expects (seq, hidden)")
    if queries is None:
        mean = hidden.mean(axis=0, keepdims=True)
        # Repeat the vault mean so the fusion pool stays aligned with the
        # joint embedding mean-pool the classification head was trained on.
        return np.repeat(mean, LATENT_PER_BANK, axis=0)
    scores = hidden @ queries.T
    scores = scores - scores.max(axis=0, keepdims=True)
    weights = np.exp(scores)
    weights = weights / np.clip(weights.sum(axis=0, keepdims=True), 1e-9, None)
    return weights.T @ hidden


def compress_batch(hidden: np.ndarray, queries: np.ndarray | None = None) -> np.ndarray:
    return np.stack([compress_hidden(row, queries) for row in hidden], axis=0)
