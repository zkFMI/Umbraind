import json

import numpy as np
import pytest

from app.mpc.confidential_live import digest, load_projections, projection_identity


def test_cached_projection_must_match_model_training_source_and_loaded_bytes(tmp_path):
    path = tmp_path / "projections.npz"
    receipt = tmp_path / "projection-receipt.json"
    np.savez(path, prompt_mean=np.array([0.25, -0.5]))
    source = {"sha256": {"train.json": "first dataset"}}
    record = projection_identity(source, "first model") | {"projection_sha256": digest(path)}
    receipt.write_text(json.dumps(record))

    arrays, checksum = load_projections(path, receipt, source, "first model", digest(path))
    np.testing.assert_array_equal(arrays["prompt_mean"], [0.25, -0.5])
    assert checksum == digest(path)
    for field, value in (("source", {"sha256": {"train.json": "other dataset"}}),
                         ("checkpoint_revision", "other revision"), ("original_parameter_sha256", "other model"),
                         ("evaluation_used", True), ("training_rows", 63), ("projection_sha256", "other bytes")):
        receipt.write_text(json.dumps(record | {field: value}))
        with pytest.raises(RuntimeError, match="Recovered projections"):
            load_projections(path, receipt, source, "first model", digest(path))
    receipt.write_text(json.dumps(record))
    np.savez(path, prompt_mean=np.array([1.5, 2.0]))
    with pytest.raises(RuntimeError, match="pinned training artifact"):
        load_projections(path, receipt, source, "first model", record["projection_sha256"])


def test_projection_and_receipt_cannot_be_replaced_together(tmp_path):
    path = tmp_path / "projections.npz"
    receipt = tmp_path / "projection-receipt.json"
    source = {"sha256": {"train.json": "first dataset"}}
    np.savez(path, prompt_mean=np.array([0.25, -0.5]))
    pinned = digest(path)
    np.savez(path, prompt_mean=np.array([1.5, 2.0]))
    receipt.write_text(json.dumps(projection_identity(source, "first model") |
                                  {"projection_sha256": digest(path)}))
    with pytest.raises(RuntimeError, match="pinned training artifact"):
        load_projections(path, receipt, source, "first model", pinned)
