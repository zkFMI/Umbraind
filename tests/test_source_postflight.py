"""Sealed MPC results must fail closed if their executable source drifts."""

from copy import deepcopy
import hashlib
import json

import pytest

from app.mpc.spdz_trial import source_postflight


def _sealed(tmp_path):
    source = tmp_path / "app" / "mpc" / "circuit.mpc"
    source.parent.mkdir(parents=True)
    source.write_text("original circuit\n")
    manifest = {"source_sha256": {"app/mpc/circuit.mpc": hashlib.sha256(source.read_bytes()).hexdigest()}}
    receipt = {"verdict": "smoke_only", "primary_metric": 1.0,
               "earliest_unresolved_gate": "independent confirmation"}
    return source, manifest, receipt


def test_unchanged_source_preserves_success_and_seal(tmp_path):
    _, manifest, receipt = _sealed(tmp_path)
    sealed = json.dumps(manifest, sort_keys=True)
    original = deepcopy(receipt)
    source_postflight(tmp_path, manifest, receipt)
    assert receipt == original
    assert json.dumps(manifest, sort_keys=True) == sealed


@pytest.mark.parametrize("successful_verdict", ["smoke_only", "diagnostic_only"])
def test_changed_source_invalidates_success_metric_without_resealing(tmp_path, successful_verdict):
    source, manifest, receipt = _sealed(tmp_path)
    receipt["verdict"] = successful_verdict
    sealed = json.dumps(manifest, sort_keys=True)
    source.write_text("changed circuit\n")
    source_postflight(tmp_path, manifest, receipt)
    assert receipt["verdict"] == "blocked"
    assert receipt["primary_metric"] is None
    assert receipt["earliest_unresolved_gate"] == "source changed during execution"
    assert receipt["source_postflight_changed"] == ["app/mpc/circuit.mpc"]
    assert json.dumps(manifest, sort_keys=True) == sealed


def test_missing_source_invalidates_success_metric(tmp_path):
    source, manifest, receipt = _sealed(tmp_path)
    source.unlink()
    source_postflight(tmp_path, manifest, receipt)
    assert receipt["verdict"] == "blocked"
    assert receipt["primary_metric"] is None
    assert receipt["source_postflight_changed"] == ["app/mpc/circuit.mpc"]
