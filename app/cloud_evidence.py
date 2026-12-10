"""Persist native run evidence privately; never upload TLS certificate/key files."""
from __future__ import annotations

import os
from pathlib import Path


def persist(root: Path, run_id: str) -> str | None:
    name = os.environ.get("UMBRA_EVIDENCE_BUCKET")
    if not name:
        return None
    from google.cloud import storage
    bucket = storage.Client().bucket(name)
    run = root/"runs"/run_id
    selected = [run/name for name in (
        "receipt.json", "contract.json", "experiment.json", "web-result.json", "run.log",
        "party-0.log", "party-1.log", "party-2.log", "engine-pin.txt", "runtime-resources.json",
        "compiler-resources.json", "bundle/export-receipt.json", "bundle/public-weights.txt")]
    selected += [p for p in (run/"source-snapshot").rglob("*") if p.is_file()]
    selected += [p for p in (run/"bundle").glob("party-*/Player-Data/Input-P*-0") if p.is_file()]
    for path in selected:
        if path.exists():
            key = f"runs/{run_id}/{path.relative_to(run)}"
            bucket.blob(key).upload_from_filename(str(path), if_generation_match=0, timeout=60)
    return f"gs://{name}/runs/{run_id}/"
