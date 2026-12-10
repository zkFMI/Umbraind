"""Outcome-first runner adapted from zkFMI's contract/receipt and engine pinning.

See docs/ZKFMI_REUSE.md. Never starts a different protocol or model on failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import math

STAGE = "RUN_ROUGH_END_TO_END_AND_OBSERVE_FINAL_METRIC"
HEADER_SHA = "ccc7d6a496423ead58a3fc44f66a17f7fc692928395821bc546add38cefe58aa"
ARTIFACTS = ("Networking/ssl_sockets.h", "libSPDZ.so", "malicious-shamir-party.x")


def prepare_gelu_bundle(root: Path, output: Path, manifest: dict) -> dict:
    fixture_path = root / manifest["gelu_fixture"]
    if digest(fixture_path) != manifest["gelu_fixture_sha256"]:
        raise RuntimeError("GELU benchmark fixture changed")
    fixture = json.loads(fixture_path.read_text())
    rows, width = fixture["rows"], fixture["width"]
    if fixture.get("public_synthetic") is not True or (rows, width) != (8, 2048):
        raise RuntimeError("GELU benchmark requires its declared public full-width fixture")
    for field in ("gate", "up", "expected"):
        if len(fixture[field]) != rows * width or not all(math.isfinite(x) for x in fixture[field]):
            raise RuntimeError("Invalid GELU benchmark values")
    bundle = output / "bundle"
    bundle.mkdir()
    for party in range(3):
        (bundle / f"party-{party}/Player-Data").mkdir(parents=True)
    (bundle / "party-0/Player-Data/Input-P0-0").write_text(
        "\n".join(format(x, ".17g") for field in ("gate", "up") for x in fixture[field]) + "\n")
    (bundle / "public-weights.txt").write_text(
        "\n".join(str(round(x * 2**24)) for x in fixture["expected"]) + "\n")
    exported = {"benchmark_component": "gelu-batching", "public_synthetic": True,
                "rows": rows, "width": width, "batch_rows": 4, "fraction_bits": 24,
                "fixture_sha256": digest(fixture_path)}
    (bundle / "export-receipt.json").write_text(json.dumps(exported, indent=2))
    return exported


def prepare_softmax_bundle(root: Path, output: Path, manifest: dict) -> dict:
    path = root / manifest["softmax_fixture"]
    if digest(path) != manifest["softmax_fixture_sha256"]:
        raise RuntimeError("Softmax fixture changed")
    fixture = json.loads(path.read_text())
    if fixture.get("public_synthetic") is not True or (fixture["rows"], fixture["width"]) != (16, 584):
        raise RuntimeError("Unexpected full-width softmax fixture")
    for field in ("scores", "expected"):
        if len(fixture[field]) != 16 * 584 or not all(math.isfinite(x) for x in fixture[field]):
            raise RuntimeError("Invalid softmax fixture values")
    bundle = output / "bundle"
    bundle.mkdir()
    for party in range(3):
        (bundle / f"party-{party}/Player-Data").mkdir(parents=True)
    (bundle / "party-0/Player-Data/Input-P0-0").write_text(
        "\n".join(format(x, ".17g") for x in fixture["scores"]) + "\n")
    (bundle / "public-weights.txt").write_text(
        "\n".join(str(round(x * 2**24)) for x in fixture["expected"]) + "\n")
    exported = {"benchmark_component": "softmax-mask", "public_synthetic": True,
                "rows": 16, "width": 584, "batch_rows": 16, "fraction_bits": 24,
                "fixture_sha256": digest(path), "positions": fixture["positions"]}
    (bundle / "export-receipt.json").write_text(json.dumps(exported, indent=2))
    return exported


def prepare_numerics_bundle(root: Path, output: Path, manifest: dict) -> dict:
    fixture_path = root / manifest["numerics_fixture"]
    if digest(fixture_path) != manifest["numerics_fixture_sha256"]:
        raise RuntimeError("Numerical diagnostic fixture changed after sealing")
    fixture = json.loads(fixture_path.read_text())
    if fixture.get("public_synthetic") is not True:
        raise RuntimeError("Numerical diagnostics require declared public synthetic data")
    cases, width = fixture["cases"], fixture["width"]
    if not 1 <= len(cases) <= 8 or width not in (256, 640):
        raise RuntimeError("Unsupported numerical diagnostic population")
    bundle = output / "bundle"
    bundle.mkdir()
    lines = []
    for case in cases:
        for field in ("input", "expected"):
            values = case[field]
            if len(values) != width or not all(math.isfinite(x) for x in values):
                raise RuntimeError("Malformed numerical diagnostic fixture")
            lines.extend(str(round(x * 2**24)) for x in values)
    (bundle / "public-weights.txt").write_text("\n".join(lines) + "\n")
    for party in range(3):
        (bundle / f"party-{party}/Player-Data").mkdir(parents=True)
    exported = {"diagnostic": "numerics", "public_synthetic": True,
                "case_names": [c["name"] for c in cases], "width": width,
                "fraction_bits": 24, "fixture_sha256": digest(fixture_path)}
    (bundle / "export-receipt.json").write_text(json.dumps(exported, indent=2))
    return exported


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_postflight(root: Path, manifest: dict, receipt: dict) -> None:
    """Invalidate a result if its sealed source is absent or differs at completion."""
    changed = []
    for relative, expected in manifest["source_sha256"].items():
        try:
            unchanged = digest(root / relative) == expected
        except OSError:
            unchanged = False
        if not unchanged:
            changed.append(relative)
    if changed:
        receipt["verdict"] = "blocked"
        receipt["primary_metric"] = None
        receipt["earliest_unresolved_gate"] = "source changed during execution"
        receipt["source_postflight_changed"] = changed


def execute(root: Path, experiment: Path) -> dict:
    manifest = json.loads(experiment.read_text())
    contract_file = manifest.get("contract_file", "mp-spdz-contract.json")
    if contract_file not in ("mp-spdz-contract.json", "mp-spdz-performance-contract.json", "mp-spdz-split-contract.json", "mp-spdz-confidential-credit-contract.json", "mp-spdz-confidential-credit-recheck-contract.json", "mp-spdz-live-credit-contract.json", "mp-spdz-open-model-contract.json"):
        raise RuntimeError("Unknown outcome-first contract")
    contract_path = root / contract_file
    contract = json.loads(contract_path.read_text())
    open_model = contract_file == "mp-spdz-open-model-contract.json"
    performance = manifest.get("benchmark_component") in ("gelu-batching", "softmax-mask")
    softmax_performance = manifest.get("benchmark_component") == "softmax-mask"
    split_head = manifest.get("architecture") == "owner-local18-head-dp"
    split_last = manifest.get("architecture") == "owner-local17-last-layer-dp"
    split_learned = manifest.get("architecture") == "owner-local18-learned-fusion-dp"
    confidential_credit = manifest.get("architecture") == "secret-target-ref-sysprompt-p0-reveal"
    split = split_head or split_last or split_learned or confidential_credit
    if (split_head or split_last or split_learned) != (contract_file == "mp-spdz-split-contract.json"):
        raise RuntimeError("Split head must use its declared architecture contract")
    if confidential_credit != (contract_file in ("mp-spdz-confidential-credit-contract.json", "mp-spdz-confidential-credit-recheck-contract.json", "mp-spdz-live-credit-contract.json", "mp-spdz-open-model-contract.json")):
        raise RuntimeError("Confidential credit architecture must use its declared contract")
    if performance != (contract_file == "mp-spdz-performance-contract.json"):
        raise RuntimeError("Component performance must use its separate declared contract")
    numerics = manifest.get("diagnostic_numerics", False)
    compile_only = manifest.get("diagnostic_compile", False)
    reference_format = manifest.get("diagnostic_reference_format", False)
    policy_probe = manifest.get("diagnostic_open_policy", False)
    diagnostic = compile_only or numerics or reference_format or policy_probe
    if policy_probe and not open_model:
        raise RuntimeError("Policy diagnostic requires the open-model research contract")
    if sum(bool(x) for x in (numerics, compile_only, reference_format, policy_probe)) > 1:
        raise RuntimeError("Select exactly one diagnostic")
    if performance and diagnostic:
        raise RuntimeError("A new performance candidate is not a diagnostic of an earlier model run")
    stage = "DIAGNOSE_RECORDED_OUTCOME" if diagnostic else STAGE
    backend = manifest.get("runtime_backend", "docker")
    if backend not in ("docker", "native-processes"):
        raise RuntimeError("Unknown runtime backend; no fallback")
    native_processes = backend == "native-processes"
    if native_processes and (
            contract_file != "mp-spdz-live-credit-contract.json"
            or not manifest.get("live_credit_case")
            or backend not in contract.get("runtime_backends", [])):
        raise RuntimeError("Native processes require the declared live deployment contract")
    engine = contract.get("runtime_engine", "malicious-shamir")
    model_profile = contract.get("model_profile", "legacy-fusion")
    if model_profile not in ("legacy-fusion", "official-270m", "open-frozen"):
        raise RuntimeError("Unsupported model profile; no model fallback")
    if (model_profile == "open-frozen") != open_model:
        raise RuntimeError("Open models require their separate research contract")
    if open_model and (manifest.get("open_model") not in contract["models"]
            or manifest.get("training_seed") != contract["training_seed"]
            or manifest.get("holdout_seed") != contract["holdout_seed"]
            or manifest.get("case_ids") != contract["case_ids"]
            or manifest.get("checkpoint_revision") != manifest["open_model"]["revision"]):
        raise RuntimeError("Open model, corpus or revision differs from the sealed contract")
    rough_command = "internal:gemma-official" if model_profile == "official-270m" else "internal:gemma-fusion"
    if performance:
        rough_command = "internal:gemma-softmax-performance" if softmax_performance else "internal:gemma-gelu-performance"
    if split_head:
        rough_command = "internal:gemma-split-head-dp"
    if split_last:
        rough_command = "internal:gemma-split-last-dp"
    if split_learned:
        rough_command = "internal:gemma-learned-fusion-dp"
    if confidential_credit:
        rough_command = "internal:gemma-confidential-credit"
    if open_model:
        rough_command = "internal:open-model-integer-yen"
    configurations = {
        "malicious-shamir": (7, 2, "malicious-shamir-party.x", ["-F", "192"], ["-N", "7", "-T", "2", "-lgp", "193"]),
        # MATMULSM dependency analysis is budget-limited without -M; large
        # matrix views can otherwise be reordered across their input stores.
        "spdz-wise": (3, 1, "sy-rep-ring-party.x", ["-R", "128", "-M", "-v"], ["-R", "128"]),
    }
    if engine not in configurations:
        raise RuntimeError("Unsupported engine; no protocol fallback")
    parties, threshold, binary, compile_options, runtime_options = configurations[engine]
    if (manifest["contract_sha256"] != digest(contract_path)
            or manifest["contract_id"] != contract["contract_id"]
            or manifest["closed_plan"] != [stage]
            or manifest["rough_command"] != rough_command
            or contract["compute_parties"] != parties or contract["corrupt_threshold"] != threshold):
        raise RuntimeError("Closed result-first preflight failed")
    if diagnostic:
        parent_path = Path(manifest["parent_receipt"])
        if digest(parent_path) != manifest["parent_receipt_sha256"]:
            raise RuntimeError("Diagnostic parent receipt changed")
        parent = json.loads(parent_path.read_text())
        if parent["verdict"] not in ("blocked", "rejected") or parent["contract_sha256"] != digest(contract_path):
            raise RuntimeError("Diagnostics require a recorded failed whole-candidate outcome")
        ledger_path = root / "runs/ledger.jsonl"
        prior = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
        if sum(r.get("parent_receipt_sha256") == manifest["parent_receipt_sha256"] for r in prior) >= 3:
            raise RuntimeError("Three diagnostics used; seal a new whole candidate")
    for path, expected in manifest["source_sha256"].items():
        if digest(root / path) != expected:
            raise RuntimeError(f"Source changed after sealing: {path}")
    run_id = manifest["experiment_id"]
    if not re.fullmatch(r"[a-z0-9-]+", run_id):
        raise ValueError("Invalid experiment ID")
    output = root / "runs" / run_id
    output.mkdir(parents=True, exist_ok=False)  # atomic claim, then immediate execution
    shutil.copy2(contract_path, output / "contract.json")
    shutil.copy2(experiment, output / "experiment.json")
    for relative, expected in manifest["source_sha256"].items():
        snapshot = output / "source-snapshot" / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, snapshot)
        if digest(snapshot) != expected:
            raise RuntimeError(f"Source changed while snapshotting: {relative}")
    started = time.time()
    receipt = {"experiment_id": run_id, "contract_id": contract["contract_id"],
               "contract_sha256": digest(contract_path), "manifest_sha256": digest(experiment),
               "stage": stage, "verdict": "blocked", "primary_metric": None,
               "phase_seconds": {}}
    if diagnostic:
        receipt["parent_receipt_sha256"] = manifest["parent_receipt_sha256"]
    log = (output / "run.log").open("w", buffering=1)
    def run(args, **kwargs):
        print("COMMAND", " ".join(map(str, args)), file=log, flush=True)
        return subprocess.run(list(map(str, args)), check=True, stdout=log, stderr=subprocess.STDOUT, **kwargs)
    image = manifest["image_id"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise RuntimeError("An immutable engine image ID is required")
    containers = []
    network = run_id
    network_created = False
    try:
        if policy_probe:
            from app.mpc.open_model_export import diagnose_policy
            result = diagnose_policy(root, output, manifest)
            receipt.update(verdict="diagnostic_only",primary_metric=None,
                           policy_diagnostic=result,
                           policy_diagnostic_sha256=digest(output/"policy-diagnostic.json"),
                           earliest_unresolved_gate="SmolLM2 policy encoder adaptation")
            return receipt
        if reference_format:
            receipt["earliest_unresolved_gate"] = "official-model task quality; plaintext format diagnostic only"
            run([manifest["python"], "-m", "app.mpc.official_format_probe", output / "format-result.json",
                 "--parent", manifest["parent_receipt"], "--revision", manifest["checkpoint_revision"]],
                cwd=root, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                               "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"})
            result = json.loads((output / "format-result.json").read_text())
            if result["diagnostic"] != "official_chat_format" or result["mpc_executed"] is not False:
                raise RuntimeError("Invalid reference-only diagnostic result")
            receipt.update(verdict="diagnostic_only", primary_metric=None, format_result=result,
                           format_result_sha256=digest(output / "format-result.json"))
            return receipt
        receipt["earliest_unresolved_gate"] = "engine pin"
        pin_command = "cd /opt/MP-SPDZ && sha256sum -c .pqc-tls.sha256 && cat .pqc-tls.sha256"
        if engine == "spdz-wise":
            pin_command += " && sha256sum -c .umbra-sy.sha256 && cat .umbra-sy.sha256 && cat .umbra-upstream-revision"
        if native_processes:
            from app.mpc import native_process_runtime
            pin = native_process_runtime.pin(pin_command)
        else:
            pin = subprocess.check_output(["docker", "run", "--rm", "--entrypoint", "/bin/bash", image, "-lc", pin_command], text=True)
        receipt["runtime_backend"] = backend
        receipt["cloud_revision"] = os.environ.get("K_REVISION")
        if HEADER_SHA + "  " + ARTIFACTS[0] not in pin:
            raise RuntimeError("zkFMI pinned hybrid TLS adapter mismatch")
        (output / "engine-pin.txt").write_text(pin)
        receipt["engine_image"] = image
        receipt["runtime_engine"] = engine
        receipt["compute_parties"] = parties
        receipt["engine_pin_sha256"] = digest(output / "engine-pin.txt")
        receipt["earliest_unresolved_gate"] = "official model export"
        phase_started = time.monotonic()
        if open_model:
            from app.mpc.open_model_export import prepare
            prepare(root, output, manifest)
            receipt["phase_seconds"]["open_model_encode_train_export"] = time.monotonic() - phase_started
        elif confidential_credit and manifest.get("live_credit_case"):
            if contract_file != "mp-spdz-live-credit-contract.json":
                raise RuntimeError("Live integer-yen inputs require the live contract")
            from app.mpc.confidential_live import prepare
            prepare(root, output, manifest)
            receipt["phase_seconds"]["frozen_270m_encode_and_export"] = time.monotonic() - phase_started
        elif confidential_credit and manifest.get("reuse_confidential_source"):
            from app.mpc.confidential_credit_recheck import prepare
            prepare(root, output, manifest)
            receipt["phase_seconds"]["verify_and_reuse_confidential_inputs"] = time.monotonic() - phase_started
        elif split:
            exporter = "app.mpc.split_last_export" if split_last else "app.mpc.split_head_export"
            if split_learned:
                exporter = "app.mpc.learned_fusion_export"
            if confidential_credit:
                exporter = "app.mpc.confidential_credit_export"
            export_command = [manifest["python"], "-m", exporter, output / "bundle",
                              "--revision", manifest["checkpoint_revision"], "--epsilon", manifest.get("epsilon_example", "none")]
            if split_last:
                export_command.extend(["--slots", manifest["slots_per_owner"]])
            elif manifest.get("score_calibration"):
                export_command.extend(["--calibration", manifest["score_calibration"]])
            if split_head and manifest.get("verbalizer"):
                export_command.extend(["--verbalizer", manifest["verbalizer"]])
            for case_id in manifest["case_ids"]:
                export_command.extend(["--case", case_id])
            run(export_command, cwd=root,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                     "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"})
            receipt["phase_seconds"]["model_load_local_front_and_export"] = time.monotonic() - phase_started
        elif performance:
            if softmax_performance:
                prepare_softmax_bundle(root, output, manifest)
            else:
                prepare_gelu_bundle(root, output, manifest)
            receipt["phase_seconds"]["prepare_public_component_fixture"] = time.monotonic() - phase_started
        elif numerics:
            prepare_numerics_bundle(root, output, manifest)
            receipt["phase_seconds"]["prepare_public_numerics_fixture"] = time.monotonic() - phase_started
        else:
            export_command = [manifest["python"], "-m", "app.mpc.spdz_export", output / "bundle", "--mode", "fusion", "--compute-parties", parties]
            if model_profile == "official-270m" and not numerics:
                export_command = [manifest["python"], "-m", "app.mpc.official_spdz_export", output / "bundle", "--case", manifest.get("case_id", "horizon-balloon"), "--fraction-bits", manifest.get("fraction_bits", 24)]
                if "prompt_style" in manifest:
                    export_command.extend(["--prompt-style", manifest["prompt_style"]])
                if manifest.get("require_reference_quality"):
                    export_command.append("--require-reference-quality")
            if "reuse_bundle" in manifest:
                source = Path(manifest["reuse_bundle"])
                source_receipt = source / "export-receipt.json"
                if digest(source_receipt) != manifest["reuse_bundle_receipt_sha256"]:
                    raise RuntimeError("Reused official export receipt changed")
                cached = json.loads(source_receipt.read_text())
                if (model_profile != "official-270m" or cached["case_id"] != manifest["case_id"]
                        or cached["fraction_bits"] != manifest["fraction_bits"]
                        or cached["exporter"]["sha256"] != digest(root / "app/mpc/official_spdz_export.py")):
                    raise RuntimeError("Reused official export does not match the sealed candidate")
                files = {**cached["inputs"], "public-weights.txt": cached["public_weights_sha256"],
                         "input-layout.json": cached["input_layout_sha256"]}
                (output / "bundle").mkdir()
                for relative, expected in files.items():
                    destination = output / "bundle" / relative
                    if Path(relative).is_absolute() or ".." in Path(relative).parts:
                        raise RuntimeError("Invalid cached artifact path")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / relative, destination)
                    if digest(destination) != expected:
                        raise RuntimeError(f"Reused official artifact changed: {relative}")
                shutil.copy2(source_receipt, output / "bundle/export-receipt.json")
                receipt["reused_export_receipt_sha256"] = manifest["reuse_bundle_receipt_sha256"]
                receipt["phase_seconds"]["verify_and_copy_existing_export"] = time.monotonic() - phase_started
            else:
                run(export_command, cwd=root,
                    env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"})
                receipt["phase_seconds"]["model_load_local_front_and_export"] = time.monotonic() - phase_started
        bundle = output / "bundle"
        exported = json.loads((bundle / "export-receipt.json").read_text())
        receipt["export"] = exported
        if model_profile in ("official-270m", "open-frozen") and not numerics and not performance:
            if exported["checkpoint_revision"] != manifest["checkpoint_revision"]:
                raise RuntimeError("Official checkpoint changed after sealing")
            if not split and not exported["mpc_sequence_within_limit"]:
                raise RuntimeError("Full evidence exceeds the declared circuit sequence limit; no truncation")
        programs = output / "Programs"
        for folder in ("Bytecode", "Schedules", "Public-Input", "Source"):
            (programs / folder).mkdir(parents=True)
        source_name, program_args = "umbra_gemma", [6, 6, 12]
        if confidential_credit:
            source_name = "gemma_confidential_credit_yen" if manifest.get("live_credit_case") or open_model else "gemma_confidential_credit"
            channel = exported["dp_channel"]
            program_args = [exported["case_count"], channel["same_class_weight"], channel["each_other_class_weight"]]
        elif split_learned:
            source_name = "gemma_learned_fusion"
            channel = exported["dp_channel"]
            program_args = [exported["case_count"], channel["same_class_weight"], channel["each_other_class_weight"]]
        elif split_last:
            source_name = "gemma_split_last"
            channel = exported["dp_channel"]
            program_args = [exported["case_count"], exported["slots_per_owner"], channel["same_class_weight"], channel["each_other_class_weight"]]
        elif split_head:
            source_name = "gemma_split_head"
            channel = exported["dp_channel"]
            program_args = [exported["case_count"], channel["same_class_weight"], channel["each_other_class_weight"]]
            if manifest.get("score_calibration") == "contextual":
                program_args.append("contextual-calibration")
        elif performance:
            source_name = "gemma_softmax_benchmark" if softmax_performance else "gemma_gelu_benchmark"
            program_args = [exported["rows"], exported["width"], exported["batch_rows"]]
        elif numerics:
            source_name = "gemma_numerics_probe"
            program_args = [len(exported["case_names"]), exported["width"]]
        elif model_profile == "official-270m":
            source_name = "gemma_official"
            program_args = [*exported["party_lengths"], exported["fraction_bits"]]
            if contract.get("public_synthetic_conformance"):
                program_args.append("public-synthetic-conformance")
        program_name = source_name + "-" + "-".join(map(str, program_args))
        shutil.copy2(root / f"app/mpc/{source_name}.mpc", programs / f"Source/{source_name}.mpc")
        if model_profile in ("official-270m", "open-frozen"):
            shutil.copy2(root / "app/mpc/gemma_numerics.py", programs / "Source/gemma_numerics.py")
        shutil.copy2(bundle / "public-weights.txt", programs / "Public-Input" / program_name)
        if model_profile == "official-270m" and contract.get("public_synthetic_conformance") and not numerics and not performance:
            reference_logits = exported["reference_logits"]
            if len(reference_logits) != 4 or not all(math.isfinite(x) for x in reference_logits):
                raise RuntimeError("Invalid public synthetic reference")
            with (programs / "Public-Input" / program_name).open("a") as stream:
                stream.write("\n".join(str(round(x * 2**exported["fraction_bits"])) for x in reference_logits) + "\n")
        receipt["combined_public_input_sha256"] = digest(programs / "Public-Input" / program_name)
        os.chmod(output, 0o755)
        # The inherited image user needs to write compiler artifacts; synthetic
        # private inputs remain mounted only in their respective party containers.
        for folder in (programs, *programs.iterdir()):
            os.chmod(folder, 0o777)
        receipt["earliest_unresolved_gate"] = "compile complete declared circuit"
        phase_started = time.monotonic()
        if native_processes:
            compiler_evidence = native_process_runtime.compile_program(output, source_name, program_args, compile_options, log)
            receipt["phase_seconds"]["compile"] = time.monotonic() - phase_started
            (output / "compiler-resources.json").write_text(json.dumps(compiler_evidence, indent=2))
            receipt["compiler_resources_sha256"] = digest(output / "compiler-resources.json")
            if compiler_evidence["exit_code"]:
                raise RuntimeError(f"Native compiler exited {compiler_evidence['exit_code']}; evidence retained")
        else:
            compiler_name = f"{run_id}-compiler"
            compiler_command = ["docker", "run", "--name", compiler_name, "--memory", "64g", "--memory-swap", "64g",
                                "--entrypoint", "/bin/bash", "-v", f"{programs}:/opt/MP-SPDZ/Programs", image,
                                "-lc", f"cd /opt/MP-SPDZ && ./compile.py {' '.join(compile_options)} Programs/Source/{source_name}.mpc {' '.join(map(str, program_args))}"]
            print("COMMAND", " ".join(map(str, compiler_command)), file=log, flush=True)
            memory_samples = []
            compiler = subprocess.Popen(compiler_command, stdout=log, stderr=subprocess.STDOUT)
            while compiler.poll() is None:
                sample = subprocess.run(["docker", "exec", compiler_name, "cat",
                                         "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.peak",
                                         "/sys/fs/cgroup/memory.max"], text=True, capture_output=True)
                if sample.returncode == 0:
                    values = sample.stdout.split()
                    available = next((line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                      if line.startswith("MemAvailable:")), None)
                    memory_samples.append({"elapsed_seconds": time.monotonic() - phase_started,
                                           "current_bytes": int(values[0]), "peak_bytes": int(values[1]),
                                           "limit_bytes": int(values[2]),
                                           "host_available_kib": int(available) if available is not None else None})
                try:
                    compiler.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            receipt["phase_seconds"]["compile"] = time.monotonic() - phase_started
            state = json.loads(subprocess.check_output(["docker", "inspect", "--format", "{{json .State}}", compiler_name], text=True))
            compiler_evidence = {"exit_code": compiler.returncode, "state": state,
                                 "memory_limit_gib": 64, "samples": memory_samples,
                                 "observed_peak_is_lower_bound": True}
            (output / "compiler-resources.json").write_text(json.dumps(compiler_evidence, indent=2))
            receipt["compiler_resources_sha256"] = digest(output / "compiler-resources.json")
            # Retain the terminated compiler until after its state and samples are saved.
            subprocess.run(["docker", "rm", compiler_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if compiler.returncode:
                raise RuntimeError(f"Compiler exited {compiler.returncode}; resource evidence retained")
        schedule = programs / "Schedules" / f"{program_name}.sch"
        receipt["schedule_sha256"] = digest(schedule)
        compiler_output = (output / "run.log").read_text()
        receipt["compiler_memory_order_warning"] = "Order of memory instructions" in compiler_output
        if receipt["compiler_memory_order_warning"]:
            raise RuntimeError("Compiler cannot guarantee memory ordering; native execution was not launched")
        requirements_text = compiler_output.rsplit("Program requires at most:", 1)[-1]
        requirements = re.findall(r"^\s*(\d+) ([^\n]+?)\s*$", requirements_text, re.MULTILINE)
        receipt["compiler_requirements"] = {name: int(value) for value, name in requirements}
        receipt["compiler_requirements_text"] = requirements_text.strip()
        if compile_only:
            receipt.update(verdict="diagnostic_only", earliest_unresolved_gate="complete native original-model execution and fidelity")
            return receipt
        receipt["earliest_unresolved_gate"] = f"{parties} real MPC parties"
        if native_processes:
            certs = output / "certs"
            certs.mkdir()
            native_process_runtime.copy_certificates(certs)
            receipt["memory_limit_gib_per_party"] = None
            (output / "resource-limits.json").write_text(json.dumps({
                "enforcement": "Shared Cloud Run container limit", "per_party_limit": None,
                "reason": "Child processes share the declared instance resources; not separate hosts"
            }, indent=2))
            phase_started = time.monotonic()
            exits, states = native_process_runtime.run_parties(
                output, bundle, programs, certs, binary, runtime_options, parties, program_name, log)
            receipt["runtime_resources_sha256"] = digest(output / "runtime-resources.json")
        else:
            # Only public peer certificates are shared; each node receives its own
            # private TLS key from the existing zkFMI demo image.
            certs = output / "certs"
            certs.mkdir()
            os.chmod(certs, 0o777)
            run(["docker", "run", "--rm", "--user", "0", "--entrypoint", "/bin/bash", "-v", f"{certs}:/certs", image,
                 "-lc", "cp /opt/MP-SPDZ/Player-Data/P*.pem /opt/MP-SPDZ/Player-Data/P*.key /certs/ && "
                 f"chown {os.getuid()}:{os.getgid()} /certs/* && chmod 600 /certs/*.key && chmod 644 /certs/*.pem"])
            run(["docker", "network", "create", "--internal", network])
            network_created = True
            hosts = output / "hosts"
            hosts.write_text("\n".join(f"{run_id}-p{i}" for i in range(parties)) + "\n")
            # Bound the campaign on its shared 234 GiB host. Never allow a vector
            # circuit to consume other projects' memory through unrestricted peers.
            memory_gib = min(64, 192 // parties)
            if performance or split:
                memory_gib = 8
            if split_last:
                memory_gib = 32
            receipt["memory_limit_gib_per_party"] = memory_gib
            (output / "resource-limits.json").write_text(json.dumps({
                "memory_gib_per_party": memory_gib,
                "swap_allowed": False,
                "applied_at": "container launch",
                "reason": "Contain each party on the shared host; OOM is a failed run",
            }, indent=2))
            phase_started = time.monotonic()
            for party in range(parties):
                data = bundle / f"party-{party}/Player-Data"
                for cert in certs.glob("*.pem"):
                    shutil.copy2(cert, data / cert.name)
                shutil.copy2(certs / f"P{party}.key", data / f"P{party}.key")
                os.chmod(data, 0o777)
                name = f"{run_id}-p{party}"
                containers.append(name)
                run(["docker", "run", "-d", "--user", f"{os.getuid()}:{os.getgid()}", "--name", name, "--network", network,
                     "--memory", f"{memory_gib}g", "--memory-swap", f"{memory_gib}g",
                     "--entrypoint", "/bin/bash", "-v", f"{data}:/opt/MP-SPDZ/Player-Data",
                     "-v", f"{programs}:/opt/MP-SPDZ/Programs:ro", "-v", f"{hosts}:/run/umbra-hosts:ro", image,
                     "-lc", f"cd /opt/MP-SPDZ && c_rehash Player-Data >/dev/null 2>&1 && exec ./{binary} {' '.join(runtime_options)} -ip /run/umbra-hosts -OF . {party} {program_name}"])
            if performance or split:
                samples = []
                while True:
                    observation = {"elapsed_seconds": time.monotonic() - phase_started, "parties": []}
                    running = False
                    for party, name in enumerate(containers):
                        state = json.loads(subprocess.check_output(
                            ["docker", "inspect", "--format", "{{json .State}}", name], text=True))
                        running |= state["Running"]
                        if state["Running"]:
                            sample = subprocess.run(["docker", "exec", name, "cat", "/sys/fs/cgroup/memory.current",
                                                     "/sys/fs/cgroup/memory.peak"], text=True, capture_output=True)
                            if sample.returncode == 0:
                                current, peak = map(int, sample.stdout.split())
                                observation["parties"].append({"party": party, "current_bytes": current, "peak_bytes": peak})
                    samples.append(observation)
                    if not running:
                        break
                    time.sleep(1)
                resources_path = output / "runtime-resources.json"
                resources_path.write_text(json.dumps({"samples": samples, "observed_peak_is_lower_bound": True}, indent=2))
                receipt["runtime_resources_sha256"] = digest(resources_path)
                receipt["observed_peak_bytes_per_party"] = {
                    str(p): max((s["peak_bytes"] for row in samples for s in row["parties"] if s["party"] == p), default=None)
                    for p in range(parties)}
            exits, states = [], []
            for party, name in enumerate(containers):
                code = subprocess.check_output(["docker", "wait", name], text=True).strip()
                exits.append(int(code))
                (output / f"party-{party}.log").write_bytes(subprocess.check_output(["docker", "logs", name], stderr=subprocess.STDOUT))
                state = json.loads(subprocess.check_output(["docker", "inspect", "--format", "{{json .State}}", name], text=True))
                states.append({key: state[key] for key in ("OOMKilled", "ExitCode", "Error", "StartedAt", "FinishedAt")})
        receipt["party_exit_codes"] = exits
        receipt["party_states"] = states
        receipt["phase_seconds"]["secure_execution_including_preprocessing_and_startup"] = time.monotonic() - phase_started
        receipt["party_log_sha256"] = {str(i): digest(output / f"party-{i}.log") for i in range(parties)}
        logs = [(output / f"party-{party}.log").read_text() for party in range(parties)]
        receipt["native_benchmarks"] = {}
        for party, party_log in enumerate(logs):
            metrics = {}
            for key, pattern in (
                ("time_seconds_including_preprocessing", r"^Time = ([0-9.eE+-]+) seconds"),
                ("party_data_sent_MB", r"^Data sent = ([0-9.eE+-]+) MB"),
                ("global_data_sent_MB", r"^Global data sent = ([0-9.eE+-]+) MB"),
            ):
                found = re.findall(pattern, party_log, re.MULTILINE)
                value = float(found[0]) if len(found) == 1 else None
                metrics[key] = value if value is not None and math.isfinite(value) and value >= 0 else None
            receipt["native_benchmarks"][str(party)] = metrics
        if confidential_credit:
            cls_results = re.findall(r"^UMBRA_DECISION_CLASS (\d+) ([0-3])$", logs[0], re.MULTILINE)
            logic_results = re.findall(r"^UMBRA_DECISION_LOGIC (\d+) ([01]) ([01]) ([01]) ([01]) ([01])$", logs[0], re.MULTILINE)
            if (any(exits)
                    or [int(i) for i, _ in cls_results] != list(range(exported["case_count"]))
                    or [int(i) for i, *_ in logic_results] != list(range(exported["case_count"]))
                    or any("UMBRA_DECISION_" in text for text in logs[1:])
                    or any(re.search(r"UMBRA_(?:DP_CLASS|CLASS|FIDELITY|LOGIT|COIN)", text) for text in logs)):
                raise RuntimeError("Missing, duplicate, foreign-recipient or undeclared confidential credit output")
            classes = ("continue", "need_info", "inconsistency", "infeasible")
            logic_names = (
                "balloon_in_horizon",
                "conditional_inflow_material",
                "instrument_overlap",
                "liquidity_gap_if_condition_fails",
                "liquidity_gap_unconditional",
            )
            observations = []
            for (c_idx, c_val), (l_idx, *l_vals), reference in zip(cls_results, logic_results, exported["cases"], strict=True):
                released_cls = classes[int(c_val)]
                released_logic_bits = [int(b) for b in l_vals]
                released_logic_codes = [logic_names[m] for m, b in enumerate(released_logic_bits) if b]
                observations.append({
                    "case_id": reference["case_id"],
                    "group": reference.get("group", "authored"),
                    "authored_class": reference["authored_class"],
                    "released_class": released_cls,
                    "released_class_match": released_cls == reference["authored_class"],
                    "authored_logic_bits": reference["authored_logic_bits"],
                    "released_logic_bits": released_logic_bits,
                    "released_logic_codes": released_logic_codes,
                    "released_logic_exact_match": released_logic_bits == reference["authored_logic_bits"],
                    "mpc_matches_fixed_reference": (
                        released_cls == reference["synthetic_fixed_class"]
                        and released_logic_bits == reference["synthetic_fixed_logic_bits"]
                    ),
                })
            decision_acc = sum(x["released_class_match"] for x in observations) / len(observations)
            logic_acc = sum(x["released_logic_exact_match"] for x in observations) / len(observations)
            holdout_obs = [x for x in observations if x["group"] == "holdout"]
            authored_obs = [x for x in observations if x["group"] == "authored"]
            def group_accuracy(rows, field):
                return sum(x[field] for x in rows) / len(rows) if rows else None
            receipt.update(
                verdict="smoke_only",
                primary_metric=decision_acc,
                decision_accuracy_all_36=decision_acc,
                decision_accuracy_holdout_32=group_accuracy(holdout_obs, "released_class_match"),
                decision_accuracy_authored_4=group_accuracy(authored_obs, "released_class_match"),
                logic_exact_accuracy_all_36=logic_acc,
                logic_exact_accuracy_holdout_32=group_accuracy(holdout_obs, "released_logic_exact_match"),
                logic_exact_accuracy_authored_4=group_accuracy(authored_obs, "released_logic_exact_match"),
                mpc_fixed_reference_agreement=sum(x["mpc_matches_fixed_reference"] for x in observations) / len(observations),
                ablation_summary=exported["evaluation_summary"],
                confidential_credit_observations=observations,
                output_dp_parameter=exported["dp_channel"]["exact_privacy_parameter"],
                adoption_verdict="not_assessed; no user-defined adoption threshold",
                earliest_unresolved_gate="independent multi-organization deployment and real banking data remain unverified",
            )
            receipt["evaluation_case_count"] = len(observations)
            if len(observations) != 36:
                for prefix in ("decision_accuracy", "logic_exact_accuracy"):
                    receipt[prefix + "_all_cases"] = receipt.pop(prefix + "_all_36")
                    receipt.pop(prefix + "_holdout_32")
                    receipt.pop(prefix + "_authored_4")
            return receipt
        if split:
            results = re.findall(r"^UMBRA_DP_CLASS (\d+) ([0-3])$", logs[0], re.MULTILINE)
            if (any(exits) or [int(i) for i, _ in results] != list(range(exported["case_count"]))
                    or any("UMBRA_DP_CLASS" in text for text in logs[1:])
                    or any(re.search(r"UMBRA_(?:CLASS|FIDELITY|LOGIT|COIN)", text) for text in logs)):
                raise RuntimeError("Missing, duplicate, foreign-recipient or undeclared split output")
            classes = ("continue", "need_info", "inconsistency", "infeasible")
            observations = []
            for (index, value), reference in zip(results, exported["cases"], strict=True):
                observations.append({"case_id": reference["case_id"], "released_class": classes[int(value)],
                                     "group": reference.get("group", "authored"),
                                     "authored_class": reference["authored_class"],
                                     "released_match": classes[int(value)] == reference["authored_class"],
                                     "expected_dp_correct_probability": reference["expected_dp_correct_probability"]})
            expected_accuracy = sum(x["expected_dp_correct_probability"] for x in observations) / len(observations)
            receipt.update(verdict="smoke_only", primary_metric=expected_accuracy,
                           split_observations=observations,
                           observed_dp_authored_fraction=sum(x["released_match"] for x in observations) / len(observations),
                           output_dp_parameter=exported["dp_channel"]["exact_privacy_parameter"],
                           adoption_verdict="not_assessed; epsilon is a research example, no adoption threshold",
                           earliest_unresolved_gate="split utility/metadata/budget/integrity and independent operators remain unverified")
            return receipt
        if performance:
            label = "SOFTMAX" if softmax_performance else "GELU"
            observations = re.findall(r"^UMBRA_" + label + r"_(ERROR|PAIR) ([1-4]) ([0-9.eE+-]+)$", logs[0], re.MULTILINE)
            expected_keys = [("ERROR", str(i)) for i in (1, 2, 3, 4)] + [("PAIR", str(i)) for i in (1, 4)]
            if (any(exits) or [(a, b) for a, b, _ in observations] != expected_keys
                    or any(f"UMBRA_{label}_" in text for text in logs[1:])):
                raise RuntimeError("Invalid or foreign-recipient component output")
            errors = [{"kind": kind, "run": int(i), "max_abs_error": float(x)} for kind, i, x in observations]
            timers = {}
            for party, text in enumerate(logs):
                pairs = re.findall(r"^Time([1-4]) = ([0-9.eE+-]+) seconds", text, re.MULTILINE)
                if len(pairs) != 4 or sorted(k for k, _ in pairs) != ["1", "2", "3", "4"]:
                    raise RuntimeError("Missing or duplicate native phase timers")
                values = {k: float(x) for k, x in pairs}
                if not all(math.isfinite(x) and x > 0 for x in values.values()):
                    raise RuntimeError("Non-finite native performance observation")
                timers[str(party)] = values
            baseline = max(v["1"] + v["4"] for v in timers.values())
            candidate = max(v["2"] + v["3"] for v in timers.values())
            if not all(math.isfinite(e["max_abs_error"]) and e["max_abs_error"] >= 0 for e in errors):
                raise RuntimeError("Non-finite or invalid numerical observation")
            speedup = baseline / candidate
            receipt.update(component=manifest["benchmark_component"], component_errors=errors, native_phase_timers=timers,
                           speedup=speedup, primary_metric=speedup,
                           adoption_verdict="not_assessed; no user-defined adoption threshold",
                           verdict="smoke_only",
                           earliest_unresolved_gate="whole-model observations are not established by this kernel measurement")
            return receipt
        if numerics:
            outputs = re.findall(r"^UMBRA_NUMERIC (norm|exp) ([^\s]+) ([0-9.eE+-]+)$", logs[0], re.MULTILINE)
            if (any(exits) or len(outputs) != len(exported["case_names"]) + 9
                    or any("UMBRA_NUMERIC" in text for text in logs[1:])):
                raise RuntimeError("Missing, duplicate, foreign-party, or failed numerical diagnostic output")
            norm_cases = [case for op, case, _ in outputs if op == "norm"]
            exp_cases = [case for op, case, _ in outputs if op == "exp"]
            if (norm_cases != [str(i) for i in range(len(exported["case_names"]))]
                    or len(exp_cases) != 9 or len(set(exp_cases)) != 9):
                raise RuntimeError("Numerical diagnostic did not execute the exact declared operator cases")
            errors = [{"operator": op, "case": case, "max_abs_error": float(value)}
                      for op, case, value in outputs]
            limits = manifest["numerics_error_limits"]
            matched = all(math.isfinite(e["max_abs_error"]) and 0 <= e["max_abs_error"] <= limits[e["operator"]]
                          for e in errors)
            receipt.update(numerics_observations=errors, primary_metric=int(matched),
                           verdict="diagnostic_only" if matched else "rejected",
                           earliest_unresolved_gate="full declared original-model execution and numerical conformance")
            return receipt
        result = re.findall(r"UMBRA_CLASS\s+(\d+)", logs[0])
        if any(exits) or len(result) != 1 or any("UMBRA_CLASS" in text for text in logs[1:]):
            raise RuntimeError("Missing, duplicate, foreign-party, or failed MPC output")
        classes = ("continue", "need_info", "inconsistency", "infeasible")
        observed = classes[int(result[0])]
        matched = observed == exported["reference_class"] == exported["expected_class"]
        if model_profile == "official-270m" and contract.get("public_synthetic_conformance"):
            errors = re.findall(r"UMBRA_FIDELITY\s+([0-9.eE+-]+)", logs[0])
            if len(errors) != 1 or any("UMBRA_FIDELITY" in text for text in logs[1:]):
                raise RuntimeError("Missing or foreign-party numerical conformance output")
            error = float(errors[0])
            receipt["max_abs_logit_error"] = error
            receipt["numerical_conformance"] = math.isfinite(error) and 0 <= error <= contract["max_abs_logit_error"]
            matched = matched and receipt["numerical_conformance"]
        unresolved = "independent confirmation and application integration"
        if receipt.get("numerical_conformance") is False:
            unresolved = "original-model numerical conformance"
        elif observed != exported["reference_class"]:
            unresolved = "original-model reference class agreement"
        elif observed != exported["expected_class"]:
            unresolved = "authored task quality of the unchanged official model"
        receipt.update(primary_metric=int(matched), observed_class=observed,
                       reference_class_match=observed == exported["reference_class"],
                       authored_class_match=observed == exported["expected_class"],
                       verdict="smoke_only" if matched else "rejected", earliest_unresolved_gate=unresolved)
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        quality_path = output / "bundle/reference-quality.json"
        if quality_path.exists():
            quality = json.loads(quality_path.read_text())
            receipt.update(reference_quality=quality, reference_quality_sha256=digest(quality_path),
                           native_executed=bool(containers))
            if manifest.get("require_reference_quality") and not quality["matched_expected"]:
                receipt["earliest_unresolved_gate"] = "official-model authored task quality before native execution"
    finally:
        # The exporter and compiler execute files from the working tree, not
        # the source snapshot. A change after preflight must invalidate the
        # result rather than attach the old hashes to new computation.
        source_postflight(root, manifest, receipt)
        receipt["elapsed_seconds"] = round(time.time() - started, 3)
        receipt["prediction"] = manifest["point_prediction"]
        receipt["log_sha256"] = digest(output / "run.log")
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2))
        with (root / "runs/ledger.jsonl").open("a") as ledger:
            ledger.write(json.dumps(receipt) + "\n")
        log.close()
        # Natural completions only. Never terminate an in-progress party here.
        for name in containers:
            subprocess.run(["docker", "rm", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if network_created:
            subprocess.run(["docker", "network", "rm", network], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    result = execute(Path.cwd(), args.experiment.resolve())
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["verdict"] in ("smoke_only", "diagnostic_only") else 1)
