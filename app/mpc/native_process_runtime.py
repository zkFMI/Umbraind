"""Run the pinned MP-SPDZ executables inside a managed container.

Uses the same local-player arrangement as upstream Scripts/sy-rep-ring.sh and
run-common.sh. Separate processes/working directories are not independent hosts.
No changes to the protocol, compiler flags, circuit or output parsing.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import secrets
import shutil
import subprocess
import sys
import time

ENGINE = Path(os.environ.get("MP_SPDZ_ROOT", "/opt/MP-SPDZ"))


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin(command: str) -> str:
    return subprocess.check_output(["/bin/bash", "-lc", command], text=True)


def compile_program(output: Path, source: str, args: list, flags: list, log) -> dict:
    command = [sys.executable, str(ENGINE/"compile.py"), *flags,
               f"Programs/Source/{source}.mpc", *map(str, args)]
    print("COMMAND", " ".join(command), file=log, flush=True)
    started = time.monotonic()
    result = subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT)
    return {"exit_code": result.returncode, "execution_backend": "native-processes",
            "elapsed_seconds": time.monotonic()-started,
            "children_maxrss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "memory_enforcement": "Cloud Run container memory limit; not a per-child cgroup"}


def copy_certificates(destination: Path) -> None:
    # Retain the inherited synthetic protocol demo certificates. Never expose
    # these files through HTTP or copy them into public evidence objects.
    for pattern in ("P*.pem", "P*.key"):
        for path in (ENGINE/"Player-Data").glob(pattern):
            target = destination/path.name
            shutil.copy2(path, target)
            target.chmod(0o600 if target.suffix == ".key" else 0o644)


def run_parties(output: Path, bundle: Path, programs: Path, certs: Path,
                binary: str, flags: list, count: int, program: str, log) -> tuple[list[int], list[dict]]:
    port = 12000 + secrets.randbelow(40000)
    processes, streams, states = [], [], []
    for party in range(count):
        data = bundle/f"party-{party}/Player-Data"
        for path in certs.glob("*.pem"):
            shutil.copy2(path, data/path.name)
        shutil.copy2(certs/f"P{party}.key", data/f"P{party}.key")
        work = output/f"native-party-{party}"
        work.mkdir()
        (work/"Player-Data").symlink_to(data, target_is_directory=True)
        (work/"Programs").symlink_to(programs, target_is_directory=True)
        subprocess.run(["c_rehash", "Player-Data"], cwd=work, check=True,
                       stdout=subprocess.DEVNULL, stderr=log)
        command = [str(ENGINE/binary), *flags, "-h", "127.0.0.1", "-pn", str(port),
                   "-OF", ".", str(party), program]
        print("COMMAND", " ".join(command), file=log, flush=True)
        stream = (output/f"party-{party}.log").open("wb")
        streams.append(stream)
        process = subprocess.Popen(command, cwd=work, stdout=stream, stderr=subprocess.STDOUT)
        processes.append(process)
        states.append({"pid": process.pid, "StartedAt": datetime.now(timezone.utc).isoformat(),
                       "execution_backend": "native-processes", "OOMKilled": None, "Error": ""})
    exits = []
    for process, stream, state in zip(processes, streams, states, strict=True):
        code = process.wait()  # natural completion; no silent timeout/replacement
        stream.close()
        exits.append(code)
        state.update(ExitCode=code, FinishedAt=datetime.now(timezone.utc).isoformat())
    (output/"runtime-resources.json").write_text(json.dumps({
        "execution_backend": "native-processes", "states": states,
        "reference_script_sha256": {name: sha(ENGINE/name) for name in
                                    ("Scripts/sy-rep-ring.sh", "Scripts/run-common.sh")},
        "children_maxrss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "isolation": "Three processes in one Cloud Run instance; not independent operators",
    }, indent=2))
    return exits, states
