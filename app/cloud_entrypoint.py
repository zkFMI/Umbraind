"""Cloud Run ingress plus loopback-only native worker; no external SSH relay."""
from __future__ import annotations

import os
import subprocess
import sys


def main():
    env = {**os.environ, "UMBRA_MPC_BACKEND": "native-processes",
           "UMBRA_NATIVE_URL": "http://127.0.0.1:8766"}
    subprocess.Popen([sys.executable, "-m", "uvicorn", "app.native_worker:app",
                      "--host", "127.0.0.1", "--port", "8766"], env=env)
    os.execvpe(sys.executable, [sys.executable, "-m", "uvicorn", "app.main:app",
                              "--host", "0.0.0.0", "--port", os.environ.get("PORT", "8080")], env)


if __name__ == "__main__":
    main()
