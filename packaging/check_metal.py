# SPDX-License-Identifier: GPL-3.0-only
"""Check the selected optional worker, without fetching or loading a model."""
from pathlib import Path
import platform
import subprocess
import sys


def probe():
    from importlib import import_module
    print(f"Worker Python {platform.python_version()} ({platform.machine()})")
    missing = []
    for name in ("torch", "transformers", "accelerate", "safetensors"):
        try:
            module = import_module(name)
            print(name, module.__version__)
        except (ImportError, OSError, RuntimeError, AttributeError) as error:
            print(f"Cannot import {name} ({error}).")
            missing.append(name)
    if missing:
        print("Check these packages in the separate model worker and the workerPython setting.")
        return 1
    from torch import backends
    if not getattr(backends, "mps", None) or not backends.mps.is_available():
        print("PyTorch MPS is unavailable in this worker. Auto can still use CPU.")
        return 1
    print("PyTorch reports MPS available. No model has been loaded.")
    return 0


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runtime_paths import checkpoint_path, config_path, worker_environment, worker_python
    python = worker_python()
    print(f"Configuration: {config_path()}\nWorker: {python}\nDefault checkpoint: {checkpoint_path()}", flush=True)
    if python == Path(sys.executable):
        print("Using the desktop interpreter. The stock desktop has no PyTorch.", flush=True)
    try:
        return subprocess.run([str(python), "-I", "-B", __file__, "--probe"],
                              env=worker_environment(), timeout=60).returncode
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Check workerPython in runtime.json. The worker check failed ({error}).")
        return 1


if __name__ == "__main__":
    raise SystemExit(probe() if sys.argv[1:] == ["--probe"] else main())
