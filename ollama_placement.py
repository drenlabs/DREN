# SPDX-License-Identifier: GPL-3.0-only
"""GPU-layer preference for inference requests sent to the local Ollama server."""
import json

from runtime_paths import state_dir


def _validate(value):
    if value is not None and (type(value) is not int or not 0 <= value <= 999):
        raise ValueError("Choose Automatic or a GPU layer count between 0 and 999.")
    return value


def read_gpu_layers():
    path = state_dir() / "ollama-gpu-layers.json"
    try:
        if path.stat().st_size > 64:
            raise ValueError("Unexpected GPU layer setting.")
        return _validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError("Open Local Hardware and save the Ollama GPU layer setting again.") from exc


def save_gpu_layers(value):
    from workspace_data import write_utf8_atomic
    value = _validate(value)
    path = state_dir() / "ollama-gpu-layers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_utf8_atomic(path, json.dumps(value) + "\n")
