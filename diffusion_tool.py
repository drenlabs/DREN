# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Generate a gallery image in a separate, offline machine-learning runtime."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import monotonic

from image_tools import save_gallery_image
from runtime_paths import configured_path, external_process_context, worker_environment, worker_python, worker_script


def _integer(title, description, low, high, default):
    return {"type": "integer", "title": title, "description": description,
            "minimum": low, "maximum": high, "default": default}


PROPERTIES = {
    "prompt": {"type": "string", "title": "Prompt", "minLength": 1, "maxLength": 2000,
               "description": "What image to generate with the selected local Stable Diffusion pipeline."},
    "negative_prompt": {"type": "string", "title": "Negative prompt",
                        "description": "Optional visual details to discourage during generation.", "maxLength": 2000, "default": ""},
    "width": _integer("Width (multiple of 8)", "Output width in pixels, divisible by eight.", 64, 1024, 512),
    "height": _integer("Height (multiple of 8)", "Output height in pixels, divisible by eight.", 64, 1024, 512),
    "steps": _integer("Denoising steps", "Number of denoising iterations for the image.", 1, 50, 20),
    "seed": _integer("Seed (−1 for random)", "Seed for the initial image noise. Use −1 to choose one randomly.", -1, 2147483647, -1),
}
DIFFUSION_TOOL_NAMES = ("image_generate",)
DIFFUSION_TOOL_DEFINITIONS = ({"type": "function", "function": {
    "name": "image_generate", "title": "Generate image", "category": "Images",
    "description": "Generate one PNG using the local Stable Diffusion pipeline selected in AI tools.",
    "requires_confirmation": False, "parameters": {"type": "object", "properties": PROPERTIES,
    "required": ["prompt"], "additionalProperties": False}}},)
_GENERATING = threading.Lock()
_TIMEOUT = 900


def _arguments(args):
    if not isinstance(args, dict) or set(args) - set(PROPERTIES):
        raise ValueError("Unknown image generation arguments.")
    result = {}
    for key, schema in PROPERTIES.items():
        value = args.get(key, schema.get("default"))
        if schema["type"] == "string":
            if not isinstance(value, str) or not schema.get("minLength", 0) <= len(value.strip()) <= schema["maxLength"]:
                raise ValueError("Enter a valid " + schema["title"].lower() + ".")
            value = value.strip()
        elif type(value) is not int or not schema["minimum"] <= value <= schema["maximum"]:
            raise ValueError("Invalid " + key + ".")
        result[key] = value
    if result["width"] % 8 or result["height"] % 8:
        raise ValueError("Width and height must be multiples of 8.")
    if result["seed"] == -1:
        result["seed"] = secrets.randbelow(2147483648)
    return result


def _check_cancelled(context):
    event = context.get("_cancel_event")
    if event is not None and event.is_set():
        raise ValueError("Image generation cancelled.")


def _run(request, context, work):
    python = configured_path("DREN_DIFFUSION_PYTHON", "diffusionPython") or worker_python()
    if not python.is_file():
        raise ValueError("Configure a Python runtime with PyTorch, Diffusers, Transformers and safetensors.")
    (work/"request.json").write_text(json.dumps(request), encoding="utf-8")
    env = worker_environment()
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    with external_process_context():
        process = subprocess.Popen([str(python), "-I", str(worker_script("diffusion_worker.py"))],
                                   cwd=work, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with process:
        deadline = monotonic() + _TIMEOUT
        try:
            while process.poll() is None:
                _check_cancelled(context)
                if monotonic() >= deadline:
                    raise ValueError("Image generation timed out after 15 minutes.")
                try:
                    process.wait(timeout=.15)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    _check_cancelled(context)
    if process.returncode:
        error = work/"error.txt"
        detail = error.read_text(encoding="utf-8")[:1000] if error.is_file() and error.stat().st_size <= 4096 else ""
        raise ValueError(detail or f"Image generation worker exited with code {process.returncode}.")
    from PIL import Image
    output = work/"output.png"
    if not output.is_file() or output.stat().st_size > 8*1024**2:
        raise ValueError("The worker did not produce a valid PNG.")
    with Image.open(output, formats=["PNG"]) as image:
        if image.size != (request["width"], request["height"]):
            raise ValueError("Generated dimensions differ from the requested dimensions.")
        result = save_gallery_image(image, context)
    result["seed"] = request["seed"]
    return result


def execute_diffusion_tool(name, arguments, context):
    if name != "image_generate":
        raise ValueError("Unknown image generation tool.")
    request = _arguments(arguments)
    _check_cancelled(context)
    folder = context.get("diffusion_model_dir")
    if not isinstance(folder, str) or not folder or not Path(folder).is_absolute():
        raise ValueError("Choose a local Stable Diffusion pipeline folder in AI tools.")
    directory = Path(folder).resolve()
    if not (directory/"model_index.json").is_file():
        raise ValueError("The selected pipeline folder needs a Diffusers model_index.json.")
    request["pipeline"] = str(directory)
    if not _GENERATING.acquire(blocking=False):
        raise ValueError("Another image is being generated.")
    try:
        with TemporaryDirectory(prefix="dren-generate-") as work:
            return _run(request, context, Path(work))
    finally:
        _GENERATING.release()
