# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Select only files consumed by DREN's built-in Stable Diffusion worker."""
from pathlib import Path

from diffusion_worker import component_config, pipeline_index


def diffusion_candidate(metadata):
    task = metadata.get("pipeline_tag")
    return task == "text-to-image" or (not task and any(
        entry.get("rfilename") == "model_index.json" for entry in metadata.get("siblings", ())))


def ensure_access(metadata):
    if metadata.get("gated") or metadata.get("private") or metadata.get("disabled"):
        raise ValueError("Installation requires unrestricted public download access.")


def selected_files(metadata, index):
    """Use one safetensors file per declared neural network and its fixed config."""
    available = {entry.get("rfilename"): entry for entry in metadata["siblings"]}
    selected = {}

    def add(name, limit=None):
        if name not in available:
            raise ValueError("The pipeline is missing " + name + ".")
        entry = available[name]
        size = entry.get("size")
        if type(size) is not int or size < 0 or (limit and size > limit):
            raise ValueError("Invalid or oversized pipeline file: " + name)
        selected[name] = entry

    config_limit = 1024**2
    add("model_index.json", config_limit)
    components = {"unet": "diffusion_pytorch_model", "vae": "diffusion_pytorch_model", "text_encoder": "model"}
    if (index.get("safety_checker") or [None, None])[1]:
        components["safety_checker"] = "model"
        add("feature_extractor/preprocessor_config.json", config_limit)
    add("scheduler/scheduler_config.json", config_limit)
    for component in components:
        add(component + "/config.json", config_limit)
    if "tokenizer/tokenizer.json" in available:
        add("tokenizer/tokenizer.json", 32*1024**2)
    else:
        add("tokenizer/vocab.json", 32*1024**2)
        add("tokenizer/merges.txt", 32*1024**2)
    if "tokenizer/tokenizer_config.json" in available:
        add("tokenizer/tokenizer_config.json", config_limit)
    for filename in ("README.md", "LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-MODEL"):
        entry = available.get(filename)
        if entry and type(entry.get("size")) is int and entry["size"] <= 4*1024**2:
            add(filename)
    for component, stem in components.items():
        # Prefer FP16 if the publisher offers both. The worker converts to its device dtype.
        base = component + "/" + stem
        name = next((base + suffix for suffix in (".fp16.safetensors", ".safetensors")
                     if base + suffix in available), None)
        if name is None:
            raise ValueError(component + " needs an unsharded safetensors weight file.")
        add(name)
    return selected


def validate_configs(directory, index):
    """Check downloaded component configuration before fetching the weight payloads."""
    root = Path(directory)
    component_config(root/"unet/config.json", "UNet2DConditionModel")
    component_config(root/"vae/config.json", "AutoencoderKL")
    component_config(root/"text_encoder/config.json", "CLIPTextModel")
    component_config(root/"scheduler/scheduler_config.json", index["scheduler"][1])
    if (index.get("safety_checker") or [None, None])[1]:
        component_config(root/"safety_checker/config.json", "StableDiffusionSafetyChecker")
        component_config(root/"feature_extractor/preprocessor_config.json")


def verified_pipeline_folder(directory):
    index = pipeline_index(directory)
    validate_configs(directory, index)
    return index
