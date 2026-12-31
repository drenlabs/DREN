# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Standalone offline Stable Diffusion worker. Run inside a private job directory."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


SCHEDULERS = {
    "DDIMScheduler", "PNDMScheduler", "LMSDiscreteScheduler", "EulerDiscreteScheduler",
    "EulerAncestralDiscreteScheduler", "DPMSolverMultistepScheduler", "DDPMScheduler",
}
COMPONENTS = {
    "unet": [("diffusers", "UNet2DConditionModel")],
    "vae": [("diffusers", "AutoencoderKL")],
    "text_encoder": [("transformers", "CLIPTextModel")],
    "tokenizer": [("transformers", "CLIPTokenizer"), ("transformers", "CLIPTokenizerFast")],
    "scheduler": [("diffusers", name) for name in SCHEDULERS],
    "safety_checker": [(None, None), ("stable_diffusion", "StableDiffusionSafetyChecker")],
    "feature_extractor": [(None, None), ("transformers", "CLIPImageProcessor"),
                          ("transformers", "CLIPFeatureExtractor")],
}


def config(path):
    if not path.is_file() or path.stat().st_size > 1024**2:
        raise ValueError(f"Missing or oversized pipeline configuration: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration: {path.name}")
    return data


def component_config(path, expected_class=None):
    data = config(path)
    if expected_class and data.get("_class_name", expected_class) != expected_class:
        raise ValueError(f"{path.parent.name} declares an unsupported component class.")
    # Reject extension settings even if today's fixed constructor ignores them.
    # CLIP safety-checker configs can contain nested text/vision configurations.
    pending = [data]
    while pending:
        entry = pending.pop()
        if isinstance(entry, list):
            pending.extend(entry)
        elif isinstance(entry, dict):
            for key, value in entry.items():
                if key in {"auto_map", "trust_remote_code", "custom_pipeline", "custom_pipelines",
                           "kernel_config", "use_kernels"} and value:
                    raise ValueError(f"Unsupported custom component setting: {key}")
                if key in {"attn_implementation", "_attn_implementation"} and value not in (None, "eager", "sdpa"):
                    raise ValueError("Unsupported attention implementation.")
                if isinstance(value, (dict, list)):
                    pending.append(value)
    return data


def pipeline_index(folder):
    index = component_config(folder/"model_index.json")
    if index.get("_class_name") != "StableDiffusionPipeline":
        raise ValueError("Select a StableDiffusionPipeline (SD 1.x or 2.x) folder.")
    optional = {"safety_checker", "feature_extractor"}
    for key, supported in COMPONENTS.items():
        value = index.get(key, [None, None] if key in optional else [])
        if not isinstance(value, list) or tuple(value) not in supported:
            raise ValueError("Unsupported local pipeline component: " + key)
    for key, value in index.items():
        if key not in COMPONENTS and isinstance(value, list) and value != [None, None]:
            raise ValueError("Unsupported additional pipeline component: " + key)
    checker = (index.get("safety_checker") or [None, None])[1]
    extractor = (index.get("feature_extractor") or [None, None])[1]
    if not checker and index.get("requires_safety_checker", True):
        raise ValueError("This pipeline requires a safety checker, but the component is missing.")
    if checker and not extractor:
        raise ValueError("The safety checker requires a CLIP image processor.")
    return index


def _normalize_clip_keys(weights, expected, component):
    # Transformers 5 removed a CLIP wrapper level. Apply its published
    # PrefixChange only when a converted name actually exists in this module.
    prefixes = {"text_encoder": ("text_model.", ""),
                "safety_checker": ("vision_model.vision_model.", "vision_model.")}
    if component not in prefixes:
        return
    old, new = prefixes[component]
    for name in list(weights):
        if name in expected:
            continue
        if name.startswith(old):
            candidate = new + name[len(old):]
        elif name.startswith(new):
            candidate = old + name[len(new):]
        else:
            continue
        if candidate in expected:
            if candidate in weights:
                raise ValueError("Ambiguous CLIP weight names: " + candidate)
            weights[candidate] = weights.pop(name)
        elif name in (old + "embeddings.position_ids", new + "embeddings.position_ids"):
            # This position index is a derived, nonpersistent buffer in current CLIP.
            del weights[name]


def _weights(directory, stem, module, dtype):
    from safetensors.torch import load_file
    files = [directory/(stem + suffix) for suffix in (".safetensors", ".fp16.safetensors")]
    selected = next((p for p in files if p.is_file()), None)
    if selected is None:
        raise ValueError(f"{directory.name} needs an unsharded {stem}.safetensors or .fp16.safetensors file.")
    weights = load_file(selected, device="cpu")
    _normalize_clip_keys(weights, module.state_dict().keys(), directory.name)
    module.load_state_dict(weights, strict=True, assign=True)
    return module.eval().to(dtype=dtype)


def _tokenizer(directory, tokenizer_class, max_length):
    # Only tokenizer data enters this directory. The model's Python files, chat
    # templates and dynamic-class settings cannot participate in tokenizer loading.
    with TemporaryDirectory(prefix="dren-clip-") as directory_name:
        clean = Path(directory_name)
        for filename in ("tokenizer.json", "vocab.json", "merges.txt"):
            file = directory/filename
            if file.is_file():
                if file.stat().st_size > 32*1024**2:
                    raise ValueError("CLIP tokenizer file exceeds 32 MiB.")
                shutil.copyfile(file, clean/filename)
        settings = {"tokenizer_class": "CLIPTokenizer", "model_max_length": max_length}
        local_config = directory/"tokenizer_config.json"
        if local_config.exists():
            source = config(local_config)
            for key in ("pad_token", "eos_token", "bos_token", "unk_token"):
                value = source.get(key)
                if isinstance(value, dict):
                    value = value.get("content")
                if isinstance(value, str) and len(value) <= 128:
                    settings[key] = value
        (clean/"tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
        return tokenizer_class.from_pretrained(str(clean), local_files_only=True)


def generate(request):
    folder = Path(request["pipeline"])
    index = pipeline_index(folder)
    try:
        import torch
        import diffusers
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKL, StableDiffusionPipeline, UNet2DConditionModel
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        from transformers import CLIPConfig, CLIPTextConfig, CLIPTextModel, CLIPTokenizer, CLIPImageProcessor
    except ImportError as exc:
        raise ValueError("Configure DREN’s diffusion Python runtime with PyTorch, Diffusers, Transformers, "
                         "safetensors and accelerate. " + str(exc)) from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    dtype = torch.float16 if device == "cuda" else torch.float32
    # Fixed local constructors and tensor-only reads. No repository-named class
    # or pipeline module is imported, and no framework checkpoint loader runs.
    text_config = CLIPTextConfig.from_dict(component_config(folder/"text_encoder/config.json", "CLIPTextModel"))
    text_config._attn_implementation = "eager"
    if not 1 <= text_config.max_position_embeddings <= 512:
        raise ValueError("Unsupported CLIP token window.")
    with init_empty_weights(include_buffers=False):
        unet = UNet2DConditionModel.from_config(component_config(folder/"unet/config.json", "UNet2DConditionModel"))
        vae = AutoencoderKL.from_config(component_config(folder/"vae/config.json", "AutoencoderKL"))
        encoder = CLIPTextModel(text_config)
    unet = _weights(folder/"unet", "diffusion_pytorch_model", unet, dtype)
    vae = _weights(folder/"vae", "diffusion_pytorch_model", vae, dtype)
    encoder = _weights(folder/"text_encoder", "model", encoder, dtype)
    tokenizer = _tokenizer(folder/"tokenizer", CLIPTokenizer, text_config.max_position_embeddings)
    scheduler_name = index["scheduler"][1]
    scheduler = getattr(diffusers, scheduler_name).from_config(
        component_config(folder/"scheduler/scheduler_config.json", scheduler_name))
    checker = extractor = None
    if (index.get("safety_checker") or [None, None])[1]:
        with init_empty_weights(include_buffers=False):
            checker = StableDiffusionSafetyChecker(CLIPConfig.from_dict(
                component_config(folder/"safety_checker/config.json", "StableDiffusionSafetyChecker")))
        checker = _weights(folder/"safety_checker", "model", checker, dtype)
        extractor = CLIPImageProcessor.from_dict(component_config(folder/"feature_extractor/preprocessor_config.json"))
    pipe = StableDiffusionPipeline(vae, encoder, tokenizer, unet, scheduler, checker, extractor,
                                   requires_safety_checker=bool(checker))
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    generator = torch.Generator(device=device).manual_seed(request["seed"])
    with torch.inference_mode():
        result = pipe(prompt=request["prompt"], negative_prompt=request["negative_prompt"],
                      width=request["width"], height=request["height"],
                      num_inference_steps=request["steps"], generator=generator)
    result.images[0].save("output.png", "PNG")


if __name__ == "__main__":
    try:
        generate(config(Path("request.json")))
    except Exception as error:
        Path("error.txt").write_text(str(error)[:950] or type(error).__name__, encoding="utf-8")
        raise SystemExit(1)
