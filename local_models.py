# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Read local safetensors structure without loading weights or importing torch."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from runtime_paths import checkpoint_path, worker_python

DEFAULT_CHECKPOINT = checkpoint_path()
DEFAULT_PYTHON = worker_python()
LOCAL_NAME = "Qwen3-4B · local"
HEADER_LIMIT = 16 * 1024**2


def read_json(path, limit=1024**2):
    path = Path(path)
    if path.stat().st_size > limit:
        raise ValueError(f"Metadata exceeds its size limit: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path.name}")
    return value


def _qwen_thinking_mode(architecture, template):
    """Only the new assistant turn defines a reasoning channel. History can quote either marker."""
    if architecture not in ("qwen3", "qwen3_moe") or not isinstance(template, str):
        return ""
    sections = re.split(r"{%-?\s*if\s+add_generation_prompt\s*-?%}", template)
    if len(sections) < 2:
        return ""
    suffix = sections[-1].replace(r"\n", "\n")
    if ("<|im_start|>assistant" in suffix and re.search(r"\benable_thinking\b", suffix)
            and re.search(r"<think>\s*</think>", suffix)):
        return "toggle"
    if re.search(r"<\|im_start\|>assistant\s*<think>", suffix) and "</think>" not in suffix:
        return "required"
    return ""


def native_thinking_mode(path, custom_template=""):
    path = Path(path)
    try:
        architecture = read_json(path / "config.json").get("model_type")
        if architecture not in ("qwen3", "qwen3_moe"):
            return ""
        template_file = path / "chat_template.jinja"
        if template_file.is_file():
            if template_file.stat().st_size > 1024**2:
                return ""
            template = template_file.read_text(encoding="utf-8")
        else:
            template = read_json(path / "tokenizer_config.json").get("chat_template", "")
    except (OSError, UnicodeError, ValueError):
        return ""
    default_mode = _qwen_thinking_mode(architecture, template)
    return _qwen_thinking_mode(architecture, custom_template) if custom_template and default_mode else default_mode


def _quantization_level(config):
    quant = config.get("quantization_config") or config.get("quantization")
    if not quant:
        return "NATIVE"
    if isinstance(quant, dict):
        return str(quant.get("bnb_4bit_quant_type") or quant.get("quant_method") or "quantized").upper()
    return "QUANTIZED"


def local_catalog(path=DEFAULT_CHECKPOINT):
    path = Path(path).expanduser()
    if not (path / "config.json").is_file() or not any((path/name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")):
        return []
    from training_data import model_weight_files
    weights = model_weight_files(path)
    config = read_json(path / "config.json")
    files = weights + [path / name for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json", "chat_template.jinja")]
    fingerprint = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file()]
    digest = hashlib.sha256(json.dumps([str(path.resolve()), fingerprint]).encode()).hexdigest()
    name = LOCAL_NAME if path.name == "Qwen3-4B-Instruct-2507-bnb-4bit" else path.name + " · local"
    return [{"name": name, "backend": "local", "path": str(path.resolve()), "native_thinking_mode": native_thinking_mode(path),
             "digest": "metadata:" + digest, "size": sum(weight.stat().st_size for weight in weights),
             "modified_at": datetime.fromtimestamp(max(weight.stat().st_mtime for weight in weights), timezone.utc).isoformat(),
             "details": {"family": config.get("model_type", "unknown"), "format": "safetensors",
                         "quantization_level": _quantization_level(config)}}]


def safetensors_inventory(path):
    """Return stored shapes/bytes plus logical shapes recovered from BNB metadata."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        if length > HEADER_LIMIT or length > size - 8:
            raise ValueError("Invalid or oversized safetensors header")
        header = json.loads(handle.read(length))
        if not isinstance(header, dict):
            raise ValueError("Invalid safetensors header object")
        start = 8 + length
        tensors, quant_states = [], {}
        for name, item in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(item, dict):
                raise ValueError(f"Invalid tensor metadata: {name}")
            shape, offsets = item.get("shape"), item.get("data_offsets")
            if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
                raise ValueError(f"Invalid tensor shape: {name}")
            if (not isinstance(offsets, list) or len(offsets) != 2 or
                    any(type(n) is not int for n in offsets) or
                    not 0 <= offsets[0] <= offsets[1] <= size - start):
                raise ValueError(f"Invalid tensor offsets: {name}")
            tensor = {"name": name, "type": item["dtype"], "shape": shape,
                      "stored_bytes": offsets[1] - offsets[0], "format": "safetensors",
                      "data_offsets": offsets, "parameter": name.endswith((".weight", ".bias"))}
            if ".quant_state.bitsandbytes__" in name:
                if tensor["stored_bytes"] > 65536:
                    raise ValueError("Oversized bitsandbytes quantization state")
                handle.seek(start + offsets[0])
                state = json.loads(handle.read(tensor["stored_bytes"]))
                logical = state.get("shape")
                if not isinstance(logical, list) or not logical or any(type(n) is not int or n <= 0 for n in logical):
                    raise ValueError(f"Invalid logical quantized shape: {name}")
                quant_states[name.split(".quant_state.bitsandbytes__", 1)[0]] = state
                tensor["quantization_state"] = state
            tensors.append(tensor)
        for tensor in tensors:
            state = quant_states.get(tensor["name"])
            if state:
                tensor["logical_shape"] = state["shape"]
                tensor["quantization"] = state
            if tensor["parameter"]:
                tensor["logical_parameters"] = math.prod(tensor.get("logical_shape", tensor["shape"]))
        return tensors, header.get("__metadata__", {})


def checkpoint_inventory(path):
    """Combine bounded shard headers and validate the index's tensor provenance."""
    from training_data import model_weight_files
    path = Path(path).resolve()
    weights = model_weight_files(path)
    tensors, names, states, metadata = [], set(), {}, {}
    header_bytes = 0
    for weight in weights:
        with weight.open("rb") as handle:
            prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors header")
        header_bytes += struct.unpack("<Q", prefix)[0]
        if header_bytes > 64 * 1024**2:
            raise ValueError("Combined checkpoint headers exceed 64 MiB")
        rows, shard_metadata = safetensors_inventory(weight)
        metadata[weight.name] = shard_metadata
        for tensor in rows:
            name = tensor["name"]
            if name in names:
                raise ValueError(f"Duplicate tensor across checkpoint shards: {name}")
            names.add(name)
            tensor["source_file"] = weight.name
            if tensor.get("quantization_state"):
                states[name.split(".quant_state.bitsandbytes__", 1)[0]] = tensor["quantization_state"]
            tensors.append(tensor)
            if len(tensors) > 500_000:
                raise ValueError("Checkpoint exceeds the 500,000 tensor inspection limit")
    index_path = path/"model.safetensors.index.json"
    if index_path.is_file() and weights[0].name != "model.safetensors":
        mapping = read_json(index_path, HEADER_LIMIT)["weight_map"]
        if set(mapping) != names or any(mapping[row["name"]] != row["source_file"] for row in tensors):
            raise ValueError("Checkpoint index does not match the tensors stored in its shards")
    for tensor in tensors:
        if tensor["name"] in states:
            state = states[tensor["name"]]
            tensor.update(logical_shape=state["shape"], quantization=state)
            if tensor["parameter"]:
                tensor["logical_parameters"] = math.prod(state["shape"])
    return tensors, metadata[weights[0].name] if len(weights) == 1 else metadata


def inspect_local(path):
    path = Path(path)
    config = read_json(path / "config.json")
    tokenizer = read_json(path / "tokenizer_config.json") if (path / "tokenizer_config.json").is_file() else {}
    generation = read_json(path / "generation_config.json") if (path / "generation_config.json").exists() else {}
    tensors, file_metadata = checkpoint_inventory(path)
    arch = config.get("model_type", "unknown")
    card = (path / "README.md").read_text(encoding="utf-8") if (path / "README.md").is_file() else ""
    license_match = re.search(r"^license:\s*([\w.-]+)\s*$", card, re.MULTILINE)
    license_name = license_match[1] if license_match else "Not declared in local model card"
    parameters = sum(t.get("logical_parameters", 0) for t in tensors)
    fields = {
        "block_count": config.get("num_hidden_layers"),
        "embedding_length": config.get("hidden_size"),
        "feed_forward_length": config.get("intermediate_size"),
        "context_length": config.get("max_position_embeddings"),
        "attention.head_count": config.get("num_attention_heads"),
        "attention.head_count_kv": config.get("num_key_value_heads"),
        "attention.key_length": config.get("head_dim"),
        "attention.value_length": config.get("head_dim"),
        "vocab_size": config.get("vocab_size"),
        "rope.freq_base": config.get("rope_theta"),
        "attention.layer_norm_rms_epsilon": config.get("rms_norm_eps"),
    }
    info = {f"{arch}.{key}": value for key, value in fields.items() if value is not None}
    info.update({"general.architecture": arch, "general.parameter_count": parameters,
                 "general.name": path.name, "general.license": license_name,
                 "tokenizer.ggml.pre": tokenizer.get("tokenizer_class", "Hugging Face tokenizer")})
    template = (path / "chat_template.jinja").read_text(encoding="utf-8") if (path / "chat_template.jinja").is_file() else tokenizer.get("chat_template", "")
    thinking_mode = _qwen_thinking_mode(arch, template)
    capabilities = ["completion"] + (["tools"] if "tool_call" in template else []) + (["thinking"] if thinking_mode else [])
    return {
        "backend": "local", "local_path": str(path), "native_thinking_mode": thinking_mode,
        "model_file": str(path / ("model.safetensors" if (path/"model.safetensors").is_file() else "model.safetensors.index.json")),
        "details": {"family": arch, "format": "safetensors", "quantization_level": _quantization_level(config)},
        "model_info": info, "capabilities": capabilities, "tensors": tensors,
        "parameters": json.dumps(generation, indent=2), "template": template,
        "license": license_name + " — see the local README.md model card",
        "config": config, "generation_config": generation, "safetensors_metadata": file_metadata,
        "inventory_note": "Stored tensor shapes use safetensors/PyTorch order. Packed U8 tensors are NF4 storage, not 8-bit learned weights. Logical parameter counts use their bitsandbytes shape metadata; quantization buffers are excluded.",
    }
