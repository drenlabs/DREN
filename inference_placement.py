# SPDX-License-Identifier: GPL-3.0-only
"""Selection, enforcement and reporting for DREN's native inference worker."""
import json
import os
import re

from runtime_paths import state_dir


MODES = ("auto", "gpu", "hybrid", "cpu", "mps")
_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def normalize_policy(raw):
    if not isinstance(raw, dict) or set(raw) - {"mode", "gpu_uuids"}:
        raise ValueError("Invalid native inference device selection.")
    mode, devices = raw.get("mode", "auto"), raw.get("gpu_uuids", [])
    if mode not in MODES or not isinstance(devices, list) or len(devices) > 256:
        raise ValueError("Choose a supported native inference device.")
    if any(not isinstance(value, str) or not _UUID.fullmatch(value) for value in devices):
        raise ValueError("Select a GPU from the hardware inventory.")
    if len(set(devices)) != len(devices) or (devices and mode not in ("gpu", "hybrid")):
        raise ValueError("Choose distinct GPUs in a CUDA placement mode.")
    return {"mode": mode, "gpu_uuids": list(devices)}


def load_policy():
    path = state_dir() / "inference-placement.json"
    try:
        if path.stat().st_size > 32768:
            raise ValueError("Inference selection is too large. Choose a device in Local Hardware.")
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raw = {}
    return normalize_policy(raw)


def save_policy(policy):
    from workspace_data import write_utf8_atomic
    result = normalize_policy(policy)
    path = state_dir() / "inference-placement.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_utf8_atomic(path, json.dumps(result, indent=2) + "\n")
    return result


def select_cuda_environment(policy):
    """Run in a fresh child before importing torch. Respect its inherited mask."""
    ids = policy["gpu_uuids"]
    if ids:
        from gpu_runtime import query_gpus
        inventory = query_gpus()
        visible = {row["uuid"] for row in inventory["gpus"]}
        if not set(ids) <= visible:
            raise ValueError("Selected CUDA GPU is unavailable. Check Local Hardware or the inherited CUDA device mask.")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    elif policy["mode"] in ("cpu", "mps"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if policy["mode"] == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"


def resolve_mode(policy, torch):
    mode = policy["mode"]
    if mode == "auto" and torch.cuda.is_available():
        return "gpu"
    if mode in ("gpu", "hybrid") and not torch.cuda.is_available():
        raise ValueError("The selected CUDA runtime is unavailable. Choose an available device in Local Hardware.")
    if mode in ("auto", "mps"):
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        if mode == "mps":
            raise ValueError("Apple Metal requires an MPS-capable Mac and an MPS-enabled PyTorch worker. "
                             "Check workerPython in runtime.json or choose CPU in Local Hardware.")
        return "cpu"
    return mode


def validate_metal_checkpoint(path, config):
    """Reject packed weights before allocating a model, leaving inspection available."""
    from local_models import checkpoint_inventory

    message = ("Native Metal chat needs floating-point Transformers safetensors. "
               "Choose an unquantized checkpoint or use a supported model in Ollama.")
    if config.get("quantization_config") or config.get("quantization"):
        raise ValueError(message)
    tensors, _ = checkpoint_inventory(path)
    if any(row.get("quantization") or row["name"].endswith(".qweight") or
           (row["name"].endswith(".weight") and row["type"] not in ("F16", "BF16", "F32", "F64"))
           for row in tensors):
        raise ValueError(message)


def split_devices(skeleton, mode, gpu_count, packed, torch, dtype):
    """Plan a complete in-memory dispatch. Never select disk or an unselected GPU."""
    if mode == "gpu":
        from gpu_runtime import build_device_map
        return build_device_map(skeleton.config.to_dict(), list(range(gpu_count)))
    if packed:
        # Serialized NF4 decoder weights cannot be treated as ordinary float
        # layers. Only stage the floating embedding/output pair from host RAM.
        if skeleton.config.model_type not in ("qwen3", "qwen2", "llama", "mistral"):
            raise ValueError("GPU + RAM for packed NF4 supports Qwen2, Qwen3, Llama and Mistral text decoders.")
        core = skeleton.model
        device_map = {"lm_head": "cpu"}
        for name, child in core.named_children():
            if name == "layers":
                for layer in range(len(child)):
                    device_map[f"model.layers.{layer}"] = layer * gpu_count // len(child)
            else:
                device_map[f"model.{name}"] = "cpu" if name == "embed_tokens" else 0
        return device_map

    from accelerate import infer_auto_device_map
    from accelerate.utils import get_max_memory
    free = get_max_memory()
    budgets = {index: int(free[index] * .85) for index in range(gpu_count)}
    budgets["cpu"] = int(free["cpu"] * .85)
    layout = infer_auto_device_map(skeleton, max_memory=budgets, dtype=dtype,
                                   no_split_module_classes=skeleton._no_split_modules or [])
    if "disk" in layout.values():
        raise ValueError("Weights exceed the available GPU and system memory. Choose a smaller checkpoint.")
    if all(device == "cpu" for device in layout.values()):
        raise ValueError("No complete model block fits in the selected GPU memory. Choose CPU or a smaller checkpoint.")
    return layout


def load_transformers(path, mode, gpu_count, torch, stored_dtype, packed):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(path, **kwargs)
    if getattr(config, "quantization_config", None) and (mode == "mps" or not packed):
        raise ValueError("Choose an unquantized Hugging Face checkpoint for this placement, or run a supported quantized model in Ollama.")
    if mode == "cpu":
        dtype = torch.bfloat16 if packed else torch.float32
    elif mode == "mps":
        dtype = torch.float16
    else:
        dtype = stored_dtype or torch.bfloat16
    if mode in ("cpu", "mps"):
        layout = {"": mode}
    else:
        from accelerate import init_empty_weights
        with init_empty_weights():
            skeleton = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
        skeleton.tie_weights()
        layout = split_devices(skeleton, mode, gpu_count, packed, torch, dtype)
        del skeleton
        if mode == "hybrid" and packed:
            config.quantization_config = dict(config.quantization_config, llm_int8_enable_fp32_cpu_offload=True)
    tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(path, config=config, dtype=dtype, device_map=layout, **kwargs)
    return model, tokenizer


def tensor_placement(model):
    """Count registered tensor storage by device, including Accelerate host-backed placeholders."""
    layout = getattr(model, "hf_device_map", {})
    def totals(items):
        counts = {}
        storages = set()
        for name, tensor in items:
            device = str(tensor.device)
            if device == "meta":
                owner = name
                while owner and owner not in layout:
                    owner = owner.rpartition(".")[0]
                assigned = layout.get(owner)
                module_name, _, key = name.rpartition(".")
                hook = getattr(model.get_submodule(module_name), "_hf_hook", None)
                weights_map = getattr(hook, "weights_map", None)
                if assigned == "disk":
                    device = "disk"
                elif weights_map is not None and key in weights_map:
                    # Inspect the existing CPU tensor backing this offload hook.
                    # Tied input/output weights may have separate meta placeholders.
                    tensor = weights_map[key]
                    device = str(tensor.device)
            size = tensor.numel() * tensor.element_size()
            if tensor.device.type != "meta":
                storage = tensor.untyped_storage()
                identity = (device, storage.data_ptr(), storage.nbytes())
                if identity in storages:
                    continue
                storages.add(identity)
                size = storage.nbytes()
            counts[device] = counts.get(device, 0) + size
        return counts
    return totals(model.named_parameters()), totals(model.named_buffers())


def allocator_metrics(torch, mode, gpu_count):
    if mode == "mps":
        return {"allocated_bytes": torch.mps.current_allocated_memory(),
                "reserved_bytes": torch.mps.driver_allocated_memory()}
    if mode == "cpu":
        return {"allocated_bytes": 0, "reserved_bytes": 0}
    return {"allocated_bytes": sum(torch.cuda.memory_allocated(i) for i in range(gpu_count)),
            "reserved_bytes": sum(torch.cuda.memory_reserved(i) for i in range(gpu_count)),
            "peak_allocated_bytes": sum(torch.cuda.max_memory_allocated(i) for i in range(gpu_count))}


def placement_report(model, torch, mode, engine, device, gpu_count):
    weights, buffers = tensor_placement(model)
    selected_cuda = {f"cuda:{i}" for i in range(gpu_count)}
    allowed = {"gpu": selected_cuda, "hybrid": selected_cuda | {"cpu"},
               "cpu": {"cpu"}, "mps": {"mps", "mps:0"}}[mode]
    unexpected = set(weights) - allowed
    if unexpected:
        label = "GPU-only" if mode == "gpu" else mode.upper()
        raise RuntimeError(f"{label} placement failed. Weights reside on unexpected devices: {', '.join(sorted(unexpected))}.")
    if mode == "hybrid" and not set(weights) & selected_cuda:
        raise RuntimeError("GPU + RAM placement failed. No weights reside on the selected GPUs.")
    devices = []
    if mode in ("gpu", "hybrid"):
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            devices.append({"device": f"cuda:{i}", "name": props.name, "uuid": ("GPU-" + str(props.uuid).removeprefix("GPU-") if getattr(props, "uuid", None) else ""),
                            "allocated_bytes": torch.cuda.memory_allocated(i), "reserved_bytes": torch.cuda.memory_reserved(i)})
    return {"mode": mode, "engine": engine, "device": device, "weight_bytes": weights,
            "buffer_bytes": buffers, "cuda_devices": devices}


def synchronize(torch, mode, gpu_count):
    if mode in ("gpu", "hybrid"):
        for index in range(gpu_count):
            torch.cuda.synchronize(index)
    elif mode == "mps":
        torch.mps.synchronize()
