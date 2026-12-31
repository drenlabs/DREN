# SPDX-License-Identifier: GPL-3.0-only
"""Swarm memory inputs. Reuse DREN's hardware probe and model metadata.

No GPU processes, model calls or model file reads on the UI thread. All
quantities are bytes. Zero available and an unavailable reading are distinct.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import sys
from time import time

from inference_placement import load_policy
from model_data import kv_estimate, system_memory
from ollama_placement import read_gpu_layers


@dataclass(frozen=True)
class Memory:
    ram_available: int | None = None
    ram_total: int | None = None
    vram_available: int | None = None
    vram_total: int | None = None
    weights: int | None = None
    resident: int | None = None
    unified: bool = False
    context_bytes: int | None = None
    resident_vram: int | None = None
    warm_context: bool = False
    # An explicit CPU policy should not hide a usable GPU in the mode picker.
    gpu_present: bool = False
    context_limit: int | None = None
    warm_tokens: int | None = None


def _bytes(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


def _fresh(stamp):
    # Hardware samples every 15 seconds. Leave room for one missed poll.
    return type(stamp) in (float, int) and 0 <= time() - stamp <= 30


def _limit_ram(available, total, root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Respect each Linux cgroup v2 ancestor, including a container's root.

    https://docs.kernel.org/admin-guide/cgroup-v2.html (memory.current, memory.max)
    """
    if sys.platform != "linux":
        return available, total
    try:
        relative = next(line[3:] for line in membership.read_text().splitlines() if line.startswith("0::"))
    except (OSError, UnicodeError, StopIteration):
        return available, total
    parts = Path(relative.lstrip("/")).parts
    group = root if ".." in parts else root.joinpath(*parts)
    while True:
        try:
            limit = int((group / "memory.max").read_text())
            used = int((group / "memory.current").read_text())
            if limit >= 0 and used >= 0:
                if total is not None:
                    total = min(total, limit)
                if available is not None:
                    available = min(available, max(0, limit - used))
        except (OSError, ValueError):
            pass  # Unlimited ("max") or this level has no memory controller.
        if group == root:
            return available, total
        group = group.parent


def context_info(payload):
    """Keep just the fields used by kv_estimate. Omit tokenizer and tensor data."""
    info = payload.get("model_info") if isinstance(payload, dict) else None
    arch = info.get("general.architecture") if isinstance(info, dict) else None
    if not isinstance(arch, str) or not arch:
        return {}
    fields = ("block_count", "context_length", "embedding_length", "full_attention_interval", "attention.head_count",
              "attention.head_count_kv", "attention.key_length", "attention.value_length")
    result = {"general.architecture": arch}
    if type(info.get("general.parameter_count")) is int:
        result["general.parameter_count"] = info["general.parameter_count"]
    for suffix in fields:
        key = f"{arch}.{suffix}"
        if key in info:
            result[key] = info[key]
    return result


def model_input(window, name, local_path="", *, page=None):
    """Look up the Swarm selection independently of the main Chat selection."""
    rows = getattr(window, "local_models" if local_path else "remote_models", ())
    field = "path" if local_path else "name"
    tag = next((row for row in rows if isinstance(row, dict) and row.get(field) == (local_path or name)), {})
    key = (name, tag.get("digest", ""))
    details = getattr(window, "cache", {}).get(key)
    probe = getattr(window, "swarm_checks", {}).get(key)
    info = context_info(details) or context_info(probe) or context_info(tag)
    runtime = None
    if local_path:
        # Native Chat and Swarm have independent workers. Only the latter is reusable.
        engine = getattr(page or getattr(window, "swarm_chat", None), "engine", None)
        client = getattr(engine, "_local_client", None)
        if getattr(client, "model_path", None) == local_path:
            runtime = client.runtime
    elif getattr(window, "runtime_fresh", False) and _fresh(getattr(window, "last_runtime", 0)):
        for row in getattr(window, "running_models", ()):
            if isinstance(row, dict) and row.get("name", row.get("model")) == name:
                if not tag.get("digest") or not row.get("digest") or tag["digest"] == row["digest"]:
                    runtime = row
                break
    return {"name": name, "size": tag.get("size"), "model_info": info, "runtime": runtime}


def _visible(rows):
    # Match the native worker's inherited mask. HardwareProbe doesn't report
    # PCI bus order, so don't guess which card a numeric CUDA mask denotes.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return rows
    visible = []
    for token in map(str.strip, mask.split(",")):
        if token.isdigit():
            if len(rows) == 1 and token == "0":
                return rows
            return []
        matches = [row for row in rows if token.startswith("GPU-") and str(row.get("uuid")).startswith(token)]
        if len(matches) != 1 or matches[0] in visible:
            break
        visible.append(matches[0])
    return visible


def _gpu(data, native, fresh):
    rows = [row for row in data.get("gpus") or () if isinstance(row, dict)]
    try:
        if native:
            policy = data["native_policy"] if "native_policy" in data else load_policy()
            if policy.get("mode") in ("cpu", "mps"):
                return 0, 0
            rows = _visible(rows)
            selected = set(policy.get("gpu_uuids", ()))
            if selected:
                rows = [row for row in rows if row.get("uuid") in selected]
                if len(rows) != len(selected):
                    return None, None
        else:
            layers = data["ollama_gpu_layers"] if "ollama_gpu_layers" in data else read_gpu_layers()
            if layers == 0:
                return 0, 0
    except (OSError, ValueError, TypeError, AttributeError):
        return None, None
    if not rows:
        return None, None
    total = available = 0
    for row in rows:
        capacity = _bytes(row.get("memory_total"))
        free = _bytes(row.get("memory_free"))
        used = _bytes(row.get("memory_used"))
        if free is None and used is not None and capacity is not None:
            free = max(0, capacity - used)
        if capacity is not None and free is not None:
            free = min(free, capacity)
        total = total + capacity if total is not None and capacity is not None else None
        available = available + free if available is not None and free is not None else None
    return (available if fresh else None), total


def _residency(runtime, native):
    if not isinstance(runtime, dict):
        return None, None
    if native:
        placement = runtime.get("placement") or {}
        weights = placement.get("weight_bytes") if isinstance(placement, dict) else None
        if not isinstance(weights, dict) or not weights or any(_bytes(n) is None for n in weights.values()):
            return None, None
        return sum(weights.values()), sum(n for device, n in weights.items() if str(device).startswith("cuda"))
    size, gpu = _bytes(runtime.get("size")), _bytes(runtime.get("size_vram"))
    return size, min(size, gpu) if size is not None and gpu is not None else gpu


def snapshot(data, *, model=None, local_path="", remote=False):
    """Combine a HardwareProbe sample and selected model without mutating either."""
    data = data or {}
    fresh = "timestamp" not in data or _fresh(data["timestamp"])
    ram = data.get("memory") if fresh else None
    if not isinstance(ram, dict) or not ram:
        ram = system_memory()
    available = _bytes(ram.get("available"))
    if available is None and sys.platform == "darwin":
        available = _bytes(ram.get("free"))  # Conservative lower bound, no reclaimable pages.
    total = _bytes(ram.get("total"))
    if available is not None and total is not None:
        available = min(available, total)
    available, total = _limit_ram(available, total)
    unified = bool(data.get("unified", sys.platform == "darwin" and platform.machine() == "arm64"))
    if remote:
        return Memory(available, total, 0, 0, unified=unified)
    gpu_free, gpu_total = (0, 0) if unified else _gpu(data, bool(local_path), fresh)
    model = model if isinstance(model, dict) else {}
    resident, resident_gpu = _residency(model.get("runtime"), bool(local_path))
    try:
        context = _bytes(kv_estimate({"model_info": context_info(model)}, 8192))
    except (OverflowError, ValueError, TypeError):
        context = None
    runtime = model.get("runtime")
    # /api/ps includes the loaded context, which is already deducted from free
    # memory. Credit at most one reusable context on a matching active model.
    warm = bool(not local_path and isinstance(runtime, dict) and resident and
                (_bytes(runtime.get("context_length")) or 0) >= 8192)
    rows = [row for row in data.get("gpus") or () if isinstance(row, dict)]
    gpu_present = not unified and bool(_visible(rows) if local_path else rows)
    info = context_info(model)
    limit = _bytes(info.get(info.get("general.architecture", "") + ".context_length"))
    return Memory(available, total, gpu_free, gpu_total, _bytes(model.get("size")) or None,
                  resident, unified, context or None, 0 if unified else resident_gpu, warm, gpu_present,
                  limit or None, _bytes(runtime.get("context_length")) if warm else None)
