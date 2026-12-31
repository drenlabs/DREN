# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Pure data interpretation for DREN Model Insights. No model execution here."""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime
import io
import math
import ntpath
from pathlib import Path
import re
import sys

GIB = 1024**3
MIB = 1024**2


def number(value):
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def integer(value):
    parsed = number(value)
    return int(parsed) if parsed is not None and parsed >= 0 and parsed.is_integer() else None


def human_bytes(value, digits=2):
    parsed = number(value)
    if parsed is None or parsed < 0:
        return "—"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if parsed < 1024 or unit == "TiB":
            return f"{parsed:,.{0 if unit == 'B' else digits}f} {unit}"
        parsed /= 1024


def compact_number(value):
    parsed = number(value)
    if parsed is None:
        return "—"
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(parsed) >= scale:
            return f"{parsed / scale:.2f}".rstrip("0").rstrip(".") + suffix
    return f"{parsed:,.0f}"


def readable_date(value):
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone()
        return stamp.strftime("%d %b %Y at %H:%M")
    except (ValueError, TypeError):
        return str(value or "—")


def architecture(info):
    return str(info.get("general.architecture") or "unknown")


def model_specs(payload):
    info = payload.get("model_info") or {}
    details = payload.get("details") or {}
    arch = architecture(info)
    get = lambda key: info.get(arch + "." + key)
    vocab = info.get("tokenizer.ggml.tokens")
    layers = integer(get("block_count"))
    kv = get("attention.head_count_kv")
    interval = integer(get("full_attention_interval"))
    full = None
    if isinstance(kv, list) and layers is not None and len(kv) == layers:
        full = sum(1 for heads in kv if number(heads) is not None and number(heads) > 0)
    elif interval and layers:
        full = layers // interval
    hybrid = full is not None and layers is not None and 0 < full < layers
    return {
        "architecture": arch,
        "parameters": integer(info.get("general.parameter_count")),
        "parameter_label": details.get("parameter_size", "—"),
        "layers": layers,
        "hidden": integer(get("embedding_length")),
        "ffn": integer(get("feed_forward_length")),
        "context": integer(get("context_length")),
        "heads": integer(get("attention.head_count")),
        "kv_heads": kv,
        "key_length": integer(get("attention.key_length")),
        "value_length": integer(get("attention.value_length")),
        "vocab": len(vocab) if isinstance(vocab, list) and vocab else integer(get("vocab_size")),
        "quantization": details.get("quantization_level", "—"),
        "format": details.get("format", "—"),
        "capabilities": list(payload.get("capabilities") or []),
        "hybrid": hybrid,
        "full_attention_layers": full if hybrid else layers,
        "linear_layers": layers - full if hybrid else 0,
        "vision_layers": integer(get("vision.block_count")),
        "vision_hidden": integer(get("vision.embedding_length")),
        "rope_base": get("rope.freq_base"),
        "epsilon": get("attention.layer_norm_rms_epsilon"),
        "expert_count": integer(get("expert_count")),
    }


def architecture_description(specs):
    if specs["hybrid"]:
        return (f"Hybrid network: {specs['linear_layers']} linear/state-space blocks and "
                f"{specs['full_attention_layers']} full-attention blocks. "
                "The block map is a structural view of the installed model.")
    if specs["expert_count"]:
        return f"Mixture-of-experts network with {specs['expert_count']} experts reported by the model."
    return ("Transformer language model. Tokens pass through learned embeddings, "
            "repeated processing blocks, and the output projection.")


def kv_estimate(payload, context, cache_type="F16"):
    """Attention KV allocation only; unknown layouts stay unknown."""
    specs = model_specs(payload)
    layers, heads, hidden = specs["layers"], specs["heads"], specs["hidden"]
    context_length = integer(context)
    if not layers or not heads or not hidden or not context_length:
        return None
    key = specs["key_length"]
    value = specs["value_length"]
    inferred = hidden // heads if hidden % heads == 0 else None
    key, value = key or inferred, value or key or inferred
    if not key or not value:
        return None
    kv_heads = specs["kv_heads"]
    if isinstance(kv_heads, list):
        counts = [integer(v) for v in kv_heads]
        if len(counts) != layers or None in counts:
            return None
        head_sum = sum(counts)
    else:
        count = integer(kv_heads)
        if not count:
            return None
        head_sum = specs["full_attention_layers"] * count
    bytes_per_element = {"F16": 2, "Q8_0": 34/32, "Q4_0": 18/32}.get(cache_type)
    if bytes_per_element is None:
        return None
    return int(head_sum * (key + value) * context_length * bytes_per_element)


TENSOR_BLOCKS = {
    "F64": (1, 8), "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
    "Q5_1": (32, 24), "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
}


def tensor_elements(tensor):
    shape = tensor.get("shape")
    if not isinstance(shape, list) or not shape:
        return None
    dimensions = [integer(d) for d in shape]
    return math.prod(dimensions) if all(dimensions) else None


def tensor_bytes(tensor):
    if tensor.get("format") == "safetensors" and integer(tensor.get("stored_bytes")) is not None:
        return integer(tensor["stored_bytes"])
    elements = tensor_elements(tensor)
    block = TENSOR_BLOCKS.get(str(tensor.get("type")))
    if elements is None or block is None:
        return None
    return math.ceil(elements / block[0]) * block[1]


def tensor_summary(tensors):
    counts = Counter(str(t.get("type", "Unknown")) for t in tensors)
    sizes = {kind: 0 for kind in counts}
    unknown = 0
    for tensor in tensors:
        size = tensor_bytes(tensor)
        if size is None:
            unknown += 1
        else:
            sizes[str(tensor.get("type", "Unknown"))] += size
    return counts, sizes, unknown


def compact_metadata(value, key=""):
    """Keep the on-screen JSON useful; full vocabulary remains in JSON export."""
    if isinstance(value, dict):
        return {k: compact_metadata(v, k) for k, v in value.items()}
    if isinstance(value, list):
        if len(value) > 128:
            return {"item_count": len(value), "first_items": value[:6],
                    "note": "Full array is retained in the exported JSON."}
        return [compact_metadata(v) for v in value]
    return value


def parameter_rows(text):
    rows = []
    for line in str(text or "").splitlines():
        fields = line.strip().split(None, 1)
        if fields:
            rows.append((fields[0], fields[1] if len(fields) > 1 else ""))
    return rows


def model_blob_path(payload):
    if payload.get("backend") == "local":
        return payload.get("model_file")
    match = re.search(r"^FROM\s+(.+)$", str(payload.get("modelfile", "")), re.MULTILINE)
    if match:
        candidate = match[1].strip().strip('"')
        if candidate.startswith("/"):
            return candidate
    return None


def parse_gpu_csv(text):
    result = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) != 11:
            continue
        row = [field.strip() for field in row]
        def mib(index):
            value = number(row[index])
            return int(value * MIB) if value is not None and value >= 0 else None
        result.append({
            "index": integer(row[0]), "name": row[1], "uuid": row[2],
            "memory_total": mib(3), "memory_used": mib(4), "memory_free": mib(5),
            "utilization": number(row[6]), "temperature": number(row[7]),
            "power": number(row[8]), "power_limit": number(row[9]), "driver": row[10],
        })
    return result


def parse_process_csv(text):
    result = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 3:
            continue
        pid, name, memory = row[0].strip(), row[1].strip(), row[-1].strip()
        executable = name.split(" --", 1)[0]
        result.append({"pid": integer(pid), "name": ntpath.basename(executable),
                       "memory": int(number(memory) * MIB) if number(memory) is not None else None})
    return result


def _windows_system_memory():
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total_physical", ctypes.c_uint64), ("available_physical", ctypes.c_uint64),
                    ("total_page_file", ctypes.c_uint64), ("available_page_file", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64), ("available_virtual", ctypes.c_uint64),
                    ("available_extended_virtual", ctypes.c_uint64)]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        kernel.GlobalMemoryStatusEx.restype = ctypes.c_int
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {}
        # Windows page-file fields are commit limits, not Linux-style swap sizes.
        return {"total": status.total_physical, "available": status.available_physical,
                "swap_total": None, "swap_free": None}
    except (OSError, AttributeError):
        return {}


def _mac_vm_pages(lib):
    """Read free and inactive page counts together, without spawning vm_stat."""
    import ctypes

    # mach/host_info.h (HOST_VM_INFO) and mach/vm_statistics.h. The 15
    # natural_t fields are fixed even on 64-bit hosts. Speculative pages
    # are already counted in free_count.
    word = ctypes.c_uint32
    stats = (word * 15)()
    count = word(len(stats))
    host_self = lib.mach_host_self
    host_self.restype = word
    read = lib.host_statistics
    read.argtypes = (word, ctypes.c_int, ctypes.POINTER(word), ctypes.POINTER(word))
    release = lib.mach_port_deallocate
    release.argtypes = (word, word)
    task = word.in_dll(lib, "mach_task_self_")
    host = host_self()
    try:
        if read(host, 2, stats, ctypes.byref(count)) == 0 and count.value >= 3:
            return stats[0], stats[2]
        return None, None
    finally:
        release(task, host)


def system_memory(path=None):
    if path is None and sys.platform == "win32":
        return _windows_system_memory()
    if path is None and sys.platform == "darwin":
        import ctypes
        import os

        try:
            lib = ctypes.CDLL(None)
            read_value = lib.sysctlbyname
            read_value.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                   ctypes.c_void_p, ctypes.c_size_t)
            read_value.restype = ctypes.c_int

            def sysctl_int(name):
                value = ctypes.c_uint64()
                length = ctypes.c_size_t(ctypes.sizeof(value))
                if read_value(name, ctypes.byref(value), ctypes.byref(length), None, 0) == 0:
                    return value.value
                return None
            total = sysctl_int(b"hw.memsize")
            try:
                free_pages, inactive = _mac_vm_pages(lib)
            except (AttributeError, OSError, ValueError):
                free_pages = inactive = None
            if free_pages is None:
                free_pages = sysctl_int(b"vm.page_free_count")
            size = os.sysconf("SC_PAGE_SIZE")
            free = free_pages * size if free_pages is not None else None
            # Free + inactive is an estimate for sizing, not a guarantee
            # that every inactive page can be reclaimed immediately.
            available = free + inactive * size if free is not None and inactive is not None else None
            if available is not None and total is not None:
                available = min(available, total)
            return {"total": total, "available": available, "free": free, "swap_total": None, "swap_free": None}
        except (AttributeError, OSError, ValueError):
            return {}
    path = Path(path) if path is not None else Path("/proc/meminfo")
    try:
        values = {}
        for line in path.read_text().splitlines():
            key, rest = line.split(":", 1)
            values[key] = int(rest.split()[0]) * 1024
        return {"total": values.get("MemTotal"), "available": values.get("MemAvailable"),
                "swap_total": values.get("SwapTotal"), "swap_free": values.get("SwapFree")}
    except (OSError, ValueError, IndexError):
        return {}


def generation_rate(metrics):
    """Measured decoding throughput. Total request time includes unrelated work."""
    rate = metrics.get("tokens_per_second")
    if type(rate) in (int, float) and 0 < rate <= sys.float_info.max:
        return float(rate)
    return None


def speed_report(reply):
    def seconds(key):
        value = number(reply.get(key))
        return value / 1e9 if value is not None and value >= 0 else None
    def rate(count_key, duration_key):
        count, duration = number(reply.get(count_key)), seconds(duration_key)
        return count / duration if count is not None and duration and duration > 0 else None
    return {"generated_tokens": integer(reply.get("eval_count")),
            "prompt_tokens": integer(reply.get("prompt_eval_count")),
            "generation_tps": rate("eval_count", "eval_duration"),
            "prompt_tps": rate("prompt_eval_count", "prompt_eval_duration"),
            "load_seconds": seconds("load_duration"), "total_seconds": seconds("total_duration")}
