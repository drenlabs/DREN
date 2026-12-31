# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Explicit CUDA placement and cross-process GPU ownership for training.

No ML imports: inventory and planning are usable in the desktop environment.
Model parallelism is a single process with complete decoder blocks on each GPU,
not DDP, tensor parallelism, or a claim of linear throughput scaling.
"""
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time


def normalize_gpu_selection(gpu_ids, strategy="single"):
    if strategy not in ("single", "model_parallel"):
        raise ValueError("Choose Single GPU or Split model across GPUs")
    if (not isinstance(gpu_ids, list) or not gpu_ids or len(gpu_ids) > 256
            or any(type(value) is not int or not 0 <= value <= 255 for value in gpu_ids)):
        raise ValueError("GPU IDs must be a nonempty list of CUDA device indices from 0 to 255")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("Each GPU may be selected only once")
    if strategy == "single" and len(gpu_ids) != 1:
        raise ValueError("Single GPU training requires exactly one selected GPU")
    if strategy == "model_parallel" and len(gpu_ids) < 2:
        raise ValueError("Split model training requires at least two selected GPUs")
    return list(gpu_ids)


def query_gpus():
    """Return physical NVIDIA indices; inaccessible/filtered devices are excluded.

    Selection IDs remain physical nvidia-smi indices, including under a parent
    CUDA_VISIBLE_DEVICES mask. UUIDs are used when creating the worker's mask.
    """
    from runtime_paths import nvidia_smi, external_process_context
    executable = nvidia_smi()
    if not executable:
        return {"available": False, "gpus": [], "error": "NVIDIA GPU inventory is unavailable (nvidia-smi not found)."}
    try:
        with external_process_context():
            result = subprocess.run([executable, "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used,utilization.gpu,pci.bus_id",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                    timeout=5, check=True)
        rows = []
        for values in csv.reader(io.StringIO(result.stdout)):
            if not values:
                continue
            if len(values) != 8:
                raise ValueError("Unexpected GPU inventory response")
            index, identity, name, total, free, used, utilization, bus = (value.strip() for value in values)
            rows.append({"index": int(index), "uuid": identity, "name": name,
                         "total_bytes": int(float(total)*1024**2), "free_bytes": int(float(free)*1024**2),
                         "used_bytes": int(float(used)*1024**2),
                         "utilization": int(utilization) if utilization.isdigit() else None,
                         "pci_bus_id": bus})
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            allowed = [token.strip() for token in visible.split(",")]
            if any(token.isdigit() for token in allowed) and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
                return {"available": False, "gpus": [], "error":
                    "Numeric CUDA_VISIBLE_DEVICES is ambiguous without CUDA_DEVICE_ORDER=PCI_BUS_ID. Use NVIDIA GPU UUIDs or set PCI_BUS_ID ordering before launching DREN."}
            ordered = sorted(rows, key=lambda row: row["pci_bus_id"])
            chosen = []
            for token in allowed:
                matches = ([ordered[int(token)]] if token.isdigit() and int(token) < len(ordered) else
                           [row for row in rows if token.startswith("GPU-") and row["uuid"].startswith(token)])
                # CUDA stops at the first invalid selection. Never broaden an
                # inherited visibility mask by keeping later tokens instead.
                if len(matches) != 1 or matches[0] in chosen:
                    break
                chosen.append(matches[0])
            rows = chosen
        return {"available": bool(rows), "gpus": rows,
                "error": None if rows else "No accessible NVIDIA GPUs were found."}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"available": False, "gpus": [], "error": f"GPU inventory failed: {error}"}


def build_device_map(model_config, gpu_ids):
    """Deterministic complete-layer mapping for verified decoder module layouts."""
    ids = normalize_gpu_selection(gpu_ids, "model_parallel")
    if model_config.get("model_type") not in ("llama", "mistral", "qwen2", "qwen3"):
        raise ValueError("Split model training currently supports Llama, Mistral, Qwen2 and Qwen3 text decoders")
    count = model_config.get("num_hidden_layers")
    if type(count) is not int or count < len(ids):
        raise ValueError("The model must have at least one decoder layer for each selected GPU")
    # Root covers rotary embeddings and architecture auxiliaries. Both ends stay
    # on the primary GPU, also preserving tied embedding/output storage.
    placement = {"": ids[0], "model.embed_tokens": ids[0], "model.norm": ids[0], "lm_head": ids[0]}
    for layer in range(count):
        placement[f"model.layers.{layer}"] = ids[min(len(ids)-1, layer*len(ids)//count)]
    return placement


def validate_cuda_devices(torch, gpu_ids):
    if not torch.cuda.is_available():
        raise ValueError("QLoRA training requires an available CUDA GPU. Choose a GPU Python environment with CUDA-enabled PyTorch.")
    count = torch.cuda.device_count()
    for identity in gpu_ids:
        if identity >= count:
            raise ValueError(f"Selected CUDA device {identity} is unavailable; runtime exposes {count} GPU(s)")
        with torch.cuda.device(identity):
            if not torch.cuda.is_bf16_supported():
                raise ValueError(f"This QLoRA recipe requires BF16 support on CUDA device {identity}. Precision is not changed automatically.")
    torch.cuda.set_device(gpu_ids[0])


def gpu_memory_snapshot(torch, gpu_ids):
    rows = []
    for identity in gpu_ids:
        with torch.cuda.device(identity):
            rows.append({"index": identity, "name": torch.cuda.get_device_name(identity),
                         "allocated_bytes": torch.cuda.memory_allocated(),
                         "reserved_bytes": torch.cuda.memory_reserved(),
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
    return rows


class GpuLease:
    """OS-held exclusive UUID locks; process exit releases them automatically."""
    def __init__(self, identities, directory=None):
        from runtime_paths import _platform_directories
        self.identities = sorted(set(identities))
        # Resource ownership spans workspaces, even when their DREN_STATE_DIRs
        # differ. The explicit directory argument is only for isolated tests.
        self.directory = Path(directory) if directory is not None else _platform_directories()[1]/"gpu-locks"
        self.handles = []

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            for identity in self.identities:
                path = self.directory/(hashlib.sha256(identity.encode()).hexdigest()+".lock")
                handle = path.open("a+b")
                try:
                    if os.name == "nt":
                        import msvcrt
                        if path.stat().st_size == 0:
                            handle.write(b" ")
                            handle.flush()
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (OSError, IOError) as error:
                    handle.close()
                    raise ValueError(f"GPU {identity} is already reserved by another DREN training job") from error
                self.handles.append(handle)
                handle.seek(0)
                handle.truncate()
                handle.write(json.dumps({"gpu": identity, "pid": os.getpid(), "started_at": time.time()}).encode())
                handle.flush()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        for handle in reversed(self.handles):
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
        self.handles.clear()


@contextmanager
def training_gpu_context(plan, directory=None):
    """Call before importing CUDA libraries, only in the dedicated worker."""
    if os.environ.get("WORLD_SIZE", "1") not in ("", "1") or os.environ.get("LOCAL_RANK", "-1") not in ("", "-1"):
        raise ValueError("DREN training runs in one process; launch it directly, outside torchrun or distributed launchers")
    ids = normalize_gpu_selection(plan.get("gpu_ids", [0]), plan.get("gpu_strategy", "single"))
    snapshot = query_gpus()
    inventory = {row["index"]: row for row in snapshot["gpus"]}
    missing = [identity for identity in ids if identity not in inventory]
    if missing:
        raise ValueError("Selected GPUs are unavailable: " + ", ".join(map(str, missing)) +
                         (". " + snapshot["error"] if snapshot.get("error") else ""))
    devices = [inventory[identity] for identity in ids]
    if any(not row["uuid"].startswith("GPU-") for row in devices):
        raise ValueError("GPU inventory did not provide stable NVIDIA GPU UUIDs")
    original = {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
    with GpuLease([row["uuid"] for row in devices], directory):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(row["uuid"] for row in devices)
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        try:
            yield {"strategy": plan.get("gpu_strategy", "single"), "devices": devices,
                   "logical_ids": list(range(len(ids))), "selected_ids": ids,
                   "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}
        finally:
            for key, value in original.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
