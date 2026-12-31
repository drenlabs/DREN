# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Bounded, reproducible floating LoRA edits with immutable source artifacts.

The public plan is data, never Python. CPU processing imports NumPy lazily in
the configured worker; inventory and recipe validation need only the stdlib.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import time
import uuid

MAX_FILE_BYTES = 2*1024**3
MAX_HEADER_BYTES = 16*1024**2
MAX_TENSOR_BYTES = 256*1024**2
MAX_EDIT_BYTES = 1024**3
MAX_OPERATIONS = 32
CHUNK_ELEMENTS = 262144
DTYPES = {"F16": 2, "BF16": 2, "F32": 4}
LIMITS = {"file_bytes": MAX_FILE_BYTES, "tensor_bytes": MAX_TENSOR_BYTES,
          "edited_bytes": MAX_EDIT_BYTES, "operations": MAX_OPERATIONS}
MAX_LIVE_VALUES = 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not accepted")
        result[key] = value
    return result


def parse_json(text):
    def invalid(value):
        raise ValueError("Non-finite JSON numbers are not accepted")
    return json.loads(text, object_pairs_hook=_object, parse_constant=invalid)


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e6:
        raise ValueError(f"{name} must be a finite number between -1,000,000 and 1,000,000")
    return float(value)


def normalize_recipe(values):
    if (not isinstance(values, dict) or set(values)-{"version", "operations"}
            or type(values.get("version", 1)) is not int or values.get("version", 1) != 1):
        raise ValueError("Use a version 1 weight recipe with an operations list")
    operations = values.get("operations")
    if not isinstance(operations, list) or not 1 <= len(operations) <= MAX_OPERATIONS:
        raise ValueError(f"Choose between 1 and {MAX_OPERATIONS} tensor operations")
    result = []
    for entry in operations:
        if not isinstance(entry, dict):
            raise ValueError("Every operation must be a JSON object")
        name, kind = entry.get("tensor"), entry.get("op")
        if not isinstance(name, str) or not 1 <= len(name) <= 1024 or not re.fullmatch(r".+\.lora_[AB]\.weight", name):
            raise ValueError("Select an exact saved LoRA A or B tensor name")
        fields = {"scale": {"value"}, "add": {"value"}, "clamp": {"min", "max"}, "zero": set()}
        if not isinstance(kind, str) or kind not in fields or set(entry) != {"tensor", "op"} | fields[kind]:
            raise ValueError("Use scale/add with value, clamp with min/max, or zero without extra fields")
        operation = {"tensor": name, "op": kind}
        for key in fields[kind]:
            operation[key] = _number(entry[key], key)
        if kind == "clamp" and operation["min"] > operation["max"]:
            raise ValueError("Clamp minimum must not exceed its maximum")
        result.append(operation)
    return {"version": 1, "operations": result}


def _live_name(value, title, limit):
    if not isinstance(value, str) or not 1 <= len(value) <= limit or any(ord(char) < 32 for char in value):
        raise ValueError(f"{title} must be nonempty text up to {limit} characters")
    return value


def _live_values(values):
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_LIVE_VALUES:
        raise ValueError(f"Read or edit between 1 and {MAX_LIVE_VALUES} numerical weights at a time")
    result = []
    for value in values:
        try:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Live weights must be finite numbers")
            result.append(float(value))
        except (OverflowError, TypeError) as error:
            raise ValueError("Live weights must be finite numbers") from error
    return result


def cast_numeric_values(dtype, values):
    """Round explicit numbers exactly to a supported stored floating dtype."""
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ValueError("Live edits support F16, BF16 and F32 floating parameters; packed quantized weights are not editable")
    values = _live_values(values)
    result = []
    try:
        for value in values:
            if dtype == "BF16":
                bits = struct.unpack("<I", struct.pack("<f", value))[0]
                bits = ((bits+0x7fff+((bits >> 16) & 1)) >> 16) << 16
                rounded = struct.unpack("<f", struct.pack("<I", bits & 0xffffffff))[0]
            else:
                code = "<e" if dtype == "F16" else "<f"
                rounded = struct.unpack(code, struct.pack(code, value))[0]
            if not math.isfinite(rounded):
                raise ValueError("A requested value overflows the parameter dtype")
            result.append(rounded)
    except (OverflowError, struct.error) as error:
        raise ValueError("A requested value overflows the parameter dtype") from error
    return result


def snapshot_numeric_slice(model_id, tensor, dtype, shape, offset, values):
    """Content-bound numerical window; worker supplies real current parameters."""
    _live_name(model_id, "Loaded model identity", 128)
    _live_name(tensor, "Tensor name", 1024)
    if not isinstance(shape, list) or len(shape) > 16 or any(type(value) is not int or value < 1 for value in shape):
        raise ValueError("Tensor shape must contain positive integer dimensions")
    saved = cast_numeric_values(dtype, values)
    if type(offset) is not int or offset < 0 or offset+len(saved) > math.prod(shape):
        raise ValueError("The numerical slice is outside the tensor")
    snapshot = {"model_id": model_id, "tensor": tensor, "dtype": dtype, "shape": list(shape),
                "offset": offset, "values": saved}
    snapshot["slice_id"] = digest(snapshot)
    return snapshot


def normalize_live_edit(values):
    fields = {"model_id", "tensor", "offset", "values", "expected_slice_id"}
    if not isinstance(values, dict) or set(values) != fields:
        raise ValueError("Live edits need model_id, tensor, offset, values and expected_slice_id from the inspected slice")
    _live_name(values["model_id"], "Loaded model identity", 128)
    _live_name(values["tensor"], "Tensor name", 1024)
    if type(values["offset"]) is not int or values["offset"] < 0:
        raise ValueError("Slice offset must be a nonnegative integer")
    token = values["expected_slice_id"]
    if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError("Read the current numerical slice before preparing an edit")
    return {**values, "values": _live_values(values["values"])}


def preview_numeric_edit(snapshot, requested_values):
    fields = {"model_id", "tensor", "dtype", "shape", "offset", "values", "slice_id"}
    if not isinstance(snapshot, dict) or set(snapshot) != fields:
        raise ValueError("Read a numerical slice from the loaded model first")
    verified = snapshot_numeric_slice(snapshot["model_id"], snapshot["tensor"], snapshot["dtype"],
                                      snapshot["shape"], snapshot["offset"], snapshot["values"])
    if canonical(verified) != canonical(snapshot):
        raise ValueError("The numerical slice identity is invalid; read it again")
    requested = _live_values(requested_values)
    if len(requested) != len(snapshot["values"]):
        raise ValueError("Replace exactly the inspected number of weights")
    saved = cast_numeric_values(snapshot["dtype"], requested)
    differences = [after-before for before, after in zip(snapshot["values"], saved)]
    proposal = {"status": "preview", "before": verified, "requested_values": requested, "values": saved,
        "statistics": {"changed_elements": sum(before != after for before, after in zip(snapshot["values"], saved)),
                       "delta_l2": math.sqrt(math.fsum(value*value for value in differences)),
                       "max_abs_delta": max(map(abs, differences)),
                       "rounded_elements": sum(wanted != actual for wanted, actual in zip(requested, saved))},
        "apply_request": {"model_id": snapshot["model_id"], "tensor": snapshot["tensor"], "offset": snapshot["offset"],
                          "values": saved, "expected_slice_id": snapshot["slice_id"]}}
    proposal["proposal_id"] = digest(proposal)
    return proposal


def _cancel(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("Weight operation cancelled; the source adapter was not changed")


def _hash_file(path, cancelled=None):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            _cancel(cancelled)
            data = handle.read(8*1024**2)
            if not data:
                return checksum.hexdigest()
            checksum.update(data)


def _inside(root, name):
    path = root/name
    if not path.resolve().is_relative_to(root):
        raise ValueError("Adapter files must stay inside the selected source folder")
    if not path.is_file():
        raise ValueError(f"The source adapter is missing {name}")
    return path


def inspect_adapter(source_dir):
    root = Path(source_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Choose a local LoRA adapter folder")
    configuration = _inside(root, "adapter_config.json")
    if configuration.stat().st_size > 1024**2:
        raise ValueError("Adapter configuration exceeds 1 MiB")
    config = parse_json(configuration.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config.get("peft_type") != "LORA" or config.get("use_dora")
            or config.get("use_rslora") or config.get("rank_pattern") or config.get("alpha_pattern")
            or config.get("modules_to_save") or config.get("bias", "none") != "none"):
        raise ValueError("Weight edits currently support ordinary LoRA adapters without DoRA, RSLoRA, rank patterns, saved modules or bias training")
    rank = config.get("r")
    if type(rank) is not int or not 1 <= rank <= 4096:
        raise ValueError("The adapter must declare a valid LoRA rank")
    path = _inside(root, "adapter_model.safetensors")
    size = path.stat().st_size
    if not 8 < size <= MAX_FILE_BYTES:
        raise ValueError("Adapter weights must fit the 2 GiB file limit")
    with path.open("rb") as handle:
        prefix = handle.read(8)
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= MAX_HEADER_BYTES or length > size-8 or length % 8:
            raise ValueError("Invalid or oversized safetensors header")
        header = parse_json(handle.read(length).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be an object")
    rows, pairs = [], defaultdict(dict)
    for name, record in header.items():
        if name == "__metadata__":
            if not isinstance(record, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in record.items()):
                raise ValueError("Invalid safetensors metadata")
            continue
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", name)
        if not match or len(name) > 1024:
            raise ValueError("Only floating LoRA A/B tensors are editable; packed base weights and quantization state are unsupported")
        if not isinstance(record, dict) or set(record) != {"dtype", "shape", "data_offsets"}:
            raise ValueError("Invalid safetensors tensor descriptor")
        dtype, shape, offsets = record["dtype"], record["shape"], record["data_offsets"]
        if not isinstance(dtype, str) or dtype not in DTYPES:
            raise ValueError("Only F16, BF16 and F32 adapter tensors are supported; raw quantized bytes cannot be edited as weights")
        if not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("LoRA edits require nonempty two-dimensional tensors")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets):
            raise ValueError("Invalid tensor offsets")
        elements = math.prod(shape)
        if not 0 <= offsets[0] <= offsets[1] <= size-8-length or offsets[1]-offsets[0] != elements*DTYPES[dtype]:
            raise ValueError("Tensor shape, dtype and stored byte range disagree")
        if shape[0 if match[2] == "A" else 1] != rank:
            raise ValueError("LoRA tensor shape does not match the declared rank")
        rows.append({"name": name, "dtype": dtype, "shape": shape, "offset": 8+length+offsets[0],
                     "bytes": offsets[1]-offsets[0], "elements": elements})
        pairs[match[1]][match[2]] = shape
    if not rows or len(rows) > 4096 or any(set(value) != {"A", "B"} for value in pairs.values()):
        raise ValueError("Choose a complete adapter with paired LoRA A/B tensors, up to 4,096 tensors")
    cursor = 8+length
    for row in sorted(rows, key=lambda row: row["offset"]):
        if row["offset"] != cursor:
            raise ValueError("Safetensors ranges must be contiguous and non-overlapping")
        cursor += row["bytes"]
    if cursor != size:
        raise ValueError("Safetensors payload contains unclaimed bytes")
    return {"source_dir": str(root), "weights_bytes": size, "rank": rank,
            "base_model": config.get("base_model_name_or_path", ""), "tensors": rows, "limits": dict(LIMITS)}


def _identity(source, cancelled=None):
    root = Path(source)
    return {name: _hash_file(_inside(root, name), cancelled) for name in ("adapter_config.json", "adapter_model.safetensors")}


def _decode(raw, dtype, np):
    if dtype == "BF16":
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return np.frombuffer(raw, dtype="<f2" if dtype == "F16" else "<f4").astype(np.float64)


def _encode(values, dtype, np):
    with np.errstate(over="ignore", invalid="ignore"):
        if dtype == "BF16":
            bits = values.astype("<f4").view("<u4")
            rounded = bits + np.uint32(0x7fff) + ((bits >> 16) & np.uint32(1))
            raw = (rounded >> 16).astype("<u2").tobytes()
        else:
            raw = values.astype("<f2" if dtype == "F16" else "<f4").tobytes()
    decoded = _decode(raw, dtype, np)
    if not np.isfinite(decoded).all():
        raise ValueError("An edit overflows the saved tensor dtype; reduce the change")
    return raw, decoded


def _process(source, inventory, recipe, cancelled=None, progress=None, destination=None):
    try:
        import numpy as np
    except ImportError as error:
        raise ValueError("Weight editing needs NumPy in the configured worker Python") from error
    by_name = {row["name"]: row for row in inventory["tensors"]}
    operations = defaultdict(list)
    for operation in recipe["operations"]:
        if operation["tensor"] not in by_name:
            raise ValueError("Tensor is absent from the selected adapter: " + operation["tensor"])
        operations[operation["tensor"]].append(operation)
    if any(by_name[name]["bytes"] > MAX_TENSOR_BYTES for name in operations):
        raise ValueError("An edited tensor exceeds the 256 MiB limit")
    if sum(by_name[name]["bytes"] for name in operations) > MAX_EDIT_BYTES:
        raise ValueError("Selected tensor edits exceed 1 GiB")
    statistics = []
    with (Path(source)/"adapter_model.safetensors").open("rb") as incoming:
        # Unselected tensors are preserved verbatim, but the exported adapter
        # must not silently carry existing NaNs or infinities into a new variant.
        for row in inventory["tensors"]:
            if row["name"] in operations:
                continue
            incoming.seek(row["offset"])
            remaining = row["elements"]
            while remaining:
                _cancel(cancelled)
                count = min(CHUNK_ELEMENTS, remaining)
                raw = incoming.read(count*DTYPES[row["dtype"]])
                if len(raw) != count*DTYPES[row["dtype"]] or not np.isfinite(_decode(raw, row["dtype"], np)).all():
                    raise ValueError("Source adapter has truncated or non-finite values in " + row["name"])
                remaining -= count
        outgoing = destination.open("r+b") if destination is not None else None
        try:
            for index, (name, edits) in enumerate(operations.items()):
                row = by_name[name]
                incoming.seek(row["offset"])
                if outgoing:
                    outgoing.seek(row["offset"])
                remaining = row["elements"]
                before_hash, after_hash = hashlib.sha256(), hashlib.sha256()
                before_squares = after_squares = delta_squares = maximum_delta = 0.0
                changed = 0
                while remaining:
                    _cancel(cancelled)
                    count = min(CHUNK_ELEMENTS, remaining)
                    raw = incoming.read(count*DTYPES[row["dtype"]])
                    if len(raw) != count*DTYPES[row["dtype"]]:
                        raise ValueError("Source tensor changed or was truncated")
                    original = _decode(raw, row["dtype"], np)
                    if not np.isfinite(original).all():
                        raise ValueError("Source adapter contains non-finite values in " + name)
                    values = original.copy()
                    for edit in edits:
                        if edit["op"] == "scale":
                            values *= edit["value"]
                        elif edit["op"] == "add":
                            values += edit["value"]
                        elif edit["op"] == "clamp":
                            np.clip(values, edit["min"], edit["max"], out=values)
                        else:
                            values.fill(0)
                    output, final = _encode(values, row["dtype"], np)
                    delta = final-original
                    before_squares += float(np.dot(original, original))
                    after_squares += float(np.dot(final, final))
                    delta_squares += float(np.dot(delta, delta))
                    maximum_delta = max(maximum_delta, float(np.max(np.abs(delta))))
                    changed += int(np.count_nonzero(final != original))
                    before_hash.update(raw)
                    after_hash.update(output)
                    if outgoing:
                        outgoing.write(output)
                    remaining -= count
                statistics.append({"tensor": name, "dtype": row["dtype"], "shape": row["shape"], "elements": row["elements"],
                    "changed_elements": changed, "before_l2": math.sqrt(before_squares), "after_l2": math.sqrt(after_squares),
                    "delta_l2": math.sqrt(delta_squares), "delta_rms": math.sqrt(delta_squares/row["elements"]),
                    "max_abs_delta": maximum_delta, "before_sha256": before_hash.hexdigest(), "after_sha256": after_hash.hexdigest()})
                if progress:
                    progress(stage="editing" if outgoing else "preview", completed=index+1, total=len(operations), message=name)
            if outgoing:
                outgoing.flush()
                os.fsync(outgoing.fileno())
        finally:
            if outgoing:
                outgoing.close()
    return statistics


def preview_edit(source_dir, output_root, recipe, cancelled=None, progress=None):
    normalized = normalize_recipe(recipe)
    inventory = inspect_adapter(source_dir)
    source = inventory["source_dir"]
    output = Path(output_root).expanduser().resolve()
    if not str(output_root).strip() or output == Path(source) or output.is_relative_to(Path(source)):
        raise ValueError("Choose an output folder outside the source adapter")
    identity = _identity(source, cancelled)
    statistics = _process(source, inventory, normalized, cancelled, progress)
    if identity != _identity(source, cancelled):
        raise ValueError("The source adapter changed during preview; inspect it again")
    proposal = {"status": "preview", "version": 1, "source_dir": source, "output_root": str(output),
                "source_hashes": identity, "recipe": normalized, "statistics": statistics,
                "weights_bytes": inventory["weights_bytes"], "limits": dict(LIMITS)}
    proposal["proposal_id"] = digest(proposal)
    return proposal


def _copy(source, destination, cancelled):
    checksum = hashlib.sha256()
    with source.open("rb") as incoming, destination.open("xb") as outgoing:
        while True:
            _cancel(cancelled)
            block = incoming.read(8*1024**2)
            if not block:
                outgoing.flush()
                os.fsync(outgoing.fileno())
                return checksum.hexdigest()
            checksum.update(block)
            outgoing.write(block)


def apply_edit(source_dir, output_root, recipe, preview, cancelled=None, progress=None):
    if not isinstance(preview, dict) or not isinstance(preview.get("proposal_id"), str):
        raise ValueError("Preview the exact recipe before creating an edited adapter")
    fresh = preview_edit(source_dir, output_root, recipe, cancelled, progress)
    if canonical(fresh) != canonical(preview):
        raise ValueError("The source, output folder, recipe or preview changed; review a fresh preview")
    _cancel(cancelled)
    source, root = Path(fresh["source_dir"]), Path(fresh["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    identity = uuid.uuid4().hex
    staging = root/(".dren-weight-"+identity+".partial")
    final = root/("adapter-edit-"+time.strftime("%Y%m%d-%H%M%S")+"-"+identity)
    staging.mkdir(exist_ok=False)
    published = False
    try:
        for name, expected in fresh["source_hashes"].items():
            if _copy(_inside(source, name), staging/name, cancelled) != expected:
                raise ValueError("The source changed while its immutable copy was being created")
        statistics = _process(source, inspect_adapter(source), fresh["recipe"], cancelled, progress,
                              staging/"adapter_model.safetensors")
        if canonical(statistics) != canonical(fresh["statistics"]):
            raise ValueError("Applied deltas no longer match the reviewed preview")
        inspect_adapter(staging)
        if _identity(source, cancelled) != fresh["source_hashes"]:
            raise ValueError("The source adapter changed before publication; no edited adapter was published")
        hashes = _identity(staging, cancelled)
        manifest = {"format": "dren-weight-edit", "version": 1, "created_at": time.time(),
                    "proposal": fresh, "output_hashes": hashes,
                    "continuation": "Adapter weights only. Use warm start; optimizer and RNG state are not preserved."}
        with (staging/"dren-weight-edit.json").open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
            handle.flush()
            os.fsync(handle.fileno())
        _cancel(cancelled)
        if final.exists():
            raise ValueError("The export destination already exists")
        staging.rename(final)
        published = True
        return {"status": "complete", "adapter_path": str(final), "manifest_path": str(final/"dren-weight-edit.json"),
                "proposal_id": fresh["proposal_id"], "statistics": statistics, "source_unchanged": True}
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)
