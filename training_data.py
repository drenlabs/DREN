# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Deterministic split, audit, run-history and checkpoint integrity helpers."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys

from local_models import read_json
from model_settings import (dataset_kind, example_characters, example_preview,
                            read_examples)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path, cancelled=None):
    with Path(path).expanduser().open("rb") as handle:
        if cancelled is not None:
            checksum = hashlib.sha256()
            while True:
                if cancelled():
                    raise InterruptedError("Stopped while verifying model files; no training step was started.")
                chunk = handle.read(8*1024**2)
                if not chunk:
                    return checksum.hexdigest()
                checksum.update(chunk)
        return hashlib.file_digest(handle, "sha256").hexdigest()


def model_weight_files(model_path):
    """Ordered safetensors paths, validating bounded index and path containment.

    The monolithic name takes precedence, preserving existing checkpoint
    identities. Indexed layouts accept flat relative safetensors filenames.
    """
    root = Path(model_path).expanduser().resolve()
    def contained(path):
        if not path.resolve().is_relative_to(root):
            raise ValueError("Model weight files must stay within the selected model directory")
        return path
    monolithic = contained(root/"model.safetensors")
    if monolithic.is_file():
        return [monolithic]
    index_path = contained(root/"model.safetensors.index.json")
    if not index_path.is_file():
        raise ValueError("The model needs model.safetensors or model.safetensors.index.json with all its shards")
    index = read_json(index_path, limit=16*1024**2)
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping or any(not isinstance(key, str) or not key for key in mapping):
        raise ValueError("The safetensors index needs a nonempty tensor-to-shard weight_map")
    names = set()
    for name in mapping.values():
        if (not isinstance(name, str) or not name or len(name) > 255 or "/" in name or "\\" in name
                or ":" in name or not name.endswith(".safetensors") or name in (".safetensors", "..safetensors")):
            raise ValueError("The safetensors index contains an invalid shard filename")
        names.add(name)
    if len(names) > 4096:
        raise ValueError("The safetensors index exceeds 4,096 shards")
    paths = [contained(root/name) for name in sorted(names)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise ValueError("Missing model weight shards: " + ", ".join(missing[:8]))
    return paths


def model_weights_fingerprint(model_path, cancelled=None):
    """Content identity for monolithic or indexed sharded model weights.

    Hashes both the index and every referenced shard. Single-file fingerprints
    remain byte-for-byte compatible with earlier DREN full-state checkpoints.
    """
    root = Path(model_path).expanduser().resolve()
    paths = model_weight_files(root)
    index = root/"model.safetensors.index.json"
    indexed = paths != [root/"model.safetensors"]
    files = ([index] if indexed else []) + paths
    fingerprints = {}
    versions = {}
    for path in files:
        before = path.stat()
        versions[path] = (before.st_size, before.st_mtime_ns, before.st_ino)
        fingerprints[path.name] = file_hash(path, cancelled)
        after = path.stat()
        if versions[path] != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError("Model files changed during fingerprinting; retry with stable model files")
    for path in files:
        after = path.stat()
        if versions[path] != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError("Model files changed during fingerprinting; retry with stable model files")
    if not indexed:
        return fingerprints["model.safetensors"]
    # Re-resolve after all shards; an edit must not hide a newly referenced file.
    if paths != model_weight_files(root) or fingerprints[index.name] != file_hash(index, cancelled):
        raise ValueError("The model weight index changed during fingerprinting")
    return digest({"format": "dren-sharded-safetensors-v1", "files": fingerprints})


def tokenizer_assets_fingerprint(model_path):
    """Identify local tokenizer assets, including additions/removals and named templates."""
    root = Path(model_path)
    paths = set()
    for pattern in ("tokenizer*", "vocab.*", "merges.txt", "special_tokens_map.json",
                    "added_tokens.json", "*.model", "chat_template*", "*.jinja"):
        for path in root.glob(pattern):
            if path.is_file():
                paths.add(path)
            elif path.is_dir():
                paths.update(child for child in path.rglob("*") if child.is_file())
    return digest({path.relative_to(root).as_posix(): file_hash(path) for path in sorted(paths)})


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".writing")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def example_identity(row):
    """Content identity; preserve historical conversation hashes for resume."""
    return digest({"text": row["text"]}) if "text" in row else digest(row["messages"])


def example_group(row):
    if "text" in row:
        return digest({"source_id": row["source_id"]}) if row.get("source_id") else example_identity(row)
    return digest(row["messages"][:-1])


def example_group_ids(rows):
    """Join source groups connected by duplicate text before any deduplication."""
    kind = dataset_kind(rows)
    groups = [example_group(row) for row in rows]
    if kind == "conversations":
        return groups
    parents = {group: group for group in groups}

    def root(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    by_content = {}
    for row, group in zip(rows, groups):
        identity = example_identity(row)
        if identity in by_content:
            left, right = root(group), root(by_content[identity])
            parents[max(left, right)] = min(left, right)
        else:
            by_content[identity] = group
    return [root(group) for group in groups]


def validate_dataset_recipe(rows, plan):
    kind = dataset_kind(rows)
    if kind == "documents":
        if plan["assistant_only"]:
            raise ValueError("Raw document training learns all text. Disable 'Train on assistant responses only'.")
        if plan["chat_template"]:
            raise ValueError("Raw document training does not use a chat template. Clear the custom chat template.")
        if plan["packing"]:
            raise ValueError("Disable sequence packing for raw documents; document windows already preserve their own boundaries.")
    return kind


def document_token_ids(row, tokenizer):
    """Tokenize data directly; an EOS belongs only at the real document end."""
    return _document_ids_with_eos(tokenizer.encode(row["text"], add_special_tokens=False), tokenizer)


def _document_ids_with_eos(tokens, tokenizer):
    eos = tokenizer.eos_token_id
    if type(eos) is not int or eos < 0:
        raise ValueError("Raw document training requires a tokenizer end-of-sequence token")
    ids = list(tokens)
    if not ids or ids[-1] != eos:
        ids.append(eos)
    if len(ids) < 2:
        raise ValueError("A document needs at least one content token before its end-of-sequence token")
    return ids


def document_chunks(row, tokenizer, sequence_length):
    """Retain every next-token target using one context token at each boundary."""
    return list(_document_windows(document_token_ids(row, tokenizer), sequence_length))


def _document_windows(ids, sequence_length):
    if type(sequence_length) is not int or sequence_length < 2:
        raise ValueError("Document windows need at least two tokens")
    start = 0
    while start < len(ids)-1:
        end = min(start+sequence_length, len(ids))
        chunk = ids[start:end]
        # Causal shifting also ignores position zero. Keeping that mask explicit
        # makes the pretokenized loss contract visible to collators and audits.
        yield {"input_ids": chunk, "labels": [-100]+chunk[1:]}
        if end == len(ids):
            break
        start = end-1


def document_columns(examples, tokenizer, sequence_length, check_stop):
    """Prepare one split without joining documents or padding the last window."""
    columns = {"input_ids": [], "labels": []}
    offset = 0
    while offset < len(examples):
        check_stop()
        end, chars = offset + 1, len(examples[offset]["text"])
        while end < len(examples) and end - offset < 64:
            size = len(examples[end]["text"])
            if chars + size > 131072:
                break
            end += 1
            chars += size
        texts = [row["text"] for row in examples[offset:end]]
        if getattr(tokenizer, "is_fast", False):
            ids = tokenizer(texts, add_special_tokens=False, padding=False, truncation=False,
                            return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        else:
            ids = (tokenizer.encode(text, add_special_tokens=False) for text in texts)
        for tokens in ids:
            check_stop()
            for chunk in _document_windows(_document_ids_with_eos(tokens, tokenizer), sequence_length):
                columns["input_ids"].append(chunk["input_ids"])
                columns["labels"].append(chunk["labels"])
        offset = end
    return columns


def prepared_token_stats(dataset, evaluation_checksum=None):
    """Hash the exact prepared rows used by older runs and count their supervised targets."""
    if dataset is None:
        return None
    input_count = loss_count = 0
    checksum = hashlib.sha256()
    for row in dataset:
        ids = row["input_ids"]
        labels = row.get("labels", ids)
        targets = len(labels) - labels.count(-100)
        if labels and labels[0] != -100:
            targets -= 1  # The first position is context for the causal language model.
        if targets < 1:
            raise ValueError("An example has no learning targets after formatting/masking")
        input_count += len(ids)
        loss_count += targets
        encoded = json.dumps({"input_ids": ids, "labels": labels}, sort_keys=True).encode() + b"\n"
        checksum.update(encoded)
        if evaluation_checksum is not None:
            evaluation_checksum.update(encoded)
    return {"sequences": len(dataset), "input_tokens": input_count, "loss_tokens": loss_count,
            "sha256": checksum.hexdigest()}


def grouped_split(rows, fraction, seed, deduplicate=True):
    kind = dataset_kind(rows)
    fingerprints = [example_identity(row) for row in rows]
    original_groups = example_group_ids(rows)
    duplicate_count = len(rows)-len(set(fingerprints))
    seen, unique, unique_groups = set(), [], []
    for row, fingerprint, group in zip(rows, fingerprints, original_groups):
        if deduplicate and fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(row)
        unique_groups.append(group)
    groups = defaultdict(list)
    for index, group in enumerate(unique_groups):
        groups[group].append(index)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    evaluation_keys = set()
    if fraction:
        if len(keys) < 2:
            label = "source document groups" if kind == "documents" else "prompt contexts"
            raise ValueError(f"Held-out evaluation needs at least two distinct {label}")
        target = max(1, round(len(unique)*fraction))
        first = min(keys, key=lambda key: abs(len(groups[key])-target))
        evaluation_keys.add(first)
        count = len(groups[first])
        for key in keys:
            if key in evaluation_keys or len(evaluation_keys) == len(keys)-1:
                continue
            candidate = count+len(groups[key])
            if abs(target-candidate) < abs(target-count):
                evaluation_keys.add(key)
                count = candidate
    training, evaluation = [], []
    for row, group in zip(unique, unique_groups):
        (evaluation if group in evaluation_keys else training).append(row)
    if not training:
        raise ValueError("The training split is empty")
    report = {"input_examples": len(rows), "unique_examples": len(set(fingerprints)),
              "exact_duplicates": duplicate_count, "duplicates_removed": duplicate_count if deduplicate else 0,
              "prompt_groups": len(groups), "train_examples": len(training), "eval_examples": len(evaluation),
              "dataset_kind": kind, "group_count": len(groups),
              "document_groups": len(groups) if kind == "documents" else 0,
              "requested_eval_fraction": fraction, "actual_eval_fraction": len(evaluation)/len(unique),
              "split_fingerprint": digest({"train": [example_identity(x) for x in training],
                                            "eval": [example_identity(x) for x in evaluation]})}
    return training, evaluation, report


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered)-1)*fraction
    low = int(position)
    high = min(len(ordered)-1, low+1)
    return ordered[low]+(ordered[high]-ordered[low])*(position-low)


def dataset_audit(path, model_path=None, template="", token_limit=1000, sequence_length=1024):
    if not 0 <= token_limit <= 100000 or not 128 <= sequence_length <= 8192:
        raise ValueError("Invalid token audit limits")
    rows = list(read_examples(path))
    kind = dataset_kind(rows)
    roles = Counter(m["role"] for row in rows for m in row.get("messages", []))
    sizes = [example_characters(row) for row in rows]
    hashes = [example_identity(row) for row in rows]
    groups = defaultdict(set)
    for row, group in zip(rows, example_group_ids(rows)):
        groups[group].add(example_identity(row) if kind == "documents" else row["messages"][-1]["content"])
    result = {"path": str(Path(path).expanduser().resolve()), "examples": len(rows), "characters": sum(sizes),
              "roles": dict(roles), "exact_duplicates": len(rows)-len(set(hashes)),
              "dataset_kind": kind, "group_count": len(groups),
              "document_groups": len(groups) if kind == "documents" else 0,
              "prompt_groups": len(groups), "multi_answer_groups": sum(len(v)>1 for v in groups.values()) if kind == "conversations" else 0,
              "min_characters": min(sizes), "max_characters": max(sizes), "mean_characters": statistics.fmean(sizes),
              "preview": [example_preview(row) for row in rows[:2]],
              "token_audit": None}
    if model_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        subset = rows[:token_limit] if token_limit else rows
        lengths, examples, formatted, prepared_sequences, loss_tokens = [], [], [], 0, 0
        for index, row in enumerate(subset, 1):
            if kind == "documents":
                text = row["text"]
                ids = document_token_ids(row, tokenizer)
                length = len(ids)
                sequences = max(1, math.ceil((length-1)/(sequence_length-1)))
                prepared_sequences += sequences
                loss_tokens += length-1
            else:
                text = tokenizer.apply_chat_template(row["messages"], chat_template=template or None, tokenize=False, add_generation_prompt=False)
                length = len(tokenizer.encode(text, add_special_tokens=False))+1
                sequences = 1
            lengths.append(length)
            if index <= 2:
                formatted.append({"row": index, "text": text[:4096], "truncated_preview": len(text)>4096})
            if index <= 200:
                examples.append({"row": index, "tokens": length, "messages": len(row.get("messages", [])),
                                 "answer_tokens_standalone": len(tokenizer.encode(row["messages"][-1]["content"], add_special_tokens=False)) if kind == "conversations" else None,
                                 "sequences": sequences,
                                 "oversize": length > sequence_length})
        histogram = [0]*24
        maximum = max(lengths)
        for value in lengths:
            histogram[min(23, int(value/max(1, maximum)*24))] += 1
        result["token_audit"] = {"analyzed": len(lengths), "total_examples": len(rows), "scope": "first rows" if len(lengths)<len(rows) else "all rows",
                                 "min": min(lengths), "mean": statistics.fmean(lengths), "p50": percentile(lengths, .5),
                                 "p95": percentile(lengths, .95), "p99": percentile(lengths, .99), "max": maximum,
                                 "oversize": sum(x>sequence_length for x in lengths), "sequence_length": sequence_length,
                                 "histogram": histogram, "rows": examples, "formatted_preview": formatted}
        if kind == "documents":
            result["token_audit"].update(prepared_sequences=prepared_sequences, loss_tokens=loss_tokens,
                                        chunked_documents=sum(x>sequence_length for x in lengths),
                                        truncation=False, boundary_overlap_tokens=1)
    return result


RESUME_VARIABLE_FIELDS = {"output_root", "dataset", "resume_checkpoint", "pause_after_steps", "logging_steps"}
RESUME_IDENTITY_FIELDS = {"model_weights_sha256", "model_config_sha256", "dataset_sha256",
                          "tokenizer_assets_sha256", "prepared_train_sha256", "prepared_validation_sha256"}


def checkpoint_info(path):
    path = Path(path).expanduser().resolve()
    metadata = read_json(path/"dren-checkpoint.json")
    if metadata.get("format") != "dren-training-checkpoint" or metadata.get("version") not in (1, 2):
        raise ValueError("Choose a DREN full-state checkpoint")
    for filename in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt"):
        if not (path/filename).is_file():
            raise ValueError(f"Checkpoint is missing {filename}")
    if not list(path.glob("rng_state*.pth")):
        raise ValueError("Checkpoint has no RNG state")
    metadata["path"] = str(path)
    metadata["trainer_state"] = read_json(path/"trainer_state.json")
    return metadata


def validate_resume(metadata, plan, fingerprints, split):
    # Version 1 remains inspectable in run history, but cannot prove that restoring
    # optimizer/RNG state would continue with the same tokenization and loss mask.
    stored = metadata.get("fingerprints", {})
    if metadata.get("version") != 2 or not RESUME_IDENTITY_FIELDS.issubset(stored):
        raise ValueError("Full-state resume refused: this checkpoint lacks verified tokenizer and prepared-input identity. "
                         "Choose Warm-start adapter with this checkpoint directory to reuse its adapter weights with a fresh optimizer.")
    for key, value in fingerprints.items():
        if stored.get(key) != value:
            raise ValueError(f"Resume refused: {key} changed since the checkpoint. "
                             "Restore the original inputs, or choose Warm-start adapter to begin with a fresh optimizer.")
    if metadata["split_fingerprint"] != split["split_fingerprint"]:
        raise ValueError("Resume refused: the dataset split changed")
    # Checkpoints predating explicit GPU selection used exactly CUDA device 0.
    original = {"gpu_ids": [0], "gpu_strategy": "single", **metadata["plan"]}
    changed = [key for key in plan if key not in RESUME_VARIABLE_FIELDS and plan[key] != original.get(key)]
    if changed:
        raise ValueError("Resume uses the original training recipe; changed fields: " + ", ".join(changed))
    step = metadata["trainer_state"]["global_step"]
    if step >= metadata["trainer_state"]["max_steps"]:
        raise ValueError("This checkpoint already reached its planned training endpoint")


def _windows_process_identity(pid):
    """Return a creation-time identity and liveness without guessing from a PID."""
    import ctypes

    class FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(FileTime)] * 4
        kernel.GetProcessTimes.restype = ctypes.c_int
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.WaitForSingleObject.restype = ctypes.c_uint32
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle.restype = ctypes.c_int
        # QUERY_LIMITED_INFORMATION | SYNCHRONIZE: no process mutation rights.
        handle = kernel.OpenProcess(0x1000 | 0x100000, False, pid)
        if not handle:
            return None, "exited" if ctypes.get_last_error() in (87, 1168) else "unknown"
        try:
            wait = kernel.WaitForSingleObject(handle, 0)
            if wait == 0:
                return None, "exited"
            if wait != 258:  # WAIT_TIMEOUT means the process is still running.
                return None, "unknown"
            creation, exit_time, kernel_time, user_time = (FileTime() for _ in range(4))
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in
                                                   (creation, exit_time, kernel_time, user_time))):
                return None, "unknown"
            ticks = (creation.high << 32) | creation.low
            return f"windows:{ticks}", "running"
        finally:
            kernel.CloseHandle(handle)
    except (OSError, AttributeError):
        return None, "unknown"


def _process_identity(pid):
    if isinstance(pid, bool):
        return None, "unknown"
    try:
        numeric_pid = int(pid)
        if numeric_pid != pid or not 0 < numeric_pid <= 0xFFFFFFFF:
            return None, "unknown"
    except (TypeError, ValueError, OverflowError):
        return None, "unknown"
    if sys.platform == "win32":
        return _windows_process_identity(numeric_pid)
    if not sys.platform.startswith("linux"):
        return None, "unknown"
    try:
        text = Path(f"/proc/{numeric_pid}/stat").read_text()
        fields = text.rsplit(")", 1)[1].split()
        if fields[0] in ("Z", "X"):
            return None, "exited"
        return fields[19], "running"
    except (FileNotFoundError, ProcessLookupError):
        return None, "exited"
    except (OSError, IndexError):
        return None, "unknown"


def process_stamp(pid):
    """Stable process identity; None means identity could not be established."""
    return _process_identity(pid)[0]


def list_runs(root):
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    records = []
    for directory in sorted(root.iterdir(), reverse=True)[:500]:
        if not directory.is_dir():
            continue
        try:
            if (directory/"run.json").is_file():
                record = read_json(directory/"run.json", 4*1024**2)
                if record.get("format") != "dren-training-run":
                    continue
            elif (directory/"training-result.json").is_file() and (directory/"training-plan.json").is_file():
                record = {**read_json(directory/"training-result.json"), "recipe": read_json(directory/"training-plan.json")}
            else:
                continue
            record["path"] = str(directory)
            if record.get("status") in ("preparing", "training", "evaluating"):
                current_stamp, state = _process_identity(record.get("pid"))
                saved_stamp = record.get("process_stamp")
                if state == "exited" or (saved_stamp and current_stamp and current_stamp != saved_stamp):
                    record["status"] = "interrupted"
                elif not saved_stamp or not current_stamp:
                    record["last_known_status"] = record["status"]
                    record["status"] = "unverified"
                    record["status_detail"] = "Worker identity could not be verified; its running state is unknown."
            record["checkpoints"] = []
            for checkpoint in sorted((directory/"checkpoints").glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1]) if x.name.split("-")[-1].isdigit() else -1):
                try:
                    info = checkpoint_info(checkpoint)
                    record["checkpoints"].append({"path": str(checkpoint), "step": info["trainer_state"]["global_step"],
                                                   "planned_steps": info["trainer_state"]["max_steps"]})
                except (ValueError, OSError, KeyError):
                    continue
            records.append(record)
        except (ValueError, OSError):
            continue
    return records


def compare_runs(records):
    if len(records) != 2:
        raise ValueError("Select exactly two runs")
    left, right = records
    comparable = bool(left.get("evaluation_fingerprint")) and left.get("evaluation_fingerprint") == right.get("evaluation_fingerprint")
    return {"losses_comparable": comparable,
            "note": "Same base and exact held-out token/label sequences." if comparable else "Different or missing evaluation fingerprints; compare settings, not loss as a shared benchmark.",
            "runs": [{"path": row.get("path"), "status": row.get("status"), "steps": row.get("steps"),
                      "baseline_eval_loss": row.get("baseline_eval_loss"), "final_eval_loss": row.get("final_eval_loss"),
                      "training_loss": row.get("training_loss"), "trainable_parameters": row.get("trainable_parameters"),
                      "plan": row.get("plan", row.get("recipe", {}).get("plan"))} for row in records]}
