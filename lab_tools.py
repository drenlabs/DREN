# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Bounded lab inspection and inert, reviewable job proposals.

Paths come from the application's snapshot. Tool arguments select child IDs and
recipe values, never new roots, executables, commands or network destinations.
No handler loads model weights, mutates a queue or starts training.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

MAX_DATASET_BYTES = 20 * 1024**2
MAX_DATASET_ROWS = 10_000
MAX_JSON_BYTES = 512 * 1024
MAX_DIRECTORIES = 500


def string(title, description, **values):
    return {"type": "string", "title": title, "description": description, "maxLength": 240, **values}


def integer(title, description, low, high, default):
    return {"type": "integer", "title": title, "description": description,
            "minimum": low, "maximum": high, "default": default}


def definition(name, title, category, description, properties=None, required=(), confirm=False):
    return {"type": "function", "function": {
        "name": name, "title": title, "category": category, "requires_confirmation": confirm,
        "description": description, "parameters": {"type": "object", "properties": properties or {},
        "required": list(required), "additionalProperties": False}}}


def recipe_properties():
    whole = {"rank": (4, 128), "alpha": (1, 256), "max_steps": (0, 100000),
             "batch_size": (1, 8), "gradient_accumulation": (1, 128), "sequence_length": (128, 8192),
             "seed": (0, 2**31-1), "first_layer": (0, 4095), "last_layer": (0, 4095),
             "logging_steps": (1, 1000), "eval_steps": (1, 10000), "save_steps": (1, 10000),
             "save_total_limit": (1, 20), "early_stopping_patience": (1, 100), "pause_after_steps": (0, 100000)}
    real = {"dropout": (0, .5), "learning_rate": (1e-7, .01), "epochs": (.1, 10),
            "warmup_ratio": (0, .2), "weight_decay": (0, 1), "eval_fraction": (0, .4),
            "max_grad_norm": (0, 100), "adam_beta1": (0, .99999),
            "adam_beta2": (0, .999999), "adam_epsilon": (1e-12, .01)}
    result = {key: {"type": "integer", "minimum": low, "maximum": high} for key, (low, high) in whole.items()}
    result.update({key: {"type": "number", "minimum": low, "maximum": high} for key, (low, high) in real.items()})
    for key in ("layer_range", "assistant_only", "deduplicate", "compare_baseline", "gradient_checkpointing",
                "packing", "early_stopping", "gradient_telemetry"):
        result[key] = {"type": "boolean"}
    result.update({
        "optimizer": {"type": "string", "enum": ["adamw_8bit", "adamw_torch"]},
        "lr_scheduler_type": {"type": "string", "enum": ["linear", "cosine"]},
        "gpu_strategy": {"type": "string", "enum": ["single", "model_parallel"]},
        "gpu_ids": {"type": "array", "minItems": 1, "maxItems": 256, "uniqueItems": True,
                    "items": {"type": "integer", "minimum": 0, "maximum": 255}},
        "targets": {"type": "array", "minItems": 1, "maxItems": 7, "uniqueItems": True,
                    "items": {"type": "string", "enum": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}},
    })
    return result


OVERRIDES = {"type": "object", "title": "Recipe changes", "description": "Optional recipe values. Model, dataset, output and checkpoint paths stay selected by the user.",
             "properties": recipe_properties(), "additionalProperties": False, "default": {}}
RUN = string("Run", "Directory ID returned by List training runs, not a path.", minLength=1)
CHECKPOINT = string("Checkpoint", "ID returned by List checkpoints, such as checkpoint-25.", minLength=1)
LIMIT = integer("Limit", "Maximum entries to return.", 1, 40, 15)

LAB_TOOL_DEFINITIONS = (
    definition("gpu_inventory", "GPU inventory", "Hardware", "Read detected NVIDIA GPU identities, memory and utilization without allocating GPU memory."),
    definition("runtime_capabilities", "Runtime packages", "Hardware", "Inspect package versions in the configured worker Python without importing model libraries or downloading packages."),
    definition("model_files", "Model files", "Hardware", "List the selected model's top-level artifacts and sizes, plus its configuration. Does not read tensor contents."),
    definition("training_recipe", "Current recipe", "Training", "Read the current training recipe and selected files without starting a job."),
    definition("validate_training_recipe", "Validate recipe", "Training", "Validate changes to the selected recipe and return normalized settings without applying them.", {"overrides": OVERRIDES}),
    definition("estimate_training", "Estimate training work", "Training", "Estimate batches, optimizer steps and token upper bounds from the complete bounded selected dataset. Not a VRAM guarantee.", {"overrides": OVERRIDES}),
    definition("training_preflight", "Training preflight", "Training", "Check recipe, files, dataset split and detected GPU selection without loading weights. The worker checks actual CUDA compatibility and memory again.", {"overrides": OVERRIDES}),
    definition("prepare_training", "Prepare training job", "Training", "Propose starting or queueing a validated recipe for visible user review. This tool never starts or queues training by itself.", {
        "action": string("Action", "Start after approval, or add a recipe to the queue.", enum=["start", "enqueue"], default="enqueue"), "overrides": OVERRIDES}, ("action",), True),
    definition("control_training", "Control training", "Training", "Request pause or cancellation of the current training job. Requires visible user approval and a matching job snapshot.", {
        "action": string("Action", "Pause at a checkpoint, or cancel training.", enum=["pause", "cancel"], default="pause")}, ("action",), True),
    definition("dataset_quality", "Dataset quality", "Datasets", "Audit selected conversations or documents for duplicates, source groups and text lengths; maximum 20 MiB / 10,000 rows. Does not load a tokenizer."),
    definition("preview_dataset_split", "Preview dataset split", "Datasets", "Preview the same deterministic source-group-preserving split used by training, without writing files.", {"overrides": OVERRIDES}),
    definition("dataset_fingerprint", "Dataset fingerprint", "Datasets", "Compute SHA-256 and size of the selected dataset, up to 20 MiB. No dataset contents are returned."),
    definition("list_runs", "List training runs", "Runs", "List training run metadata in the selected output folder.", {"limit": LIMIT,
        "status": string("Status", "Optional saved status filter. Saved running states do not prove process liveness.", default="")}),
    definition("inspect_run", "Inspect training run", "Runs", "Read a run's recipe, fingerprints, runtime and results from bounded JSON metadata.", {"run": RUN}, ("run",)),
    definition("run_metrics", "Training metrics", "Runs", "Read recent scalar training and evaluation events from a selected run, with explicit tail limits.", {"run": RUN, "limit": LIMIT}, ("run",)),
    definition("compare_runs", "Compare training runs", "Runs", "Compare two runs and changed settings. Losses are comparable only with matching evaluation fingerprints.", {"left": RUN, "right": RUN}, ("left", "right")),
    definition("list_checkpoints", "List checkpoints", "Runs", "List checkpoint steps and required-state-file completeness within a selected run.", {"run": RUN, "limit": LIMIT}, ("run",)),
    definition("inspect_checkpoint", "Inspect checkpoint", "Runs", "Read checkpoint recipe, trainer position and fingerprint metadata without loading optimizer or tensor files.", {"run": RUN, "checkpoint": CHECKPOINT}, ("run", "checkpoint")),
    definition("list_adapters", "List adapters", "Adapters", "List adapter artifacts under the selected output folder without loading tensor files.", {"limit": LIMIT}),
    definition("inspect_adapter", "Inspect adapter", "Adapters", "Inspect adapter configuration and weight file size for an ID returned by List adapters.", {
        "adapter": string("Adapter", "Directory ID returned by List adapters.", minLength=1)}, ("adapter",)),
    definition("queue_status", "Training queue", "Queue", "Read the current queue snapshot and statuses without starting jobs."),
    definition("control_queue", "Control queue", "Queue", "Propose starting, pausing or cancelling the active queue job for visible approval. This tool never dispatches jobs itself.", {
        "action": string("Action", "Start pending jobs, pause dispatch, or cancel the current job and stop dispatch.", enum=["start", "pause", "cancel"], default="pause")}, ("action",), True),
)
LAB_TOOL_NAMES = tuple(item["function"]["name"] for item in LAB_TOOL_DEFINITIONS)


def _cancel(context):
    event = context.get("_cancel_event")
    if event is not None and event.is_set():
        raise InterruptedError("Tool cancelled.")


def _json(path, limit=MAX_JSON_BYTES):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Missing or oversized metadata file: {path.name}")
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Metadata exceeds the read limit: {path.name}")
    from ai_tools import _parse_json
    result = _parse_json(raw.decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Metadata must contain an object: {path.name}")
    return result


def _root(context, key, title, exists=True):
    chosen = context.get(key)
    if not isinstance(chosen, str) or not chosen or len(chosen) > 4096:
        raise ValueError(f"Select {title} in DREN first.")
    root = Path(chosen).expanduser().resolve()
    if exists and not root.is_dir():
        raise ValueError(f"The selected {title} is not a directory.")
    return root


def _child(root, name):
    if (not isinstance(name, str) or not name or name in (".", "..") or len(name) > 240
            or "/" in name or "\\" in name or ":" in name or "\0" in name):
        raise ValueError("Choose a listed local entry ID, not a path.")
    path = (root/name).resolve()
    if path.parent != root.resolve():
        raise ValueError("Entries outside the selected folder cannot be inspected.")
    return path


def _children(root, context):
    rows = []
    if not root.exists():
        return rows, False
    for entry in root.iterdir():
        _cancel(context)
        if len(rows) == MAX_DIRECTORIES:
            return sorted(rows, key=lambda p: p.name, reverse=True), True
        rows.append(entry)
    return sorted(rows, key=lambda p: p.name, reverse=True), False


def _read_dataset(context):
    selected = context.get("dataset_path") or (context.get("training_plan") or {}).get("dataset")
    if not isinstance(selected, str) or not selected or len(selected) > 4096:
        raise ValueError("Select a JSONL dataset in DREN first.")
    path = Path(selected).expanduser().resolve()
    if not path.is_file() or path.stat().st_size > MAX_DATASET_BYTES:
        raise ValueError("Complete dataset tools require a regular JSONL file up to 20 MiB; use Inspect dataset for a prefix.")
    from ai_tools import _example, _parse_json
    rows, size, digest = [], 0, hashlib.sha256()
    before = path.stat()
    with path.open("rb") as handle:
        while True:
            _cancel(context)
            raw = handle.readline(1024**2 + 1)
            if not raw:
                break
            size += len(raw)
            if size > MAX_DATASET_BYTES or len(raw) > 1024**2:
                raise ValueError("Dataset exceeds the 20 MiB file or 1 MiB row limit.")
            digest.update(raw)
            if not raw.strip():
                continue
            if len(rows) >= MAX_DATASET_ROWS:
                raise ValueError("Complete dataset tools support at most 10,000 examples; use Inspect dataset for a prefix.")
            try:
                row, _ = _example(_parse_json(raw.decode("utf-8")))
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"Invalid dataset example {len(rows)+1}: {error}") from error
            rows.append(row)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino) or size != after.st_size:
        raise ValueError("Dataset changed during inspection; retry with a stable file.")
    if not rows:
        raise ValueError("The selected dataset is empty.")
    from model_settings import dataset_kind
    kind = dataset_kind(rows)
    return rows, {"name": path.name, "bytes": size, "sha256": digest.hexdigest(), "scope": "Entire selected dataset", "dataset_kind": kind}


def _model_config(context):
    root = _root(context, "training_model_path", "local training model")
    return _json(_child(root, "config.json"))


def _plan(context, overrides=None, require_dataset=True):
    from model_settings import normalize_training
    source = context.get("training_plan")
    if not isinstance(source, dict):
        raise ValueError("Open Fine-tune and select a training recipe first.")
    values = copy.deepcopy(source)
    values.update(overrides or {})
    layers = _model_config(context).get("num_hidden_layers", 36)
    if type(layers) is not int or not 1 <= layers <= 4096:
        raise ValueError("Model layer count is invalid.")
    return normalize_training(values, layers, require_dataset=require_dataset)


def _split(context, plan):
    from training_data import grouped_split
    rows, identity = _read_dataset({**context, "dataset_path": plan["dataset"]})
    training, evaluation, split = grouped_split(rows, plan["eval_fraction"], plan["seed"], plan["deduplicate"])
    return training, evaluation, split, identity


def _gpus(context):
    from gpu_runtime import query_gpus
    _cancel(context)
    return query_gpus()


def _runtime(context):
    from runtime_paths import external_process_context, worker_environment
    chosen = context.get("runtime_python")
    if not isinstance(chosen, str) or not chosen or not Path(chosen).is_file():
        raise ValueError("Configure DREN's worker Python before inspecting its packages.")
    code = """import importlib.metadata as m,json,sys
names=('torch','transformers','accelerate','trl','peft','bitsandbytes','unsloth','datasets','safetensors')
packages={}
for name in names:
    try: packages[name]=m.version(name)
    except m.PackageNotFoundError: packages[name]=None
print(json.dumps({'python':sys.version.split()[0],'packages':packages}))
"""
    _cancel(context)
    try:
        with external_process_context():
            completed = subprocess.run([chosen, "-I", "-B", "-c", code], capture_output=True,
                                       timeout=10, env=worker_environment(), check=False)
        _cancel(context)
        if completed.returncode or len(completed.stdout) > 16384:
            raise ValueError("Worker package inspection failed.")
        result = json.loads(completed.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        raise ValueError("Worker package inspection failed or timed out.") from error
    result["scope"] = "Installed package metadata only; GPU kernels and model compatibility were not executed."
    return result


def _run(context, identity):
    root = _root(context, "run_root", "adapter output folder")
    directory = _child(root, identity)
    record = _json(_child(directory, "run.json"))
    if record.get("format") != "dren-training-run":
        raise ValueError("Choose a DREN training run from List runs.")
    return directory, record


def _summary(identity, record):
    fields = ("run_id", "status", "created_at", "updated_at", "steps", "planned_steps", "training_loss",
              "baseline_eval_loss", "final_eval_loss", "trainable_parameters", "evaluation_fingerprint")
    return {"run": identity, **{key: record[key] for key in fields if key in record}}


def _runs(context, limit, status=""):
    root = _root(context, "run_root", "adapter output folder", exists=False)
    entries, partial = _children(root, context)
    result, skipped = [], 0
    for entry in entries:
        if len(result) >= limit:
            partial = True
            break
        try:
            directory = _child(root, entry.name)
            if not directory.is_dir() or not (directory/"run.json").exists():
                continue
            _, record = _run(context, entry.name)
            if not status or record.get("status") == status:
                result.append(_summary(entry.name, record))
        except (ValueError, OSError, UnicodeError):
            skipped += 1
    return {"runs": result, "partial": partial, "skipped_unreadable": skipped,
            "scope": "Saved metadata; running states do not establish process liveness."}


def _checkpoint(context, run, name):
    from training_data import RESUME_IDENTITY_FIELDS
    directory, _ = _run(context, run)
    checkpoints = _child(directory, "checkpoints")
    if not re.fullmatch(r"checkpoint-[0-9]+", name):
        raise ValueError("Choose a checkpoint ID returned by List checkpoints.")
    path = _child(checkpoints, name)
    meta = _json(_child(path, "dren-checkpoint.json"))
    state = _json(_child(path, "trainer_state.json"))
    if meta.get("format") != "dren-training-checkpoint" or meta.get("version") not in (1, 2):
        raise ValueError("This is not a supported DREN checkpoint.")
    required = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt")
    missing = [file for file in required if not _child(path, file).is_file()]
    children, _ = _children(path, context)
    if not any(re.fullmatch(r"rng_state(?:_[0-9]+)?\.pth", child.name) and _child(path, child.name).is_file() for child in children):
        missing.append("rng_state*.pth")
    return {"checkpoint": name, "run": run, "version": meta["version"],
            "step": state.get("global_step"), "planned_steps": state.get("max_steps"),
            "required_files_present": not missing, "missing_files": missing,
            "resume_identity_present": meta.get("version") == 2 and RESUME_IDENTITY_FIELDS.issubset(meta.get("fingerprints", {})),
            "metadata": meta, "scope": "Metadata and file presence only; resume revalidates identity and state."}


def _adapter(context, identity):
    root = _root(context, "run_root", "adapter output folder")
    directory = _child(root, identity)
    if not _child(directory, "adapter_config.json").is_file():
        directory = _child(directory, "adapter")
    config = _json(_child(directory, "adapter_config.json"))
    weights = _child(directory, "adapter_model.safetensors")
    return {"adapter": identity, "configuration": config,
            "weights_present": weights.is_file(), "weights_bytes": weights.stat().st_size if weights.is_file() else None,
            "scope": "Configuration and size only; tensor compatibility was not executed."}


def _proposal(context, kind, plan=None):
    identity = context.get("snapshot_id")
    if not isinstance(identity, str) or not identity or len(identity) > 256:
        raise ValueError("The application snapshot cannot be reviewed. Reopen the tools panel and retry.")
    action = {"kind": kind, "snapshot_id": identity, "model_path": context.get("training_model_path", "")}
    if plan is not None:
        action["plan"] = plan
    return {"status": "requires_review", "action": action,
            "message": "Review this request in DREN. No job, recipe or queue has changed or started."}


def execute_lab_tool(name, arguments, context):
    _cancel(context)
    if name == "gpu_inventory":
        return {**_gpus(context), "scope": "NVIDIA driver inventory; the worker checks CUDA usability."}
    if name == "runtime_capabilities":
        return _runtime(context)
    if name == "model_files":
        root = _root(context, "training_model_path", "local training model")
        entries, partial = _children(root, context)
        files = []
        for entry in entries:
            try:
                child = _child(root, entry.name)
                if child.is_file():
                    files.append({"name": entry.name, "bytes": child.stat().st_size})
            except (ValueError, OSError):
                continue
            if len(files) == 40:
                partial = True
                break
        return {"model": root.name, "files": files, "partial": partial, "configuration": _model_config(context)}
    if name == "training_recipe":
        return {"model_path": context.get("training_model_path"), "plan": _plan(context, require_dataset=False),
                "training_status": context.get("training_status", {})}
    if name in ("validate_training_recipe", "estimate_training", "training_preflight", "preview_dataset_split", "prepare_training"):
        plan = _plan(context, arguments.get("overrides"))
        if name == "validate_training_recipe":
            return {"valid": True, "plan": plan, "scope": "Recipe validation only; no files, GPU allocation or kernels have been tested."}
        if name == "prepare_training":
            return _proposal(context, "training_" + arguments["action"], plan)
        training, evaluation, split, identity = _split(context, plan)
        if name == "preview_dataset_split":
            from training_data import example_group_ids
            groups = example_group_ids(training+evaluation)
            train_groups, eval_groups = set(groups[:len(training)]), set(groups[len(training):])
            shared = "shared_document_groups" if identity["dataset_kind"] == "documents" else "shared_prompt_groups"
            return {"dataset": identity, "split": split, shared: len(train_groups & eval_groups),
                    "seed": plan["seed"], "deduplicate": plan["deduplicate"], "files_written": False}
        if name == "training_preflight":
            inventory = _gpus(context)
            gpus = inventory.get("gpus", []) if isinstance(inventory, dict) else inventory
            available = {row.get("index") for row in gpus if isinstance(row, dict)}
            missing = [index for index in plan.get("gpu_ids", [0]) if index not in available]
            issues = ["Selected GPUs were not detected: " + ", ".join(map(str, missing))] if missing else []
            if identity["dataset_kind"] == "documents":
                if plan["assistant_only"]:
                    issues.append("Disable assistant-only loss for document training.")
                if plan["chat_template"]:
                    issues.append("Disable the custom chat template for document training.")
                if plan["packing"]:
                    issues.append("Disable sequence packing; documents use consecutive training windows.")
            if plan.get("gpu_strategy") == "model_parallel":
                from gpu_runtime import build_device_map
                try:
                    build_device_map(_model_config(context), plan["gpu_ids"])
                except ValueError as error:
                    issues.append(str(error))
            return {"ready_for_worker_checks": not issues, "issues": issues, "plan": plan,
                    "dataset": identity, "split": split, "gpus": inventory,
                    "remaining_checks": ["CUDA/BF16 and package compatibility", "Weight allocation and GPU memory",
                                         "Tokenized lengths and loss mask", "Checkpoint fingerprints when resuming"]}
        effective = plan["batch_size"] * plan["gradient_accumulation"]
        if identity["dataset_kind"] == "documents":
            steps = plan["max_steps"] or None
            return {"dataset": identity, "split": split, "effective_batch_size": effective,
                    "optimizer_steps_per_epoch_estimate": None, "planned_optimizer_steps_estimate": steps,
                    "maximum_tokens_per_optimizer_step": effective * plan["sequence_length"],
                    "maximum_training_tokens_estimate": steps * effective * plan["sequence_length"] if steps else None,
                    "assumptions": ["Document tokenization determines the number of training windows and steps per epoch.",
                                    "No tokenizer was loaded; run a token audit before estimating an epoch-length document run.",
                                    "Explicit maximum steps remain a cap; token upper bounds do not predict GPU memory or duration."]}
        steps_epoch = math.ceil(math.ceil(len(training) / plan["batch_size"]) / plan["gradient_accumulation"])
        steps = plan["max_steps"] or math.ceil(steps_epoch * plan["epochs"])
        return {"dataset": identity, "split": split, "effective_batch_size": effective,
                "optimizer_steps_per_epoch_estimate": steps_epoch, "planned_optimizer_steps_estimate": steps,
                "maximum_tokens_per_optimizer_step": effective * plan["sequence_length"],
                "maximum_training_tokens_estimate": steps * effective * plan["sequence_length"],
                "assumptions": ["Single-process training; model-parallel GPUs share a model and do not multiply the effective batch.",
                                "Partial batches, packing, early stopping and trainer rounding can change executed steps.",
                                "Token counts are upper bounds, not a VRAM or completion-time prediction."]}
    if name == "control_training":
        return _proposal(context, "training_" + arguments["action"])
    if name == "control_queue":
        return _proposal(context, "queue_" + arguments["action"])
    if name in ("dataset_quality", "dataset_fingerprint"):
        rows, identity = _read_dataset(context)
        if name == "dataset_fingerprint":
            return {**identity, "examples": len(rows)}
        from model_settings import example_characters
        from training_data import digest, example_identity, example_group_ids, percentile
        counts, groups, lengths = Counter(), defaultdict(set), []
        documents = identity["dataset_kind"] == "documents"
        for row, group in zip(rows, example_group_ids(rows)):
            _cancel(context)
            counts[example_identity(row)] += 1
            groups[group].add(example_identity(row) if documents else digest(row["messages"][-1]))
            lengths.append(example_characters(row))
        result = {"dataset": identity, "examples": len(rows), "unique_examples": len(counts),
                "exact_duplicates": len(rows) - len(counts), "duplicate_groups": sum(count > 1 for count in counts.values()),
                "dataset_kind": identity["dataset_kind"], "group_count": len(groups),
                "characters_per_example": {"min": min(lengths), "median": percentile(lengths, .5), "p95": percentile(lengths, .95), "max": max(lengths)},
                "note": "No semantic quality or token-length claim is made."}
        if documents:
            result["document_groups"] = len(groups)
        else:
            result.update(prompt_groups=len(groups), multiple_answer_groups=sum(len(answers)>1 for answers in groups.values()),
                          roles=dict(Counter(message["role"] for row in rows for message in row["messages"])))
            result["note"] = "Multiple answers may be intentional. No semantic quality or token-length claim is made."
        return result
    if name == "list_runs":
        return _runs(context, arguments.get("limit", 15), arguments.get("status", ""))
    if name == "inspect_run":
        _, record = _run(context, arguments["run"])
        return {"run": arguments["run"], "record": record, "scope": "Saved metadata, not a live worker status probe."}
    if name == "compare_runs":
        from training_data import compare_runs
        _, left = _run(context, arguments["left"])
        _, right = _run(context, arguments["right"])
        result = compare_runs([{**left, "path": arguments["left"]}, {**right, "path": arguments["right"]}])
        left_plan, right_plan = left.get("plan", {}), right.get("plan", {})
        result["changed_settings"] = {key: {"left": left_plan.get(key), "right": right_plan.get(key)}
                                     for key in sorted(set(left_plan) | set(right_plan)) if left_plan.get(key) != right_plan.get(key)}
        return result
    if name == "run_metrics":
        directory, record = _run(context, arguments["run"])
        path = _child(directory, "events.jsonl")
        events, ignored, tail = [], 0, False
        if path.is_file():
            size = path.stat().st_size
            with path.open("rb") as handle:
                if size > 1024**2:
                    handle.seek(size - 1024**2)
                    handle.readline(1024**2)
                    tail = True
                data = handle.read(1024**2 + 1)
            if len(data) > 1024**2:
                raise ValueError("Event file grew beyond its bounded tail read; retry.")
            from ai_tools import _parse_json
            fields = ("stage", "timestamp", "step", "steps", "total_steps", "loss", "eval_loss", "learning_rate",
                      "grad_norm", "tokens_per_second", "elapsed_seconds", "epoch", "allocated_bytes", "reserved_bytes",
                      "input_tokens_seen", "training_wall_seconds", "input_tokens_per_second", "peak_allocated_bytes", "peak_allocated_scope")
            for raw in data.splitlines():
                _cancel(context)
                try:
                    event = _parse_json(raw.decode("utf-8"))
                    if not isinstance(event, dict):
                        raise ValueError("Expected event object")
                    compact = {key: value for key, value in event.items() if key in fields and (isinstance(value, (str, int, float)) and not isinstance(value, bool))}
                    if compact:
                        events.append(compact)
                        events = events[-arguments.get("limit", 15):]
                except (ValueError, UnicodeError):
                    ignored += 1
        return {"run": arguments["run"], "summary": _summary(arguments["run"], record), "events": events,
                "tail_only": tail, "ignored_invalid_lines": ignored, "scope": "Most recent bounded scalar events; no interpolation."}
    if name == "inspect_checkpoint":
        return _checkpoint(context, arguments["run"], arguments["checkpoint"])
    if name == "list_checkpoints":
        directory, _ = _run(context, arguments["run"])
        entries, partial = _children(_child(directory, "checkpoints"), context)
        entries.sort(key=lambda p: int(p.name.split("-")[-1]) if re.fullmatch(r"checkpoint-[0-9]+", p.name) else -1, reverse=True)
        result, skipped = [], 0
        for entry in entries:
            if not re.fullmatch(r"checkpoint-[0-9]+", entry.name):
                continue
            if len(result) >= arguments.get("limit", 15):
                partial = True
                break
            try:
                info = _checkpoint(context, arguments["run"], entry.name)
                info.pop("metadata")
                result.append(info)
            except (ValueError, OSError, UnicodeError):
                skipped += 1
        return {"checkpoints": result, "partial": partial, "skipped_unreadable": skipped}
    if name == "list_adapters":
        root = _root(context, "run_root", "adapter output folder", exists=False)
        entries, partial = _children(root, context)
        result, skipped = [], 0
        for entry in entries:
            if len(result) >= arguments.get("limit", 15):
                partial = True
                break
            try:
                info = _adapter(context, entry.name)
                configuration = info.pop("configuration")
                info["rank"] = configuration.get("r")
                info["base_model"] = configuration.get("base_model_name_or_path")
                result.append(info)
            except (ValueError, OSError, UnicodeError):
                skipped += 1
        return {"adapters": result, "partial": partial, "skipped_unreadable": skipped}
    if name == "inspect_adapter":
        return _adapter(context, arguments["adapter"])
    if name == "queue_status":
        queue = context.get("queue")
        if not isinstance(queue, dict) or not isinstance(queue.get("jobs"), list):
            raise ValueError("The training queue snapshot is unavailable.")
        jobs = []
        for row in queue["jobs"][:32]:
            if isinstance(row, dict):
                jobs.append({key: row[key] for key in ("id", "label", "status", "error", "result") if key in row})
        return {"jobs": jobs, "counts": dict(Counter(row.get("status", "unknown") for row in jobs)),
                "training_status": context.get("training_status", {}), "scope": "Application snapshot; starting work requires approval."}
    raise ValueError("Unknown lab tool.")
