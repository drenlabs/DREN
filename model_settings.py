# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Validated, portable model profiles and local text-training dataset contracts."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

MIN_CONTEXT = 1024
MAX_CONTEXT = 262144
MAX_REPLY_TOKENS = 32768
MAX_CHAT_BYTES = 8 * 1024**2
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEFAULT_PROFILE = {
    "name": "Balanced", "context": 4096, "max_new_tokens": 512,
    "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
    "typical_p": 1.0, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0,
    "seed": None, "stop_strings": [], "system_prompt": "", "chat_template": "",
    "adapter_path": "", "adapter_scale": 1.0,
    "insight_candidates": 5, "output_trace_limit": 256, "prompt_trace_limit": 512,
    "activation_position": -1,
    "history_turns": 0, "context_overflow": "stop", "thinking": True, "response_format": "text",
}
PRESETS = {
    "Balanced": {},
    "Precise": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 42},
    "Creative": {"temperature": 1.0, "top_p": 0.95, "top_k": 60, "min_p": 0.03, "repetition_penalty": 1.05},
    "Code": {"temperature": 0.2, "top_p": 0.9, "top_k": 40, "seed": 42, "max_new_tokens": 1024},
}


def numeric(value, low, high, name, integer=False):
    if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{name} must be a finite number")
    if not low <= value <= high or integer and value != int(value):
        raise ValueError(f"{name} must be {'an integer ' if integer else ''}between {low} and {high}")
    return int(value) if integer else float(value)


def normalize_profile(values, *, allow_model_reply_length=False):
    if not isinstance(values, dict):
        raise ValueError("A profile must be a JSON object")
    unknown = set(values) - set(DEFAULT_PROFILE)
    if unknown:
        raise ValueError("Unknown profile fields: " + ", ".join(sorted(unknown)))
    result = copy.deepcopy(DEFAULT_PROFILE)
    result.update(values)
    for key, low, high, whole in (
        ("context", MIN_CONTEXT, MAX_CONTEXT, True), ("max_new_tokens", 1, MAX_REPLY_TOKENS, True),
        ("temperature", 0, 2, False), ("top_p", 0.01, 1, False), ("top_k", 0, 10000, True),
        ("min_p", 0, 1, False), ("typical_p", 0.01, 1, False),
        ("repetition_penalty", 0.5, 2, False), ("no_repeat_ngram_size", 0, 16, True),
        ("adapter_scale", 0, 2, False),
        ("insight_candidates", 1, 50, True), ("output_trace_limit", 0, 2048, True),
        ("prompt_trace_limit", 0, 8192, True), ("activation_position", -MAX_CONTEXT, MAX_CONTEXT-1, True),
        ("history_turns", -1, 500, True),
    ):
        if key == "max_new_tokens" and result[key] is None and allow_model_reply_length:
            continue
        result[key] = numeric(result[key], low, high, key, whole)
    if result["context_overflow"] not in ("stop", "drop_oldest"):
        raise ValueError("Choose stop at the context limit or drop oldest complete turns")
    if result["response_format"] not in ("text", "json"):
        raise ValueError("Choose Text or JSON as the reply format")
    if type(result["thinking"]) is not bool:
        raise ValueError("Thinking must be enabled or disabled")
    if result["max_new_tokens"] is not None and result["max_new_tokens"] >= result["context"]:
        raise ValueError("Reply token cap must leave room for the prompt")
    if result["seed"] is not None:
        result["seed"] = numeric(result["seed"], 0, 2**31-1, "seed", True)
    for key, limit in (("name", 100), ("system_prompt", 64000), ("chat_template", 64000), ("adapter_path", 4096)):
        if not isinstance(result[key], str) or len(result[key]) > limit:
            raise ValueError(f"Invalid {key}: expected text up to {limit:,} characters")
    stops = result["stop_strings"]
    if not isinstance(stops, list) or len(stops) > 16 or any(not isinstance(x, str) or not x or len(x) > 128 for x in stops):
        raise ValueError("Use at most 16 nonempty stop strings, each up to 128 characters")
    result["stop_strings"] = list(dict.fromkeys(stops))
    return result


def preset(name):
    return normalize_profile({"name": name, **PRESETS[name]})


def validate_message_budget(messages):
    """Reject oversized text before building a transport's final JSON envelope."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("Chat requires at least one message.")
    # Each normalized record has role/content keys, even when the text is empty.
    # UTF-8, escaping, attachments and options are checked on the final wire bytes.
    size = len(messages) * len('{"role":"","content":""}')
    for message in messages:
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            size += len(message["content"])
        if size > MAX_CHAT_BYTES:
            raise ValueError("Chat request exceeds 8 MiB. Reduce the retained history.")


def conversation_messages(history, prompt, profile):
    messages = [{"role": "system", "content": profile["system_prompt"]}] if profile["system_prompt"] else []
    turns = profile.get("history_turns", 0)
    selected = [] if turns == -1 else history[-turns*2:] if turns > 0 else history
    return messages + [dict(m) for m in selected] + [{"role": "user", "content": prompt}]


def render_context(tokenizer, messages, profile, *, return_encoding=False, thinking_mode=""):
    """Count the real template; only discard complete earlier turns when selected."""
    selected = [dict(message) for message in messages]
    # Model-managed generation uses the remaining window after tokenization.
    reserve = profile["max_new_tokens"] if profile["max_new_tokens"] is not None else 1
    budget = profile["context"] - reserve
    dropped = 0
    options = {"enable_thinking": profile["thinking"]} if thinking_mode == "toggle" else {}
    while True:
        rendered = tokenizer.apply_chat_template(selected, chat_template=profile["chat_template"] or None,
                                                 tokenize=False, add_generation_prompt=True, **options)
        if return_encoding:
            encoded = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
            count = len(encoded["input_ids"][0])
        else:
            count = len(tokenizer.encode(rendered, add_special_tokens=False))
        if count <= budget:
            return rendered, encoded if return_encoding else count, dropped
        first = 1 if selected and selected[0]["role"] == "system" else 0
        can_drop = (len(selected)-first >= 3 and selected[first]["role"] == "user"
                    and selected[first+1]["role"] == "assistant")
        if profile["context_overflow"] != "drop_oldest" or not can_drop:
            raise ValueError(f"Conversation needs {count:,} input tokens plus {reserve:,} reserved for the reply; "
                             f"context is {profile['context']:,}. Increase context, reduce the reply budget/history, "
                             "or select Drop oldest turns. System instructions and the latest message are preserved.")
        del selected[first:first+2]
        dropped += 1


def trim_stops(text, stops):
    positions = [text.find(stop) for stop in stops if stop in text]
    return text[:min(positions)] if positions else text


TRAIN_DEFAULTS = {
    "dataset": "", "output_root": str(Path.home() / "Models/DREN-adapters"),
    "rank": 16, "alpha": 16, "dropout": 0.0, "targets": list(TARGETS),
    "layer_range": False, "first_layer": 0, "last_layer": 35,
    "learning_rate": 0.0002, "epochs": 1.0, "max_steps": 0,
    "batch_size": 1, "gradient_accumulation": 4, "sequence_length": 1024,
    "seed": 42, "chat_template": "",
    "assistant_only": True, "warmup_ratio": 0.03, "weight_decay": 0.01,
    "lr_scheduler_type": "linear",
    "eval_fraction": 0.1, "deduplicate": True, "compare_baseline": True,
    "optimizer": "adamw_8bit", "max_grad_norm": 1.0, "gradient_checkpointing": True,
    "packing": False, "logging_steps": 1, "eval_steps": 10,
    "save_steps": 25, "save_total_limit": 3, "early_stopping": False,
    "early_stopping_patience": 3, "gradient_telemetry": False,
    "resume_checkpoint": "", "pause_after_steps": 0,
    "warm_start_adapter": "",
    "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8,
    "gpu_ids": [0], "gpu_strategy": "single",
}


def normalize_training(values, layer_count=36, require_dataset=True):
    if not isinstance(values, dict) or set(values) - set(TRAIN_DEFAULTS):
        raise ValueError("Invalid training configuration fields")
    result = copy.deepcopy(TRAIN_DEFAULTS)
    result.update(values)
    from gpu_runtime import normalize_gpu_selection
    result["gpu_ids"] = normalize_gpu_selection(result["gpu_ids"], result["gpu_strategy"])
    # A portable queue can reference models other than the one currently loaded.
    # Their physical layer bounds are checked when their recipes are applied.
    max_layer = 2**31-1 if layer_count is None else max(0, layer_count-1)
    for key, low, high, whole in (
        ("rank", 4, 128, True), ("alpha", 1, 256, True), ("dropout", 0, .5, False),
        ("learning_rate", 1e-7, .01, False), ("epochs", .1, 10, False),
        ("max_steps", 0, 100000, True), ("batch_size", 1, 8, True),
        ("gradient_accumulation", 1, 128, True), ("sequence_length", 128, 8192, True),
        ("seed", 0, 2**31-1, True), ("first_layer", 0, max_layer, True),
        ("last_layer", 0, max_layer, True),
        ("warmup_ratio", 0, .2, False), ("weight_decay", 0, 1, False),
        ("eval_fraction", 0, .4, False), ("max_grad_norm", 0, 100, False),
        ("logging_steps", 1, 1000, True), ("eval_steps", 1, 10000, True),
        ("save_steps", 1, 10000, True), ("save_total_limit", 1, 20, True),
        ("early_stopping_patience", 1, 100, True), ("pause_after_steps", 0, 100000, True),
        ("adam_beta1", 0, .99999, False), ("adam_beta2", 0, .999999, False), ("adam_epsilon", 1e-12, .01, False),
    ):
        result[key] = numeric(result[key], low, high, key, whole)
    if result["rank"] not in (4, 8, 16, 32, 64, 128):
        raise ValueError("Choose a supported LoRA rank")
    if type(result["layer_range"]) is not bool or result["first_layer"] > result["last_layer"]:
        raise ValueError("Invalid training layer range")
    if not isinstance(result["targets"], list) or not result["targets"] or any(name not in TARGETS for name in result["targets"]):
        raise ValueError("Select at least one supported target module")
    result["targets"] = [name for name in TARGETS if name in result["targets"]]
    if type(result["assistant_only"]) is not bool or result["lr_scheduler_type"] not in ("linear", "cosine"):
        raise ValueError("Invalid loss mask or learning-rate scheduler")
    for key in ("deduplicate", "compare_baseline", "gradient_checkpointing", "packing", "early_stopping", "gradient_telemetry"):
        if type(result[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if result["gpu_strategy"] == "model_parallel" and result["packing"]:
        raise ValueError("Disable sequence packing for Split model across GPUs. This training path uses SDPA; packed sample isolation requires a separately validated attention implementation.")
    if result["optimizer"] not in ("adamw_8bit", "adamw_torch"):
        raise ValueError("Choose AdamW 8-bit or AdamW torch")
    if result["early_stopping"] and (not result["eval_fraction"] or result["save_steps"] % result["eval_steps"]):
        raise ValueError("Early stopping requires held-out data and a checkpoint interval that is a multiple of the evaluation interval")
    if result["pause_after_steps"] and result["max_steps"] and result["pause_after_steps"] >= result["max_steps"]:
        raise ValueError("Automatic pause step must be before the final planned step")
    for key in ("dataset", "output_root", "chat_template", "resume_checkpoint", "warm_start_adapter"):
        if not isinstance(result[key], str) or len(result[key]) > 64000:
            raise ValueError(f"Invalid {key}")
    if (require_dataset and not result["dataset"]) or not result["output_root"]:
        raise ValueError("Choose a dataset and an adapter output folder")
    for key in ("dataset", "output_root", "resume_checkpoint", "warm_start_adapter"):
        if result[key]:
            result[key] = str(Path(result[key]).expanduser().resolve())
    return result


def normalize_example(row):
    """Validate one conversation or raw document without inventing chat turns."""
    if not isinstance(row, dict):
        raise ValueError("expected an object")
    if "text" in row:
        if any(key in row for key in ("messages", "prompt", "response", "completion", "instruction", "input", "output")):
            raise ValueError("a document text row cannot also contain conversation fields")
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("document text must be nonempty text")
        result = {"text": row["text"]}
        if "source_id" in row:
            if not isinstance(row["source_id"], str) or not row["source_id"].strip() or len(row["source_id"]) > 4096:
                raise ValueError("source_id must be nonempty text up to 4,096 characters")
            result["source_id"] = row["source_id"]
        return result
    if "messages" in row:
        messages = row["messages"]
    elif "prompt" in row and ("response" in row or "completion" in row):
        messages = [{"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row.get("response", row.get("completion"))}]
    elif "instruction" in row and "output" in row:
        if not isinstance(row["instruction"], str) or not isinstance(row.get("input", ""), str):
            raise ValueError("instruction and input must be text")
        messages = [{"role": "user", "content": row["instruction"] + ("\n"+row["input"] if row.get("input") else "")},
                    {"role": "assistant", "content": row["output"]}]
    else:
        raise ValueError("expected text, messages, prompt/response, prompt/completion or instruction/output")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("expected a conversation with at least two messages")
    if any(isinstance(m, dict) and ("tool_calls" in m or "function_call" in m) for m in messages):
        raise ValueError("this panel accepts text conversations; tool-call datasets need a dedicated formatter")
    if any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
           or not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
        raise ValueError("messages must contain nonempty text and system/user/assistant roles")
    if messages[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in messages):
        raise ValueError("conversation must include a user and end with an assistant answer")
    if any(m["role"] == "system" for m in messages[1:]):
        raise ValueError("a system message may appear only at the start")
    return {"messages": [{"role": m["role"], "content": m["content"]} for m in messages]}


def dataset_kind(rows):
    kinds = {"documents" if "text" in row else "conversations" for row in rows}
    if len(kinds) > 1:
        raise ValueError("Keep raw documents and conversations in separate datasets")
    if not kinds:
        raise ValueError("The dataset contains no examples")
    return next(iter(kinds))


def example_content(row):
    return row["text"] if "text" in row else "\n".join(m["content"] for m in row["messages"])


def example_characters(row):
    return len(row["text"]) if "text" in row else sum(len(m["content"]) for m in row["messages"])


def example_preview(row, limit=800):
    if "text" in row:
        return {**row, "text": row["text"][:limit]}
    return {"messages": [{"role": m["role"], "content": m["content"][:limit]} for m in row["messages"]]}


def read_examples(path):
    path = Path(path).expanduser()
    if path.stat().st_size > 128*1024**2:
        raise ValueError("The native dataset loader supports JSONL files up to 128 MiB")
    with path.open(encoding="utf-8") as handle:
        count, kind = 0, None
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if len(line) > 1024**2:
                raise ValueError(f"Row {line_number} exceeds 1 MiB")
            try:
                row = normalize_example(json.loads(line))
                current_kind = dataset_kind([row])
                if kind is not None and kind != current_kind:
                    raise ValueError("Keep raw documents and conversations in separate datasets")
                kind = current_kind
            except (ValueError, TypeError) as error:
                raise ValueError(f"Row {line_number}: {error}") from error
            count += 1
            if count > 100000:
                raise ValueError("The native dataset loader supports up to 100,000 examples")
            yield row
        if not count:
            raise ValueError("The dataset contains no examples")


def dataset_summary(path):
    count, characters, examples, kind = 0, 0, [], None
    for row in read_examples(path):
        count += 1
        characters += example_characters(row)
        kind = dataset_kind([row])
        if len(examples) < 2:
            examples.append(example_preview(row))
    return {"examples": count, "characters": characters, "preview": examples, "dataset_kind": kind,
            "path": str(Path(path).resolve())}


def adapter_parameter_estimate(tensors, rank, targets, layers=None):
    total = 0
    for tensor in tensors:
        parts = tensor["name"].split(".")
        if not tensor.get("parameter") or len(parts) < 2 or parts[-2] not in targets:
            continue
        if layers is not None:
            try:
                index = int(parts[parts.index("layers")+1])
            except (ValueError, IndexError):
                continue
            if index not in layers:
                continue
        shape = tensor.get("logical_shape", tensor.get("shape", []))
        if len(shape) == 2:
            total += rank * sum(shape)
    return total
