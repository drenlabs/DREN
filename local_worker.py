# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Persistent offline GPU worker. JSON-lines over stdin/stdout; logs on stderr."""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

from inference_placement import (
    allocator_metrics, load_transformers, normalize_policy, placement_report, resolve_mode,
    select_cuda_environment, synchronize, validate_metal_checkpoint,
)
from local_models import native_thinking_mode, read_json
from model_settings import MAX_CONTEXT, MIN_CONTEXT, normalize_profile, numeric, render_context, trim_stops

OUT = sys.stdout
LOCK = threading.Lock()


def emit(kind, request_id=None, **values):
    with LOCK:
        OUT.write(json.dumps({"type": kind, "id": request_id, **values}, ensure_ascii=False, allow_nan=False) + "\n")
        OUT.flush()


def uses_packed_4bit(config):
    quantization = config.get("quantization_config") or {}
    return (isinstance(quantization, dict) and quantization.get("quant_method", "bitsandbytes") == "bitsandbytes"
            and (quantization.get("load_in_4bit") is True or quantization.get("_load_in_4bit") is True))


def first_token_distribution(logits, tokenizer, candidates, torch):
    probabilities = torch.softmax(logits[0, -1].float(), dim=-1)
    entropy = -(probabilities * torch.log2(probabilities.clamp_min(1e-30))).sum().item()
    values, token_ids = probabilities.topk(candidates)
    return {
        "candidates": [
            {"id": token_id, "piece": tokenizer.convert_ids_to_tokens(token_id), "probability": probability}
            for token_id, probability in zip(token_ids.tolist(), values.tolist())
        ],
        "entropy_bits": entropy,
        "distribution": "First response token, raw softmax before temperature/top-p; not factual confidence.",
    }


@contextmanager
def observe_full_prefill(model, input_length, inspect_logits):
    """Observe raw logits for the entire prompt, before generate applies its sampling processors."""
    def capture(module, args, kwargs, output):
        tokens = kwargs.get("input_ids")
        if tokens is not None and tokens.shape[-1] == input_length:
            handle.remove()
            inspect_logits(output.logits)

    handle = model.register_forward_hook(capture, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


class NativeGenerationStream:
    """Decode the tokenizer's reasoning and answer ranges independently, before special IDs disappear."""

    def __init__(self, tokenizer, thinking_mode, show_thinking):
        from transformers import TextStreamer

        self.tokenizer = tokenizer
        self.events = queue.Queue()
        self.show_thinking = show_thinking
        self.await_open = thinking_mode == "toggle" and show_thinking
        self.thinking = thinking_mode == "required"
        self.thought_start = 0
        self.answer_start = None if self.thinking else 0
        self.position = 0
        self.skip_prompt = True
        self.first_token_at = None
        self.open_id = self.close_id = None
        if self.await_open or self.thinking:
            self.open_id, self.close_id = tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
            if (None in (self.open_id, self.close_id)
                    or tokenizer.convert_ids_to_tokens([self.open_id, self.close_id]) != ["<think>", "</think>"]):
                raise ValueError("The checkpoint tokenizer is missing its reasoning delimiters")

        class Decoder(TextStreamer):
            def on_finalized_text(decoder, text, stream_end=False):
                if text and (not self.thinking or self.show_thinking):
                    self.events.put(("thinking_delta" if self.thinking else "delta", text))

        self.decoder = Decoder(tokenizer, skip_special_tokens=True)

    def put(self, value):
        if self.skip_prompt:
            self.skip_prompt = False
            return
        if self.first_token_at is None:
            self.first_token_at = time.monotonic()
        if not self.await_open and not self.thinking:
            self.decoder.put(value)
            return

        tokens = value.reshape(-1)
        start = 0
        for index, token_id in enumerate(tokens.tolist()):
            if self.await_open:
                self.await_open = False
                if token_id != self.open_id:
                    break
                self.thinking = True
                self.thought_start = self.position + index + 1
                self.answer_start = None
                start = index + 1
            elif self.thinking and token_id == self.close_id:
                if index > start and self.show_thinking:
                    self.decoder.put(tokens[start:index])
                self.decoder.end()
                self.thinking = False
                self.answer_start = self.position + index + 1
                start = index + 1
                break
        if start < len(tokens) and (self.show_thinking or not self.thinking):
            self.decoder.put(tokens[start:])
        self.position += len(tokens)

    def end(self):
        self.decoder.end()
        self.events.put(None)

    def completed_text(self, ids):
        split = len(ids) if self.answer_start is None else self.answer_start
        thought_end = len(ids) if self.answer_start is None else max(0, split - 1)
        thinking = ""
        if self.show_thinking and thought_end > self.thought_start:
            thinking = self.tokenizer.decode(ids[self.thought_start:thought_end], skip_special_tokens=True)
        return self.tokenizer.decode(ids[split:], skip_special_tokens=True), thinking


class LiveWeightSession:
    """Bounded numerical edits, called only by the worker's serial command loop.

    No file is written. A single undo slot retains at most 1,024 CPU values;
    neither inspection nor undo copies an entire parameter or model.
    """
    DTYPES = {"torch.float16": "F16", "torch.bfloat16": "BF16", "torch.float32": "F32"}

    def __init__(self, model, torch_module):
        self.model, self.torch = model, torch_module
        self.model_id = uuid.uuid4().hex
        self.revision = 0
        self.active_edits = 0
        self.undo = None

    def identity(self):
        return {"model_id": self.model_id, "session_id": self.model_id, "revision": self.revision,
                "undo_token": self.undo["token"] if self.undo else None, "weights_modified": self.active_edits > 0}

    @staticmethod
    def _integer(value, name, low, high):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer between {low} and {high}")
        return value

    def _check_identity(self, payload):
        if payload.get("model_id") != self.model_id:
            raise ValueError("The loaded model changed; inspect its weights again before editing")

    def _description(self, name, parameter):
        dtype = self.DTYPES.get(str(parameter.dtype))
        reason = ""
        if (getattr(parameter, "is_quantized", False) or getattr(parameter, "quant_state", None) is not None
                or type(parameter).__name__ in ("Params4bit", "Int8Params")):
            reason = "Packed quantized parameters cannot be edited numerically"
        elif dtype is None:
            reason = "Only F16, BF16 and F32 floating parameters are editable"
        elif parameter.device.type == "meta":
            reason = "The parameter is not resident in memory"
        elif parameter.is_inference():
            reason = "Parameters created in inference mode cannot be safely edited in this session"
        elif parameter.layout != self.torch.strided or not parameter.is_contiguous():
            reason = "The parameter must use contiguous dense storage"
        elif len(parameter.shape) > 16 or parameter.numel() == 0:
            reason = "The parameter shape is unsupported"
        return {"name": name, "dtype": dtype or str(parameter.dtype), "shape": list(parameter.shape),
                "elements": parameter.numel(), "editable": not reason, "reason": reason}

    def _parameter(self, name):
        if not isinstance(name, str) or not 1 <= len(name) <= 1024:
            raise ValueError("Choose an exact parameter name")
        try:
            parameter = self.model.get_parameter(name)
        except (AttributeError, KeyError) as error:
            raise ValueError("The named parameter does not exist in this loaded model") from error
        description = self._description(name, parameter)
        if not description["editable"]:
            raise ValueError(description["reason"])
        return parameter, description

    def _snapshot(self, name, offset, count):
        from weight_programming import snapshot_numeric_slice
        parameter, description = self._parameter(name)
        offset = self._integer(offset, "Offset", 0, max(0, parameter.numel()-1))
        count = self._integer(count, "Count", 1, 1024)
        if offset+count > parameter.numel():
            raise ValueError("The numerical slice is outside the parameter")
        # Narrow before transfer/cast: never materialize a full tensor on CPU.
        values = parameter.detach().view(-1).narrow(0, offset, count).float().cpu().tolist()
        return snapshot_numeric_slice(self.model_id, name, description["dtype"], description["shape"], offset, values)

    def _replace(self, snapshot, values):
        from weight_programming import cast_numeric_values
        parameter, description = self._parameter(snapshot["tensor"])
        saved = cast_numeric_values(description["dtype"], values)
        try:
            with self.torch.no_grad():
                replacement = self.torch.tensor(saved, dtype=parameter.dtype, device=parameter.device)
                target = parameter.view(-1).narrow(0, snapshot["offset"], len(saved))
                target.copy_(replacement)
            if parameter.device.type == "cuda":
                self.torch.cuda.synchronize(parameter.device)
            elif parameter.device.type == "mps":
                self.torch.mps.synchronize()
            return self._snapshot(snapshot["tensor"], snapshot["offset"], len(saved))
        except Exception as error:
            # A failed device copy/synchronization can leave uncertain storage.
            # Release the session instead of continuing inference on it.
            raise LiveWeightMutationError("Live weight write failed; the model must be released and its in-memory edits reset") from error

    def execute(self, operation, payload):
        if not isinstance(payload, dict):
            raise ValueError("Live weight arguments must be an object")
        if operation == "list":
            if set(payload)-{"model_id", "filter", "offset", "limit"}:
                raise ValueError("Unknown parameter-list option")
            if "model_id" in payload:
                self._check_identity(payload)
            search = payload.get("filter", "")
            if not isinstance(search, str) or len(search) > 1024:
                raise ValueError("Parameter filter must be text up to 1,024 characters")
            offset = self._integer(payload.get("offset", 0), "Offset", 0, 100000)
            limit = self._integer(payload.get("limit", 100), "Limit", 1, 200)
            tensors, matches = [], 0
            for index, (name, parameter) in enumerate(self.model.named_parameters()):
                if index >= 100000:
                    raise ValueError("This model exceeds the 100,000-parameter-name inspection limit")
                if search.casefold() not in name.casefold():
                    continue
                if offset <= matches < offset+limit:
                    tensors.append(self._description(name, parameter))
                matches += 1
            result = {"tensors": tensors, "total": matches, "offset": offset,
                      "next_offset": offset+len(tensors) if offset+len(tensors) < matches else None}
        elif operation == "read":
            if set(payload)-{"model_id", "tensor", "offset", "count"}:
                raise ValueError("Unknown numerical-read option")
            self._check_identity(payload)
            result = {"snapshot": self._snapshot(payload.get("tensor"), payload.get("offset", 0), payload.get("count", 16))}
        elif operation == "apply":
            from weight_programming import normalize_live_edit
            request = normalize_live_edit(payload)
            self._check_identity(request)
            before = self._snapshot(request["tensor"], request["offset"], len(request["values"]))
            if before["slice_id"] != request["expected_slice_id"]:
                raise ValueError("The numerical weights changed since inspection; read and preview the slice again")
            after = self._replace(before, request["values"])
            self.revision += 1
            self.active_edits += 1
            self.undo = {"token": uuid.uuid4().hex, "before": before, "after": after}
            result = {"snapshot": after}
        elif operation == "undo":
            if set(payload) != {"model_id", "undo_token"}:
                raise ValueError("Undo requires the loaded model identity and latest undo token")
            self._check_identity(payload)
            if self.undo is None or payload["undo_token"] != self.undo["token"]:
                raise ValueError("This live edit can no longer be undone")
            after = self.undo["after"]
            current = self._snapshot(after["tensor"], after["offset"], len(after["values"]))
            if current["slice_id"] != after["slice_id"]:
                raise ValueError("The edited weights changed; undo cannot overwrite a newer state")
            restored = self._replace(current, self.undo["before"]["values"])
            self.revision += 1
            self.active_edits -= 1
            self.undo = None
            result = {"snapshot": restored}
        else:
            raise ValueError("Unknown live weight operation")
        return {"operation": operation, "status": "complete", **self.identity(), **result}


class LiveWeightMutationError(RuntimeError):
    pass


def main():
    sys.stdout = sys.stderr
    os.environ.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                       "UNSLOTH_DISABLE_STATISTICS": "1", "TOKENIZERS_PARALLELISM": "false"})
    commands = queue.Queue()
    cancel = threading.Event()

    def reader():
        for line in sys.stdin:
            try:
                if len(line.encode("utf-8")) > 8*1024**2:
                    raise ValueError("Request exceeds 8 MiB")
                command = json.loads(line)
                if command.get("command") == "cancel":
                    cancel.set()
                else:
                    if command.get("command") == "generate":
                        cancel.clear()
                    commands.put(command)
            except Exception as error:
                emit("error", message=str(error))
        cancel.set()
        commands.put({"command": "shutdown"})

    threading.Thread(target=reader, daemon=True).start()
    model = tokenizer = torch = weight_session = None
    load_seconds = 0
    while True:
        command = commands.get()
        request_id = command.get("id")
        kind = command.get("command")
        if kind == "shutdown":
            break
        try:
            if kind == "load":
                policy = normalize_policy(command.get("placement", {}))
                if torch is not None:
                    raise ValueError("Start a fresh worker to load another model or change device placement.")
                select_cuda_environment(policy)
                start = time.monotonic()
                import torch as torch_module
                torch = torch_module
                mode = resolve_mode(policy, torch)
                gpu_count = max(1, len(policy["gpu_uuids"])) if mode in ("gpu", "hybrid") else 0
                if gpu_count and gpu_count > torch.cuda.device_count():
                    raise ValueError("The worker cannot access every selected GPU. Refresh Local Hardware.")
                device = "cuda:0" if gpu_count else mode
                model_path = Path(command["path"])
                config = read_json(model_path / "config.json")
                if mode == "mps":
                    validate_metal_checkpoint(model_path, config)
                limit = min(MAX_CONTEXT, int(config.get("max_position_embeddings", MAX_CONTEXT)))
                loaded_context = numeric(command.get("context", 4096), MIN_CONTEXT, limit, "Execution context", True)
                packed_4bit = uses_packed_4bit(config)
                stored_dtype = str(config.get("torch_dtype") or config.get("dtype") or "").removeprefix("torch.")
                load_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(stored_dtype)
                use_unsloth = mode == "gpu" and gpu_count == 1
                if use_unsloth:
                    from unsloth import FastLanguageModel
                    model, tokenizer = FastLanguageModel.from_pretrained(
                        model_name=command["path"], max_seq_length=loaded_context,
                        dtype=torch.bfloat16 if packed_4bit else load_dtype, load_in_4bit=packed_4bit,
                        device_map={"": 0}, local_files_only=True, token=False, trust_remote_code=False,
                        fast_inference=False,
                    )
                else:
                    model, tokenizer = load_transformers(command["path"], mode, gpu_count, torch, load_dtype, packed_4bit)
                adapter_path = command.get("adapter_path", "")
                if adapter_path:
                    directory = Path(adapter_path).expanduser().resolve()
                    if not (directory/"adapter_config.json").is_file() or not (directory/"adapter_model.safetensors").is_file():
                        raise ValueError("Choose a LoRA adapter folder containing adapter_config.json and adapter_model.safetensors")
                    adapter_config = json.loads((directory/"adapter_config.json").read_text())
                    if adapter_config.get("peft_type") != "LORA":
                        raise ValueError("This runner supports LoRA adapters")
                    from peft import PeftModel
                    model = PeftModel.from_pretrained(model, str(directory), is_trainable=False, local_files_only=True)
                if use_unsloth:
                    FastLanguageModel.for_inference(model)
                model.eval()
                weight_session = LiveWeightSession(model, torch)
                synchronize(torch, mode, gpu_count)
                load_seconds = time.monotonic() - start
                placement = placement_report(model, torch, mode, "Unsloth" if use_unsloth else "Transformers",
                                             device, gpu_count)
                emit("ready", request_id, context=loaded_context, load_seconds=load_seconds, placement=placement,
                     gpu=", ".join(row["name"] for row in placement["cuda_devices"]) or ("Apple Metal" if mode == "mps" else "CPU"),
                     model_path=command["path"], adapter_path=adapter_path, **allocator_metrics(torch, mode, gpu_count),
                     **weight_session.identity())
            elif kind in ("weights_list", "weights_read", "weights_apply", "weights_undo"):
                operation = kind.removeprefix("weights_")
                try:
                    if model is None or weight_session is None:
                        raise RuntimeError("Load the local model before inspecting or editing weights")
                    result = weight_session.execute(operation, command.get("payload", {}))
                    emit("weights_result", request_id, operation=operation, result=result)
                except Exception as error:
                    fatal = isinstance(error, LiveWeightMutationError)
                    emit("weights_error", request_id, operation=operation, fatal=fatal,
                         message=f"{type(error).__name__}: {error}")
                    if fatal:
                        return
            elif kind == "generate":
                if model is None:
                    raise RuntimeError("Load the local model first.")
                from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
                request_started = time.monotonic()
                depth = int(command.get("depth", 0))
                if depth not in range(4):
                    raise ValueError("Invalid insight depth")
                requested_profile = command.get("profile", {})
                context = numeric(requested_profile.get("context", loaded_context), MIN_CONTEXT, loaded_context, "Execution context", True)
                profile = normalize_profile({**requested_profile, "context": context,
                                             "max_new_tokens": command.get("max_new_tokens", 512),
                                             "temperature": command.get("temperature", 0.7)},
                                            allow_model_reply_length=True)
                max_new, temperature = profile["max_new_tokens"], profile["temperature"]
                if profile["seed"] is not None:
                    torch.manual_seed(profile["seed"])
                adapter_state = {"modules": 0, "effective_scales": []}
                if adapter_path:
                    from peft.tuners.lora import LoraLayer
                    for module in model.modules():
                        if isinstance(module, LoraLayer):
                            adapter_state["modules"] += 1
                            for active_adapter in module.active_adapters:
                                module.set_scale(active_adapter, profile["adapter_scale"])
                                adapter_state["effective_scales"].append(float(module.scaling[active_adapter]))
                    adapter_state["effective_scales"] = sorted(set(adapter_state["effective_scales"]))
                messages = command.get("messages")
                if not isinstance(messages, list) or not messages or any(
                    not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system")
                    or not isinstance(m.get("content"), str) for m in messages
                ):
                    raise ValueError("Invalid conversation")
                thinking_mode = native_thinking_mode(model_path, profile["chat_template"])
                _, encoding, dropped_turns = render_context(tokenizer, messages, profile, return_encoding=True,
                                                             thinking_mode=thinking_mode)
                input_ids = encoding["input_ids"][0].tolist()
                if max_new is None:
                    max_new = context - len(input_ids)
                inputs = encoding.to(device)
                emit("started", request_id, input_tokens=len(input_ids), context=context, depth=depth,
                     dropped_history_turns=dropped_turns)
                for index in range(gpu_count):
                    torch.cuda.reset_peak_memory_stats(index)
                analysis = {"depth": depth, "candidates": [], "layers": [], "prompt_tokens": []}
                analysis_start = time.monotonic()
                # Super deep also needs hidden states, and PEFT may delegate generate to
                # an inner module. Keep the explicit diagnostic forward for those paths.
                capture_prefill = depth == 2 and use_unsloth and not adapter_path
                if depth >= 2 and not capture_prefill:
                    with torch.inference_mode():
                        observed = model(**inputs, use_cache=False, logits_to_keep=1, output_hidden_states=depth >= 3,
                                         return_dict=True)
                        analysis.update(first_token_distribution(observed.logits, tokenizer, profile["insight_candidates"], torch))
                        if depth >= 3:
                            position = profile["activation_position"]
                            position = len(input_ids)+position if position < 0 else position
                            if not 0 <= position < len(input_ids):
                                raise ValueError(f"Activation position is outside this {len(input_ids)}-token input")
                            states = observed.hidden_states
                            if not states:
                                raise RuntimeError("This runtime did not expose hidden-state snapshots.")
                            for index, state in enumerate(states):
                                vector = state[0, position].float()
                                values = torch.stack((vector.mean(), vector.square().mean().sqrt(),
                                                      vector.std(unbiased=False), vector.abs().max())).cpu().tolist()
                                name = "Embeddings" if index == 0 else (
                                    "Final normalization" if index == len(states)-1 else f"Block {index-1} output")
                                analysis["layers"].append(dict(name=name, mean=values[0], rms=values[1],
                                                                std=values[2], abs_max=values[3]))
                            analysis["activation_note"] = f"Input token position {position} of {len(input_ids)} (ID {input_ids[position]}), extra prefill. Final row includes final RMS normalization."
                            analysis["activation_position"] = position
                            analysis["prompt_tokens"] = [
                                {"id": token_id, "piece": tokenizer.convert_ids_to_tokens(token_id)}
                                for token_id in input_ids[:profile["prompt_trace_limit"]]
                            ]
                            analysis["prompt_tokens_omitted"] = max(0, len(input_ids)-profile["prompt_trace_limit"])
                            del states, state, vector
                        del observed
                    synchronize(torch, mode, gpu_count)
                analysis["analysis_seconds"] = time.monotonic() - analysis_start if depth >= 2 else 0
                if cancel.is_set():
                    emit("done", request_id, text="", cancelled=True, metrics={"input_tokens": len(input_ids),
                         "output_tokens": 0, "context": context}, insights=analysis)
                    continue
                if not capture_prefill:
                    emit("insights", request_id, insights=analysis)

                class CancelCriteria(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kwargs):
                        return cancel.is_set()

                streamer = NativeGenerationStream(tokenizer, thinking_mode, profile["thinking"])
                generated, failures = [], []
                config = GenerationConfig(max_new_tokens=max_new, do_sample=temperature > 0,
                                          temperature=temperature if temperature > 0 else 1.0,
                                          top_p=profile["top_p"] if temperature > 0 else 1.0,
                                          top_k=profile["top_k"] if temperature > 0 else 50,
                                          min_p=profile["min_p"] if temperature > 0 else None,
                                          typical_p=profile["typical_p"] if temperature > 0 else 1.0,
                                          repetition_penalty=profile["repetition_penalty"],
                                          no_repeat_ngram_size=profile["no_repeat_ngram_size"],
                                          stop_strings=profile["stop_strings"] or None,
                                          pad_token_id=tokenizer.pad_token_id,
                                          eos_token_id=tokenizer.eos_token_id, use_cache=True)
                generation_started = time.monotonic()

                def record_distribution(logits):
                    synchronize(torch, mode, gpu_count)
                    started = time.monotonic()
                    analysis.update(first_token_distribution(logits, tokenizer, profile["insight_candidates"], torch))
                    analysis["analysis_seconds"] = time.monotonic() - started
                    emit("insights", request_id, insights=analysis)

                def generate():
                    try:
                        with torch.inference_mode():
                            stop_options = {"tokenizer": tokenizer} if profile["stop_strings"] else {}
                            observer = (observe_full_prefill(model, len(input_ids), record_distribution)
                                        if capture_prefill else nullcontext())
                            with observer:
                                generated.append(model.generate(**inputs, generation_config=config, streamer=streamer, **stop_options,
                                                                stopping_criteria=StoppingCriteriaList([CancelCriteria()])))
                            if capture_prefill and not analysis["candidates"] and not cancel.is_set():
                                # Some backends bypass torch module hooks. Finish generation
                                # before a fallback forward so the decode cache stays intact.
                                started = time.monotonic()
                                observed = model(**inputs, use_cache=False, logits_to_keep=1, return_dict=True)
                                analysis.update(first_token_distribution(observed.logits, tokenizer,
                                                                         profile["insight_candidates"], torch))
                                analysis["analysis_seconds"] = time.monotonic() - started
                                emit("insights", request_id, insights=analysis)
                    except Exception as error:
                        failures.append(error)
                        streamer.end()

                thread = threading.Thread(target=generate, daemon=True)
                thread.start()
                try:
                    while True:
                        try:
                            event = streamer.events.get(timeout=0.25)
                            if event is None:
                                break
                            emit(event[0], request_id, text=event[1])
                        except queue.Empty:
                            if not thread.is_alive():
                                break
                finally:
                    if sys.exc_info()[0] is not None:
                        cancel.set()
                    # Even an unexpected stream failure must finish the model
                    # thread before the command loop can edit its parameters.
                    thread.join()
                if failures:
                    raise failures[0]
                synchronize(torch, mode, gpu_count)
                elapsed = time.monotonic() - generation_started
                output_ids = generated[0][0, len(input_ids):].tolist()
                text, thinking = streamer.completed_text(output_ids)
                text = trim_stops(text, profile["stop_strings"])
                if depth >= 2:
                    analysis["output_tokens"] = [{"id": token_id, "piece": tokenizer.convert_ids_to_tokens(token_id)}
                                                 for token_id in output_ids[:profile["output_trace_limit"]]]
                    analysis["output_tokens_omitted"] = max(0, len(output_ids)-profile["output_trace_limit"])
                metrics = {
                    "input_tokens": len(input_ids), "output_tokens": len(output_ids), "context": context,
                    "dropped_history_turns": dropped_turns,
                    "generation_seconds": elapsed, "tokens_per_second": len(output_ids)/elapsed if elapsed else 0,
                    "time_to_first_token": streamer.first_token_at-request_started if streamer.first_token_at else None,
                    "load_seconds": load_seconds, "total_seconds": time.monotonic()-request_started,
                    **allocator_metrics(torch, mode, gpu_count), "temperature": temperature,
                    "top_p": profile["top_p"] if temperature > 0 else 1.0,
                    "top_k": profile["top_k"] if temperature > 0 else None,
                    "min_p": profile["min_p"] if temperature > 0 else None,
                    "typical_p": profile["typical_p"] if temperature > 0 else None,
                    "repetition_penalty": profile["repetition_penalty"], "seed": profile["seed"],
                    "no_repeat_ngram_size": profile["no_repeat_ngram_size"],
                    "adapter_path": adapter_path, "adapter_scale": profile["adapter_scale"] if adapter_path else None,
                    "adapter_state": adapter_state,
                    "hit_token_limit": len(output_ids) >= max_new and output_ids[-1] != tokenizer.eos_token_id,
                }
                emit("done", request_id, text=text, thinking=thinking, metrics=metrics, insights=analysis, cancelled=cancel.is_set())
                del inputs, generated
            else:
                raise ValueError("Unknown worker command")
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            if (kind == "load" and isinstance(error, ModuleNotFoundError)
                    and error.name in {"torch", "transformers", "accelerate", "peft", "bitsandbytes", "unsloth"}):
                message = (f"The local worker is missing {error.name}. Check workerPython in runtime.json "
                           "or choose an Ollama model.")
            emit("error", request_id, message=message)
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
