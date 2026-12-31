# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Detailed QLoRA engine with held-out evaluation and reproducible full-state checkpoints."""
import json
import math
import os
from pathlib import Path
import time
import uuid
import hashlib
import importlib.metadata
import sys

from model_settings import normalize_training, read_examples
from training_data import (checkpoint_info, document_columns, prepared_token_stats, file_hash, grouped_split, process_stamp,
                           tokenizer_assets_fingerprint, validate_resume, validate_dataset_recipe,
                           write_json, model_weights_fingerprint)
from gpu_runtime import build_device_map, validate_cuda_devices, gpu_memory_snapshot

ACTIVE_RUN = None


def update_run(**values):
    if ACTIVE_RUN:
        path = ACTIVE_RUN/"run.json"
        current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        current.update(values)
        current["updated_at"] = time.time()
        write_json(path, current)


def record_failure(error):
    try:
        update_run(status="failed", error=f"{type(error).__name__}: {error}")
    except (OSError, ValueError):
        pass


def mask_response_tokens(input_ids, instruction_ids, response_ids, system_ids=()):
    """Mask Qwen chat headers/user turns without importing Unsloth patches.

    Exact token markers are required and all turns are scanned, including packed
    sequences. Fail closed when no assistant learning targets can be found.
    """
    if not instruction_ids or not response_ids:
        raise ValueError("The tokenizer did not encode the required chat markers")
    labels = [-100] * len(input_ids)
    position, in_response = 0, False
    markers = [(list(instruction_ids), False), (list(response_ids), True)]
    if system_ids:
        markers.append((list(system_ids), False))
    while position < len(input_ids):
        matched = False
        for marker, next_response in markers:
            if input_ids[position:position+len(marker)] == marker:
                position += len(marker)
                in_response, matched = next_response, True
                break
        if not matched:
            if in_response:
                labels[position] = input_ids[position]
            position += 1
    if not any(value != -100 for value in labels[1:]):
        raise ValueError("An example has no assistant learning targets; check the chat template/tokenizer markers")
    return labels


def run_training(request, send, cancelled, paused):
    global ACTIVE_RUN
    ACTIVE_RUN = None
    if cancelled() or paused():
        return {"status": "cancelled", "message": "Stopped before training started; no checkpoint was created."}
    model_path = Path(request["model_path"]).expanduser().resolve()
    model_config = json.loads((model_path/"config.json").read_text(encoding="utf-8"))
    plan = normalize_training(request["plan"], model_config.get("num_hidden_layers", 36))
    topology = request.get("_gpu_topology")
    gpu_ids = topology["logical_ids"] if topology else plan["gpu_ids"]
    parallel = plan["gpu_strategy"] == "model_parallel"
    device_map = build_device_map(model_config, gpu_ids) if parallel else {"": gpu_ids[0]}
    if request.get("expected_dataset_signature"):
        from workspace_data import dataset_signature
        if dataset_signature(plan["dataset"]) != request["expected_dataset_signature"]:
            raise ValueError("Queued dataset changed before the worker started")
    resume = checkpoint_info(plan["resume_checkpoint"]) if plan["resume_checkpoint"] else None
    if resume and resume.get("gpu_topology"):
        expected = [row["uuid"] for row in resume["gpu_topology"].get("devices", [])]
        current = [row["uuid"] for row in (topology or {}).get("devices", [])]
        if expected != current:
            raise ValueError("Resume refused: the selected physical GPU identities changed. Use the original GPUs or warm-start the adapter.")
    dataset_hash = file_hash(plan["dataset"])
    rows = list(read_examples(plan["dataset"]))
    if file_hash(plan["dataset"]) != dataset_hash:
        raise ValueError("Dataset changed while it was being read; retry with a stable file")
    kind = validate_dataset_recipe(rows, plan)
    train_rows, eval_rows, split = grouped_split(rows, plan["eval_fraction"], plan["seed"], plan["deduplicate"])
    send("progress", stage="fingerprints", message="Verifying model and dataset fingerprints…")
    fingerprints = {"model_weights_sha256": model_weights_fingerprint(model_path, lambda: cancelled() or paused()),
                    "model_config_sha256": file_hash(model_path/"config.json"),
                    "tokenizer_assets_sha256": tokenizer_assets_fingerprint(model_path),
                    "dataset_sha256": dataset_hash}
    if plan["warm_start_adapter"]:
        if resume:
            fingerprints["starting_adapter_sha256"] = resume["fingerprints"]["starting_adapter_sha256"]
        else:
            directory = Path(plan["warm_start_adapter"]).expanduser().resolve()
            adapter_config = json.loads((directory/"adapter_config.json").read_text(encoding="utf-8"))
            if (adapter_config.get("peft_type") != "LORA" or adapter_config.get("use_dora")
                    or adapter_config.get("use_rslora")):
                raise ValueError("Warm start currently supports ordinary LoRA adapters")
            adapter_layers = adapter_config.get("layers_to_transform")
            if isinstance(adapter_layers, int):
                adapter_layers = [adapter_layers]
            expected_layers = list(range(plan["first_layer"], plan["last_layer"]+1)) if plan["layer_range"] else None
            if (adapter_config["r"] != plan["rank"] or adapter_config["lora_alpha"] != plan["alpha"]
                    or set(adapter_config["target_modules"]) != set(plan["targets"]) or adapter_layers != expected_layers):
                raise ValueError("Warm-start adapter rank, alpha, target modules and layer range must match the recipe")
            fingerprints["starting_adapter_sha256"] = file_hash(directory/"adapter_model.safetensors")
    if resume:
        validate_resume(resume, plan, fingerprints, split)
    output = Path(plan["output_root"]).expanduser().resolve() / ("adapter-"+time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6])
    output.mkdir(parents=True, exist_ok=False)
    ACTIVE_RUN = output
    run_id = uuid.uuid4().hex
    trainer = None
    state_data = {"phase": "baseline", "started": None, "pause": False,
                  "checkpoint": resume["path"] if resume else None,
                  "baseline_loss": resume.get("baseline_eval_loss") if resume else None,
                  "gradients": [], "eval_history": [], "train_history": [], "starting_tokens": 0,
                  "last_loss_step": 0, "weighted_loss": 0.0, "logged_steps": 0}
    update_run(format="dren-training-run", version=1, run_id=run_id, status="preparing", created_at=time.time(),
               pid=os.getpid(), process_stamp=process_stamp(os.getpid()), model_path=str(model_path),
               plan=plan, fingerprints=fingerprints, split=split, output_path=str(output),
               parent_checkpoint=plan["resume_checkpoint"] or None,
               gpu_topology=topology, device_map=device_map, dataset_kind=kind)
    write_json(output/"training-plan.json", {"model_path": str(model_path), "plan": plan, "split": split})

    def emit(stage, **data):
        event = {"type": "progress", "stage": stage, "timestamp": time.time(), **data}
        with (output/"events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False)+"\n")
        send("progress", **{k: v for k, v in event.items() if k != "type"})

    def finish_cancelled(message):
        state = trainer.state if trainer is not None and state_data["started"] is not None else None
        previous = resume["trainer_state"] if resume else {}
        result = {"status": "cancelled", "output_path": str(output), "message": message,
                  "steps": state.global_step if state else previous.get("global_step", 0),
                  "planned_steps": state.max_steps if state else previous.get("max_steps", plan["max_steps"] or None),
                  "latest_checkpoint": state_data["checkpoint"]}
        update_run(**result)
        write_json(output/"training-result.json", result)
        return result

    if cancelled() or paused():
        return finish_cancelled("Stopped before model loading.")
    emit("loading", message=f"Loading base model · {len(train_rows):,} training / {len(eval_rows):,} validation examples", output_path=str(output), split=split)
    if cancelled() or paused():
        return finish_cancelled("Stopped before model loading.")
    import torch
    validate_cuda_devices(torch, gpu_ids)
    if parallel:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        set_seed(plan["seed"])
    else:
        from unsloth import FastLanguageModel
        from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from transformers import EarlyStoppingCallback, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    packages = ("torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate") + (() if parallel else ("unsloth",))
    runtime = {"python": sys.version, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(gpu_ids[0]),
               "gpus": [{"index": identity, "name": torch.cuda.get_device_name(identity)} for identity in gpu_ids],
               "strategy": plan["gpu_strategy"], "engine": "transformers-peft" if parallel else "unsloth",
               "packages": {name: importlib.metadata.version(name) for name in packages},
               "engine_sha256": file_hash(Path(__file__))}
    update_run(runtime=runtime)
    if cancelled() or paused():
        return finish_cancelled("Stopped before model loading.")
    if parallel:
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.bfloat16,
            quantization_config=quantization, device_map=device_map, local_files_only=True,
            token=False, trust_remote_code=False, attn_implementation="sdpa")
        actual_map = getattr(model, "hf_device_map", {})
        if not actual_map or any(type(value) is not int or value not in gpu_ids for value in actual_map.values()):
            raise ValueError("Model placement escaped the selected GPUs; CPU/disk offload is not supported for training")
        if set(actual_map.values()) != set(gpu_ids):
            raise ValueError("The model was not placed on every selected GPU")
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, token=False, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("The tokenizer needs a padding or end-of-sequence token")
            tokenizer.pad_token = tokenizer.eos_token
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=plan["gradient_checkpointing"],
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(model_path), max_seq_length=plan["sequence_length"], load_in_4bit=True,
            dtype=torch.bfloat16, device_map=device_map, local_files_only=True, token=False, trust_remote_code=False)
    memory = gpu_memory_snapshot(torch, gpu_ids)
    emit("model_loaded", message=f"4-bit base loaded on {len(gpu_ids)} GPU(s)",
         allocated_bytes=sum(row["allocated_bytes"] for row in memory),
         reserved_bytes=sum(row["reserved_bytes"] for row in memory), gpus=memory,
         gpu=torch.cuda.get_device_name(gpu_ids[0]), gpu_topology=topology, device_map=device_map)

    def check_preparation_stop():
        if cancelled() or paused():
            raise InterruptedError("Stopped during dataset preparation; no new training step or checkpoint was created.")

    def format_rows(examples, partition):
        if kind == "documents":
            return Dataset.from_dict(document_columns(examples, tokenizer, plan["sequence_length"], check_preparation_stop))
        texts = []
        for index, row in enumerate(examples, 1):
            check_preparation_stop()
            text = tokenizer.apply_chat_template(row["messages"], chat_template=plan["chat_template"] or None,
                                                 tokenize=False, add_generation_prompt=False)
            length = len(tokenizer.encode(text, add_special_tokens=False))+1
            if length > plan["sequence_length"]:
                raise ValueError(f"{partition} example {index} needs {length:,} tokens; sequence length is {plan['sequence_length']:,}. Increase it rather than silently truncating the answer.")
            if plan["assistant_only"] and ("<|im_start|>user\n" not in text or "<|im_start|>assistant\n" not in text):
                raise ValueError("Assistant-only masking needs Qwen user/assistant markers in the template")
            texts.append(text)
        return Dataset.from_dict({"text": texts})

    try:
        training_dataset = format_rows(train_rows, "Training")
        evaluation_dataset = format_rows(eval_rows, "Validation") if eval_rows else None
    except InterruptedError as error:
        return finish_cancelled(str(error))
    layers = list(range(plan["first_layer"], plan["last_layer"]+1)) if plan["layer_range"] else None
    if parallel:
        model = get_peft_model(model, LoraConfig(r=plan["rank"], lora_alpha=plan["alpha"],
            lora_dropout=plan["dropout"], target_modules=plan["targets"], layers_to_transform=layers,
            bias="none", task_type="CAUSAL_LM"))
        model.is_parallelizable = True
        model.model_parallel = True
    else:
        model = FastLanguageModel.get_peft_model(
            model, r=plan["rank"], lora_alpha=plan["alpha"], lora_dropout=plan["dropout"], target_modules=plan["targets"],
            layers_to_transform=layers, bias="none", use_gradient_checkpointing="unsloth" if plan["gradient_checkpointing"] else False,
            random_state=plan["seed"])
    if plan["warm_start_adapter"] and not resume:
        from safetensors.torch import load_file
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        stored = load_file(str(Path(plan["warm_start_adapter"]).expanduser()/"adapter_model.safetensors"))
        expected = get_peft_model_state_dict(model)
        if set(stored) != set(expected) or any(stored[key].shape != expected[key].shape for key in expected):
            raise ValueError("Adapter tensor names/shapes do not match this model and recipe")
        set_peft_model_state_dict(model, stored)
        del stored, expected
    trainable, total = model.get_nb_trainable_parameters()
    update_run(trainable_parameters=trainable, total_parameters=total)
    emit("preparing", message="Preparing optimizer, masking and checkpoint state", trainable_parameters=trainable,
         total_parameters=total, split=split, effective_batch_size=plan["batch_size"]*plan["gradient_accumulation"])
    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            state_data["phase"] = "training"
            state_data["started"] = time.monotonic()
            state_data["starting_tokens"] = getattr(state, "num_input_tokens_seen", 0)
            state_data["last_loss_step"] = state.global_step
            for identity in gpu_ids:
                with torch.cuda.device(identity):
                    torch.cuda.reset_peak_memory_stats()
            update_run(status="training", steps=state.global_step, planned_steps=state.max_steps)
            emit("training", step=state.global_step, total_steps=state.max_steps,
                 message="Resuming optimizer/RNG state" if resume else "Training started")

        def on_step_end(self, args, state, control, **kwargs):
            if cancelled():
                state_data["pause"] = False
                control.should_training_stop = True
                return
            if paused() or plan["pause_after_steps"] and state.global_step >= plan["pause_after_steps"]:
                state_data["pause"] = True
            if state_data["pause"]:
                control.should_save = True
                control.should_training_stop = True
            elif cancelled():
                control.should_training_stop = True

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if not plan["gradient_telemetry"] or (state.global_step+1) % plan["logging_steps"]:
                return
            values = []
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    norm = parameter.grad.detach().float().norm().item()
                    if not math.isfinite(norm):
                        raise ValueError("A trainable adapter gradient became non-finite")
                    values.append({"name": name, "l2": norm, "shape": list(parameter.shape), "elements": parameter.numel()})
            values.sort(key=lambda row: row["l2"], reverse=True)
            state_data["gradients"] = values[:64]
            emit("gradients", step=state.global_step+1, gradients=values[:64], measured_tensors=len(values),
                 note="Adapter gradients at the pre-optimizer callback, after Trainer gradient clipping")

        def on_save(self, args, state, control, **kwargs):
            checkpoint = Path(args.output_dir)/f"checkpoint-{state.global_step}"
            write_json(checkpoint/"dren-checkpoint.json", {"format": "dren-training-checkpoint", "version": 2,
                "run_id": run_id, "model_path": str(model_path), "plan": plan, "fingerprints": fingerprints,
                "split_fingerprint": split["split_fingerprint"], "baseline_eval_loss": state_data["baseline_loss"],
                "gpu_topology": topology, "device_map": device_map})
            state_data["checkpoint"] = str(checkpoint)
            update_run(latest_checkpoint=str(checkpoint), steps=state.global_step)
            emit("checkpoint", message=f"Full state saved at step {state.global_step:,}", checkpoint_path=str(checkpoint),
                 step=state.global_step, total_steps=state.max_steps)

        def on_evaluate(self, args, state, control, **kwargs):
            if state_data["phase"] == "training" and paused():
                state_data["pause"] = True
                control.should_save = True
                control.should_training_stop = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            for key in ("loss", "eval_loss"):
                if key in logs and not math.isfinite(float(logs[key])):
                    raise ValueError(f"Training produced a non-finite {key}")
            if logs.get("grad_norm") is not None and not math.isfinite(float(logs["grad_norm"])):
                raise ValueError("Training produced a non-finite global gradient norm")
            if logs.get("loss") is not None:
                state_data["train_history"].append([state.global_step, float(logs["loss"])])
                interval = state.global_step-state_data["last_loss_step"]
                state_data["weighted_loss"] += float(logs["loss"])*interval
                state_data["logged_steps"] += interval
                state_data["last_loss_step"] = state.global_step
            if logs.get("eval_loss") is not None:
                state_data["eval_history"].append([state.global_step, float(logs["eval_loss"])])
            elapsed = time.monotonic()-state_data["started"] if state_data["started"] else None
            tokens = getattr(state, "num_input_tokens_seen", None)
            memory = gpu_memory_snapshot(torch, gpu_ids)
            values = {"step": state.global_step, "total_steps": state.max_steps, "epoch": state.epoch,
                      "loss": logs.get("loss"), "eval_loss": logs.get("eval_loss"), "learning_rate": logs.get("learning_rate"),
                      "grad_norm": float(logs["grad_norm"]) if logs.get("grad_norm") is not None else None,
                      "input_tokens_seen": tokens, "training_wall_seconds": elapsed,
                      "input_tokens_per_second": (tokens-state_data["starting_tokens"])/elapsed if elapsed and tokens is not None else None,
                      "allocated_bytes": sum(row["allocated_bytes"] for row in memory),
                      "reserved_bytes": sum(row["reserved_bytes"] for row in memory),
                      "peak_allocated_bytes": sum(row["peak_allocated_bytes"] for row in memory),
                      "peak_allocated_scope": "sum of per-device peaks", "gpus": memory}
            update_run(steps=state.global_step, latest_metrics=values)
            emit(state_data["phase"], **values)

    arguments = SFTConfig(
        output_dir=str(output/"checkpoints"), max_length=plan["sequence_length"], dataset_text_field="text",
        per_device_train_batch_size=plan["batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=plan["gradient_accumulation"], learning_rate=plan["learning_rate"],
        num_train_epochs=plan["epochs"], max_steps=plan["max_steps"] or -1,
        warmup_ratio=plan["warmup_ratio"], weight_decay=plan["weight_decay"], lr_scheduler_type=plan["lr_scheduler_type"],
        optim=plan["optimizer"], max_grad_norm=plan["max_grad_norm"], bf16=True, fp16=False,
        adam_beta1=plan["adam_beta1"], adam_beta2=plan["adam_beta2"], adam_epsilon=plan["adam_epsilon"],
        logging_steps=plan["logging_steps"], save_strategy="steps", save_steps=plan["save_steps"],
        save_total_limit=plan["save_total_limit"], save_only_model=False,
        eval_strategy="steps" if evaluation_dataset is not None else "no", eval_steps=plan["eval_steps"],
        load_best_model_at_end=plan["early_stopping"], metric_for_best_model="eval_loss" if plan["early_stopping"] else None,
        greater_is_better=False if plan["early_stopping"] else None,
        report_to="none", push_to_hub=False, seed=plan["seed"], data_seed=plan["seed"],
        packing=plan["packing"], padding_free=False, gradient_checkpointing=plan["gradient_checkpointing"],
        **({"dataset_kwargs": {"skip_prepare_dataset": True}, "completion_only_loss": False,
            "assistant_only_loss": False} if kind == "documents" else {}),
        **({"gradient_checkpointing_kwargs": {"use_reentrant": False}} if parallel else {}),
        include_num_input_tokens_seen=True, dataloader_num_workers=0, dataset_num_proc=1)
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=arguments,
                         train_dataset=training_dataset, eval_dataset=evaluation_dataset, callbacks=[Progress()])
    if plan["assistant_only"] and parallel:
        user_ids = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
        response_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        system_ids = tokenizer.encode("<|im_start|>system\n", add_special_tokens=False)
        def mask(row):
            return {"labels": mask_response_tokens(row["input_ids"], user_ids, response_ids, system_ids)}
        trainer.train_dataset = trainer.train_dataset.map(mask, desc="Masking assistant responses")
        if trainer.eval_dataset is not None:
            trainer.eval_dataset = trainer.eval_dataset.map(mask, desc="Masking validation responses")
    elif plan["assistant_only"]:
        trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

    evaluation_checksum = None
    if trainer.eval_dataset is not None:
        evaluation_checksum = hashlib.sha256()
        evaluation_checksum.update(fingerprints["model_weights_sha256"].encode())
        evaluation_checksum.update(fingerprints["model_config_sha256"].encode())
    preparation = {"train": prepared_token_stats(trainer.train_dataset),
                   "validation": prepared_token_stats(trainer.eval_dataset, evaluation_checksum)}
    fingerprints["prepared_train_sha256"] = preparation["train"]["sha256"]
    fingerprints["prepared_validation_sha256"] = preparation["validation"]["sha256"] if preparation["validation"] else None
    if tokenizer_assets_fingerprint(model_path) != fingerprints["tokenizer_assets_sha256"]:
        raise ValueError("Tokenizer/template assets changed during preparation; retry with stable model files")
    if resume:
        # Tokenization, packing and assistant-only masking have now been applied.
        # Reject drift before Trainer restores any optimizer, scheduler or RNG state.
        validate_resume(resume, plan, fingerprints, split)
    evaluation_fingerprint = evaluation_checksum.hexdigest() if evaluation_checksum is not None else None
    update_run(prepared_dataset=preparation, evaluation_fingerprint=evaluation_fingerprint, fingerprints=fingerprints)
    emit("prepared", message="Tokenization and loss-mask audit complete", prepared_dataset=preparation,
         dataset_kind=kind, source_documents=len(rows) if kind == "documents" else None)
    if cancelled() or paused():
        return finish_cancelled("Stopped before training started.")
    if evaluation_dataset is not None and plan["compare_baseline"] and not resume:
        update_run(status="evaluating")
        emit("baseline", message="Measuring the starting model on held-out examples")
        state_data["baseline_loss"] = float(trainer.evaluate()["eval_loss"])
        update_run(baseline_eval_loss=state_data["baseline_loss"])
    if plan["early_stopping"]:
        trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=plan["early_stopping_patience"]))
    if cancelled() or paused():
        return finish_cancelled("Stopped before training started.")
    outcome = trainer.train(resume_from_checkpoint=plan["resume_checkpoint"] or None)
    if state_data["pause"] and not cancelled():
        result = {"status": "paused", "checkpoint_path": state_data["checkpoint"], "output_path": str(output),
                  "steps": trainer.state.global_step, "planned_steps": trainer.state.max_steps,
                  "baseline_eval_loss": state_data["baseline_loss"], "split": split, "trainable_parameters": trainable}
        update_run(**result)
        write_json(output/"training-result.json", result)
        return result
    if cancelled():
        return finish_cancelled("Stopped during training.")
    final_loss = None
    if evaluation_dataset is not None:
        state_data["phase"] = "final_evaluation"
        update_run(status="evaluating")
        emit("final_evaluation", message="Measuring the selected adapter on held-out examples")
        final_loss = float(trainer.evaluate()["eval_loss"])
    if cancelled():
        return finish_cancelled("Stopped before saving the final adapter.")
    model.save_pretrained(str(output), safe_serialization=True)
    if cancelled():
        return finish_cancelled("Stopped while saving the final adapter; final export is incomplete.")
    tokenizer.save_pretrained(str(output))
    if cancelled():
        return finish_cancelled("Stopped while saving the final tokenizer; final export was not marked complete.")
    result = {"status": "complete", "adapter_path": str(output), "output_path": str(output),
              "steps": trainer.state.global_step, "planned_steps": trainer.state.max_steps,
              "trainable_parameters": trainable, "examples": len(rows), "split": split,
              "training_loss": state_data["weighted_loss"]/state_data["logged_steps"] if state_data["logged_steps"] else None,
              "training_loss_scope": f"Mean of logged optimizer-step windows in this segment ({state_data['logged_steps']} steps)",
              "trainer_reported_loss": outcome.training_loss, "baseline_eval_loss": state_data["baseline_loss"],
              "final_eval_loss": final_loss, "final_perplexity": math.exp(final_loss) if final_loss is not None and final_loss < 700 else None,
              "best_checkpoint": trainer.state.best_model_checkpoint, "latest_checkpoint": state_data["checkpoint"],
              "model_path": str(model_path), "metrics": outcome.metrics, "fingerprints": fingerprints,
              "train_history": state_data["train_history"], "eval_history": state_data["eval_history"],
              "adapter_gradients": state_data["gradients"], "prepared_dataset": preparation,
              "evaluation_fingerprint": evaluation_fingerprint}
    update_run(**result)
    write_json(output/"training-result.json", result)
    return result
