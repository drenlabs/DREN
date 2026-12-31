# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Match logged training failures to concrete, read-only diagnostic checks."""
from dataclasses import dataclass
import json
import re

from dataset_doctor import read_local_file


MAX_LOG_BYTES = 4 * 1024**2


@dataclass(frozen=True)
class Diagnosis:
    cause: str
    checks: tuple
    evidence: str
    line: int


# Match worker error signatures instead of intent or general training vocabulary.
_RULES = (
    (r"CUDA.{0,25}out of memory|torch\.OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED",
     "GPU memory allocation failed", ("Compare free VRAM on each selected GPU with the requested allocation.",
      "Check whether a chat model is still resident. Compare this recipe’s micro-batch size, sequence length and gradient checkpointing with the last successful run.")),
    (r"already reserved by another DREN training job",
     "A selected GPU is reserved", ("Inspect the active training run and queue for the GPU named in the error.",
      "Check whether the owning run has finished before retrying.")),
    (r"requires an available CUDA GPU|CUDA device .{0,50} is unavailable|Selected GPUs are unavailable|CUDA driver version is insufficient|not compiled with CUDA",
     "The training worker cannot use the selected CUDA device", ("Check the GPU inventory from the configured training Python environment.",
      "Compare the recipe’s selected devices with the indices and UUIDs visible to that worker.")),
    (r"requires BF16 support|does not support bfloat16",
     "The GPU cannot use the requested precision", ("Inspect BF16 support on each selected device.",
      "Check the base model and the worker’s supported training precisions.")),
    (r"no space left on device|disk quota exceeded|\[Errno 28\]",
     "Storage was exhausted", ("Check free space and quota on the filesystem containing the run or checkpoint path.",
      "Compare the space available with recent checkpoint sizes and the retention count.")),
    (r"permission denied|permissionerror|read-only file system",
     "The worker could not access a path", ("Inspect the exact path and operation on the error line.",
      "Check that the training worker can read the selected inputs and write to the run and checkpoint directories.")),
    (r"No module named|ImportError: cannot import name|ModuleNotFoundError",
     "A dependency is unavailable in the training worker", ("Identify the missing module or symbol on the error line.",
      "Check its installed version in DREN’s configured training interpreter and compare it with the runtime used for a successful run.")),
    (r"no assistant learning targets|no learning targets after formatting|masking needs Qwen|encode the required chat markers",
     "The formatter did not produce trainable assistant tokens", ("Inspect an affected row and its last assistant message in Dataset audit.",
      "Compare the tokenizer’s user/assistant markers and chat template with the recipe’s assistant-only mask.")),
    (r"example \d+ needs [\d,]+ tokens|sequence length is [\d,]+",
     "A formatted conversation exceeds the sequence window", ("Locate the row named in the error and inspect its token audit.",
      "Compare its formatted length with the recipe’s sequence length and available VRAM.")),
    (r"raw document training|disable sequence packing for raw documents|documents and conversations in separate datasets",
     "Dataset format and recipe are incompatible", ("Inspect the JSONL format in Dataset Doctor or Dataset audit.",
      "For document rows, check conversation-only masking, custom chat templates and packing. Keep documents and conversations in separate training files.")),
    (r"held-out evaluation needs at least two|training split is empty",
     "The train/validation split has too few independent groups", ("Compare the dataset audit’s group and duplicate counts with the requested evaluation split.",
      "Inspect repeated document sources or prompt contexts and confirm enough distinct groups remain.")),
    (r"resume refused|checkpoint is missing|checkpoint has no RNG|full-state checkpoint|resume uses the original",
     "Checkpoint and resume inputs do not match", ("Inspect the checkpoint path, its saved recipe and the identity named in the error.",
      "Compare dataset, model, tokenizer and selected GPU identities with the original run. Inspect missing optimizer or RNG state if reported.")),
    (r"queued dataset changed|dataset changed while|model files changed|assets changed during",
     "An input changed after selection", ("Compare the current file fingerprint with the recorded dataset or model identity.",
      "Inspect the input version the queued job or checkpoint originally referenced.")),
    (r"non-finite|\b(?:loss|gradient norm|grad_norm)\b.{0,12}\b(?:nan|inf)\b",
     "A loss or gradient became non-finite", ("Locate the first affected step and inspect its loss, gradient norm and example.",
      "Compare precision, learning rate and gradient clipping with a known-good run.")),
    (r"jsondecodeerror|row \d+:|expected text, messages|dataset contains no examples",
     "An example could not be loaded", ("Open the selected JSONL file in Dataset Doctor and inspect the named line.",
      "Check for incomplete JSON, missing training targets and mixed dataset formats.")),
    (r"adapter tensor names/shapes|warm-start adapter rank|target modules.*not found",
     "The adapter and base model are incompatible", ("Compare base architecture, adapter tensor shapes, rank and target modules.",
      "Verify that the selected checkpoint was created for this model and layer range.")),
)
_RULES = [(re.compile(pattern, re.I), title, checks) for pattern, title, checks in _RULES]
_FAILURE = re.compile(r"traceback|\b(?:error|failed|exception|failure|killed)\b|\b\w+(?:Error|Exception)\b", re.I)


def load_training_log(path):
    data = read_local_file(path, MAX_LOG_BYTES)
    return data.decode("utf-8-sig", errors="replace")


def _signal(line):
    # Avoid diagnosing a word in a training recipe, dataset preview or file path
    # as if it were the worker's exception.
    if line.startswith("{"):
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            record = None
        if isinstance(record, dict):
            for key in ("error", "exception", "message"):
                value = record.get(key)
                if isinstance(value, str) and value.strip():
                    return value
            if record.get("status") == "failed":
                return "Run marked failed; no exception message in this record."
            return ""
    return line


def explain_failure(log):
    if len(log.encode("utf-8")) > MAX_LOG_BYTES:
        raise ValueError("Use a log or excerpt up to 4 MiB")
    if not log.strip():
        raise ValueError("Paste training output or open a log first")
    if log.lstrip().startswith("{"):
        try:
            record = json.loads(log)
        except (ValueError, RecursionError):
            record = None
        if isinstance(record, dict):
            # Pretty-printed DREN run manifests also contain recipe fields and
            # arbitrary user text. Only the structured error/message is evidence.
            message = _signal(json.dumps(record))
            if not message:
                return []
            key = next((k for k in ("error", "exception", "message") if record.get(k) == message), "status")
            line = next((i for i, item in enumerate(log.splitlines(), 1)
                         if re.match(r'^\s*"' + key + r'"\s*:', item)), 1)
            log = "\n" * (line - 1) + message
    found = {}
    unknown = None
    for number, raw in enumerate(log.splitlines(), 1):
        line = _signal(raw.strip())
        if not line:
            continue
        evidence = line[:450]
        for pattern, cause, checks in _RULES:
            if pattern.search(line):
                found[cause] = Diagnosis(cause, checks, evidence, number)
        if _FAILURE.search(line):
            unknown = (evidence, number)
    if found:
        return sorted(found.values(), key=lambda issue: issue.line, reverse=True)
    if unknown:
        return [Diagnosis("The recorded error has no recognized cause", (
            "Inspect the full traceback around this line, including any earlier chained exception.",
            "Check the failed run’s run.json error field and compare the last successful training event."), *unknown)]
    return []
