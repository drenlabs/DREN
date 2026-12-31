# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Portable chat sessions, experiment cases, recipes and non-destructive dataset building."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import time
import uuid
import sys
import tempfile

from model_data import generation_rate
from model_settings import normalize_profile, normalize_training, read_examples, dataset_kind, example_characters, TRAIN_DEFAULTS
from training_data import digest, file_hash, grouped_split

DEPTH_NAMES = ("Quick", "Technical", "Deep", "Super deep")
MAX_SESSION_FILE_BYTES = 2 * 1024**3
RECIPE_PRESETS = {
    "Balanced QLoRA": {},
    "Short iteration": {"rank": 8, "alpha": 8, "max_steps": 20, "sequence_length": 512, "eval_steps": 5, "save_steps": 5},
    "Attention-only": {"rank": 16, "alpha": 16, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "Longer sequences": {"sequence_length": 2048, "batch_size": 1, "gradient_accumulation": 8, "gradient_checkpointing": True},
}


def write_utf8_atomic(path, text):
    """Replace a text file only after its complete UTF-8 payload is durable."""
    payload = text.encode("utf-8")
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def encode_session(document, max_bytes=MAX_SESSION_FILE_BYTES):
    """Keep readable JSON when it fits, then try compact JSON within the same budget."""
    for options in ({"indent": 2}, {"separators": (",", ":")}):
        with io.StringIO() as output:
            size = 1  # trailing newline
            for part in json.JSONEncoder(ensure_ascii=False, **options).iterencode(document):
                size += len(part.encode("utf-8"))
                if size > max_bytes:
                    break
                output.write(part)
            else:
                output.write("\n")
                return output.getvalue()
    raise ValueError(f"Session exceeds the {max_bytes:,}-byte save/load limit")


def save_session_file(path, document):
    """Stream embedded documents to a sibling temporary file before publishing it."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix="." + path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            size = 1
            for part in json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).iterencode(document):
                chunk = part.encode("utf-8")
                size += len(chunk)
                if size > MAX_SESSION_FILE_BYTES:
                    raise ValueError("Session exceeds the 2 GiB save/load limit")
                stream.write(chunk)
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_session_file(path):
    with Path(path).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > MAX_SESSION_FILE_BYTES:
            raise ValueError("Session files are limited to 2 GiB")
        raw = stream.read(size + 1)
        if len(raw) != size:
            raise ValueError("Session file changed while opening. Try again.")
    return json.loads(raw.decode("utf-8"))


def normalize_delegations(rows):
    """Only inert labels survive a completed turn. A restored session never resumes workers."""
    if not isinstance(rows, list) or len(rows) > 8:
        raise ValueError("Invalid subagent activity list")
    saved = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid subagent activity")
        depth, status, seconds = row.get("depth"), row.get("status"), row.get("seconds")
        if (type(depth) is not int or depth not in (1, 2) or (depth == 2 and not saved)
                or status not in ("completed", "cancelled", "failed")
                or type(seconds) not in (int, float) or not 0 <= seconds <= sys.maxsize):
            raise ValueError("Invalid subagent status, level or duration")
        item = {"depth": depth, "status": status, "seconds": seconds}
        for key, limit in (("model", 120), ("task", 240)):
            value = row.get(key)
            if (not isinstance(value, str) or not value.strip() or len(value) > limit
                    or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]", value)):
                raise ValueError("Invalid subagent label")
            item[key] = value
        saved.append(item)
    return saved


def normalize_session(document, *, local_history=False):
    # Dataset/training workers also import this module and do not require Qt.
    from chat_images import normalize_attachments
    from chat_documents import normalize_documents, normalize_sources
    from ai_tools import normalize_tool_runs

    if not isinstance(document, dict):
        raise ValueError("Expected a session object")
    if document.get("application") == "DREN Model Insights" and isinstance(document.get("chat"), dict):
        chat = document["chat"]
        model = document.get("model", {})
        document = {"format": "dren-chat-session", "version": 1, "model_path": chat.get("model_path", model.get("path", "") if isinstance(model, dict) else ""),
                    "messages": chat.get("messages", []), "profile": chat.get("profile", {}), "depth": chat.get("depth", 1),
                    "turns": chat.get("turns"), "draft": chat.get("draft", ""),
                    "draft_attachments": chat.get("draft_attachments", []),
                    "draft_sources": chat.get("draft_sources", []),
                    "documents": chat.get("documents", [])}
    if document.get("format") != "dren-chat-session" or document.get("version") != 1:
        raise ValueError("Choose a DREN chat session or a DREN chat export")
    documents = normalize_documents(document.get("documents", []))
    messages = document.get("messages", [])
    if not isinstance(messages, list) or len(messages) % 2:
        raise ValueError("Sessions require complete user/assistant pairs")
    clean = []
    for index, message in enumerate(messages):
        role = "user" if index % 2 == 0 else "assistant"
        if not isinstance(message, dict) or message.get("role") != role or not isinstance(message.get("content"), str) or len(message["content"]) > (64000 if role == "user" else 262144):
            raise ValueError("Invalid session conversation")
        if "images" in message:
            raise ValueError("Session images must be portable attachments, not raw image fields")
        attachments = normalize_attachments(message.get("attachments", []))
        if attachments and role != "user":
            raise ValueError("Only user messages may contain image attachments")
        if "sources" in message and role != "user":
            raise ValueError("Only user messages may contain document sources")
        sources = normalize_sources(message.get("sources", []))
        saved = {"role": role, "content": message["content"]}
        if attachments:
            saved["attachments"] = attachments
        if sources:
            saved["sources"] = sources
        clean.append(saved)
    depth = document.get("depth", 1)
    if isinstance(depth, str) and depth in DEPTH_NAMES:
        depth = DEPTH_NAMES.index(depth)
    if type(depth) is not int or depth not in range(4):
        raise ValueError("Invalid saved insight depth")
    draft = document.get("draft", "")
    model_path = document.get("model_path", "")
    if not isinstance(draft, str) or not isinstance(model_path, str) or len(model_path) > 4096:
        raise ValueError("Invalid draft or model path")
    # Autosave can contain an unsent draft or a generated response larger
    # than a portable file allows. Keep all type and field validation.
    if not local_history and len(draft) > 64000:
        raise ValueError("Portable sessions support drafts up to 64,000 characters")
    draft_attachments = normalize_attachments(document.get("draft_attachments", []))
    draft_sources = normalize_sources(document.get("draft_sources", []))
    turns = document.get("turns")
    if turns is None:
        turns = [{"user": clean[i]["content"], "assistant": clean[i+1]["content"], "label": "Qwen",
                  **({"attachments": copy.deepcopy(clean[i]["attachments"])} if clean[i].get("attachments") else {}),
                  **({"sources": copy.deepcopy(clean[i]["sources"])} if clean[i].get("sources") else {})}
                 for i in range(0, len(clean), 2)]
    if not isinstance(turns, list):
        raise ValueError("Invalid session transcript")
    clean_turns = []
    for turn in turns:
        if not isinstance(turn, dict) or any(
                not isinstance(turn.get(key), str) or (not local_history and len(turn[key]) > limit)
                for key, limit in (("user", 64000), ("assistant", 262144), ("label", 100))):
            raise ValueError("Invalid transcript entry")
        if not isinstance(turn.get("thinking", ""), str) or len(turn.get("thinking", "")) > 262144:
            raise ValueError("Invalid model-emitted thinking text")
        if "history" in turn and type(turn["history"]) is not bool:
            raise ValueError("Invalid transcript history marker")
        if "error" in turn and (not isinstance(turn["error"], str) or len(turn["error"]) > 64000):
            raise ValueError("Invalid saved request error")
        if "images" in turn:
            raise ValueError("Transcript images must be portable attachments, not raw image fields")
        if "tokens_per_second" in turn and generation_rate(turn) is None:
            raise ValueError("Invalid saved token speed")
        saved = copy.deepcopy(turn)
        # In-memory disclosures are not portable transcript fields. This also
        # prevents an imported file from fabricating privileged activity rows.
        for field in ("reasoning_summary", "account_activity", "research_activity", "_site_excerpt", "worked_seconds",
                      "_command_views", "_turn_profile"):
            saved.pop(field, None)
        saved.pop("_memory_refs", None)  # Keep fetched references inside the live session.
        saved.pop("_browser_page", None)  # The shared tab excerpt belongs only to the live chat.
        saved.pop("selected_excerpt", None)
        saved.pop("_quote_identity", None)
        if "delegations" in turn:
            saved["delegations"] = normalize_delegations(turn["delegations"])
        attachments = normalize_attachments(turn.get("attachments", []))
        if attachments:
            saved["attachments"] = attachments
        else:
            saved.pop("attachments", None)
        sources = normalize_sources(turn.get("sources", []))
        if sources:
            saved["sources"] = sources
        else:
            saved.pop("sources", None)
        tool_runs = normalize_tool_runs(turn.get("tool_runs", []))
        if tool_runs:
            saved["tool_runs"] = tool_runs
        else:
            saved.pop("tool_runs", None)
        clean_turns.append(saved)
    return {"format": "dren-chat-session", "version": 1, "model_path": model_path,
            "messages": clean, "turns": clean_turns, "profile": normalize_profile(document.get("profile", {})),
            "auto_recall": document.get("auto_recall", True) is True,
            "depth": depth, "draft": draft, "draft_attachments": draft_attachments, "draft_sources": draft_sources,
            "documents": documents}


def session_markdown(session):
    from chat_images import normalize_attachments
    from chat_documents import normalize_documents, normalize_sources
    from ai_tools import normalize_tool_runs

    def escaped_label(value):
        return re.sub(r"([\\`*_{}\[\]<>()#+.!|>-])", r"\\\1", value)

    def add_images(attachments):
        for attachment in normalize_attachments(attachments):
            label = attachment["name"].replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
            parts.extend([f'![{label}](data:{attachment["mime"]};base64,{attachment["data"]})', ""])

    def add_sources(items):
        sources = normalize_sources(items)
        if sources:
            parts.extend(["### Sources", ""])
            for source in sources:
                parts.extend([f"**[{source['id']}] {escaped_label(source['name'])} · {escaped_label(source['location'])}**", ""])
                parts.extend("> " + line for line in source["text"].splitlines())
                parts.append("")

    parts = ["# DREN chat session", ""]
    for turn in session["turns"]:
        parts.extend(["## You", "", turn["user"], ""])
        add_images(turn.get("attachments", []))
        parts.extend(["## "+turn["label"], "", turn["assistant"], ""])
        if (rate := generation_rate(turn)) is not None:
            parts.extend([f"{rate:,.1f} tokens/s", ""])
        if turn.get("error"):
            parts.extend(["### Request error", "", escaped_label(str(turn["error"])), ""])
        add_sources(turn.get("sources", []))
        tool_runs = normalize_tool_runs(turn.get("tool_runs", []))
        if tool_runs:
            parts.extend(["### Tool runs", ""])
            for run in tool_runs:
                status = "failed" if run.get("error") else "complete"
                parts.extend([f"**{escaped_label(run['name'])} · {status} · {run['seconds']:.2f}s**", ""])
                # JSON can itself contain Markdown fences; use a longer fence so
                # exported tool text cannot terminate its own quoted data block.
                content = json.dumps({key: run[key] for key in ("arguments", "result", "error") if key in run},
                                     indent=2, ensure_ascii=False, allow_nan=False)
                fence = "`" * max(3, max((len(match.group()) + 1 for match in re.finditer(r"`+", content)), default=3))
                parts.extend([fence + "json", content, fence, ""])
        if turn.get("thinking"):
            parts.extend(["### Model-emitted thinking", "", turn["thinking"], ""])
    if session.get("draft") or session.get("draft_attachments") or session.get("draft_sources"):
        parts.extend(["## Unsent draft", "", session.get("draft", ""), ""])
        add_images(session.get("draft_attachments", []))
        add_sources(session.get("draft_sources", []))
    documents = normalize_documents(session.get("documents", []))
    if documents:
        parts.extend(["## Selected documents", ""])
        for document in documents:
            count = len(document["sections"])
            parts.append(f"- {escaped_label(document['name'])} ({escaped_label(document['format'])}; {count} section{'s' if count != 1 else ''})")
        parts.append("")
    return "\n".join(parts)


def load_cases(path):
    path = Path(path)
    if path.stat().st_size > 2*1024**2:
        raise ValueError("Comparison suites are limited to 2 MiB")
    cases = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"].strip() or len(row["prompt"]) > 64000:
            raise ValueError(f"Suite row {number} needs a nonempty prompt")
        identity = str(row.get("id", f"case-{number}"))
        if identity in seen or len(identity) > 100:
            raise ValueError("Suite IDs must be unique and at most 100 characters")
        expected = row.get("expected")
        if expected is not None and (not isinstance(expected, str) or len(expected) > 64000):
            raise ValueError("Expected output must be text")
        seen.add(identity)
        cases.append({"id": identity, "prompt": row["prompt"], "expected": expected})
        if len(cases) > 50:
            raise ValueError("Use at most 50 comparison prompts")
    if not cases:
        raise ValueError("The suite is empty")
    return cases


def literal_checks(text, expected):
    if expected is None:
        return None
    return {"exact_trimmed": text.strip() == expected.strip(), "contains": expected in text}


def dataset_signature(path):
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def build_dataset(request):
    sources = request.get("sources")
    if not isinstance(sources, list) or not 1 <= len(sources) <= 8:
        raise ValueError("Choose one to eight JSONL input files")
    seed = int(request.get("seed", 42))
    rng = random.Random(seed)
    replacement = bool(request.get("replacement", False))
    minimum, maximum = int(request.get("min_characters", 0)), int(request.get("max_characters", 64000))
    cap = int(request.get("max_rows", 0))
    fraction = float(request.get("eval_fraction", .1))
    if not 0 <= minimum <= maximum <= 1000000 or not 0 <= cap <= 100000 or not 0 <= fraction <= .4:
        raise ValueError("Invalid dataset build limits")
    rows, provenance = [], []
    kind = None
    for source in sources:
        path = Path(source["path"]).expanduser().resolve()
        before = file_hash(path)
        original = list(read_examples(path))
        source_kind = dataset_kind(original)
        if kind is not None and kind != source_kind:
            raise ValueError("Documents and conversations must be built as separate datasets")
        kind = source_kind
        if file_hash(path) != before:
            raise ValueError(f"Input changed while reading: {path.name}")
        filtered = []
        for row in original:
            row = copy.deepcopy(row)
            if request.get("normalize_newlines", True):
                if kind == "documents":
                    row["text"] = row["text"].replace("\r\n", "\n").replace("\r", "\n")
                else:
                    for message in row["messages"]:
                        message["content"] = message["content"].replace("\r\n", "\n").replace("\r", "\n")
            length = example_characters(row)
            if minimum <= length <= maximum:
                filtered.append(row)
        wanted = int(source.get("rows", 0))
        if not 0 <= wanted <= 100000:
            raise ValueError("Each source sample size must be 0–100,000")
        if wanted:
            if not filtered:
                raise ValueError(f"No rows remain in {path.name}")
            if not replacement and wanted > len(filtered):
                raise ValueError(f"{path.name} has only {len(filtered)} eligible rows; reduce the sample or enable replacement")
            selected = rng.choices(filtered, k=wanted) if replacement else rng.sample(filtered, wanted)
        else:
            selected = filtered
        rows.extend(selected)
        provenance.append({"path": str(path), "sha256": before, "input_rows": len(original),
                           "eligible_rows": len(filtered), "selected_rows": len(selected)})
        if len(rows) > 100000:
            raise ValueError("Combined datasets are limited to 100,000 rows; set source sample sizes")
    if not rows:
        raise ValueError("No examples remain after filtering")
    before_dedup = len(rows)
    if request.get("deduplicate", True):
        seen, unique = set(), []
        for row in rows:
            # Keep equal text from different sources: it connects those sources
            # into one split group when this combined file is trained later.
            key = digest(row if kind == "documents" else row["messages"])
            if key not in seen:
                unique.append(row)
                seen.add(key)
        rows = unique
    duplicates_removed = before_dedup-len(rows)
    if request.get("shuffle", True):
        rng.shuffle(rows)
    if cap:
        rows = rows[:cap]
    training, validation, split = grouped_split(rows, fraction, seed, False)
    name = request.get("name", "")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
        raise ValueError("Use a dataset name containing letters, numbers, dots, underscores or hyphens")
    folder = Path(request["output_folder"]).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"combined": folder/f"{name}.jsonl", "train": folder/f"{name}.train.jsonl",
             "validation": folder/f"{name}.validation.jsonl", "manifest": folder/f"{name}.manifest.json"}
    if any(path.exists() for path in paths.values()):
        raise ValueError("Choose a new dataset name; an output file already exists")
    manifest = {"format": "dren-built-dataset", "version": 1, "created_at": time.time(),
                "dataset_kind": kind,
                "sources": provenance, "rows": len(rows), "train_rows": len(training), "validation_rows": len(validation),
                "duplicates_removed": duplicates_removed,
                "options": {key: value for key, value in request.items() if key != "sources"},
                "split": split, "paths": {key: str(path) for key, path in paths.items()}}
    created, temporary = [], []
    try:
        for key, values in (("combined", rows), ("train", training), ("validation", validation)):
            temp = paths[key].with_name(paths[key].name+".writing-"+uuid.uuid4().hex)
            temporary.append(temp)
            with temp.open("x", encoding="utf-8") as handle:
                written = 0
                for row in values:
                    line = json.dumps(row, ensure_ascii=False)+"\n"
                    written += len(line.encode("utf-8"))
                    if written > 128*1024**2:
                        raise ValueError("An output exceeds the 128 MiB training-loader limit; sample fewer rows")
                    handle.write(line)
            os.link(temp, paths[key])
            created.append(paths[key])
            temp.unlink()
        manifest["combined_sha256"] = file_hash(paths["combined"])
        with paths["manifest"].open("x", encoding="utf-8") as handle:
            created.append(paths["manifest"])
            handle.write(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")
    except Exception:
        for path in created+temporary:
            path.unlink(missing_ok=True)
        raise
    return manifest


def make_queue_entry(model_path, plan, label="", layer_count=36):
    plan = normalize_training(plan, layer_count)
    plan["dataset"] = str(Path(plan["dataset"]).expanduser().resolve())
    plan["output_root"] = str(Path(plan["output_root"]).expanduser().resolve())
    return {"id": uuid.uuid4().hex, "label": label or f"Rank {plan['rank']} with learning rate {plan['learning_rate']:g}",
            "model_path": str(Path(model_path).expanduser().resolve()), "plan": plan,
            "dataset_signature": dataset_signature(plan["dataset"]), "status": "pending", "result": None, "error": ""}


def _finite_queue_number(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def normalize_queue(document, layer_count=None):
    if not isinstance(document, dict) or document.get("format") != "dren-training-queue" or document.get("version") != 1:
        raise ValueError("Choose a DREN queue file")
    jobs = document.get("jobs")
    if not isinstance(jobs, list) or len(jobs) > 32:
        raise ValueError("Queues support at most 32 jobs")
    clean, ids = [], set()
    for job in jobs:
        if (not isinstance(job, dict) or not isinstance(job.get("id"), str) or
                not job["id"].strip() or len(job["id"]) > 100 or job["id"] in ids):
            raise ValueError("Invalid or duplicate queue job ID")
        ids.add(job["id"])
        plan = normalize_training(job.get("plan"), layer_count)
        path = job.get("model_path")
        if not isinstance(path, str) or not path or len(path) > 4096:
            raise ValueError("Queue entries need a model path")
        signature = job.get("dataset_signature")
        if (not isinstance(signature, dict) or set(signature) != {"path", "size", "mtime_ns"}
                or not isinstance(signature["path"], str)
                or type(signature["size"]) is not int or type(signature["mtime_ns"]) is not int):
            raise ValueError("Queue entries need a dataset signature")
        status = job.get("status", "pending")
        if status in ("running", "validating"):
            status = "interrupted"
        if status not in ("pending", "complete", "failed", "paused", "cancelled", "blocked", "interrupted"):
            raise ValueError("Invalid queue job status")
        result = job.get("result")
        if result is not None:
            if not isinstance(result, dict):
                raise ValueError("Invalid saved queue result")
            for key in ("adapter_path", "output_path", "checkpoint_path", "latest_checkpoint"):
                if result.get(key) is not None and (not isinstance(result[key], str) or len(result[key]) > 4096):
                    raise ValueError("Invalid result path")
            for key in ("steps", "planned_steps", "training_loss", "final_eval_loss", "baseline_eval_loss"):
                if result.get(key) is not None and not _finite_queue_number(result[key]):
                    raise ValueError("Invalid result measurement")
        timestamps = {}
        for key in ("started_at", "finished_at"):
            if key in job:
                if not _finite_queue_number(job[key]) or job[key] < 0:
                    raise ValueError("Invalid queue job timestamp")
                timestamps[key] = job[key]
        clean.append({"id": job["id"], "label": str(job.get("label", "Job"))[:160], "model_path": path,
                      "plan": plan, "dataset_signature": signature, "status": status,
                      "result": result,
                      "error": str(job.get("error", ""))[:2000], **timestamps})
    return clean
