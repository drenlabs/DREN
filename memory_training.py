# SPDX-License-Identifier: GPL-3.0-only
"""Build a local training dataset from an explicit corpus and selected memory revisions."""
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile

from model_settings import TRAIN_DEFAULTS, dataset_kind, read_examples
from runtime_paths import state_dir
from training_data import file_hash, grouped_split

_KEY = re.compile(r"[a-z0-9][a-z0-9._-]{0,95}")
_SECRET = re.compile(
    r"-----BEGIN [^-\r\n]*PRIVATE KEY-----|\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{18,}|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{24,}|xox[baprs]-[\w-]{12,})"
    r"|\bbearer\s+[a-z0-9_.~-]{12,}"
    r"|\b(?:password|passwd|passphrase|api[_ -]?key|access[_ -]?token|client[_ -]?secret|"
    r"refresh[_ -]?token)\s*['\"]?\s*[:=]\s*['\"]?[^\s'\";,}{]{3,}"
    r"|://[^/\s@]+:[^/\s@]+@",
    re.IGNORECASE,
)


def _checked_text(value, label):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"Invalid {label}")
    if _SECRET.search(value):
        raise ValueError(f"The selected {label} appears to contain a credential. Remove it before training.")
    return value


def _memory_rows(records, kind):
    selected = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Memory selections must contain complete records")
        key = _checked_text(record.get("key"), "record key")
        if not _KEY.fullmatch(key):
            raise ValueError("Invalid selected record key")
        if key in selected:
            raise ValueError("Each selected memory key must appear only once")
        revision = _checked_text(record.get("revision"), "record revision")
        if len(revision) > 256 or not re.fullmatch(r"[A-Za-z0-9_.-]+", revision):
            raise ValueError("Invalid selected record revision")
        title = _checked_text(record.get("title") or key, "record title")
        if re.search(r"(?:^|[. _-])(?:password|passphrase|apikey|api[ _-]key|private[ _-]key|access[ _-]token|client[ _-]secret)$", key, re.I):
            raise ValueError("The selected record appears to store a credential")
        content = _checked_text(record.get("content"), "record content")
        if kind == "documents":
            row = {"text": content, "source_id": f"memory:{key}"}
        else:
            row = {"messages": [
                {"role": "user", "content": f"What does my saved note about {title} say?"},
                {"role": "assistant", "content": content},
            ]}
        selected[key] = (row, revision)
    return selected


def _private_file(path, contents):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(contents)


def build_memory_dataset(corpus_path, records, *, percent=10.0, seed=0, output_dir=None):
    """Return a private JSONL dataset and manifest. The percentage caps written examples.

    All normalized corpus examples are retained. A seeded sample of distinct selected
    records contributes at most one example per key. Returned revisions describe only
    included examples. A successful call leaves files for the caller's training workflow.
    """
    try:
        limit = Decimal(str(percent))
    except (InvalidOperation, ValueError):
        raise ValueError("Memory percentage must be a finite number in [0, 100]") from None
    if not limit.is_finite() or not 0 <= limit <= 100 or type(seed) is not int:
        raise ValueError("Choose a finite percentage in [0, 100] and an integer seed")
    path = Path(corpus_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError("Select an ordinary JSONL training dataset")
    # Reuse the native size and format checks before fingerprinting.
    ordinary = list(read_examples(path))
    source_hash = file_hash(path)
    # Bind the receipt to the bytes consumed even if the source changes during loading.
    if ordinary != list(read_examples(path)) or file_hash(path) != source_hash:
        raise ValueError("The selected corpus changed while it was read")
    for row in ordinary:
        for value in ([row["text"], row.get("source_id", "document")] if "text" in row else
                      [message["content"] for message in row["messages"]]):
            _checked_text(value, "corpus example")
    kind = dataset_kind(ordinary)
    selected = _memory_rows(records, kind)
    if limit and not selected:
        raise ValueError("Select at least one memory record")
    cap = len(selected) if limit == 100 else int(len(ordinary) * limit / (100 - limit))
    if limit and not cap:
        raise ValueError("At this percentage, one memory example would exceed the requested share. Add corpus rows or raise the percentage.")
    rng = random.Random(seed)
    keys = sorted(selected)
    rng.shuffle(keys)
    kept = sorted(keys[:cap])
    rows = ordinary + [selected[key][0] for key in kept]
    rng.shuffle(rows)
    # Validate the grouped split required by the default fine-tuning recipe.
    grouped_split(rows, TRAIN_DEFAULTS["eval_fraction"], seed, TRAIN_DEFAULTS["deduplicate"])
    root = state_dir()/"memory-datasets" if output_dir is None else Path(output_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = Path(tempfile.mkdtemp(prefix="dren-memory-", dir=root)).resolve()
    dataset_path = directory/"training.jsonl"
    manifest_path = directory/"manifest.json"
    try:
        _private_file(dataset_path, (json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n" for row in rows))
        written = list(read_examples(dataset_path))
        if written != rows:
            raise ValueError("The mixed dataset failed DREN's native validation")
        manifest = dict(schema="dren-memory-mix-v1", seed=seed, dataset_kind=kind,
                        corpus_sha256=source_hash, sha256=file_hash(dataset_path),
                        corpus_count=len(ordinary), selected_count=len(selected), memory_count=len(kept),
                        total_count=len(rows), requested_percent=float(limit), actual_percent=100*len(kept)/len(rows),
                        revisions={key:selected[key][1] for key in kept},
                        omitted_keys=sorted(set(keys)-set(kept)))
        _private_file(manifest_path, [json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+"\n"])
    except BaseException:
        shutil.rmtree(directory)
        raise
    return dict(manifest, path=str(dataset_path), manifest_path=str(manifest_path))
