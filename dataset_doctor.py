# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Inspect and repair local DREN training examples with reviewed line-level edits."""
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from uuid import uuid4

from model_settings import normalize_example, read_examples
from training_data import digest, example_group


MAX_BYTES = 128 * 1024**2
MAX_LINE = 1024**2
_ROLES = {"human": "user", "gpt": "assistant", "assistant": "assistant", "user": "user", "system": "system"}
_END = re.compile(rb"\r\n|[\r\n]")


def _lines(data):
    start = 0
    for match in _END.finditer(data):
        yield start, match.end()
        start = match.end()
    if start < len(data):
        yield start, len(data)


def _object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Repeated JSON field {key[:60]!r}")
        value[key] = item
    return value


def _bad_number(value):
    raise ValueError(f"{value} is not a finite JSON number")


def _parse(text):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_bad_number)


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def compact_replacement(text):
    if "\n" in text or "\r" in text:
        # Keep number spelling and quoted content verbatim when removing layout whitespace.
        return re.sub(r'("(?:[^"\\]|\\.)*")|[ \t\r\n]+', lambda match: match[1] or "", text)
    return text


def validate_replacement(text):
    if len(text) + 1 > MAX_LINE or "\n" in text or "\r" in text:
        raise ValueError("Each example must fit on one JSONL line of at most 1 MiB")
    value = _parse(text)
    result = normalize_example(value)
    # JSON can encode lone UTF-16 surrogates. The tokenizer and loader use UTF-8.
    _dump(value).encode("utf-8")
    return result


@dataclass(frozen=True)
class Finding:
    line: int
    start: int
    end: int
    reason: str
    action: str
    replacement: str = ""
    invalid: bool = False


@dataclass(frozen=True)
class Decision:
    text: str | None
    origin: str
    model: str = ""


@dataclass
class DatasetReview:
    path: Path
    content: bytes
    sha256: str
    examples: int
    kinds: dict
    findings: dict

    def original(self, number):
        issue = self.findings[number]
        return self.content[issue.start:issue.end].decode("utf-8", errors="replace").rstrip("\r\n")


def _suggest(text):
    """Only transform recognized syntax or role labels; preserve example contents."""
    reasons = []
    if text.startswith("\ufeff"):
        text = text.removeprefix("\ufeff")
        reasons.append("remove the UTF-8 byte-order mark")
    try:
        value = _parse(text)
    except json.JSONDecodeError as error:
        at = error.pos
        prefix = text[:at].rstrip()
        if text[at:at+1] in ("}", "]") and prefix.endswith(","):
            text = prefix[:-1] + text[at:]
        elif text[at:at+1] == "," and text[at+1:].lstrip()[:1] in ("}", "]"):
            text = text[:at] + text[at+1:]
        else:
            raise
        value = _parse(text)
        reasons.append("remove the trailing JSON comma")
    if isinstance(value, str):
        text = value
        value = _parse(text)
        reasons.append("decode the double-encoded object")
    roles_changed = False
    if isinstance(value, dict) and isinstance(value.get("messages"), list):
        for message in value["messages"]:
            if isinstance(message, dict) and isinstance(message.get("role"), str):
                role = message["role"]
                normalized = _ROLES.get(role.strip().lower())
                if normalized and normalized != role:
                    message["role"] = normalized
                    roles_changed = True
                    if "normalize message roles" not in reasons:
                        reasons.append("normalize message roles")
    if not reasons:
        return None
    proposed = text
    if roles_changed:
        original_precise = json.loads(text, parse_float=Decimal)
        if json.loads(_dump(_parse(text)), parse_float=Decimal) != original_precise:
            return None  # Re-encoding these values would round user metadata.
        proposed = _dump(value)
    validate_replacement(proposed)
    return ", ".join(reasons), proposed


@contextmanager
def _local_input(path, limit):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(Path(path).expanduser(), flags), "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError(f"Choose a regular file up to {limit // 1024**2} MiB")
        yield handle


def read_local_file(path, limit):
    with _local_input(path, limit) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"File exceeds {limit // 1024**2} MiB")
    return data


def _verify_source(review):
    remaining = len(review.content)
    current = hashlib.sha256()
    with _local_input(review.path, MAX_BYTES) as handle:
        while remaining:
            block = handle.read(min(remaining, 1024**2))
            if not block:
                break
            remaining -= len(block)
            current.update(block)
        if remaining or handle.read(1) or current.hexdigest() != review.sha256:
            raise ValueError("The source has changed. Reopen it to review the current examples.")


def inspect_dataset(path):
    path = Path(path).expanduser().resolve()
    content = read_local_file(path, MAX_BYTES)
    findings, kinds, seen, answers = {}, {}, {}, {}
    examples = 0
    for number, (start, end) in enumerate(_lines(content), 1):
        raw = content[start:end]
        if not raw.strip():
            continue
        examples += 1
        if examples > 100000:
            raise ValueError("DREN supports up to 100,000 examples per dataset")
        try:
            text = raw.decode("utf-8").rstrip("\r\n")
            row = validate_replacement(text)
            value = _parse(text)
        except (ValueError, RecursionError) as error:
            proposal = None
            if len(raw) <= 4 * MAX_LINE:
                try:
                    proposal = _suggest(raw.decode("utf-8").rstrip("\r\n"))
                except (ValueError, RecursionError):
                    pass
            if proposal:
                reason, replacement = proposal
                findings[number] = Finding(number, start, end, reason, "Repair", replacement, True)
            else:
                findings[number] = Finding(number, start, end, str(error)[:320], "Review", invalid=True)
            continue
        kind = "Documents" if "text" in row else "Conversations"
        kinds[kind] = kinds.get(kind, 0) + 1
        # Include all user metadata, especially document source IDs and weights.
        # Python floats can collapse distinct high precision metadata values.
        identity = digest([value, json.loads(text, parse_float=str)])
        if identity in seen:
            findings[number] = Finding(number, start, end, f"Duplicate of line {seen[identity]}", "Omit duplicate")
        elif kind == "Conversations":
            group = example_group(row)
            answer = digest(row["messages"][-1]["content"])
            if group in answers and answers[group][0] != answer:
                findings[number] = Finding(number, start, end,
                    f"Same prompt as line {answers[group][1]} with a different answer", "Review")
            else:
                answers[group] = (answer, number)
        seen.setdefault(identity, number)
    if not examples:
        raise ValueError("The dataset contains no examples")
    return DatasetReview(path, content, hashlib.sha256(content).hexdigest(), examples, kinds, findings)


def export_corrected(review, decisions, folder, kind="All"):
    """Validate the full proposed output before publishing a unique two-file bundle."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError("Choose an existing destination folder")
    if kind not in ("All", "Documents", "Conversations"):
        raise ValueError("Choose a supported dataset type")
    if set(decisions) - review.findings.keys():
        raise ValueError("An edit refers to an unknown finding")
    _verify_source(review)
    with TemporaryDirectory(prefix=".dren-doctor-", dir=folder) as tmp:
        bundle = Path(tmp) / "result"
        bundle.mkdir(mode=0o700)
        output = bundle / "corrected.jsonl"
        audit = []
        output_line = 0
        output_hash = hashlib.sha256()
        output_size = 0
        output_kind = None
        with output.open("wb") as stream:
            for number, (start, end) in enumerate(_lines(review.content), 1):
                raw = review.content[start:end]
                decision = decisions.get(number)
                if not raw.strip():
                    continue
                via = decision.origin if decision else ""
                if decision and decision.text is None:
                    data = None
                else:
                    try:
                        text = decision.text if decision else raw.decode("utf-8").rstrip("\r\n")
                        normalized = validate_replacement(text)
                    except (ValueError, RecursionError) as error:
                        raise ValueError(f"Line {number} still needs a repair or an explicit omission: {str(error)[:200]}") from error
                    current_kind = "Documents" if "text" in normalized else "Conversations"
                    if kind != "All" and kind != current_kind:
                        via, data = "dataset type filter", None
                    else:
                        if output_kind and output_kind != current_kind:
                            raise ValueError("Choose Documents or Conversations to export a single training format")
                        output_kind = current_kind
                        data = (text + "\n").encode("utf-8")
                if data is not None:
                    output_size += len(data)
                    if output_size > MAX_BYTES:
                        raise ValueError("The corrected dataset exceeds DREN’s 128 MiB limit")
                    stream.write(data)
                    output_hash.update(data)
                    output_line += 1
                if decision or data is None:
                    audit.append({"source_line": number, "output_line": output_line if data is not None else None,
                                  "action": "replace" if data is not None else "omit", "origin": via,
                                  "reason": review.findings[number].reason if number in review.findings else "Dataset type filter",
                                  **({"model": decision.model} if decision and decision.model else {})})
        # Use the actual consumer to enforce the training loader's full-file contract.
        if not output_line:
            raise ValueError("The selected changes leave no examples to train on")
        for _ in read_examples(output):
            pass
        manifest = {"format": "dren-dataset-repair", "version": 1, "source_file": review.path.name,
                    "source_sha256": review.sha256, "source_examples": review.examples,
                    "output_file": output.name, "output_sha256": output_hash.hexdigest(),
                    "output_examples": output_line, "dataset_kind": output_kind, "changes": audit,
                    "ordering": "Original nonblank examples in source order; omitted rows listed in changes."}
        (bundle / "provenance.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        _verify_source(review)
        # Reserve a fresh output name atomically. Only our own empty directory can
        # be replaced; use a nested directory on all platforms for atomic publish.
        destination = folder / (review.path.stem[:55] + "-corrected-" + uuid4().hex[:12])
        destination.mkdir(mode=0o700)
        try:
            bundle.rename(destination / "dataset")
        except OSError:
            destination.rmdir()
            raise
    return destination / "dataset" / output.name


def model_proposal(original, answer):
    """Accept only structural repairs supported by text already in the selected row."""
    request = _parse(answer)
    if not isinstance(request, dict):
        raise ValueError("The model returned an invalid proposal")
    reason = request.get("reason")
    reason = reason[:360] if isinstance(reason, str) else ""
    if request.get("replacement") is None:
        raise ValueError(reason or "The model could not propose a repair")
    proposed = _dump(request["replacement"])
    precise = json.loads(answer, parse_float=Decimal)["replacement"]
    if json.loads(proposed, parse_float=Decimal) != precise:
        raise ValueError("The proposal would round a numeric field. Review it manually.")
    normalized = validate_replacement(proposed)
    try:
        before = _parse(original)
    except (ValueError, RecursionError):
        before = None
    if isinstance(before, dict):
        aliases = {"body", "document", "content", "question", "answer", "text", "messages", "conversations",
                   "prompt", "response", "completion", "instruction", "input", "output"}
        for key, value in json.loads(original, parse_float=Decimal).items():
            if key.lower() not in aliases and (key not in precise or precise[key] != value):
                raise ValueError(f"The proposal changed or removed the original {key} field. Review it manually.")
        try:
            previous = normalize_example(before)
        except ValueError:
            previous = None
        if previous is not None and previous != normalized:
            raise ValueError("The proposal changed the original training content or roles. Review it manually.")
        if previous is None:
            turns = normalized.get("messages", [])
            contents = {(turn["role"], turn["content"]) for turn in turns}
            for field, role in (("question", "user"), ("prompt", "user"), ("answer", "assistant"),
                                ("completion", "assistant"), ("response", "assistant"), ("output", "assistant")):
                value = before.get(field)
                if isinstance(value, str) and value.strip() and (role, value) not in contents:
                    raise ValueError(f"The proposal changed the role or contents of {field}. Review it manually.")
            if "text" in normalized:
                for field in ("body", "document", "content", "text"):
                    value = before.get(field)
                    if isinstance(value, str) and value.strip() and normalized["text"] != value:
                        raise ValueError("The proposal changed the original document text. Review it manually.")
        if isinstance(before.get("messages"), list):
            # Do not silently remove turns, tool payloads or per-turn metadata.
            target = request["replacement"].get("messages")
            if not isinstance(target, list) or len(target) != len(before["messages"]):
                raise ValueError("The proposal changed the number of conversation turns. Review it manually.")
            for old, new in zip(before["messages"], target):
                if isinstance(old, dict) and isinstance(old.get("role"), str):
                    expected_role = _ROLES.get(old["role"].strip().lower())
                    if expected_role and new["role"] != expected_role:
                        raise ValueError("The proposal changed the role of a conversation turn. Review it manually.")
                if isinstance(old, dict) and any(key not in new or new[key] != value for key, value in old.items()
                                                  if key != "role"):
                    raise ValueError("The proposal changed message content or metadata. Review it manually.")
    # Tokenize JSON strings (even in a malformed object), retaining their values.
    literals = set()
    for match in re.finditer(r'"(?:[^"\\]|\\.)*"', original):
        # Field names aren't evidence for any generated training content.
        if original[match.end():].lstrip().startswith(":"):
            continue
        try:
            literals.add(json.loads(match[0]))
        except ValueError:
            continue
    if "messages" in normalized:
        texts = [message["content"] for message in normalized["messages"]]
    else:
        texts = [normalized["text"]]
        if "source_id" in normalized:
            texts.append(normalized["source_id"])
    if any(text not in literals for text in texts):
        raise ValueError("The proposal contains training text absent from the original row. Review it manually.")
    return proposed, reason
