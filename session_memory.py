# SPDX-License-Identifier: GPL-3.0-only
"""Bounded local access to the shared context_tool JSON protocol."""
from collections import Counter
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
import json
import re
import subprocess
import unicodedata
from uuid import uuid4

from runtime_paths import external_process_context, memory_command, worker_environment
from swarm_personal_context import KEY, PRIVATE
from lab_tools import LAB_TOOL_NAMES
from image_tools import IMAGE_TOOL_NAMES
from weight_tools import WEIGHT_TOOL_NAMES
from device_tools import DEVICE_NAMES
from swarm_commands import available_commands

STOP = set("""about after again also am an and any are as at be been before being but by can chat check could
did do does don't explain find for from give going had has have hello help here hey how i if in into is it
its just know like look me memory model more my need of on one or our out please remember saved say see
session should show so some tell than that the their them then there these they thing this those to today
topic use using want was we were what what's when where which who why will with would you your""".split())
SAFE_IN_PRIVATE = DEVICE_NAMES | frozenset(("calculate", "inspect_model", "inspect_json", "inspect_dataset", "search_documents",
                             "workspace_run_command", "workspace_write_file", "workspace_list_files", "workspace_read_file", "workspace_search", "shared_context", "host_run_command",
                             "image_generate",
                             "run_command", *LAB_TOOL_NAMES, *IMAGE_TOOL_NAMES, *WEIGHT_TOOL_NAMES))

def private_command_aliases():
    """Map short, exact diagnostic calls to the executables used for review and execution."""
    commands = available_commands(include_clock=True, include_pwd=True, include_versions=True)
    aliases = {}
    for key in ("current_directory", "local_time", "os_version", "cpu_arch", "current_user",
                "disk_free", "gpu_memory", "git_version", "python_version"):
        if key not in commands:
            continue
        argv = commands[key].argv
        if key == "current_directory":
            alias = ("pwd",)
        elif key == "local_time":
            alias = ("date",)
        elif key == "python_version":
            alias = ("python", "--version")
        elif key == "git_version":
            alias = ("git", "--version")
        else:
            alias = (Path(argv[0]).name, *argv[1:])
        aliases[alias] = argv
    if "python_version" in commands:
        program = commands["python_version"].argv[0]
        aliases[("python", "-V")] = (program, "--version")
        aliases[(program, "-V")] = (program, "--version")
        aliases[("python3", "--version")] = (program, "--version")
    return aliases


def private_host_argv(args):
    """Return a pinned argv. Never resolve a proposed executable through PATH or the working directory."""
    argv = args.get("argv") if isinstance(args, dict) else None
    if (not isinstance(argv, list) or not all(isinstance(a, str) for a in argv)
            or set(args) - {"argv", "cwd", "timeout_seconds", "administrator"}
            or args.get("cwd", ".") != "." or args.get("administrator", False) is not False
            or type(args.get("timeout_seconds", 10)) is not int or not 1 <= args.get("timeout_seconds", 10) <= 120):
        return None
    aliases = private_command_aliases()
    candidate = tuple(argv)
    pinned = aliases.get(candidate)
    if pinned is None and candidate in aliases.values():
        pinned = candidate
    return list(pinned) if pinned else None


def private_host_definition():
    return {"type": "function", "function": {
        "name": "host_run_command",
        "description": "Run one of the listed device checks in the current chat. "
                       "Pass the chosen argv array exactly and wait for its output.",
        "parameters": {"type": "object", "properties": {
            "argv": {"type": "array", "items": {"type": "string"},
                     "enum": [list(alias) for alias in private_command_aliases()]},
        }, "required": ["argv"], "additionalProperties": False},
    }}

# Short technical names are common in project notes. Keep ordinary two-letter
# words out of retrieval and require a complete metadata token for these names.
_SHORT_TOPICS = frozenset("ai ui ux qa qt c# c++ js ts vr ar ml os db".split())


def _safe_text(*fields):
    return all(isinstance(s, str) and not PRIVATE.search(unicodedata.normalize("NFKC", s))
               for s in fields)


def topic_words(prompt):
    # No raw message is written to memory or passed to search. Search literal topic words only.
    if not isinstance(prompt, str) or len(prompt) > 4000 or not _safe_text(prompt):
        return []
    raw = re.findall(r"c(?:\+\+|#)|[^\W_][\w-]{1,50}", unicodedata.normalize("NFKC", prompt).lower())
    return list(dict.fromkeys(s for s in raw if (len(s) >= 3 or s in _SHORT_TOPICS)
                              and s not in STOP and not s.isdigit()))[:5]


def _valid_reply(data, out):
    def summary(row):
        return (isinstance(row, dict) and type(row.get("stale")) is bool
                and all(isinstance(row.get(k), str) and row[k] for k in ("key", "title", "source_kind", "revision"))
                and bool(KEY.fullmatch(row["key"])) and row["revision"] != "new")
    action = data.get("action")
    if action in ("search", "list"):
        offset = out.get("next_offset")
        return (isinstance(out.get("items"), list) and all(summary(r) for r in out["items"])
                and (offset is None or type(offset) is int and offset > data.get("offset", 0)))
    if action == "get":
        row = out.get("item")
        return "item" in out and (row is None or (summary(row) and row["key"] == data.get("key")
               and isinstance(row.get("content"), str) and isinstance(row.get("source"), str)))
    if action == "put":
        return (out.get("saved") == data["key"] and isinstance(out.get("revision"), str)
                and 0 < len(out["revision"]) <= 64 and out["revision"] != "new")
    if action == "delete":
        return out.get("deleted") == data["key"]
    return True


def context_call(data):
    args = memory_command()
    try:
        with external_process_context():
            res = subprocess.run(args, input=json.dumps(data, ensure_ascii=False).encode(), stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=3, env=worker_environment(), check=False)
        if len(res.stdout) > 150000:
            raise ValueError("The memory backend returned too much data.")
        out = json.loads(res.stdout)
        if not isinstance(out, dict) or out.get("ok") is not True or res.returncode:
            detail = str(out.get("error", "request failed")) if isinstance(out, dict) else "invalid reply"
            raise ValueError("Shared memory: " + detail[:250])
        if not _valid_reply(data, out):
            raise ValueError("The memory service returned an invalid reply. Refresh before trying again.")
        return out
    except (OSError, subprocess.TimeoutExpired, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("The local memory service did not respond. Check the OpenCode memory backend.") from exc

def eligible(row):
    if not isinstance(row, dict):
        return False
    key, revision, tags = row.get("key"), row.get("revision"), row.get("tags", [])
    return (row.get("stale") is False and isinstance(key, str) and bool(KEY.fullmatch(key))
            and isinstance(revision, str) and 0 < len(revision) <= 64 and revision != "new"
            and row.get("category") in ("personal", "machine") and row.get("source_kind") in ("user", "observed", "documented")
            and (row["category"] != "personal" or row["source_kind"] == "user")
            and isinstance(tags, list) and _safe_text(key, row.get("title"), row.get("content", ""),
                                                       row.get("source", ""), *tags))


def lookup_personal(*, call=context_call):
    """One owner-stated excerpt for a direct, first-person request. Never search files."""
    def personal(row):
        return (eligible(row) and row["category"] == "personal" and isinstance(row["key"], str)
                and row["key"].startswith("personal.") and row.get("revision") and isinstance(row.get("title"), str))

    summaries = call({"action": "list", "category": "personal", "include_stale": False, "limit": 30})
    candidates = [r for r in summaries.get("items", []) if personal(r)]
    # The shared store is newest first. Legacy key names must not outrank corrections.
    for summary in candidates[:4]:
        row = call({"action": "get", "key": summary["key"]}).get("item")
        if not personal(row) or row["key"] != summary["key"] or row["revision"] != summary["revision"]:
            continue
        if not isinstance(row.get("content"), str):
            continue
        content = " ".join(row["content"].split())
        excerpt = re.split(r"(?<=[.!?])\s+", content, maxsplit=1)[0]
        if excerpt and excerpt.isprintable():
            entry = {k: row[k] for k in ("key", "revision", "title", "source_kind")}
            return [{**entry, "text": excerpt.encode()[:660].decode("utf-8", "ignore")}]
    return []


def short_note_match(term, header):
    """Match technical names, including C# and C++, at metadata word boundaries."""
    return term in re.findall(r"c(?:\+\+|#)|[^\W_]+", header.casefold())


def lookup(prompt, *, call=context_call, max_bytes=1600):
    words = topic_words(prompt)
    if not words or max_bytes < 150:
        return []
    ranks, summaries, newest = Counter(), {}, {}
    for term in words:
        short = term in _SHORT_TOPICS
        # The CLI performs literal substring search (e.g. "ai" in "training").
        # Read more summaries for short names but keep the same bound on full reads.
        results = call({"action":"search", "query":term, "limit":30 if short else 5})
        for pos, rec in enumerate(results.get("items", ())):
            if not eligible(rec):
                continue
            key = rec["key"]
            header = (rec["title"]+" "+key+" "+" ".join(rec.get("tags", []))).casefold()
            if short and not short_note_match(term, header):
                continue
            # Two apps can have independent owner-stated records for the same
            # preference. For automatic recall only, present the newest title once.
            if rec["category"] == "personal":
                title = " ".join(unicodedata.normalize("NFKC", rec["title"]).casefold().split())
                older = newest.get(title)
                if older and older != key:
                    if str(rec.get("updated_at", "")) <= str(summaries[older].get("updated_at", "")):
                        continue
                    del ranks[older]
                newest[title] = key
            ranks[key] += (6 if term in header else 1) + .2 / (pos + 1)
            summaries[key] = rec
    rows = []
    for key,score in ranks.most_common(5):
        # A word merely appearing deep in one record is usually a coincidence.
        if score < 2:
            continue
        row = call({"action":"get","key":key}).get("item")
        if not eligible(row) or row["key"] != key or row["revision"] != summaries[key]["revision"]:
            continue
        content = " ".join(row.get("content","").split())
        if not content:
            continue
        entry = {k:row[k] for k in ("key","revision","title","source_kind")}
        entry["text"] = content.encode()[:660].decode("utf-8","ignore")
        if len(json.dumps(rows+[entry],ensure_ascii=False).encode()) > max_bytes:
            continue
        rows.append(entry)
        if len(rows) == 2:
            break
    return rows

def edit_expiration(record):
    """Preserve the remaining whole-day lifetime. Never revive an expired note."""
    if record.get("stale") is not False:
        raise ValueError("This note expired. Create a new note if it is still accurate.")
    expires = record.get("expires_at")
    if expires is None:
        return None
    try:
        seconds = (datetime.fromisoformat(expires) - datetime.now(timezone.utc)).total_seconds()
    except (TypeError, ValueError) as exc:
        raise ValueError("The note expiration could not be verified.") from exc
    if seconds <= 0:
        raise ValueError("This note expired while it was open.")
    return ceil(seconds / 86400)


def save_note(title, content, *, prior=None, call=context_call):
    title, content = title.strip(), content.strip()
    if not (0<len(title)<=160 and 0<len(content)<=3000) or not _safe_text(title, content):
        raise ValueError("Use a short factual note. Secrets, transcripts and role-marked messages cannot be saved.")
    key = prior["key"] if prior else "personal.dren."+uuid4().hex
    old = {}
    if prior:
        old = call({"action":"get","key":key}).get("item") or {}
        if old.get("key") != key or old.get("revision") != prior["revision"]:
            raise ValueError("The note changed. Refresh and review it before editing.")
    data = {k:old[k] for k in ("category","tags") if k in old}
    if old:
        data["expires_in_days"] = edit_expiration(old)
    return call({"action":"put","category":"personal",**data,"key":key,"expected_revision":old.get("revision","new"),
                 "title":title,"content":content,"source":"Reviewed in DREN Memory","source_kind":"user"})

def forget_note(record, *, call=context_call):
    found = call({"action":"get","key":record["key"]}).get("item") or {}
    if found.get("key") != record["key"] or found.get("revision") != record["revision"]:
        raise ValueError("The note changed. Refresh and review it before deleting.")
    return call({"action":"delete","key":record["key"],"expected_revision":record["revision"]})

