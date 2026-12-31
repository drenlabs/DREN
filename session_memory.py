# SPDX-License-Identifier: GPL-3.0-only
"""Bounded local access to the shared context_tool JSON protocol."""
from collections import Counter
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
from swarm_commands import available_commands

STOP = set("""about after again also am an and any are as at be been before being but by can chat check could
did do does don't explain find for from give going had has have hello help here hey how i if in into is it
its just know like look me memory model more my need of on one or our out please remember saved say see
session should show so some tell than that the their them then there these they thing this those to today
topic use using want was we were what what's when where which who why will with would you your""".split())
SAFE_IN_PRIVATE = frozenset(("calculate", "inspect_model", "inspect_json", "inspect_dataset", "search_documents",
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

def topic_words(prompt):
    # No raw message is written to memory or passed to search. Search literal topic words only.
    if PRIVATE.search(prompt) or len(prompt) > 4000:
        return []
    raw = re.findall(r"[^\W_][\w-]{2,50}", unicodedata.normalize("NFKC", prompt).lower(), re.UNICODE)
    return list(dict.fromkeys(s for s in raw if s not in STOP and not s.isdigit()))[:5]

def context_call(data):
    args = memory_command()
    try:
        with external_process_context():
            res = subprocess.run(args, input=json.dumps(data, ensure_ascii=False).encode(), stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=3, env=worker_environment(), check=False)
        if len(res.stdout) > 150000:
            raise ValueError("The memory backend returned too much data.")
        out = json.loads(res.stdout)
        if not isinstance(out, dict) or not out.get("ok") or res.returncode:
            detail = str(out.get("error", "request failed")) if isinstance(out, dict) else "invalid reply"
            raise ValueError("Shared memory: " + detail[:250])
        return out
    except (OSError, subprocess.TimeoutExpired, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("The local memory service did not respond. Check the OpenCode memory backend.") from exc

def eligible(row):
    return (isinstance(row, dict) and row.get("stale") is False and KEY.fullmatch(str(row.get("key","")))
            and row.get("category") in ("personal","machine") and row.get("source_kind") in ("user","observed","documented")
            and (row["category"] != "personal" or row["source_kind"] == "user")
            and not PRIVATE.search(" ".join(str(row.get(k,"")) for k in ("key","title","content","source","tags"))))

def lookup_personal(*, call=context_call):
    """One owner-stated excerpt for a direct, first-person request. Never search files."""
    def personal(row):
        return (eligible(row) and row["category"] == "personal" and isinstance(row["key"], str)
                and row["key"].startswith("personal.") and row.get("revision") and isinstance(row.get("title"), str))

    summaries = call({"action": "list", "category": "personal", "include_stale": False, "limit": 30})
    candidates = [r for r in summaries.get("items", []) if personal(r)]
    candidates.sort(key=lambda r: "preferences" not in r["key"])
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


def lookup(prompt, *, call=context_call, max_bytes=1600):
    words = topic_words(prompt)
    if not words or max_bytes < 150:
        return []
    ranks, summaries = Counter(), {}
    for term in words:
        for pos, rec in enumerate(call({"action":"search","query":term,"limit":5}).get("items", ())):
            if eligible(rec):
                key = rec["key"]
                match = term in (rec["title"]+" "+key+" "+" ".join(rec.get("tags", []))).casefold()
                ranks[key] += (6 if match else 1) + (5-pos)*.04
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

def save_note(title, content, *, prior=None, call=context_call):
    title, content = title.strip(), content.strip()
    if not (0<len(title)<=160 and 0<len(content)<=3000) or PRIVATE.search(title+' '+content):
        raise ValueError("Use a short factual note. Secrets, transcripts and role-marked messages cannot be saved.")
    key = prior["key"] if prior else "personal.dren."+uuid4().hex
    old = {}
    if prior:
        old = call({"action":"get","key":key}).get("item") or {}
        if old.get("revision") != prior["revision"]:
            raise ValueError("The note changed. Refresh and review it before editing.")
    data = {k:old[k] for k in ("category","tags","expires_in_days") if k in old}
    # Preserve the remaining expiration horizon on an explicitly edited record.
    if old.get("expires_at"):
        from datetime import datetime, timezone
        from math import ceil
        data["expires_in_days"] = max(1, ceil((datetime.fromisoformat(old["expires_at"])-datetime.now(timezone.utc)).total_seconds()/86400))
    return call({"action":"put","category":"personal",**data,"key":key,"expected_revision":old.get("revision","new"),
                 "title":title,"content":content,"source":"Reviewed in DREN Memory","source_kind":"user"})

def forget_note(record, *, call=context_call):
    found = call({"action":"get","key":record["key"]}).get("item") or {}
    if found.get("revision") != record["revision"]:
        raise ValueError("The note changed. Refresh and review it before deleting.")
    return call({"action":"delete","key":record["key"],"expected_revision":record["revision"]})

