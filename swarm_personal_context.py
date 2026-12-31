# SPDX-License-Identifier: GPL-3.0-only
"""Read a bounded selection of owner-stated notes over the shared-context CLI."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic
from threading import Event, Thread, Timer


UNAVAILABLE = "Saved personal context is unavailable. Configure the shared-context backend in DREN."
EMPTY = "No shareable owner-stated personal notes were found in the current selection."
MAX_REPLY_BYTES = 120_000
KEY = re.compile(r"[a-z0-9][a-z0-9._-]{0,95}")
PRIVATE = re.compile(
    r"password|passwd|passphrase|credential|private[ _.-]*key|api[ _.-]*key|"
    r"secret|(?:access|auth|refresh|session)[ _.-]*token|\btoken\s*[:=]|"
    r"recovery[ _.-]*(?:code|phrase)|seed[ _.-]*phrase|authorization:\s*|bearer\s+|"
    r"-----BEGIN |\b(?:sk[-_]|github_pat_|gh[pousr]_|AKIA|AIza|xox[baprs]-)[a-z0-9_-]{12,}|"
    r"\beyJ[a-z0-9_-]+\.[a-z0-9_-]+\.|://[^\s/@]+:[^\s/@]+@|"
    r"transcript|private reasoning|(?:^|\n)\s*(?:user|assistant|system)\s*:|"
    r"""<\|im_(?:start|end)\|>|["']role["']\s*:""",
    re.IGNORECASE,
)
_cancelled = Event()
_active_backend = None


def _watch_parent():
    # DREN never writes command data here. EOF means cancel, close or GUI exit.
    os.read(0, 1)
    _cancelled.set()
    proc = _active_backend
    if proc is not None:
        proc.kill()


def _request(backend, request, deadline):
    global _active_backend
    # Each invocation speaks the same JSON-stdin protocol as the shared-context CLI.
    timeout = min(2.0, deadline - monotonic())
    if timeout <= 0 or _cancelled.is_set():
        raise ValueError("Backend timeout")
    args = [sys.executable, "-I", "-B", "-X", "utf8", str(backend)]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        _active_backend = proc
        watchdog = Timer(timeout, proc.kill)
        watchdog.start()
        try:
            if _cancelled.is_set():
                raise ValueError("Cancelled")
            proc.stdin.write(json.dumps(request).encode("utf-8"))
            proc.stdin.close()
            raw = proc.stdout.read(MAX_REPLY_BYTES + 1)
            if len(raw) > MAX_REPLY_BYTES or proc.wait(timeout=timeout) != 0:
                raise ValueError("Backend unavailable")
        finally:
            if proc.poll() is None:
                proc.kill()
            watchdog.cancel()
            _active_backend = None
    reply = json.loads(raw)
    if not isinstance(reply, dict) or reply.get("ok") is not True:
        raise ValueError("Invalid backend response")
    return reply


def _eligible(record):
    if (not isinstance(record, dict) or record.get("category") != "personal"
            or record.get("source_kind") != "user" or record.get("stale") is not False
            or not isinstance(record.get("key"), str) or not KEY.fullmatch(record["key"])
            or record["key"].startswith(("machine.", "session.", "history."))):
        return False
    fields = [record["key"], record.get("title", ""), record.get("content", ""), record.get("source", "")]
    tags = record.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(value, str) for value in [*fields, *tags]):
        return False
    return not PRIVATE.search("\n".join([*fields, *tags]))


def personal_notes(backend):
    if backend is None or not backend.is_absolute() or not backend.is_file():
        return UNAVAILABLE
    # The stock backend initializes its SQLite file even for a list. Do not
    # create a store on a machine where the owner has never set one up.
    home = Path.home()
    if (backend == home / ".config/opencode/context-memory/memory.py"
            and not (home / ".local/share/opencode-context/memory.sqlite3").is_file()):
        return UNAVAILABLE
    deadline = monotonic() + 6
    summary = _request(backend, {"action": "list", "category": "personal",
                                 "include_stale": False, "limit": 30}, deadline)
    if not isinstance(summary.get("items"), list):
        return UNAVAILABLE
    candidates = [row for row in summary["items"][:30] if _eligible(row)]
    candidates.sort(key=lambda row: row["key"] not in ("personal.identity", "personal.name", "personal.preferred_name"))
    notes = []
    for row in candidates[:6]:
        item = _request(backend, {"action": "get", "key": row["key"]}, deadline).get("item")
        # The record can be changed, removed or expire between the list and get.
        if (not _eligible(item) or item["key"] != row["key"] or not row.get("revision")
                or item.get("revision") != row["revision"]):
            continue
        note = " ".join(item.get("content", "").split())
        if not note or not note.isprintable():
            continue
        encoded = note.encode("utf-8")
        if len(encoded) > 224:
            note = encoded[:221].decode("utf-8", "ignore").rstrip() + "…"
        notes.append("- " + note)
        if len(notes) == 3:
            break
    return "Owner-stated saved notes:\n" + "\n".join(notes) if notes else EMPTY


def main():
    args = sys.argv[1:]
    if args[:1] == ["--parent-pipe"]:
        Thread(target=_watch_parent, daemon=True).start()
        args = args[1:]
    try:
        output = personal_notes(Path(args[0]) if len(args) == 1 else None)
    except (OSError, RuntimeError, ValueError, RecursionError, subprocess.SubprocessError):
        output = UNAVAILABLE
    sys.stdout.buffer.write((output + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
