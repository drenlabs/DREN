# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Inert Markdown for DREN. Only the file picker can supply a source path."""
import os
from pathlib import Path
import re
import stat

from runtime_paths import state_dir


MAX_SKILL_BYTES = 64 * 1024
MAX_SKILL_ACTIONS = 12
SKILL_ACTIONS = ("list_skills", "read_skill", "create_skill")
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])")


def valid_name(name):
    return isinstance(name, str) and bool(_NAME.fullmatch(name)) and not _DEVICE.fullmatch(name)


def _library():
    root = state_dir() / "swarm-skills"
    if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        raise ValueError("The DREN skills folder cannot be a link.")
    return root


def _text(text):
    if (not isinstance(text, str) or not text.strip()
            or any(not c.isprintable() and c not in "\n\r\t" for c in text)
            or len(text.encode("utf-8")) > MAX_SKILL_BYTES):
        raise ValueError("Use nonempty Markdown text up to 64 KiB.")
    return text


def _read(path):
    if path.is_symlink():
        raise ValueError("Choose a regular Markdown file.")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_SKILL_BYTES:
            raise ValueError("Choose a regular Markdown file up to 64 KiB.")
        raw = source.read(MAX_SKILL_BYTES + 1)
    try:
        return _text(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise ValueError("Choose a UTF-8 Markdown file.") from None


def _create(name, text):
    if not valid_name(name):
        raise ValueError("Use a skill name of 1–64 lowercase letters, digits and hyphens, starting with a letter or digit.")
    data = _text(text).encode("utf-8")
    root = _library()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = root / (name + ".md")
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(destination, flags, 0o600)
    except FileExistsError:
        raise ValueError("That skill already exists. Choose a different name.") from None
    try:
        with os.fdopen(fd, "wb") as target:
            target.write(data)
    except OSError:
        destination.unlink(missing_ok=True)
        raise
    return name


def import_skill(path):
    """Copy a single user-selected Markdown file. Do not load sibling files or execute frontmatter."""
    if os.fspath(path).replace(chr(92), "/").startswith("//"):
        raise ValueError("Choose a local Markdown file.")
    path = Path(path)
    if path.suffix.casefold() != ".md":
        raise ValueError("Choose a Markdown (.md) file.")
    try:
        text = _read(path)
        name = path.parent.name if path.name.casefold() == "skill.md" else path.stem
        header = re.match(r"---\r?\n(.*?)\r?\n---(?:\r?\n|$)", text, re.S)
        if header:
            field = re.search(r"^name:[ \t]*(.+)$", header[1], re.M)
            if field:
                name = field[1].strip().strip("'\"")
        return _create(re.sub("[^a-z0-9]+", "-", name.casefold()).strip("-"), text)
    except OSError:
        raise ValueError("Could not import that file into DREN skills.") from None


def skill_action(request):
    """Validate the exact action shape before accessing any file."""
    action = request["action"]
    offset = request.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Use a nonnegative offset.")
    try:
        if action == "list_skills" and set(request) <= {"action", "offset"}:
            root = _library()
            names = sorted(p.stem for p in root.glob("*.md") if valid_name(p.stem)
                           and not p.is_symlink() and p.is_file() and p.stat().st_nlink == 1)
            result = {"skills": names[offset:offset + 24]}
            if offset + 24 < len(names):
                result["next_offset"] = offset + 24
            return result
        name = request.get("name")
        if not valid_name(name):
            raise ValueError("Choose a DREN skill name, using lowercase letters, digits and hyphens.")
        if action == "create_skill" and set(request) == {"action", "name", "text"}:
            return {"created": _create(name, request["text"])}
        if action == "read_skill" and set(request) <= {"action", "name", "offset"}:
            text = _read(_library() / (name + ".md"))
            result = {"name": name, "text": text[offset:offset + 1536]}
            if offset + 1536 < len(text):
                result["next_offset"] = offset + 1536
            return result
    except FileNotFoundError:
        raise ValueError("No DREN skill was found with that name.") from None
    except OSError:
        raise ValueError("Could not access the DREN skills library.") from None
    raise ValueError("Use only the fields listed for that skill action.")
