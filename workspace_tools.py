# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Bounded selected-workspace inspection and inert, exact permission requests.

Only execute_approved_action in harness_process applies a reviewed request.
Tool results and file contents cannot grant permission to invoke that executor.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

from text_files import TextEncoding, read_text_bytes

MAX_TEXT_BYTES = 256 * 1024
MAX_WRITE_BYTES = 32 * 1024
MAX_PERMISSION_BYTES = 128 * 1024
MAX_SCAN_ENTRIES = 10_000
MAX_READ_CHARS = 12_000
PROTECTED_NAMES = frozenset({".git", ".ssh", ".aws", ".azure", ".gnupg", ".kube", ".config", ".local",
                             ".netrc", "_netrc", ".npmrc", ".pypirc", ".yarnrc.yml", "credentials", "credentials.json",
                             "credentials.yaml", "credentials.yml", "secrets.json", "secrets.yaml", "secrets.yml",
                             "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"})
PROTECTED_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".kdbx", ".keystore")
SKIP_SEARCH_DIRS = frozenset({"node_modules", ".venv", "venv", "__pycache__"})


def _definition(name, title, description, properties=None, required=(), confirm=False):
    descriptions = {
        "recursive": "Include nested folders within the selected workspace.",
        "limit": "Maximum number of matching entries returned.",
        "start_line": "First line to read, counting from one.",
        "line_count": "Maximum number of lines to read.",
        "query": "Literal text to find in workspace files.",
        "case_sensitive": "Match uppercase and lowercase letters exactly.",
        "content": "Complete replacement UTF-8 text, up to 32 KiB.",
        "expected_sha256": "SHA-256 from the latest file read, or new for a nonexistent file.",
        'argv': 'One item for the executable and one per argument, e.g. ["uname", "-m"].',
        "timeout_seconds": "Maximum command duration before termination.",
    }
    properties = {key: {"title": key.replace("_", " ").capitalize(),
                        "description": descriptions.get(key, "Path inside the selected workspace."), **schema}
                  for key, schema in (properties or {}).items()}
    return {"type": "function", "function": {"name": name, "title": title, "category": "Workspace",
            "description": description, "requires_confirmation": confirm,
            "parameters": {"type": "object", "properties": properties or {}, "required": list(required),
                           "additionalProperties": False}}}


PATH = {"type": "string", "title": "Relative path", "description": "Path within the workspace selected in DREN.", "maxLength": 1024}
WORKSPACE_TOOL_DEFINITIONS = (
    _definition("workspace_list_files", "List workspace files", "List bounded workspace paths, excluding Git metadata, credentials and symlinks.", {
        "path": {**PATH, "default": "."}, "recursive": {"type": "boolean", "default": True},
        "limit": {"type": "integer", "minimum": 1, "maximum": 300, "default": 100}}),
    _definition("workspace_read_file", "Read workspace file", "Read a text file in the selected workspace with a full-file SHA-256 and bounded line range.", {
        "path": PATH, "start_line": {"type": "integer", "minimum": 1, "maximum": 1000000, "default": 1},
        "line_count": {"type": "integer", "minimum": 1, "maximum": 400, "default": 200}}, ("path",)),
    _definition("workspace_search", "Search workspace", "Find literal text in bounded workspace text files. No regular expressions or command execution.", {
        "query": {"type": "string", "title": "Search text", "minLength": 1, "maxLength": 300},
        "path": {**PATH, "default": "."}, "case_sensitive": {"type": "boolean", "default": False},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20}}, ("query",)),
    _definition("workspace_write_file", "Propose file change", "Prepare a text replacement preserving the original encoding and an exact diff for user permission. Requires the SHA-256 returned by Read file, or 'new' for a new file. Does not write anything.", {
        "path": PATH, "content": {"type": "string", "title": "Complete new contents", "maxLength": MAX_WRITE_BYTES},
        "expected_sha256": {"type": "string", "title": "Previous SHA-256 or new", "minLength": 3, "maxLength": 64}},
        ("path", "content", "expected_sha256"), True),
    _definition("host_run_command", "Run command on this computer",
                "Propose a computer command in Chat Full access. The user reviews each command. Use an absolute or relative local working directory. "
                "For administrator access request administrator=true with the underlying program and arguments. Authentication takes place in the user's system terminal. Never request a password in chat.", {
        "argv": {"type": "array", "title": "Program and arguments", "minItems": 1, "maxItems": 64,
                 "items": {"type": "string", "maxLength": 4096}},
        "cwd": {"type": "string", "title": "Working directory", "description": "Local directory, absolute or relative to the selected starting folder.",
                "minLength": 1, "maxLength": 4096, "default": "."},
        "administrator": {"type": "boolean", "description": "Ask the user to handle an administrator command in the system terminal.", "default": False},
        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120, "default": 30}}, ("argv",), True),
    _definition("workspace_run_command", "Propose workspace command", "Request permission for exact argv in an isolated Linux workspace with no network. No shell interpolation. Commands remain disabled when the sandbox is unavailable.", {
        "argv": {"type": "array", "title": "Command arguments", "minItems": 1, "maxItems": 64,
                 "items": {"type": "string", "maxLength": 4096}}, "cwd": {**PATH, "default": "."},
        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120, "default": 30}}, ("argv",), True),
)
WORKSPACE_TOOL_NAMES = tuple(item["function"]["name"] for item in WORKSPACE_TOOL_DEFINITIONS)


def cancelled(event):
    return bool(event() if callable(event) else event.is_set() if hasattr(event, "is_set") else event)


def check_cancelled(context):
    if cancelled(context.get("_cancel_event")):
        raise InterruptedError("Workspace operation cancelled.")


def is_protected(name):
    lower = name.casefold()
    return lower in PROTECTED_NAMES or lower.startswith(".env") or lower.endswith(PROTECTED_SUFFIXES)


def is_link(info):
    # Windows junctions/reparse points must not bypass the same path boundary.
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def relative_parts(value, allow_root=False):
    if not isinstance(value, str) or not value or len(value) > 1024 or "\\" in value or ":" in value or any(ord(c) < 32 for c in value):
        raise ValueError("Use a relative workspace path with forward slashes.")
    path = PurePosixPath(value)
    if path.is_absolute() or re.match(r"^[A-Za-z]:", value) or ".." in value.split("/"):
        raise ValueError("Paths must stay inside the selected workspace.")
    parts = path.parts
    if any(part != part.rstrip(" .") or re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part) for part in parts):
        raise ValueError("Use ordinary portable file names without device aliases or trailing dots/spaces.")
    if len(parts) > 32 or any(is_protected(part) for part in parts):
        raise ValueError("Git metadata and credential paths are not available to workspace tools.")
    if not parts and not allow_root:
        raise ValueError("Choose a file inside the workspace.")
    return parts


def workspace_identity(root):
    info = root.stat()
    return {"path": str(root), "device": info.st_dev, "inode": info.st_ino}


def _selected_directory(context):
    value, identity = context.get("workspace_path"), context.get("workspace_id")
    if not isinstance(value, str) or not value or not isinstance(identity, str) or not 1 <= len(identity) <= 200:
        raise ValueError("Choose a workspace in DREN before using workspace tools.")
    root = Path(value).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("The selected workspace is not a directory.")
    return root, identity


def selected_host_workspace(context):
    if context.get("workspace_policy") != "full":
        raise ValueError("Select Full access in Chat to request a computer command.")
    return _selected_directory(context)


def selected_workspace(context):
    root, identity = _selected_directory(context)
    forbidden = {Path.home().resolve(), Path(root.anchor)}
    if os.name != "nt":
        forbidden.update(Path(name) for name in ("/home", "/tmp", "/var", "/opt", "/mnt", "/media"))
        if any(root == Path(name) or Path(name) in root.parents for name in ("/etc", "/usr", "/proc", "/sys", "/dev", "/run")):
            raise ValueError("Choose a project folder rather than a system directory.")
    if root in forbidden:
        raise ValueError("Choose a project folder rather than a whole home, drive or system root.")
    return root, identity


def confined_path(root, value, *, allow_root=False, missing_leaf=False):
    parts = relative_parts(value, allow_root)
    current = root
    for index, part in enumerate(parts):
        current = current/part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if missing_leaf and index == len(parts)-1:
                return current
            raise ValueError("The workspace path does not exist.") from None
        if is_link(info):
            raise ValueError("Symlink and junction paths are not available to workspace tools.")
        if info.st_dev != root.stat().st_dev:
            raise ValueError("Workspace tools cannot cross a mounted filesystem.")
        if index < len(parts)-1 and not stat.S_ISDIR(info.st_mode):
            raise ValueError("A parent component is not a directory.")
    if not current.resolve().is_relative_to(root):
        raise ValueError("Paths must stay inside the selected workspace.")
    return current


def file_stamp(info):
    return {"device": info.st_dev, "inode": info.st_ino, "size": info.st_size,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def _open_beneath(root, relative, flags):
    """Pin each POSIX path component instead of following mutable parent links."""
    if os.name != "posix":
        return os.open(confined_path(root, relative, allow_root=True), flags)
    current = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parts = relative_parts(relative, allow_root=True)
        for index, part in enumerate(parts):
            mode = flags if index == len(parts)-1 else os.O_RDONLY | os.O_DIRECTORY
            child = os.open(part, mode | os.O_NOFOLLOW, dir_fd=current)
            os.close(current)
            current = child
        return current
    except BaseException:
        os.close(current)
        raise


def read_text_file(root, relative, max_bytes=MAX_TEXT_BYTES):
    path = confined_path(root, relative)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError("Choose a regular text file with no hard-link aliases.")
    if before.st_size > max_bytes:
        raise ValueError(f"The file exceeds the {max_bytes // 1024} KiB limit for this operation.")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    descriptor = _open_beneath(root, relative, flags)
    try:
        opened = os.fstat(descriptor)
        if file_stamp(opened) != file_stamp(before) or not stat.S_ISREG(opened.st_mode):
            raise ValueError("The file changed while it was being opened. Retry the read.")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            data = handle.read(max_bytes+1)
        after = os.fstat(descriptor)
        if len(data) > max_bytes or file_stamp(after) != file_stamp(before) or file_stamp(path.lstat()) != file_stamp(before):
            raise ValueError("The file changed while it was being read. Retry the read.")
        # Recheck parent components after opening to catch moved/replaced paths.
        confined_path(root, relative)
    finally:
        os.close(descriptor)
    text, encoding = read_text_bytes(data)
    stamp = file_stamp(after)
    if encoding != TextEncoding():
        stamp["codec"] = encoding.codec
        stamp["bom"] = encoding.bom.hex()
    return text, hashlib.sha256(data).hexdigest(), stamp


def replacement_bytes(content, original_stamp):
    stamp = original_stamp or {}
    encoding = TextEncoding(stamp.get("codec", "utf-8"), bytes.fromhex(stamp.get("bom", "")))
    return encoding.encode(content)


def _walk(root, relative, context, recursive=True):
    start = confined_path(root, relative, allow_root=True)
    if not start.is_dir():
        raise ValueError("Choose a workspace directory.")
    pending, count = [start], 0
    root_device = root.stat().st_dev
    while pending:
        directory = pending.pop()
        check_cancelled(context)
        # Bound enumeration before sorting, including directories with huge fanout.
        entries = []
        descriptor = None
        try:
            if os.name == "posix":
                descriptor = _open_beneath(root, directory.relative_to(root).as_posix(), os.O_RDONLY | os.O_DIRECTORY)
            else:
                confined_path(root, directory.relative_to(root).as_posix(), allow_root=True)
            with os.scandir(descriptor if descriptor is not None else directory) as scan:
                for entry in scan:
                    count += 1
                    if count > MAX_SCAN_ENTRIES:
                        yield None
                        return
                    try:
                        entries.append((entry.name, entry.stat(follow_symlinks=False)))
                    except OSError:
                        continue
            confined_path(root, directory.relative_to(root).as_posix(), allow_root=True)
        finally:
            if descriptor is not None:
                os.close(descriptor)
        for name, info in sorted(entries, key=lambda row: row[0].casefold()):
            check_cancelled(context)
            if is_protected(name):
                continue
            if is_link(info) or info.st_dev != root_device:
                continue
            path = directory/name
            if stat.S_ISDIR(info.st_mode):
                if recursive and name not in SKIP_SEARCH_DIRS:
                    pending.append(path)
                yield path, "directory", info
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                yield path, "file", info


def _request(root, identity, kind, **values):
    request = {"kind": kind, "workspace_path": str(root), "workspace_id": identity,
               "workspace_identity": workspace_identity(root), **values}
    if len(json.dumps(request, ensure_ascii=False).encode("utf-8")) > MAX_PERMISSION_BYTES:
        raise ValueError("This proposed change exceeds the review size limit. Use a smaller file.")
    return {"status": "requires_permission", "request": request,
            "message": "Review this exact action in DREN. Nothing has been changed or executed."}


def bounded_result(result):
    while len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > 20*1024:
        result["truncated"] = True
        if result.get("files"):
            result["files"].pop()
        elif result.get("matches"):
            result["matches"].pop()
        elif result.get("content"):
            result["content"] = result["content"][:len(result["content"])//2]
        else:
            raise ValueError("The workspace result exceeds its display limit.")
    return result


def full_file_diff(old, content, relative, existed):
    rows = difflib.unified_diff(old.splitlines(keepends=True), content.splitlines(keepends=True),
                               fromfile=relative if existed else "/dev/null", tofile=relative)
    return "".join(row if row.endswith("\n") else row+"\n\\ No newline at end of file\n" for row in rows)


def validate_command(argv, timeout_seconds):
    if (not isinstance(argv, list) or not 1 <= len(argv) <= 64
            or any(not isinstance(value, str) or len(value) > 4096 or "\0" in value for value in argv)
            or not argv[0] or len(json.dumps(argv).encode()) > 16*1024):
        raise ValueError("Use 1–64 command arguments, up to 16 KiB total, without NUL characters.")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 120:
        raise ValueError("Command timeout must be between 1 and 120 seconds.")
    return list(argv)


def _host_proposal(arguments, context):
    root, identity = selected_host_workspace(context)
    timeout = arguments.get("timeout_seconds", 30)
    argv = validate_command(arguments.get("argv"), timeout)
    administrator = arguments.get("administrator", False)
    if type(administrator) is not bool:
        raise ValueError("Administrator access must be true or false.")
    program = Path(argv[0]).name.casefold()
    if program == "sudo" and len(argv) > 1:
        underlying = argv[2:] if argv[1] == "--" else argv[1:]
        if underlying and underlying[0] and not underlying[0].startswith("-"):
            argv, administrator = underlying, True
            program = Path(argv[0]).name.casefold()
    if program in {"sudo", "sudo.exe", "su", "pkexec", "doas", "runas", "runas.exe"}:
        raise ValueError("Request administrator=true with the underlying program and arguments. Authentication belongs in the system terminal.")
    value = arguments.get("cwd", ".")
    if not isinstance(value, str) or not 1 <= len(value) <= 4096 or any(ord(c) < 32 for c in value):
        raise ValueError("Choose a local working directory.")
    path = Path(value).expanduser()
    if os.name == "nt" and (path.drive.startswith("\\\\") or path.drive and not path.is_absolute()):
        raise ValueError("Choose a local drive directory for the command.")
    directory = (root / path).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("Choose an existing directory as the working directory.")
    # A small model may put a shell command line in argv[0]. Preserve actual
    # executable paths containing spaces. Never reinterpret a string as shell code.
    executable = Path(argv[0])
    if (len(argv) == 1 and " " in argv[0] and executable.is_absolute()
            and not executable.drive.startswith("\\\\") and not executable.is_file()):
        raise ValueError('The executable path does not exist. Send the program and each argument as separate argv items, for example ["uname", "-m"].')
    return _request(root, identity, "host_command", argv=argv, cwd=str(directory),
                    cwd_identity=workspace_identity(directory), timeout_seconds=timeout,
                    administrator=administrator, workspace_policy="full")


def execute_workspace_tool(name, arguments, context):
    if name not in WORKSPACE_TOOL_NAMES or not isinstance(arguments, dict) or not isinstance(context, dict):
        raise ValueError("Invalid workspace tool request.")
    check_cancelled(context)
    if name == "host_run_command":
        return _host_proposal(arguments, context)
    root, identity = selected_workspace(context)
    path = arguments.get("path", ".")
    if name == "workspace_list_files":
        limit = arguments.get("limit", 100)
        if type(limit) is not int or not 1 <= limit <= 300 or type(arguments.get("recursive", True)) is not bool:
            raise ValueError("Invalid file listing limit.")
        rows, partial = [], False
        for row in _walk(root, path, context, arguments.get("recursive", True)):
            if row is None or len(rows) == limit:
                partial = True
                break
            entry, kind, info = row
            rows.append({"path": entry.relative_to(root).as_posix(), "type": kind, "bytes": info.st_size if kind == "file" else None})
        return bounded_result({"workspace": root.name, "files": rows, "truncated": partial,
                "scope": "Git metadata, credentials, symlinks, mounted paths and dependency caches are omitted."})
    if name == "workspace_read_file":
        start, count = arguments.get("start_line", 1), arguments.get("line_count", 200)
        if type(start) is not int or type(count) is not int or not 1 <= start <= 1000000 or not 1 <= count <= 400:
            raise ValueError("Invalid line range.")
        text, digest, stamp = read_text_file(root, arguments.get("path"))
        lines = text.splitlines(keepends=True)
        excerpt = "".join(lines[start-1:start-1+count])
        clipped = len(excerpt) > MAX_READ_CHARS
        return bounded_result({"path": arguments["path"], "sha256": digest, "bytes": stamp["size"], "total_lines": len(lines),
                "start_line": start, "content": excerpt[:MAX_READ_CHARS],
                "truncated": clipped or start-1+count < len(lines), "read_only": True})
    if name == "workspace_search":
        query, limit = arguments.get("query"), arguments.get("limit", 20)
        sensitive = arguments.get("case_sensitive", False)
        if not isinstance(query, str) or not 1 <= len(query) <= 300 or type(limit) is not int or not 1 <= limit <= 50 or type(sensitive) is not bool:
            raise ValueError("Invalid workspace search query or limit.")
        needle = query if sensitive else query.casefold()
        matches, scanned, total_bytes, partial = [], 0, 0, False
        for row in _walk(root, path, context):
            if row is None or scanned >= 500 or total_bytes >= 8*1024**2:
                partial = True
                break
            entry, kind, info = row
            if kind != "file" or info.st_size > MAX_TEXT_BYTES:
                continue
            relative = entry.relative_to(root).as_posix()
            try:
                text, _, stamp = read_text_file(root, relative)
            except (ValueError, OSError):
                continue
            scanned += 1
            total_bytes += stamp["size"]
            for number, line in enumerate(text.splitlines(), 1):
                if needle in (line if sensitive else line.casefold()):
                    matches.append({"path": relative, "line": number, "text": line[:240]})
                    if len(matches) >= limit:
                        partial = True
                        break
            if partial:
                break
        return bounded_result({"matches": matches, "files_scanned": scanned, "truncated": partial, "literal_search": True})
    if name == "workspace_write_file":
        relative, content, expected = arguments.get("path"), arguments.get("content"), arguments.get("expected_sha256")
        target = confined_path(root, relative, missing_leaf=True)
        if not isinstance(content, str) or "\0" in content or len(content.encode("utf-8")) > MAX_WRITE_BYTES:
            raise ValueError("Proposed contents must be UTF-8 text up to 32 KiB, without NUL characters.")
        if not isinstance(expected, str) or expected != "new" and not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Supply the SHA-256 from Read file, or 'new' for a file that does not exist.")
        if target.exists():
            old, actual, stamp = read_text_file(root, relative, MAX_WRITE_BYTES)
            if actual != expected:
                raise ValueError("The file changed or the previous SHA-256 does not match. Read it again before proposing changes.")
        elif expected != "new":
            raise ValueError("The file no longer exists. Use 'new' only when creating a new file.")
        else:
            old, stamp = "", None
        encoded = replacement_bytes(content, stamp)
        if len(encoded) > MAX_WRITE_BYTES:
            raise ValueError("The replacement exceeds 32 KiB in the file’s encoding.")
        diff = full_file_diff(old, content, relative, stamp is not None)
        return _request(root, identity, "write_file", path=relative, content=content, expected_sha256=expected,
                        expected_stamp=stamp, content_sha256=hashlib.sha256(encoded).hexdigest(), diff=diff)
    from harness_process import sandbox_capabilities
    argv = validate_command(arguments.get("argv"), arguments.get("timeout_seconds", 30))
    cwd = arguments.get("cwd", ".")
    directory = confined_path(root, cwd, allow_root=True)
    if not directory.is_dir():
        raise ValueError("The command working directory must be a directory.")
    sandbox = sandbox_capabilities()
    if not sandbox["available"]:
        raise ValueError(sandbox["reason"])
    return _request(root, identity, "command", argv=argv, cwd=cwd,
                    timeout_seconds=arguments.get("timeout_seconds", 30), sandbox="bubblewrap",
                    sandbox_description=sandbox["description"])
