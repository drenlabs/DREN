# SPDX-License-Identifier: GPL-3.0-only
"""Private per-session restart preferences. Never read these from a chat export."""
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from runtime_paths import state_dir


_KEY = re.compile(r"(?:chat-[a-f0-9]{32}|swarm(?:-[a-f0-9]{32})?|active-chat|active-swarm)")
_LIMIT = 64 * 1024


def _private(info, directory=False):
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    return (kind(info.st_mode) and (directory or info.st_nlink == 1)
            and (os.name != "posix" or (info.st_uid == os.getuid() and not info.st_mode & 0o077)))


def _folder(create=False):
    path = state_dir() / "session-resume"
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not _private(path.lstat(), True):
        raise OSError("Session preferences require a private directory.")
    return path


def _path(key, create=False):
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise ValueError("Invalid session key")
    return _folder(create) / (key + ".json")


def read(key):
    try:
        path = _path(key)
        if not _private(path.lstat()):
            return {}
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not _private(os.fstat(fd)):
                return {}
            data = stream.read(_LIMIT + 1)
        if len(data) <= _LIMIT:
            saved = json.loads(data)
            if (isinstance(saved, dict) and saved.get("key") == key and saved.get("version") == 1
                    and isinstance(saved.get("record"), dict)):
                return saved["record"]
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def write(key, record):
    try:
        path = _path(key, True)
        if not isinstance(record, dict):
            return False
        data = json.dumps(dict(key=key, version=1, record=record), allow_nan=False).encode()
        if len(data) > _LIMIT:
            return False
        if read(key) == record and record:
            return True
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(data)
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return True
    except (OSError, TypeError, ValueError, RecursionError):
        return False


def forget(key):
    try:
        _path(key).unlink(missing_ok=True)
        return True
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False


def clear_group(group):
    if group not in ("chat", "swarm"):
        return False
    try:
        success = forget("active-" + group)
        for path in _folder().glob(group + "*.json"):
            if _KEY.fullmatch(path.stem):
                success = forget(path.stem) and success
        return success
    except FileNotFoundError:
        return True
    except OSError:
        return False
