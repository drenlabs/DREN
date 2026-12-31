# SPDX-License-Identifier: GPL-3.0-only
"""Direct, user-authored tab requests. Never parse model or tool output."""
import os
from pathlib import Path
import re
from urllib.parse import unquote


_PLEASE = r"(?:(?:can|could|would) +you +)?(?:please +)?"
_FIRST = r"(?P<first>(?:(?:a|the) +)?(?:new +)?(?:browser +)?tab +(?:for|with|to) +)?"
_PLACE = r"(?:(?:DREN(?:'s)? +)?(?:chat|agent +swarm|workspace|browser|show +tabs)|DREN)"
# Don't retry the suffix from every space in a long pasted path while typing.
_LAST = (r"(?<! )(?P<last> +(?:in|inside|on|as) +(?:(?:a|the|this|its +own) +)?"
         rf"(?:{_PLACE}|(?:new +)?(?:(?:browser|chat|DREN) +)?tab"
         rf"(?: +(?:next +to +(?:me|(?:the +)?chat)|(?:in|inside) +{_PLACE}))?))?"
         r"(?:,? +please)?[.!?]?")
_CLOSING = {"“": "”", "‘": "’"}
_FILE_TAB = re.compile(
    _PLEASE + r"(?P<verb>open|preview|show) +" + _FIRST +
    r"(?:(?:(?:the|this) +)?(?:local +)?file:? +)?"
    r"""(?P<quote>["'`“‘]?)(?P<path>(?:file://|/|[a-z]:[\\/])[^\r\n]*?)(?P<end>["'`”’]?)"""
    + _LAST, re.I)
_WEB_TAB = re.compile(
    _PLEASE + r"(?P<verb>open|show|visit|browse|go +to|navigate +to) +" + _FIRST +
    r"(?:(?:(?:the|this) +)?(?:web ?site|web ?page|site|url|link)"
    rf"(?P<before> +(?:in|inside|on) +(?:(?:the|this) +)?{_PLACE})?(?:[:,] *|\. +| +))?"
    r"""(?P<quote>["'`“‘]?)(?P<address>[^\s<>"'`“”‘’]{1,4096})(?P<end>["'`”’]?)"""
    + _LAST, re.I)


def _direct(match):
    if not match or (match["verb"].lower() == "show" and not (
            match["first"] or match["last"] or match.groupdict().get("before"))):
        return False
    quote = match["quote"]
    return match["end"] == _CLOSING.get(quote, quote)


def normalize_tab_request(text: str) -> str:
    """Remove explicit tab phrasing on either side, leaving URL validation to chat_navigation."""
    match = _WEB_TAB.fullmatch(text.strip())
    if _direct(match):
        address = match["address"]
        if address.lower().startswith(("https://", "http://")) or re.match(r"[^/\\:?#.]+\.", address):
            return "open " + address
    return text


def file_tab_literal(text: str) -> str | None:
    """Recognize the local action while typing without touching the filesystem."""
    match = _FILE_TAB.fullmatch(text.strip())
    if not _direct(match):
        return None
    raw = match["path"]
    if match["quote"]:
        # Allow apostrophes in double-quoted paths, never join separate quoted arguments.
        return None if match["end"] in raw else raw
    # Pasted shell paths may escape spaces. Never interpret commands or extra arguments.
    parts = raw.split("\\ ") if raw.startswith("/") else [raw]
    if any(c.isspace() or c in """;&|<>"'`“”‘’""" for part in parts for c in part):
        return None
    return " ".join(parts)


def requested_file_tab(text: str) -> Path | None:
    """Return a single regular file, leaving content validation to SwarmFileView."""
    raw = file_tab_literal(text)
    if raw is None:
        return None
    if raw.lower().startswith("file://"):
        local = re.fullmatch(r"file://(?:localhost)?(/[^?#]*)", raw, re.I)
        if not local:
            raise ValueError("Choose a local file URL without a remote host, query or fragment.")
        try:
            raw = unquote(local[1], errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError("Choose a valid local file URL.") from exc
        if os.name == "nt" and re.match(r"/[a-z]:/", raw, re.I):
            raw = raw[1:]
    path = Path(raw)
    if (raw.startswith(("//", "\\\\")) or not path.is_absolute() or ".." in path.parts
            or any(ord(c) < 32 for c in raw) or any(c in raw for c in "*?")):
        raise ValueError("Choose a single absolute path to a local file.")
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Choose a regular local file that exists.")
        target = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not open the local file. Check its path and permissions.") from exc
    if target.parts[:2] in (("/", "proc"), ("/", "sys"), ("/", "dev")):
        raise ValueError("Choose a regular local file to preview.")
    return target
