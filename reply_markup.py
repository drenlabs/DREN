# SPDX-License-Identifier: GPL-3.0-only
"""Narrow Markdown emphasis for model replies. Never render arbitrary input HTML."""
from html import escape
import re


# Consume Markdown link labels and targets as one unit. The existing link
# renderer checks each destination and formats the label independently.
_TOKEN = re.compile(
    r"(?m)^ {0,3}(?P<fence>`{3,}|~{3,})[^\r\n]*|"
    r"\[[^\[\]\n]{1,240}\]\([^()\n]*\)|\n|\\\*|`+|\*+"
)
_TAGS = {1: ("<i>", "</i>"), 2: ("<b>", "</b>"), 3: ("<b><i>", "</i></b>")}


def emphasized(text, render=escape, *, literal=escape):
    """Format paired asterisks, leaving code, math operators and unmatched stars intact.

    The caller escapes each run of source text and may also resolve trusted
    citations and links. We never match delimiters inside generated HTML.
    """
    if "*" not in text and "`" not in text and "~~~" not in text:
        return render(text)
    fence = ticks = ""
    code_start = None
    pending = []
    changes = []
    for match in _TOKEN.finditer(text):
        token = match[0]
        if fence:
            if (match["fence"] and match["fence"].startswith(fence)
                    and not token.strip().strip(fence[0])):
                changes.append((code_start, match.end(), literal(text[code_start:match.end()])))
                code_start = None
                fence = ""
            continue
        if match["fence"]:
            fence = match["fence"]
            code_start = match.start()
            pending.clear()
            ticks = ""
            continue
        if token == "\n":
            if ticks:
                changes.append((code_start, match.start(), literal(text[code_start:match.start()])))
                code_start = None
                ticks = ""
            pending.clear()
            continue
        if token.startswith("`"):
            if not ticks:
                ticks = token
                code_start = match.start()
            elif ticks == token:
                changes.append((code_start, match.end(), literal(text[code_start:match.end()])))
                code_start = None
                ticks = ""
            continue
        if ticks or token.startswith("["):
            continue
        start, end = match.span()
        if token == r"\*":
            changes.append((start, end, "*"))
            continue
        width = len(token)
        if width not in _TAGS:
            continue
        left, right = text[start-1] if start else "", text[end:end+1]
        if pending and left and not left.isspace() and not right.isalnum():
            # A triple close can finish nested bold and italic at once.
            closing = []
            while pending and pending[-1][0] <= width:
                size, index = pending.pop()
                changes[index] = (*changes[index][:2], _TAGS[size][0])
                closing.append(_TAGS[size][1])
                width -= size
            if closing:
                changes.append((start, end, "".join(closing) + "*" * width))
                continue
        if right and not right.isspace() and (not left or left.isspace() or left in "([{‘“'\"—–>"):
            pending.append((width, len(changes)))
            changes.append((start, end, None))

    if code_start is not None:
        changes.append((code_start, len(text), literal(text[code_start:])))
    parts = []
    offset = 0
    for start, end, replacement in changes:
        if replacement is not None:
            parts.extend((render(text[offset:start]), replacement))
            offset = end
    parts.append(render(text[offset:]))
    return "".join(parts)
