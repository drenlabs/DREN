# SPDX-License-Identifier: GPL-3.0-only
"""Small, escape-first Markdown renderer shared by both conversation surfaces."""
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


_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(\S.*)$")
_ITEM = re.compile(r"^([ \t]*)([-+*]|[0-9]{1,9}[.)])[ \t]+(\S.*)$")
_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})")
_SIZES = (24, 21, 19, 17, 16, 16)


def _list_prefix(item, nesting):
    spaces = len(item[1].expandtabs(4))
    while nesting and nesting[-1] > spaces:
        nesting.pop()
    if not nesting or nesting[-1] < spaces:
        nesting.append(spaces)
    depth = min(len(nesting) - 1, 4)
    token = item[2]
    return (("◦" if depth % 2 else "•") if token in ("-", "+", "*") else token), depth


class LiveBlocks:
    """Format only the streamed suffix. Never rebuild replies or link unfinished markup."""
    def __init__(self, base, zoom, newline="\n"):
        from PySide6.QtGui import QTextCharFormat
        self.base = QTextCharFormat(base)
        self.base.setAnchor(False)
        self.base.setAnchorNames([])
        self.zoom, self.newline = zoom, newline
        self.style = self.base
        self.prefix, self.fence, self.nesting = "", "", []
        self.cr = False

    def write(self, cursor, chunk):
        from PySide6.QtGui import QTextCharFormat, QTextCursor, QTextFormat
        if self.cr and chunk.startswith("\n"):
            chunk = chunk[1:]
        self.cr = chunk.endswith("\r")
        text = chunk.replace("\r\n", "\n").replace("\r", "\n").replace("\u2029", "\n")
        for index, piece in enumerate(text.split("\n")):
            if index:
                if self.prefix is not None:
                    marker = _FENCE.match(self.prefix)
                    if marker:
                        if not self.fence:
                            self.fence = marker[1]
                        elif marker[1].startswith(self.fence) and not self.prefix[marker.end():].strip():
                            self.fence = ""
                        self.nesting.clear()
                    elif self.prefix.strip():
                        self.nesting.clear()
                self.prefix, self.style = "", self.base
                cursor.insertText(self.newline, self.base)
            if not piece:
                continue
            if self.prefix is not None:
                before = self.prefix
                line = before + piece
                heading = not self.fence and _HEADING.match(line)
                item = not self.fence and _ITEM.match(line)
                if heading or (item and (self.nesting or len(item[1].expandtabs(4)) < 4)):
                    # Only an ASCII marker can have been appended before the
                    # first body character. Qt positions count UTF-16 units.
                    if before:
                        cursor.setPosition(cursor.position() - len(before), QTextCursor.KeepAnchor)
                    if heading:
                        self.nesting.clear()
                        self.style = QTextCharFormat(self.base)
                        self.style.setFontWeight(650)
                        self.style.setProperty(QTextFormat.FontPixelSize,
                                               round(_SIZES[len(heading[1])-1] * self.zoom / 100))
                        piece = heading[2]
                    else:
                        marker, level = _list_prefix(item, self.nesting)
                        piece = "\u2003" * level + marker + "  " + item[3]
                    self.prefix = None
                elif len(line) > 64:
                    self.prefix = line[:64] if _FENCE.match(line) else None
                    self.nesting.clear()
                else:
                    self.prefix = line
            cursor.insertText(piece, self.style)


def reply_blocks(text, inline, *, zoom=100, indent=0, reply_index=None):
    """Lay out authored blocks, leaving the source for copy and model history intact.

    Only construct tags here. The inline renderer still owns escaping, citations
    and link validation. In particular, never parse HTML returned by it.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks, paragraph = [], []
    fence = ""
    nesting = []

    def px(n):
        return round(n * zoom / 100)

    def flush():
        if paragraph:
            blocks.append(("margin:2px 0 8px %dpx" % indent, inline("\n".join(paragraph))))
            paragraph.clear()

    for line in lines:
        marker = _FENCE.match(line)
        if fence:
            paragraph.append(line)
            if marker and marker[1].startswith(fence) and not line[marker.end():].strip():
                fence = ""
                flush()
            continue
        if marker:
            flush()
            nesting.clear()
            fence = marker[1]
            paragraph.append(line)
            continue
        if not line.strip():
            flush()
            continue
        heading = _HEADING.match(line)
        if heading:
            flush()
            nesting.clear()
            level = len(heading[1])
            size = px(_SIZES[level - 1])
            title = re.sub(r"[ \t]+#+[ \t]*$", "", heading[2])
            top = px(13 if blocks else 3)
            blocks.append((f"margin:{top}px 0 {px(5)}px {indent}px;font-weight:650;font-size:{size}px",
                           inline(title)))
            continue
        item = _ITEM.match(line)
        if item and (nesting or len(item[1].expandtabs(4)) < 4):
            flush()
            bullet, depth = _list_prefix(item, nesting)
            gutter = px(18 if len(bullet) == 1 else 8 * len(bullet) + 7)
            left = indent + px(4 + 18*depth) + gutter
            blocks.append((f"margin:2px 0 {px(5)}px {left}px;text-indent:-{gutter}px",
                           f"<b>{bullet}</b>&nbsp; " + inline(item[3])))
            continue
        nesting.clear()
        paragraph.append(line)
    flush()
    if not blocks:
        return ""
    anchor = f'<a name="reply-actions-{reply_index}"></a>' if reply_index is not None else ""
    return "".join(f'<p style="white-space:pre-wrap;{style}">'
                   + (anchor if i == len(blocks)-1 else "") + body.replace("\n", "<br>") + "</p>"
                   for i, (style, body) in enumerate(blocks))
