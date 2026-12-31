# SPDX-License-Identifier: GPL-3.0-only
"""Local OCR worker. Return a verified point or a short list of labels, never a frame."""
import ctypes
from ctypes.util import find_library
import json
from pathlib import Path
import re
import sys
from time import monotonic
import unicodedata


def _tesseract_library():
    library = find_library("tesseract")
    if not library and sys.platform == "darwin":
        # Finder does not generally inherit Homebrew library search paths.
        for root in ("/opt/homebrew", "/usr/local"):
            candidate = Path(root) / "opt/tesseract/lib/libtesseract.dylib"
            if candidate.is_file():
                return str(candidate)
    return library


def _recognize(data, width, height, stride, mode=3):
    library = _tesseract_library()
    if not library:
        return ""
    tess = ctypes.CDLL(library)
    pointer, integer, chars = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p

    def bind(name, result, *arguments):
        function = getattr(tess, name)
        function.restype = result
        function.argtypes = arguments
        return function

    create = bind("TessBaseAPICreate", pointer)
    initialize = bind("TessBaseAPIInit3", integer, pointer, chars, chars)
    set_page_mode = bind("TessBaseAPISetPageSegMode", None, pointer, integer)
    set_image = bind("TessBaseAPISetImage", None, pointer, chars, integer, integer, integer, integer)
    set_resolution = bind("TessBaseAPISetSourceResolution", None, pointer, integer)
    read_tsv = bind("TessBaseAPIGetTsvText", pointer, pointer, integer)
    free_text = bind("TessDeleteText", None, pointer)
    destroy = bind("TessBaseAPIDelete", None, pointer)
    api = create()
    if not api:
        return ""
    try:
        if initialize(api, None, b"eng") != 0:
            return ""
        set_page_mode(api, mode)
        set_image(api, data, width, height, 1, stride)
        set_resolution(api, 100)
        text = read_tsv(api, 0)
        if not text:
            return ""
        try:
            return ctypes.string_at(text).decode("utf-8")
        finally:
            free_text(text)
    finally:
        destroy(api)


def _words(text):
    return unicodedata.normalize("NFKC", text).casefold().split()


def _lines(tsv):
    lines = {}
    for row in tsv.splitlines():
        fields = row.split("\t", 11)
        if len(fields) == 12 and fields[0] == "5":
            lines.setdefault(tuple(fields[1:5]), []).append(fields)

    return lines.values()


def locate(tsv, phrase, width, height):
    """Require one whole, confident OCR line, including its original punctuation."""
    target = _words(phrase)
    if not target:
        return None
    candidate = None
    for words in _lines(tsv):
        line = _words(" ".join(word[11] for word in words))
        if line != target:
            continue
        if candidate or not all(float(word[10]) >= 65 for word in words):
            return None
        boxes = [tuple(map(int, word[6:10])) for word in words]
        if any(w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height for x, y, w, h in boxes):
            return None
        left = min(x for x, y, w, h in boxes)
        top = min(y for x, y, w, h in boxes)
        right = max(x + w for x, y, w, h in boxes)
        bottom = max(y + h for x, y, w, h in boxes)
        candidate = (round(500 * (left + right) / width), round(500 * (top + bottom) / height))
    return candidate


# Look for the clear margins above and below dark button text. A light
# button can sit on a dark canvas, or be a flat tint on a brighter canvas.
_LIGHT_RUN = re.compile(rb"(?<=[\x00-\x7f])[\xb0-\xff]{26,720}(?=[\x00-\x7f])|([\xb0-\xe7])\1{25,}")


def _contrasting_side(data, stride, start, end, edge, inside):
    outside = data[stride*start+edge:stride*(end+1)+edge:stride]
    if max(outside) < 128:
        return True
    margin = data[stride*start+inside:stride*(end+1)+inside:stride]
    return min(outside) >= max(margin) + 24


def _light_controls(data, width, height, stride):
    spans = {}
    for y in range(0, height, 4):
        for match in _LIGHT_RUN.finditer(data[y*stride:y*stride+width]):
            if match.start() == 0 or match.end() == width or match.end() - match.start() > 720:
                continue
            if len(spans) > 512:
                return []
            spans.setdefault(match.span(), []).append(y)
    boxes = []
    for (left, right), rows in spans.items():
        # Separate vertically stacked buttons. Both side margins must stay
        # light throughout the line, even where the text breaks the run.
        start = prev = rows[0]
        for y in rows[1:] + [None]:
            if (y is None or y - prev > 150 or
                    any(min(data[stride*prev+x:stride*y+x:stride]) < 176 for x in (left+2, right-3))):
                w, h = right-left, prev-start+1
                if (17 <= h <= 150 and 1.4*h <= w <= 14*h and
                        _contrasting_side(data, stride, start, prev, left-1, left+2) and
                        _contrasting_side(data, stride, start, prev, right, right-3)):
                    boxes.append((left, start, w, h))
                start = y
            prev = y
    return boxes


def _bounds(words):
    boxes = [tuple(map(int, word[6:10])) for word in words]
    return (min(x for x, y, w, h in boxes), min(y for x, y, w, h in boxes),
            max(x+w for x, y, w, h in boxes), max(y+h for x, y, w, h in boxes))


def control_text(data, width, height, stride):
    """Retry solid buttons the layout pass treated as graphics or clipped."""
    tsv = _recognize(data, width, height, stride)
    rows = tsv.splitlines()
    boxes, words = set(), {}
    for idx, row in enumerate(rows):
        fields = row.split("\t", 11)
        if len(fields) != 12 or fields[0] != "5":
            continue
        x, y, w, h = map(int, fields[6:10])
        if fields[11].strip():
            words[idx] = fields
        elif (18 <= h <= 150 and 1.4 * h <= w <= min(720, 14 * h)
              and 0 <= x <= width - w and 0 <= y <= height - h):
            boxes.add((x, y, w, h))
    light = set(_light_controls(data, width, height, stride))
    # Keep fallback work bounded on heavily decorated desktops.
    if len(boxes) > 12 or len(light) > 12:
        return tsv
    # Tesseract sometimes reports the very same button as a blank graphic.
    # Scan it once, without merging genuinely distinct duplicate labels.
    boxes = {box for box in boxes if not any(
        box[0] <= x+w//2 < box[0]+box[2] and box[1] <= y+h//2 < box[1]+box[3]
        for x, y, w, h in light)} | light
    if len(boxes) > 12:
        return tsv
    extra = []
    for idx, box in enumerate(sorted(boxes)):
        x, y, w, h = box
        inside = {i: word for i, word in words.items()
                  if x <= int(word[6]) + int(word[8])/2 < x+w
                  and y <= int(word[7]) + int(word[9])/2 < y+h}
        if inside:
            line = {tuple(word[1:5]) for word in inside.values()}
            if (box not in light or len(line) != 1
                    or any(tuple(word[1:5]) in line for i, word in words.items() if i not in inside)
                    or any(float(word[10]) < 65 for word in inside.values())):
                continue
            # A fully covered line needs no second pass. Look for ink beyond
            # both glyph margins, excluding a couple of antialiasing pixels.
            l, t, r, b = _bounds(inside.values())
            if not (x <= l < r <= x+w and y <= t < b <= y+h):
                continue
            if not any(min(data[j*stride+x:j*stride+max(x, l-2)] +
                           data[j*stride+min(x+w, r+2):j*stride+x+w], default=255) < 128
                       for j in range(t, b)):
                continue
        crop = b"".join(data[j*stride+x:j*stride+x+w] for j in range(y, y+h))
        if box in light and min(crop) >= 128:
            continue
        retry = []
        for row in _recognize(crop, w, h, w, mode=7).splitlines():
            fields = row.split("\t", 11)
            if len(fields) == 12 and fields[0] == "5" and fields[11].strip():
                cx, cy, cw, ch = map(int, fields[6:10])
                if not (0 <= cx < cx+cw <= w and 0 <= cy < cy+ch <= h):
                    retry = []
                    break
                fields[1] = f"control{idx}"
                fields[6] = str(x + cx)
                fields[7] = str(y + cy)
                retry.append(fields)
        if inside:
            # Replace a clipped line only with one confident line that covers
            # every original word and extends into previously missed ink.
            if (not retry or len({tuple(f[1:5]) for f in retry}) != 1
                    or any(float(f[10]) < 65 for f in retry)):
                continue
            left, top, right, bottom = _bounds(retry)
            if not (left <= l+2 and top <= t+2 and right >= r-2 and bottom >= b-2
                    and right-left >= r-l+4):
                continue
            for i in inside:
                rows[i] = ""
        extra.extend("\t".join(fields) for fields in retry)
    return "\n".join([*rows, *extra])


MAX_LABELS = 20
MAX_LABEL_LENGTH = 80
MAX_LABEL_CHARS = 650


def _readable_lines(tsv, width, height):
    """Retain only complete lines, in screen order. Geometry stays local."""
    candidates = []
    for words in _lines(tsv):
        text = " ".join(" ".join(w[11] for w in words).split())
        if not text or len(text) > MAX_LABEL_LENGTH or not text.isprintable():
            continue
        try:
            if not all(75 <= float(w[10]) <= 100 for w in words):
                continue
            if any(int(w[8]) <= 0 or int(w[9]) <= 0 for w in words):
                continue
            left, top, right, bottom = _bounds(words)
        except ValueError:
            continue
        if 0 <= left < right <= width and 0 <= top < bottom <= height:
            candidates.append((top, left, text))
    return [text for top, left, text in sorted(candidates)]


def _small_toolbar_labels(data, width, height, stride, sparse, started):
    """Read-only retry for tiny text that a sparse pass merged with icons."""
    centers = set()
    for words in _lines(sparse):
        for word in words:
            try:
                y, h = int(word[7]), int(word[9])
            except ValueError:
                continue
            if 7 <= h <= 22 and word[11].strip():
                centers.add(y+h//2)
    # OCR coordinates are only hints for a few bands. Neither they nor the
    # enlarged text runs are returned as clickable locations.
    previous, retries = -20, 0
    for center in sorted(centers)[:12]:
        if center-previous < 12 or center < 12 or center+12 > height:
            continue
        previous = center
        rows = [data[j*stride:j*stride+width] for j in range(center-9, center+9)]
        spans = []
        for x, column in enumerate(zip(*rows)):
            if max(column)-min(column) < 27:
                continue
            if not spans or x-spans[-1][1] >= 6:
                spans.append([x, x+1])
            else:
                spans[-1][1] = x+1
        for left, right in spans:
            if not 30 <= right-left <= 640:
                continue
            if retries >= 4 or monotonic()-started >= 1.25:
                return
            retries += 1
            w = 2*(right-left)
            enlarged = bytearray(w*48)
            for i, y in enumerate(range(center-12, center+12)):
                row = data[y*stride+left:y*stride+right]
                line = bytearray(w)
                line[::2] = line[1::2] = row
                enlarged[2*i*w:2*(i+1)*w] = line*2
            tsv = _recognize(bytes(enlarged), w, 48, w, mode=7)
            found = _readable_lines(tsv, w, 48)
            if len(found) != 1 or sum(c.isalpha() for c in found[0]) < 3:
                continue
            recognized = list(_lines(tsv))
            if len(recognized) == 1 and all(float(word[10]) >= 85 for word in recognized[0]):
                left_edge, _, right_edge, _ = _bounds(recognized[0])
                if left_edge <= 4 and right_edge >= w-4:
                    yield found[0]


def read_labels(data, width, height, stride):
    """Context for a local text model. This list is never used to authorize a click."""
    started = monotonic()
    text = control_text(data, width, height, stride)
    lines = _readable_lines(text, width, height)
    # Reserve time for a sparse pass and limited retries on small text.
    if len(lines) < 3 and monotonic() - started < 1.0:
        sparse = _recognize(data, width, height, stride, mode=11)
        lines.extend(_readable_lines(sparse, width, height))
        if not any(sum(c.isalpha() for c in line) >= 3 for line in lines):
            lines.extend(_small_toolbar_labels(data, width, height, stride, sparse, started))
    labels, seen = [], set()
    remaining = MAX_LABEL_CHARS
    for line in lines:
        key = tuple(_words(line))
        cost = len(line) + bool(labels)
        if key in seen or cost > remaining:
            continue
        seen.add(key)
        labels.append(line)
        remaining -= cost
        if len(labels) >= MAX_LABELS:
            break
    return labels


# KRunner's focused search field and highlighted result have flat, outlined
# horizontal edges. Find both rectangles before doing OCR. A desktop-wide
# search for the title could hit the query field, a document or Live itself.
_RUNNER_EDGE = re.compile(rb"(.)\1{159,}", re.DOTALL)


def _runner_lists(data, width, height, stride):
    edges, boxes = {}, []
    for y in range(1, height-1):
        line = data[y*stride:y*stride+width]
        for run in _RUNNER_EDGE.finditer(line):
            left, right = run.span()
            center = y*stride + (left+right)//2
            border = data[center]
            if border == data[center-stride]:
                continue
            # A scaled border can span several rows or be antialiased.
            below = center+stride
            while below < min(len(data), center+4*stride) and data[below] == border:
                below += stride
            if below >= len(data) or (border-data[center-stride])*(border-data[below]) <= 0:
                continue
            top = max(edges.get((x, r), -1) for x in (left-1, left, left+1)
                      for r in (right-1, right, right+1))
            edges[left, right] = y
            if top < 0:
                continue
            size = y-top+(below-center)//stride
            if 16 <= size <= 120 and 6*size <= right-left <= 34*size:
                boxes.append((left, right, top, size))
                if len(boxes) > 64:
                    return []
    # The narrower search field is centered immediately above the selected row.
    return [(left, right, y, h) for left, right, y, h in boxes if any(
        0 < y-(t+s) < h/2 and .65*h <= s <= 1.2*h and abs(a+b-left-right) < h
        and .55*(right-left) < b-a < .92*(right-left) for a, b, t, s in boxes)]


def _runner_text(data, stride, left, right, top, height):
    """Enlarge one isolated text run for the English OCR engine."""
    pad = height//8
    rows = []
    for y in range(top+pad, top+height-pad):
        row = data[y*stride+left-pad:y*stride+right+pad]
        doubled = bytearray(2*len(row))
        doubled[::2] = doubled[1::2] = row
        rows.append(doubled*2)
    w = 2*(right-left+2*pad)
    lines = list(_lines(_recognize(b"".join(rows), w, len(rows)*2, w, mode=7)))
    try:
        if len(lines) != 1 or not all(75 <= float(word[10]) <= 100 for word in lines[0]):
            return None
        x1, y1, x2, y2 = _bounds(lines[0])
    except ValueError:
        return None
    # Reject a recognized prefix if the decoder missed trailing ink.
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= len(rows)*2) or x1 > 2*pad+4 or x2 < w-2*pad-4:
        return None
    return _words(" ".join(word[11] for word in lines[0]))


def app_result(data, width, height, stride, name):
    """Return the unique full application title below KRunner's search field."""
    if (not isinstance(name, str) or not name.isprintable() or not name.strip() or len(name) > 80
            or width <= 0 or height <= 0 or stride < width or len(data) != stride*height):
        return None
    lists = _runner_lists(data, width, height, stride)
    if len(lists) != 1:
        return None
    left, right, top, size = lists[0]
    pad = size//8
    background = data[(top-max(1, size//16))*stride+left]
    target, candidate = _words(name), None
    for index in range(10):
        y = top + index*size
        if y+size > height or (index and data[(y+size//2)*stride+left] != background):
            break
        # Large spaces separate the category, icon, title and lighter
        # description. Ordinary spaces within a multiword title are smaller.
        rows = [data[j*stride+left:j*stride+right] for j in range(y+pad, y+size-pad)]
        ink = [max(abs(p-row[pad]) for p, row in zip(column, rows)) for column in zip(*rows)]
        groups = []
        for x in range(pad, len(ink)-pad):
            contrast = ink[x]
            if contrast < 26:
                continue
            if not groups or x-groups[-1][1] > size*.21:
                groups.append([x, x+1])
            else:
                groups[-1][1] = x+1
        if not groups:
            break
        if index == 0:
            if len(groups) < 3:
                return None
            a, b = groups.pop(0)
            if a < pad or _runner_text(data, stride, left+a, left+b, y, size) != ["applications"]:
                return None
            icon, title = groups[0][0], groups[1][0]
        if len(groups) < 2:
            return None
        a, b = groups.pop(0)
        if not (.3*size <= b-a <= size and abs(a-icon) <= pad and abs(groups[0][0]-title) <= pad):
            return None
        start, end = groups[0]
        if start < pad or groups[-1][1]+pad > len(ink):
            return None
        for a, b in groups[1:]:
            # Never drop a same-weight suffix such as an edition name.
            if max(ink[a:-pad]) <= .83*max(ink[start:end]):
                break
            end = b
        words = _runner_text(data, stride, left+start, left+end, y, size)
        if not words:
            return None
        if words == target:
            if candidate:
                return None
            candidate = (round(500*(2*left+start+end)/width), round(500*(2*y+size)/height))
    else:
        return None
    return candidate


def main():
    stream = sys.stdin.buffer
    width, height, stride, phrase = json.loads(stream.readline())
    data = stream.read()
    if width <= 0 or height <= 0 or stride < width or len(data) != stride * height:
        return None
    if phrase is None:
        return read_labels(data, width, height, stride)
    if isinstance(phrase, dict):
        return app_result(data, width, height, stride, phrase["app_result"]) if set(phrase) == {"app_result"} else None
    return locate(control_text(data, width, height, stride), phrase, width, height)


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except (AttributeError, OSError, ValueError, TypeError):
        print("null")
