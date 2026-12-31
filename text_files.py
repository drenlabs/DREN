# SPDX-License-Identifier: GPL-3.0-only
"""Identify Unicode text before checking for binary controls."""
import codecs
import re
from typing import NamedTuple


class TextEncoding(NamedTuple):
    codec: str = "utf-8"
    bom: bytes = b""

    def encode(self, text):
        try:
            return self.bom + text.encode(self.codec)
        except UnicodeEncodeError as error:
            raise ValueError(f"The replacement contains characters that {self.codec} cannot store.") from error


# Test the longest byte-order marks first: UTF-32 LE starts with the UTF-16 LE mark.
_MARKED = (
    TextEncoding("utf-32-le", codecs.BOM_UTF32_LE), TextEncoding("utf-32-be", codecs.BOM_UTF32_BE),
    TextEncoding("utf-16-le", codecs.BOM_UTF16_LE), TextEncoding("utf-16-be", codecs.BOM_UTF16_BE),
    TextEncoding("utf-8", codecs.BOM_UTF8),
)
SAMPLE_BYTES = 8192
_BINARY_CONTROLS = re.compile(r"[\0-\x08\x0e-\x1a\x1c-\x1f\x7f]")
_ANSI_COLOR = re.compile(r"\x1b\[[\d:;]*m")
_ASCII_TEXT = re.compile(rb"[\t-\r\x20-\x7e]")


def text_encoding(prefix, size):
    for encoding in _MARKED:
        if prefix.startswith(encoding.bom):
            return encoding
    if b"\0" in prefix:
        # Without a BOM, require repeated ASCII text in aligned wide code units.
        for width in (4, 2):
            if size % width:
                continue
            sample = prefix[:len(prefix) // width * width]
            for order in ("le", "be"):
                letter = 0 if order == "le" else width - 1
                lane = sample[letter::width]
                if len(lane) < 2 or len(_ASCII_TEXT.findall(lane)) < len(lane) * .65:
                    continue
                padding = [sample[i::width] for i in range(width) if i != letter]
                if all(column.count(0) >= len(lane) * .65 for column in padding):
                    return TextEncoding(f"utf-{8 * width}-{order}")
    return TextEncoding()


def legacy_text_encoding(sample):
    # A Windows-1252 fallback needs positive evidence of prose. A single bad
    # UTF-8 byte or arbitrary high-bit payload is not sufficient evidence.
    if (len(sample) >= 3 and b"\0" not in sample and re.search(rb"[a-zA-Z]{2}", sample)
            and len(_ASCII_TEXT.findall(sample)) >= len(sample) * .55):
        return TextEncoding("cp1252")
    return None


def decode_text(data, encoding, *, strip_bom=False):
    if strip_bom and encoding.bom:
        data = memoryview(data)[len(encoding.bom):]
    try:
        text = codecs.decode(data, encoding.codec, "strict")
    except UnicodeDecodeError as error:
        raise ValueError(f"Invalid {encoding.codec.upper()} text at byte {error.start + 1:,}.") from error
    if _BINARY_CONTROLS.search(text):
        raise ValueError("The file contains binary control characters.")
    return text


def read_text_bytes(data):
    sample = data[:SAMPLE_BYTES]
    encoding = text_encoding(sample, len(data))
    try:
        return decode_text(data, encoding, strip_bom=True), encoding
    except ValueError as error:
        if encoding != TextEncoding() or not isinstance(error.__cause__, UnicodeDecodeError):
            raise
        fallback = legacy_text_encoding(sample)
        if fallback is None:
            raise
        return decode_text(data, fallback), fallback


def document_plaintext(text):
    """Terminal colors and printed-page separators are formatting in text exports."""
    if "\x1b" in text:
        text = _ANSI_COLOR.sub("", text)
    return text.replace("\f", "\n").replace("\v", "\n")
