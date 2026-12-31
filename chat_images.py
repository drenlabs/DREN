# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Portable, bounded raster attachments for the chat UI and transports."""
from __future__ import annotations

import base64
import binascii
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PySide6.QtGui import QImage, QImageReader
from model_settings import MAX_CHAT_BYTES


MAX_IMAGES = 4
MAX_IMAGE_EDGE = 2048
MAX_ATTACHMENTS_BYTES = 2 * 1024**2
SESSION_MAX_BYTES = MAX_CHAT_BYTES
MAX_SOURCE_BYTES = 20 * 1024**2
MAX_SOURCE_PIXELS = 32 * 1024**2
MAX_SOURCE_EDGE = 16384
_FORMATS = {b"png", b"jpeg", b"jpg", b"webp"}
_MIMES = {"image/png", "image/jpeg", "image/webp"}


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ValueError("Image names must contain 1–200 characters.")
    # Names are display labels, never paths to open when restoring a session.
    return " ".join(value.split())


def _check_dimensions(width, height):
    if (width <= 0 or height <= 0 or max(width, height) > MAX_SOURCE_EDGE
            or width * height > MAX_SOURCE_PIXELS):
        raise ValueError("Image dimensions exceed the 32-megapixel / 16,384-pixel input limit.")


def _is_animated_png(raw):
    # Qt's PNG reader can silently decode only the first frame of an APNG.
    # Its animation control chunk must precede the first image-data chunk.
    offset = 8
    while offset + 12 <= len(raw):
        kind = raw[offset + 4:offset + 8]
        if kind == b"acTL":
            return True
        if kind == b"IDAT":
            break
        offset += 12 + int.from_bytes(raw[offset:offset + 4], "big")
    return False


def _decode(raw, mime=None):
    if not raw or len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("Choose a PNG, JPEG or WebP image up to 20 MiB.")
    buffer = QBuffer()
    buffer.setData(QByteArray(raw))
    buffer.open(QIODevice.ReadOnly)
    reader = QImageReader(buffer)
    reader.setDecideFormatFromContent(True)
    reader.setAutoTransform(True)
    image_format = bytes(reader.format()).lower()
    if image_format not in _FORMATS:
        raise ValueError("Choose a decodable PNG, JPEG or WebP image.")
    actual_mime = {b"png": "image/png", b"jpeg": "image/jpeg", b"jpg": "image/jpeg", b"webp": "image/webp"}[image_format]
    if mime is not None and mime != actual_mime:
        raise ValueError("Image attachment type does not match its embedded bytes.")
    size = reader.size()
    _check_dimensions(size.width(), size.height())
    if (image_format == b"png" and _is_animated_png(raw)) or (reader.supportsAnimation() and reader.imageCount() != 1):
        raise ValueError("Animated images are not supported; choose a still PNG, JPEG or WebP image.")
    image = reader.read()
    if image.isNull():
        raise ValueError("The image could not be decoded: " + reader.errorString())
    return image


def image_from_data(image, name="Pasted image"):
    """Return a self-contained PNG attachment; preserve diagrams losslessly."""
    name = _name(name)
    if not isinstance(image, QImage) or image.isNull():
        raise ValueError("The clipboard does not contain a valid raster image.")
    _check_dimensions(image.width(), image.height())
    if max(image.width(), image.height()) > MAX_IMAGE_EDGE:
        image = image.scaled(MAX_IMAGE_EDGE, MAX_IMAGE_EDGE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    image = image.convertToFormat(QImage.Format_RGBA8888)
    buffer = QBuffer()
    buffer.open(QIODevice.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise ValueError("The image could not be encoded as PNG.")
    raw = bytes(buffer.data())
    if len(raw) > MAX_ATTACHMENTS_BYTES:
        raise ValueError("Image exceeds the 2 MiB attachment budget after resizing; crop or simplify the image.")
    return {"name": name, "data": base64.b64encode(raw).decode("ascii"), "mime": "image/png",
            "width": image.width(), "height": image.height()}


def load_image(path):
    """Read only an explicitly selected local file, never session-supplied paths."""
    path = Path(path)
    if not path.is_file():
        raise ValueError("Choose a local PNG, JPEG or WebP image file.")
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("Image files are limited to 20 MiB; crop or resize the image first.")
    # Bound the read too, in case the file grows after stat().
    with path.open("rb") as handle:
        raw = handle.read(MAX_SOURCE_BYTES + 1)
    return image_from_data(_decode(raw), path.name)


def normalize_attachments(items):
    """Validate embedded bytes and return canonical attachments, without I/O."""
    if not isinstance(items, list) or len(items) > MAX_IMAGES:
        raise ValueError("Attach at most four PNG, JPEG or WebP images per message.")
    clean, total = [], 0
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get("data"), str)
                or not isinstance(item.get("mime"), str) or item["mime"] not in _MIMES):
            raise ValueError("Invalid embedded image attachment; local file paths are not portable attachments.")
        name = _name(item.get("name"))
        data = item["data"]
        if len(data) > ((MAX_ATTACHMENTS_BYTES + 2) // 3) * 4:
            raise ValueError("Embedded image exceeds the 2 MiB attachment budget; crop or remove an image.")
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("Invalid base64 image attachment.") from error
        image = _decode(raw, item["mime"])
        if any(type(item.get(key)) is not int or item[key] != actual
               for key, actual in (("width", image.width()), ("height", image.height()))):
            raise ValueError("Image attachment dimensions do not match its embedded pixels.")
        attachment = image_from_data(image, name)
        total += len(base64.b64decode(attachment["data"]))
        if total > MAX_ATTACHMENTS_BYTES:
            raise ValueError("Images exceed the 2 MiB total attachment budget; crop or remove an image.")
        clean.append(attachment)
    return clean


def attachment_images(items):
    """Return Ollama's base64 image array after validating portable attachments."""
    return [item["data"] for item in normalize_attachments(items)]
