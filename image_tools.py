# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Local raster inspection, editing and drawing for DREN's tool registry."""
from __future__ import annotations

from collections import Counter
from io import BytesIO
import os
from pathlib import Path
import re
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from uuid import uuid4

from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps

from runtime_paths import state_dir


MAX_BYTES = 32 * 1024**2
MAX_PIXELS = 16 * 1024**2
MAX_EDGE = 8192


def _integer(title, low, high, default, description=""):
    return {"type": "integer", "title": title, "minimum": low, "maximum": high, "default": default,
            "description": description or f"{title}, from {low} to {high}."}


def _definition(name, title, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "title": title, "category": "Images", "description": description,
        "requires_confirmation": False, "parameters": {"type": "object", "properties": properties or {},
        "required": list(required), "additionalProperties": False},
    }}


COLOR = {"type": "string", "title": "Color", "description": "Hex RGB or RGBA color.",
         "minLength": 4, "maxLength": 9}
LAYER = {"type": "object", "required": ["shape", "x", "y", "color"], "additionalProperties": False,
         "properties": {
             "shape": {"type": "string", "enum": ["rectangle", "ellipse", "line", "text"]},
             "x": _integer("Left", 0, 4095, 0), "y": _integer("Top", 0, 4095, 0),
             "x2": _integer("End X", 0, 4095, 100), "y2": _integer("End Y", 0, 4095, 100),
             "color": COLOR, "text": {"type": "string", "minLength": 1, "maxLength": 160},
             "size": _integer("Font size or line width", 1, 128, 18),
         }}
IMAGE_TOOL_DEFINITIONS = (
    _definition("image_inspect", "Inspect image", "Read dimensions, format, transparency and sampled colors from the image selected in AI tools."),
    _definition("image_transform", "Edit image", "Edit the image selected in AI tools and save a new PNG. Resize preserves proportions using the requested width. Upscale uses Lanczos resampling. Crop uses the rectangle in pixels.", {
        "operation": {"type": "string", "title": "Edit", "description": "Select one image operation.", "enum": [
            "resize", "upscale_2x", "crop", "rotate_clockwise", "rotate_counterclockwise", "flip_horizontal"]},
        "width": _integer("Width (px)", 1, MAX_EDGE, 512, "Output width for resizing, or width of the crop rectangle."), "height": _integer("Height (px)", 1, MAX_EDGE, 512, "Height of the crop rectangle."),
        "left": _integer("Left (px)", 0, MAX_EDGE - 1, 0, "Distance from the image’s left edge to the crop rectangle."), "top": _integer("Top (px)", 0, MAX_EDGE - 1, 0, "Distance from the image’s top edge to the crop rectangle."),
    }, ["operation"]),
    _definition("image_draw", "Draw image", "Render a PNG from ordered shapes and text. Coordinates are pixels from the top left. For lines, ellipses and rectangles supply x2 and y2; for text supply text. Later layers draw over earlier ones.", {
        "width": _integer("Canvas width (px)", 1, 4096, 512), "height": _integer("Canvas height (px)", 1, 4096, 512),
        "background": {**COLOR, "title": "Background", "default": "#ffffff"},
        "layers": {"type": "array", "title": "Layers", "description": "Drawing commands in back-to-front order.", "items": LAYER, "minItems": 1, "maxItems": 64,
                   "default": [{"shape": "ellipse", "x": 96, "y": 96, "x2": 416, "y2": 416, "color": "#5845aa"}]},
    }, ["layers"]),
)
IMAGE_TOOL_NAMES = tuple(item["function"]["name"] for item in IMAGE_TOOL_DEFINITIONS)


def _check_size(width, height):
    if min(width, height) <= 0 or max(width, height) > MAX_EDGE or width * height > MAX_PIXELS:
        raise ValueError("Images must fit within 16 megapixels and 8,192 pixels per side.")


def _selected(context):
    chosen = context.get("image_input")
    if not isinstance(chosen, str) or not chosen:
        raise ValueError("Choose a PNG, JPEG or WebP image in AI tools first.")
    path = Path(chosen)
    try:
        if not path.is_file():
            raise ValueError("Choose a regular local image file.")
        with path.open("rb") as handle:
            info = os.fstat(handle.fileno())
            if not S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
                raise ValueError("Choose a regular image file up to 32 MiB.")
            data = handle.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("Choose an image up to 32 MiB.")
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as source:
            _check_size(*source.size)
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Choose a still image.")
            image = ImageOps.exif_transpose(source).convert("RGBA")
            image.info.clear()
            return image, source.format
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError("The selected image could not be decoded within the image limits.") from error


def _gallery():
    root = state_dir() / "image-gallery"
    if root.is_symlink():
        raise ValueError("The image gallery must be a local directory.")
    return root


def gallery_file(image_id):
    if not isinstance(image_id, str) or not re.fullmatch(r"[0-9a-f]{32}", image_id):
        raise ValueError("Invalid gallery image ID.")
    file = _gallery() / (image_id + ".png")
    if file.is_symlink() or not file.is_file():
        raise ValueError("This gallery image is unavailable.")
    return file


def _check_cancelled(context):
    event = context.get("_cancel_event")
    if event is not None and event.is_set():
        raise ValueError("Image operation stopped.")


def save_gallery_image(image, context):
    """Publish a complete new PNG and return portable metadata for chat and preview."""
    _check_cancelled(context)
    _check_size(*image.size)
    gallery = _gallery()
    gallery.mkdir(mode=0o700, parents=True, exist_ok=True)
    image_id = uuid4().hex
    file = gallery / (image_id + ".png")
    temp = NamedTemporaryFile(prefix=".drawing-", dir=gallery, delete=False)
    try:
        with temp:
            image.save(temp, "PNG")
        _check_cancelled(context)
        # Publish by creating a new name. Existing results cannot be overwritten.
        os.link(temp.name, file)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return {"image_id": image_id, "format": "PNG", "width": image.width, "height": image.height}

def _inspect(image, fmt):
    sample = image.copy()
    sample.thumbnail((80, 80), Image.Resampling.NEAREST)
    colors = Counter(rgb[:3] for rgb in sample.get_flattened_data() if rgb[3])
    return {"format": fmt, "width": image.width, "height": image.height,
            "transparent_pixels": image.getextrema()[3][0] < 255,
            "sampled_colors": ["#%02x%02x%02x" % rgb for rgb, _ in colors.most_common(5)]}


def _transform(image, args):
    op = args["operation"]
    if op == "crop":
        if "width" not in args or "height" not in args:
            raise ValueError("Crop requires a width and height.")
        x, y = args.get("left", 0), args.get("top", 0)
        right, bottom = x + args["width"], y + args["height"]
        if right > image.width or bottom > image.height:
            raise ValueError("The crop must fit inside the selected image.")
        return image.crop((x, y, right, bottom))
    if op in {"resize", "upscale_2x"}:
        if op == "resize" and "width" not in args:
            raise ValueError("Resize requires a width.")
        width = image.width * 2 if op == "upscale_2x" else args["width"]
        height = max(1, round(image.height * width / image.width))
        _check_size(width, height)
        return image.resize((width, height), Image.Resampling.LANCZOS)
    transpose = {"rotate_clockwise": Image.Transpose.ROTATE_270, "rotate_counterclockwise": Image.Transpose.ROTATE_90,
                 "flip_horizontal": Image.Transpose.FLIP_LEFT_RIGHT}
    return image.transpose(transpose[op])


def _color(value):
    if not re.fullmatch(r"#(?:[a-fA-F0-9]{3,4}|[a-fA-F0-9]{6}|[a-fA-F0-9]{8})", value):
        raise ValueError("Use a hex color such as #ee5599 or #00000000.")
    return ImageColor.getcolor(value, "RGBA")


def _draw(args, context):
    size = args.get("width", 512), args.get("height", 512)
    image = Image.new("RGBA", size, _color(args.get("background", "#ffffff")))
    draw = ImageDraw.Draw(image)
    for layer in args["layers"]:
        _check_cancelled(context)
        pos = layer["x"], layer["y"]
        shape, ink = layer["shape"], _color(layer["color"])
        if pos[0] >= image.width or pos[1] >= image.height:
            raise ValueError("Layer coordinates must fall inside the canvas.")
        if shape == "text":
            if not layer.get("text"):
                raise ValueError("A text layer needs text.")
            font = ImageFont.load_default(size=layer.get("size", 18))
            draw.text(pos, layer["text"], fill=ink, font=font)
            continue
        if "x2" not in layer or "y2" not in layer:
            raise ValueError("Each line, ellipse or rectangle needs x2 and y2.")
        end = layer["x2"], layer["y2"]
        if end[0] >= image.width or end[1] >= image.height:
            raise ValueError("Layer coordinates must fall inside the canvas.")
        if shape == "line":
            draw.line((pos, end), fill=ink, width=layer.get("size", 1))
        else:
            if end[0] < pos[0] or end[1] < pos[1]:
                raise ValueError("The second corner must lie below and to the right of the first.")
            if shape == "ellipse":
                draw.ellipse((pos, end), fill=ink)
            else:
                draw.rectangle((pos, end), fill=ink)
    return image


def execute_image_tool(name, arguments, context):
    _check_cancelled(context)
    if name == "image_draw":
        return save_gallery_image(_draw(arguments, context), context)
    image, fmt = _selected(context)
    if name == "image_inspect":
        return _inspect(image, fmt)
    if name == "image_transform":
        return save_gallery_image(_transform(image, arguments), context)
    raise ValueError("Unknown image tool.")
