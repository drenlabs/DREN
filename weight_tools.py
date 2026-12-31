# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Inert requests for the GUI-owned, loaded-model tensor editor."""
from __future__ import annotations
import copy


def definition(name, title, description, properties, required=(), confirm=False):
    descriptions = {
        "tensor": "Exact parameter name returned by List live weights.",
        "model_id": "Loaded-model session identity from the latest weight result.",
        "offset": "Zero-based parameter-list offset." if name == "weights_list" else "Zero-based flattened tensor index.",
        "limit": "Maximum number of tensor names returned.",
        "filter": "Match this text within tensor names.",
        "count": "Number of numerical values to read.",
        "expected_slice_id": "Exact slice identity from the latest read; changes invalidate this token.",
        "values": "Finite numerical replacements, in the same order and count as the inspected slice.",
    }
    properties = {key: {"title": key.replace("_", " ").capitalize(),
                        "description": descriptions[key], **schema} for key, schema in properties.items()}
    return {"type": "function", "function": {"name": name, "title": title,
        "category": "Weights", "description": description, "requires_confirmation": confirm,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(required), "additionalProperties": False}}}


TENSOR = {"type": "string", "maxLength": 512, "minLength": 1, "title": "Exact tensor name"}
TOKEN = {"type": "string", "maxLength": 128, "minLength": 1}
OFFSET = {"type": "integer", "minimum": 0, "maximum": 2**53-1, "default": 0}
WEIGHT_TOOL_DEFINITIONS = (
    definition("weights_list", "List live weights", "List parameter tensors in DREN's loaded local model. No download or load is performed.", {
        "filter": {"type": "string", "maxLength": 256, "default": ""},
        "offset": OFFSET, "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 30}}),
    definition("weights_read", "Read live weight values", "Read actual floating-point parameter values by flat offset. Returns a model identity and slice identity required for edits. Packed quantized tensors are not directly editable.", {
        "tensor": TENSOR, "offset": OFFSET,
        "count": {"type": "integer", "minimum": 1, "maximum": 512, "default": 32}}, ("tensor",)),
    definition("weights_edit", "Propose live weight values", "Propose exact numerical replacements for a slice read with weights_read. DREN displays before/after values and requires human approval. Applies only to the loaded model between responses; source files stay unchanged. Editing numbers does not establish model quality.", {
        "model_id": TOKEN, "tensor": TENSOR, "offset": OFFSET, "expected_slice_id": TOKEN,
        "values": {"type": "array", "minItems": 1, "maxItems": 512, "items": {"type": "number"}}},
        ("model_id", "tensor", "offset", "expected_slice_id", "values"), True),
    definition("weights_undo", "Undo a live weight edit", "Request human approval to restore the most recent live tensor edit in the current loaded-model session.", {
        "model_id": TOKEN}, ("model_id",), True),
)
WEIGHT_TOOL_NAMES = tuple(item["function"]["name"] for item in WEIGHT_TOOL_DEFINITIONS)


def execute_weight_tool(name, arguments, context):
    if name not in WEIGHT_TOOL_NAMES:
        raise ValueError("Unknown live weight tool.")
    if not context.get("live_weights_available"):
        raise ValueError("Load a local model in DREN before inspecting or editing its live weights.")
    return {"status": "requires_live_weights", "request": {"name": name, "arguments": copy.deepcopy(arguments)}}
