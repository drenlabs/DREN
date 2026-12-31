# SPDX-License-Identifier: GPL-3.0-only
"""Request-sized windows for local models. No model or telemetry probes here."""
from dataclasses import replace
import hashlib
from pathlib import Path
import re

from PySide6.QtCore import QSettings

from harness_context import DEFAULT_CONTEXT
from model_settings import MAX_CONTEXT
from swarm_capacity import UNKNOWN_CONTEXT, calculate


def preference_key(name, path="", endpoint=""):
    identity = "checkpoint:" + str(path) if path else "ollama:" + endpoint.rstrip("/") + "/" + name
    return "modelWindows/" + hashlib.sha256(identity.encode()).hexdigest() + "/auto"


def enabled(name, path="", endpoint="", parameters=None):
    # Match 4B and 4.0B, never 14B, 4-bit quantization, or a parent folder.
    if type(parameters) is int and parameters > 0:
        default = 3_500_000_000 <= parameters < 4_500_000_000
    else:
        label = f"{name} {Path(path).name}" if path else name
        default = bool(re.search(r"(?<![\d.])4(?:\.0+)?\s*b(?![a-z0-9])", label, re.I))
    return QSettings("DREN", "ModelInsightsPublic").value(preference_key(name, path, endpoint), default, type=bool)


def save_choice(checked, name, path="", endpoint=""):
    QSettings("DREN", "ModelInsightsPublic").setValue(preference_key(name, path, endpoint), checked)


def with_window(memory, tokens):
    """Scale the 8K KV sample once. An existing 8K cache cannot pay for a 32K one."""
    if tokens == DEFAULT_CONTEXT:
        return memory
    estimate = (memory.context_bytes or UNKNOWN_CONTEXT) * tokens
    return replace(memory, context_bytes=(estimate + DEFAULT_CONTEXT - 1) // DEFAULT_CONTEXT,
                   warm_context=memory.warm_context and (memory.warm_tokens or DEFAULT_CONTEXT) >= tokens)


def grow(current, byte_count, reply, ceiling, memory, *, native=False, mode="auto", rows=1):
    """Match fit_history's byte estimate, reserving the reply and template overhead.

    Grow by powers of two to avoid reloading at every turn. Never shrink the
    user's chosen window. The backend's tokenizer is still authoritative.
    """
    required = (byte_count + 1) // 2 + (reply or 512) + 128
    if required <= current:
        return current
    limit = min(MAX_CONTEXT, ceiling or 16384)
    if memory.vram_total is None and not memory.unified or not memory.context_bytes:
        limit = min(limit, 16384)
    size = current
    while size < min(required, limit):
        candidate = min(1 << size.bit_length(), limit)
        plan = calculate(with_window(memory, candidate), mode=mode, native=native, requested=rows)
        # Growth is optional. Never force a spill, shrink a team, or queue
        # indefinitely for a larger window when a smaller one still fits.
        if plan.agents < rows or not plan.parallel or plan.kind == "tight":
            break
        size = candidate
    return size
