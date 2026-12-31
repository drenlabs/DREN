# SPDX-License-Identifier: GPL-3.0-only
"""Effort and opt-in Fast mode for Anthropic's native Messages API."""

# https://platform.claude.com/docs/en/build-with-claude/effort
_BASE = ("low", "medium", "high")
_FULL = (*_BASE, "xhigh", "max")
_OPUS_45 = {"claude-opus-4-5", "claude-opus-4-5-20251101"}
_WITH_MAX = {"claude-opus-4-6", "claude-sonnet-4-6", "claude-mythos-preview"}
_FULL_HIGH = {
    "claude-opus-4-7", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "claude-sonnet-5-5",
    "claude-fable-5", "claude-fable-5-1", "claude-fable-5-2",
    "claude-mythos-5", "claude-mythos-5-1", "claude-mythos-5-2",
}
_FULL_MEDIUM = {
    "claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5",
}

# https://platform.claude.com/docs/en/build-with-claude/fast-mode
# Only the direct API. Fast costs extra and can require account access.
_FAST = {"claude-opus-5", "claude-opus-5-5", "claude-fable-5-2", "claude-mythos-5-2"}
_FAST_BETA = "fast-mode-2026-02-01"
_ADAPTIVE_OPT_IN = {"claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-8"}


def output_ceiling(model):
    """Published streaming limits if GET /models/:id fails. Unknown IDs stay conservative."""
    # https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
    if model in _OPUS_45 or model in ("claude-haiku-4-5", "claude-haiku-4-5-20251001"):
        return 64000
    if model in _WITH_MAX or model in _FULL_HIGH or model in _FULL_MEDIUM:
        return 128000
    return None


def spec(model):
    """Only offer documented controls for exact API model IDs."""
    if not isinstance(model, str):
        model = ""
    levels, default = (), None
    if model in _OPUS_45:
        levels, default = _BASE, "high"
    elif model in _WITH_MAX:
        levels, default = (*_BASE, "max"), "high"
    elif model in _FULL_HIGH:
        levels, default = _FULL, "high"
    elif model in _FULL_MEDIUM:
        levels, default = _FULL, "medium"
    fast = model in _FAST
    return {"efforts": levels, "default_effort": default,
            "service_tiers": ("fast",) if fast else (),
            "default_service_tier": "default" if fast else None}


def apply(model, body, headers, effort=None, speed=None):
    """Validate both choices before changing the request. None preserves API defaults."""
    options = spec(model)
    if effort is not None and effort not in options["efforts"]:
        raise ValueError("Unsupported Claude effort for this model.")
    if speed is not None and speed not in (options["default_service_tier"], *options["service_tiers"]):
        raise ValueError("Unsupported Claude speed for this model.")
    if effort is not None:
        body.setdefault("output_config", {})["effort"] = effort
        # These IDs default to thinking off even at high effort. Leave automatic
        # requests alone and never expose private thinking in the text stream.
        if model in _ADAPTIVE_OPT_IN:
            body["thinking"] = {"type": "adaptive", "display": "omitted"}
    if speed is not None:
        # Anthropic's service_tier is a separate capacity setting.
        body["speed"] = "standard" if speed == "default" else speed
    if speed == "fast" and model == "claude-opus-5":
        key = next((k for k in headers if k.lower() == "anthropic-beta"), "anthropic-beta")
        flags = [flag.strip() for flag in headers.get(key, "").split(",") if flag.strip()]
        if _FAST_BETA not in flags:
            headers[key] = ",".join([*flags, _FAST_BETA])
