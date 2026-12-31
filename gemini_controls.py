# SPDX-License-Identifier: GPL-3.0-only
"""Gemini text models on Google's OpenAI-compatible Chat Completions endpoint."""

# https://ai.google.dev/gemini-api/docs/openai#thinking
# https://ai.google.dev/gemini-api/docs/thinking#understanding-thinking-levels
_BASE = ("low", "medium", "high")
_MINIMAL = ("minimal", *_BASE)
_EXTRA = (*_BASE, "xhigh")
_LEVELS = {
    "gemini-4-carbon": (_BASE, "medium"),
    "gemini-4-neon": (_EXTRA, "high"),
    "gemini-4-hydrogen": (_EXTRA, "high"),
    "gemini-helium": ((*_MINIMAL, "xhigh"), "high"),
    "gemini-3.8-flash": (_BASE, "medium"),
    "gemini-3.6-flash": (_MINIMAL, "medium"),
    "gemini-3.5-flash-lite": (_MINIMAL, "minimal"),
    "gemini-3.1-flash-lite": (_MINIMAL, "minimal"),
    "gemini-3.1-pro-preview": (_BASE, "high"),
    "gemini-3-flash-preview": (_MINIMAL, "high"),
    # Minimal and Low both map to 1,024 tokens on the 2.5 endpoint.
    "gemini-2.5-flash-lite": (("none", *_BASE), "none"),
}

# Google automatically reroutes these IDs. Keep only effort levels valid on
# both models. These IDs aren't listed for Flex or Priority.
# https://ai.google.dev/gemini-api/docs/deprecations
_REDIRECTS = {
    "gemini-2.5-pro": (_BASE, None),
    "gemini-2.5-flash": (_BASE, None),
    "gemini-3.5-flash": (_MINIMAL, "medium"),
}


def spec(model):
    """Restrict priority billing to the published Flex and Priority model lists."""
    # https://ai.google.dev/gemini-api/docs/flex-inference#supported-models
    # https://ai.google.dev/gemini-api/docs/priority-inference#supported-models
    name = model.removeprefix("models/") if isinstance(model, str) else ""
    levels, default = _LEVELS.get(name, _REDIRECTS.get(name, ((), None)))
    tiers = ("flex", "priority") if name in _LEVELS else ()
    return {"efforts": levels, "default_effort": default, "service_tiers": tiers,
            "default_service_tier": "default" if tiers else None}


def apply(model, body, headers, effort, speed):
    """Apply only validated overrides. Gemini needs no extra transport headers."""
    options = spec(model)
    if effort is not None and effort not in options["efforts"]:
        raise ValueError("Choose a supported reasoning effort for this Gemini model.")
    tiers = options["service_tiers"]
    if speed is not None and (not tiers or speed not in ("default", *tiers)):
        raise ValueError("Choose a supported processing speed for this Gemini model.")
    if effort is not None:
        body["reasoning_effort"] = effort
    # https://ai.google.dev/gemini-api/docs/openai#inference
    # Omission explicitly restores Google's Standard service on this request.
    if speed == "default":
        body.pop("service_tier", None)
    elif speed is not None:
        body["service_tier"] = speed
