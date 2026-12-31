# SPDX-License-Identifier: GPL-3.0-only
"""Shared capabilities and request validation for DREN's named API connections."""
import re

import claude_controls
import gemini_controls
import third_party_controls


_DIRECT = {"anthropic": claude_controls, "gemini": gemini_controls}
PROVIDERS = frozenset((*_DIRECT, "groq", "openrouter", "deepseek", "mistral"))


_BASE = ("low", "medium", "high")
_EXTENDED = (*_BASE, "xhigh")
_SIX = {"gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra",
        "gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna"}
_FAST = _SIX | {"gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5", "gpt-5.4",
                "gpt-5.4-mini", "gpt-5.2", "gpt-5.1", "gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini"}
_ULTRAFAST = {"gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra", "gpt-6.1-sol"}
_FLEX = {"gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-6-sol",
         "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5", "gpt-5.5-pro",
         "gpt-5.4", "gpt-5.4-pro", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.2", "gpt-5.1"}
_TEXT_DETAIL = _SIX | {
    "gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.4-mini",
    "gpt-5.4-nano", "gpt-5.5", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
}
_VERBOSITY = {"concise": "low", "standard": "medium", "detailed": "high"}


def native_verbosity(provider, model):
    """Only use a setting that controls response detail independently of effort."""
    if not isinstance(model, str):
        return False
    if provider == "openai":
        return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model) in _TEXT_DETAIL
    # OpenRouter's Claude verbosity maps to effort, which must stay independent.
    return provider == "openrouter" and model.startswith("openai/") and model[7:] in _TEXT_DETAIL


def apply_verbosity(provider, model, protocol, body, style):
    if style in (None, "automatic"):
        return
    if not isinstance(style, str) or style not in _VERBOSITY:
        raise ValueError("Choose Automatic, Concise, Standard or Detailed response verbosity.")
    if native_verbosity(provider, model):
        target = body.setdefault("text", {}) if protocol == "responses" else body
        target["verbosity"] = _VERBOSITY[style]


def openai_spec(model, protocol):
    """Conservative capabilities for API keys and pre-catalog account clients.

    See developers.openai.com/api/docs/guides/reasoning, /guides/ultrafast-mode
    and the Fast and Flex tables in /pricing. No guessing from arbitrary provider names.
    """
    name = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
    levels, default = (), None
    if name in _SIX or name in {"gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"}:
        levels = _EXTENDED
        if name in {"gpt-6-luna", "gpt-6.1-terra"}:
            levels = ("none", *levels)
        if protocol != "chat":
            levels += ("max",)
        if name not in ("gpt-6.2-astra", "gpt-6.2-sol"):
            default = "medium"
    elif name in {"gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.2"}:
        levels, default = ("none", *_EXTENDED), "medium" if name == "gpt-5.5" else "none"
    elif name == "gpt-5.1":
        levels, default = ("none", *_BASE), "none"
    elif name in {"gpt-5", "gpt-5-mini", "gpt-5-nano"}:
        levels, default = ("minimal", *_BASE), "medium"
    elif name in {"o1", "o3", "o3-mini", "o4-mini", "gpt-5-codex", "gpt-5.1-codex", "gpt-5.1-codex-mini"}:
        levels, default = _BASE, "medium"
    elif name in {"gpt-5.3-codex", "gpt-5.2-codex", "gpt-5.1-codex-max"}:
        levels, default = _EXTENDED, "medium"
    elif name == "default" and protocol == "codex":
        levels = _BASE
    speeds = ["priority"] if name in _FAST or (name == "default" and protocol == "codex") else []
    if protocol != "codex" and name in _FLEX:
        speeds.insert(0, "flex")
    if protocol == "responses" and name in _ULTRAFAST:
        speeds.append("ultrafast")
    return {"efforts": levels, "default_effort": default, "service_tiers": speeds}


def fields(provider):
    # Keep existing OpenAI/ChatGPT preferences. Never share API overrides
    # between two providers just because their endpoints speak the same protocol.
    prefix = "openai" if provider in (None, "chatgpt") else provider
    return f"{prefix}_effort", f"{prefix}_service_tier"


def spec(provider, model):
    if provider in _DIRECT:
        return _DIRECT[provider].spec(model)
    return third_party_controls.spec(provider, model)


def apply(provider, model, body, settings):
    """Apply only the selected provider's overrides, returning POST-only headers."""
    effort, speed = (settings.get(key) for key in fields(provider))
    headers = {}
    if provider in _DIRECT:
        _DIRECT[provider].apply(model, body, headers, effort, speed)
    else:
        third_party_controls.apply(provider, model, body, headers, effort, speed)
    return headers
