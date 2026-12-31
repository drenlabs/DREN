# SPDX-License-Identifier: GPL-3.0-only
"""Exact model controls for DREN's other named Chat Completions providers."""

# https://console.groq.com/docs/api-reference
# https://console.groq.com/docs/reasoning
# https://console.groq.com/docs/performance-tier (enterprise, <8192 uncached tokens)
_BASE = ("low", "medium", "high")
_GROQ_OSS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
_PERFORMANCE = (*_GROQ_OSS, "llama-3.3-70b-versatile")
_GROQ = {
    **dict.fromkeys(_GROQ_OSS, (_BASE, "medium")),
    "qwen/qwen3.8-27b": (("none", *_BASE), "none"),
    "meta-models/muse-spark-open": ((*_BASE, "xhigh"), "xhigh"),
}

# https://api-docs.deepseek.com/api/create-chat-completion/
# https://api-docs.deepseek.com/quick_start/pricing
_DEEPSEEK = dict.fromkeys(
    ("deepseek-flash", "deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"),
    (("none", "low", "high", "max"), "high"),
)

# https://docs.mistral.ai/inference/conversations/reasoning
# https://docs.mistral.ai/inference/conversations/function-calling (latest aliases)
_MISTRAL = {
    "mistral-large-4": (_BASE, "high"),
    "mistral-large-4-0": (_BASE, "high"),
    "mistral-large-latest": (_BASE, "high"),
    "mistral-small-2603": (("none", "high"), None),
    "mistral-small-4-0-26-03": (("none", "high"), None),
    "mistral-small-latest": (("none", "high"), None),
    "mistral-medium-3-5": (("none", "high"), None),
    "mistral-medium-3-5-26-04": (("none", "high"), None),
    "mistral-medium-latest": (("none", "high"), None),
    "zai-glm-5-3": (("low", "high", "max"), None),
    "zai-glm-5-3-flash": (("low", "high", "max"), None),
}

# Public https://openrouter.ai/api/v1/models snapshot, 2026-12-21. Keep the
# picker offline. Each row is ID, reasoning.supported_efforts (low to high),
# and default_effort ("none" when default_enabled is false). Only exact text
# model IDs with explicit effort choices. Direct provider levels can differ.
_ROUTER_ROWS = (
    ("aion-labs/aion-3.5", "low high max", "high"),
    ("aion-labs/aion-3.5-mini", "low high max", "high"),
    ("anthropic/claude-fable-5", "low medium high xhigh max", "high"),
    ("anthropic/claude-fable-5.1", "low medium high xhigh max", "high"),
    ("anthropic/claude-fable-5.2", "low medium high xhigh max", "high"),
    ("anthropic/claude-haiku-5.5", "none low medium high xhigh max", "medium"),
    ("anthropic/claude-mythos-5", "low medium high xhigh max", "high"),
    ("anthropic/claude-mythos-5.1", "low medium high xhigh max", "high"),
    ("anthropic/claude-mythos-5.2", "low medium high xhigh max", "high"),
    ("anthropic/claude-opus-4.6", "none low medium high max", "none"),
    ("anthropic/claude-opus-4.7", "none low medium high xhigh max", "none"),
    ("anthropic/claude-opus-4.8", "none low medium high xhigh max", "none"),
    ("anthropic/claude-opus-5", "none low medium high xhigh max", "high"),
    ("anthropic/claude-opus-5.5", "low medium high xhigh max", "high"),
    ("anthropic/claude-opus-5.6", "low medium high xhigh max", "medium"),
    ("anthropic/claude-sonnet-4.6", "none low medium high max", "medium"),
    ("anthropic/claude-sonnet-5", "none low medium high xhigh max", "high"),
    ("anthropic/claude-sonnet-5.5", "low medium high xhigh max", "high"),
    ("anthropic/claude-sonnet-5.6", "low medium high xhigh max", "medium"),
    ("baidu/ernie-5.5-flash-preview", "none low medium high", "high"),
    ("baidu/ernie-light-dt-1.0-intl", "none low high max", "max"),
    ("bytedance-seed/seed-2.0-lite", "none minimal low medium high", "medium"),
    ("bytedance-seed/seed-2.0-mini", "none minimal low medium high", "medium"),
    ("deepseek/deepseek-v4-flash", "none high xhigh", "high"),
    ("deepseek/deepseek-v4-flash-0731", "none low high max", "high"),
    ("deepseek/deepseek-v4-flash-vision-exp", "none low high max", "high"),
    ("deepseek/deepseek-v4-pro", "none high xhigh", "high"),
    ("deepseek/deepseek-v4-pro-0813", "none low high max", "high"),
    ("deepseek/deepseek-v4.1-flash", "none low high max", "high"),
    ("deepseek/deepseek-v4.1-flash-1017", "none low high max", "high"),
    ("deepseek/deepseek-v4.1-flash-1214", "none low high max", "high"),
    ("fireworks/ember-1", "none low high max", "max"),
    ("google/gemini-3-flash-preview", "none minimal low medium high", "medium"),
    ("google/gemini-3.1-flash-lite", "none minimal low medium high", "minimal"),
    ("google/gemini-3.1-flash-lite-preview", "none minimal low medium high", "minimal"),
    ("google/gemini-3.1-pro-preview", "low medium high", "medium"),
    ("google/gemini-3.1-pro-preview-customtools", "low medium high", "medium"),
    ("google/gemini-3.5-flash", "minimal low medium high", "medium"),
    ("google/gemini-3.5-flash-lite", "minimal low medium high", "minimal"),
    ("google/gemini-3.6-flash", "minimal low medium high", "medium"),
    ("google/gemini-3.7-flash", "low medium high", "medium"),
    ("google/gemini-3.8-flash", "low medium high", "medium"),
    ("google/gemini-4-argon", "low medium high", "medium"),
    ("google/gemini-4-carbon", "low medium high", "medium"),
    ("google/gemini-4-hydrogen", "low medium high xhigh", "medium"),
    ("google/gemini-4-neon", "low medium high xhigh", "medium"),
    ("google/gemini-helium", "minimal low medium high xhigh", "medium"),
    ("ibm-granite/granite-4.2-8b", "none low high", "high"),
    ("meta/muse-ember", "minimal low medium high xhigh max", "max"),
    ("meta/muse-ember-1.1", "minimal low medium high xhigh max", "max"),
    ("meta/muse-glimmer-1.5", "low medium high xhigh", "medium"),
    ("meta/muse-glimmer-30b", "low medium high xhigh", "medium"),
    ("meta/muse-spark-1.1", "minimal low medium high xhigh", "medium"),
    ("meta/muse-spark-1.2", "minimal low medium high xhigh", "medium"),
    ("meta/muse-spark-1.3", "minimal low medium high xhigh max", "medium"),
    ("meta/muse-spark-open", "low medium high xhigh", "medium"),
    ("meta/muse-wonder", "minimal low medium high xhigh max", "medium"),
    ("minimax/minimax-m3.1-flash", "low medium high xhigh max", "max"),
    ("minimax/minimax-m4", "low medium high xhigh max", "max"),
    ("mistralai/mistral-5-flash", "low high max", "high"),
    ("mistralai/mistral-5-nano", "low high max", "high"),
    ("mistralai/mistral-large-4-0", "none high", "high"),
    ("mistralai/mistral-medium-3-5", "none high", "high"),
    ("mistralai/mistral-small-2603", "none high", "none"),
    ("moonshotai/kimi-k3", "none low high max", "max"),
    ("moonshotai/kimi-k3.1-pro", "none low high max", "max"),
    ("nvidia/nemotron-3-super-120b-a12b", "none low medium", "medium"),
    ("nvidia/nemotron-3-ultra-550b-a55b", "none medium high", "high"),
    ("openai/gpt-5", "minimal low medium high", "medium"),
    ("openai/gpt-5-mini", "minimal low medium high", "medium"),
    ("openai/gpt-5-nano", "minimal low medium high", "medium"),
    ("openai/gpt-5.1", "none low medium high", "none"),
    ("openai/gpt-5.1-codex", "low medium high", "medium"),
    ("openai/gpt-5.1-codex-max", "low medium high xhigh", "medium"),
    ("openai/gpt-5.1-codex-mini", "low medium high", "medium"),
    ("openai/gpt-5.2", "none low medium high xhigh", "medium"),
    ("openai/gpt-5.2-codex", "low medium high xhigh", "medium"),
    ("openai/gpt-5.2-pro", "medium high xhigh", "medium"),
    ("openai/gpt-5.3-codex", "none low medium high xhigh", "medium"),
    ("openai/gpt-5.4", "none low medium high xhigh", "none"),
    ("openai/gpt-5.4-mini", "none low medium high xhigh", "none"),
    ("openai/gpt-5.4-nano", "none low medium high xhigh", "none"),
    ("openai/gpt-5.4-pro", "medium high xhigh", "medium"),
    ("openai/gpt-5.5", "none low medium high xhigh", "medium"),
    ("openai/gpt-5.5-pro", "medium high xhigh", "medium"),
    ("openai/gpt-5.6-cyber", "none low medium high xhigh max", "medium"),
    ("openai/gpt-5.6-luna", "none low medium high xhigh max", "medium"),
    ("openai/gpt-5.6-luna-pro", "none low medium high xhigh max", "medium"),
    ("openai/gpt-5.6-sol", "none low medium high xhigh max", "medium"),
    ("openai/gpt-5.6-sol-pro", "none low medium high xhigh max", "medium"),
    ("openai/gpt-5.6-terra", "none low medium high xhigh max", "medium"),
    ("openai/gpt-5.6-terra-pro", "none low medium high xhigh max", "medium"),
    ("openai/gpt-6-astra", "low medium high xhigh max", "medium"),
    ("openai/gpt-6-astra-pro", "low medium high xhigh max", "medium"),
    ("openai/gpt-6-luna", "none low medium high xhigh max", "medium"),
    ("openai/gpt-6-luna-pro", "none low medium high xhigh max", "medium"),
    ("openai/gpt-6-sol", "none low medium high xhigh max", "medium"),
    ("openai/gpt-6-sol-pro", "none low medium high xhigh max", "medium"),
    ("openai/gpt-6.1-sol", "low medium high xhigh max", "medium"),
    ("openai/gpt-6.1-sol-pro", "low medium high xhigh max", "medium"),
    ("openai/gpt-6.1-terra", "none low medium high xhigh max", "medium"),
    ("openai/gpt-6.1-terra-pro", "low medium high xhigh max", "medium"),
    ("openai/gpt-6.2-astra", "low medium high xhigh max", "medium"),
    ("openai/gpt-6.2-astra-pro", "low medium high xhigh max", "medium"),
    ("openai/gpt-6.2-sol", "low medium high xhigh max", "medium"),
    ("openai/gpt-6.2-sol-pro", "low medium high xhigh max", "medium"),
    ("openai/gpt-6.3-astra", "low medium high xhigh max", "medium"),
    ("openai/gpt-oss-120b", "low medium high", "medium"),
    ("openai/gpt-oss-20b", "low medium high", "medium"),
    ("particle-ai/particle-1", "none minimal low medium high xhigh max", "high"),
    ("perceptron/perceptron-mk1.5", "none minimal low medium high", "high"),
    ("prime-intellect/intellect-4", "low high max", "max"),
    ("prism-ml/ternary-bonsai-2-27b", "none medium xhigh", "xhigh"),
    ("qwen/qwen3.8-2.4t-a95b", "low medium xhigh", "xhigh"),
    ("qwen/qwen3.8-27b", "none low medium xhigh", "xhigh"),
    ("qwen/qwen3.8-max-0902", "minimal low medium high xhigh", "xhigh"),
    ("qwen/qwen3.8-max-prime", "minimal low medium high xhigh", "xhigh"),
    ("qwen/qwen4-35b-a3b", "none low high xhigh", "high"),
    ("qwen/qwen4-max", "none low high xhigh", "high"),
    ("radixark/daisyrose-27b", "none low medium xhigh", "xhigh"),
    ("reflection/beam-1.0-501b-a23b", "low medium high xhigh max", "max"),
    ("sakana/fugu-max", "high xhigh max", "high"),
    ("sakana/fugu-ultra", "high xhigh max", "xhigh"),
    ("sakana/fugu-ultra-v2", "high xhigh max", "xhigh"),
    ("sakana/sakana-namazu", "none high", "high"),
    ("stepfun/step-3.7-flash", "low medium high", "medium"),
    ("stepfun/step-5", "low medium high xhigh max", "max"),
    ("subquadratic/subq-savant-1.5", "minimal low medium high xhigh max", "high"),
    ("tencent/hy4", "none low high", "high"),
    ("thinkingmachines/inkling", "none minimal low medium high max", "high"),
    ("thinkingmachines/inkling-2-mini", "none minimal low medium high max", "high"),
    ("thinkingmachines/inkling-2-small", "minimal low medium high max", "high"),
    ("thinkingmachines/inkling-small", "none minimal low medium high max", "high"),
    ("upstage/solar-mini-4-5", "none minimal low medium high xhigh max", "none"),
    ("upstage/solar-pro-4-contributor", "none minimal low medium high xhigh max", "none"),
    ("upstage/solar-pro4", "none minimal low medium high xhigh max", "none"),
    ("x-ai/grok-4.20-multi-agent", "low medium high xhigh", "medium"),
    ("x-ai/grok-4.3", "none low medium high", "low"),
    ("x-ai/grok-4.5", "low medium high", "high"),
    ("x-ai/grok-4.6", "low medium high xhigh", "high"),
    ("x-ai/grok-4.7", "low medium high xhigh", "high"),
    ("z-ai/glm-5.2", "none high xhigh", "high"),
    ("z-ai/glm-5.3", "low high max", "max"),
    ("z-ai/glm-5.3-flash", "low high max", "max"),
    ("z-ai/glm-5.3-flashx", "low high max", "max"),
    ("z-ai/glm-5.3-flashx-legal", "low high max", "max"),
    ("z-ai/glm-5.3-prime", "low high max", "max"),
    ("z-ai/glm-5.4", "low high max", "max"),
)
_PROVIDERS = {
    "groq": _GROQ,
    "mistral": _MISTRAL,
    "deepseek": _DEEPSEEK,
    "openrouter": {model: (tuple(levels.split()), default) for model, levels, default in _ROUTER_ROWS},
}


def spec(provider, model):
    """Unknown IDs keep their provider's defaults with no exposed overrides."""
    catalog = _PROVIDERS.get(provider, {}) if isinstance(provider, str) else {}
    levels, default = catalog.get(model, ((), None)) if isinstance(model, str) else ((), None)
    fast = provider == "groq" and model in _PERFORMANCE
    return {"efforts": levels, "default_effort": default,
            "service_tiers": ("performance",) if fast else (),
            "default_service_tier": "default" if fast else None}


def apply(provider, model, body, headers, effort=None, speed=None):
    """Validate before changing the request. None leaves provider defaults alone."""
    options = spec(provider, model)
    if effort is not None and effort not in options["efforts"]:
        raise ValueError("Unsupported reasoning effort for this provider and model.")
    if speed is not None and speed not in (options["default_service_tier"], *options["service_tiers"]):
        raise ValueError("Unsupported processing speed for this provider and model.")
    if effort is not None:
        if provider == "openrouter":
            # https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
            body.setdefault("reasoning", {})["effort"] = effort
        else:
            body["reasoning_effort"] = effort
    if speed is not None:
        body["service_tier"] = "on_demand" if speed == "default" else speed
