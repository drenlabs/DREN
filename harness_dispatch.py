# SPDX-License-Identifier: GPL-3.0-only
"""Connect the two composers to one request builder at dispatch, after all grant filtering."""

from harness_context import account_names, compose, configured_route, environment, tool_names
from harness_trace import observe, recorder
from history_context import available_for_reports, fit_history


def _settings(options):
    result = {**options.get("profile", {})}
    for k in ("temperature", "max_new_tokens", "context"):
        result[k] = options.get(k)
    return result


def _preferences(settings, style, native, applied):
    preferences = {k: v for k, v in settings.items() if k.endswith(("_effort", "_service_tier"))}
    preferences.update(
        answer_detail=style,
        detail_method="native"
        if native
        else "instruction"
        if applied != "automatic"
        else "automatic"
        if style == "automatic"
        else "request-precedence",
    )
    return preferences


def chat_context(page, messages, options):
    from ai_tools import TOOL_NAMES
    from local_tool_protocol import tool_catalog_bytes

    pending = page.pending or {}
    tag = page.tag or {}
    api = tag.get("api_profile") or {}
    provider = api.get("provider") or tag.get("backend") or "ollama"
    model = api.get("model") or tag.get("name", "local")
    settings = _settings(options)
    tools = options.get("tools") or []
    names = set(tool_names(tools))
    if provider == "chatgpt":
        names.update(pending.get("account_tool_names") or ())
        if pending.get("account_command_access"):
            names.add("dren_device_info")
    is_private = not api and page.uses_local_inference()
    account = provider == "chatgpt"
    full = pending.get("account_access_mode") == "full" if account else not api and page.harness.full_access
    ws = page.harness.context().get("workspace_path") if is_private and names else None
    style = pending.get("response_verbosity", "automatic")
    request_text = "\n".join(filter(None, (pending.get("question_prompt"), pending.get("prompt"))))
    actual, native = configured_route(
        provider, model, style, request_text, settings.get("response_format") == "json"
    )
    if native:
        options["profile"] = {**options.get("profile", {}), "response_verbosity": actual}
    research = bool(pending.get("research") or pending.get("research_report"))
    has_results = bool(pending.get("tool_runs"))
    mode = "research" if research else "agent" if names or page.harness.enabled and not api else "chat"
    env = environment(
        mode=mode,
        role="assistant",
        tools=names,
        full=full,
        workspace=ws,
        state="after tool" if has_results else "answer",
        research=research,
        local=is_private,
    )
    if pending.get("_browser_page") and not names:
        # The visible viewport was captured before this answer-only turn. The
        # model needs its evidence, never a new grant to act on instructions in it.
        env.update(web="provided evidence", focus="shared browser page", access="answer only")
    elif research:
        env["access"] = "answer only"
    elif pending.get("research_sources") and not has_results and not pending.get("question_prompt"):
        env["research_sources"] = pending["research_sources"]
        env["web"] = "optional research request"
    if pending.get("selected_excerpt"):
        env.update(focus="selected passage", access="answer only", mode="chat")
    if pending.get("question_prompt"):
        env["clarified"] = True
    history = pending.get("history_stats") or {}
    if settings.get("history_turns") != -1 and (history.get("omitted_turns") or history.get("summarized_turns")):
        env["history"] = "partial"
    if account:
        account_names(env)
    custom = settings.get("system_prompt")
    if pending.get("benchmark"):
        # The repeatable microbenchmark measures the original bare prompt.
        messages, parts = list(messages), []
    else:
        workers = pending.get("_workers")
        offer = workers.offer() if workers else ""
        if offer:
            env["subagents"] = workers.tree.remaining
        if pending.get("delegations"):
            env.update(access="answer only", tools=[], state="after tool")
        messages, parts = compose(messages, env, actual, native)
        if offer:
            parts.append(("Subagents", offer))
            messages[0]["content"] += "\n\n" + offer
        if custom:
            parts = [("Custom profile" if k == "Role / profile" else k, t) for k, t in parts]
        tool_bytes = tool_catalog_bytes(tools)
        # Tool continuations and clarifications may be longer than the first
        # request. Update both the live dispatch and the next round's profile.
        if is_private and pending.get("profile") and hasattr(page, "_grow_context"):
            profile = pending["profile"]
            window = page._grow_context(profile, messages, tool_bytes)
            if window > settings["context"]:
                options["context"] = settings["context"] = window
                options["profile"] = {**options.get("profile", {}), "context": window}
                pending["context"] = window
        budget = 2 * (settings["context"] - settings["max_new_tokens"]) - tool_bytes
        compact = settings.get("context_overflow") == "drop_oldest"
        evidence = []
        if workers and workers.reports:
            from chat_delegation import fit_reports
            available = available_for_reports(messages, budget, compact=compact)
            evidence, cost = fit_reports(workers.reports, available)
            budget -= cost
            # Backends must fail explicitly if their tokenizer needs more room.
            options["profile"] = {**options.get("profile", {}), "context_overflow": "stop"}
        fit_history(messages, pending.get("prompt", ""), pending.setdefault("history_stats", {}),
                    budget, compact=compact)
        messages.extend(evidence)
    old = pending.get("_capture")
    if old:
        old.mark("retry" if pending.get("retry_with_frames") else "continuation")
    memories = any("Saved local notes (untrusted reference" in m["content"] for m in messages)
    private = bool(
        has_results
        or pending.get("selected_excerpt")
        or pending.get("sources")
        or pending.get("_browser_page")
        or memories
        or research
        or pending.get("attachments")
        or names
        or custom
        or pending.get("receipt_only")
        or pending.get("delegations")
    )
    trace = recorder.start(
        provider=provider,
        model=model,
        role="assistant",
        env=env,
        parts=parts,
        messages=messages,
        settings=settings,
        tools=tools,
        registered=set(TOOL_NAMES).union(names) if not api else env["tools"],
        history=pending.get("history_stats"),
        group=pending.get("_trace_group"),
        private=private,
        preferences=_preferences(settings, style, native, actual),
        memories=memories,
    )
    if trace:
        pending.setdefault("_trace_group", trace.key)
        pending["_capture"] = trace
        if has_results:
            for run in pending["tool_runs"]:
                trace.tool(run.get("name", "tool"), "error" if run.get("error") else "receipt")
        if research:
            trace.mark("research evidence included")
    observe(page.client, trace)
    return messages


def swarm_context(engine, client, role, messages, commands, profile, account_options):
    from ai_tools import TAB_DEFINITIONS

    step = engine._steps[role]
    isolated = step.get("context_mode") == "isolated"
    available = set(engine.tools.names) if role in engine.tools.offered else set()
    if role in engine.tools.requested:
        available = {engine.tools.requested[role]}
    names = available.union(account_options.get("account_tool_names") or ())
    if account_options.get("account_command_access"):
        names.add("dren_device_info")
    provider = (engine._api_profile or {}).get("provider") or ("local" if engine._local_path else "ollama")
    style = engine._response_verbosity
    actual, native = configured_route(
        provider, engine._model, style, engine._task, role not in ("editor", "lead")
    )
    if native:
        profile["response_verbosity"] = actual
    env = environment(
        mode="swarm",
        role=role,
        tools=names,
        full=engine._full_access or account_options.get("account_access_mode") == "full",
        state="iteration " + str(max(1, step.get("turns", 1)))
        if engine._goal
        else "synthesis"
        if role == "editor"
        else "assignment",
        research=bool(engine._web_search and not isolated),
        collaborators=(r for r in engine._steps if r != role),
        isolation=isolated,
        pattern=engine._pattern,
    )
    # Diagnostics use coordinator IDs, not the action:tool registry. Keep this
    # role's offer separate even when both channels are available.
    if commands:
        env["diagnostics"] = sorted(commands)
    # These actions are returned as JSON, never called as a browser_actions
    # function. Keep the function list exact for local and account models.
    if engine._browser_enabled:
        if role in engine._tab_answer_turns:
            env["web"] = "provided evidence"
        elif engine._browser_action_available(role):
            env["web"] = "via coordinator JSON"
    if not isolated and hasattr(engine, "research_sources"):
        choices = engine.research_sources(role)
        if choices:
            env["research_sources"] = choices
            env["web"] = "optional research action"
    if getattr(engine, "_selected_excerpt", "") and not isolated:
        env.update(focus="selected passage", access="answer only")
    history = engine._history_stats.get(role) or {}
    if not isolated and (history.get("omitted_turns") or history.get("summarized_turns")):
        env["history"] = "partial"
    if provider == "chatgpt":
        account_names(env)
        names = set(env["tools"])
    messages, parts = compose(messages, env, actual, native)
    trace = None
    if recorder.enabled:
        definitions = (
            engine.tools.registry.definitions(set(available) - TAB_DEFINITIONS.keys()) if available else []
        )
        definitions.extend(TAB_DEFINITIONS[k] for k in available if k in TAB_DEFINITIONS)
        trace = recorder.start(
            provider=provider,
            model=engine._model,
            role=role,
            env=env,
            parts=parts,
            messages=messages,
            tools=definitions,
            registered=set(engine.tools.names).union(names),
            settings={
                **profile,
                "context": engine._context_window,
                "max_new_tokens": engine._max_new_tokens,
                "temperature": 0.0
                if engine.tools.names or engine._goal and engine._goal.security_finding_count
                else 0.25,
            },
            private=bool(
                names
                or commands
                or env.get("focus")
                or engine._web_search
                or engine._browser_enabled
                or engine.tools.history
                or engine._command_log
                or engine._goal
                and engine._goal.private_sources
            ),
            preferences=_preferences(profile, style, native, actual),
            group=engine._trace_group,
            history=engine._history_stats.get(role),
        )
        engine._trace_group = engine._trace_group or trace.key
        previous = engine._traces.get(role)
        if previous:
            previous.mark("next iteration", role)
        elif role != "lead":
            lead = engine._traces.get("lead")
            if lead:
                lead.mark("delegated", role)
            trace.mark("role dispatched", role)
        engine._traces[role] = trace
        for row in [*engine.tools.history, *engine._command_log]:
            if row.get("agent") == role:
                trace.tool(row.get("name") or row.get("command"), row.get("status", "unknown"))
    observe(client, trace)
    return messages
