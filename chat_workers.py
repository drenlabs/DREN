# SPDX-License-Identifier: GPL-3.0-only
"""Chat delegation. A worker receives its assignment, never a copy of the parent session."""
from copy import deepcopy
import json
import re
from time import monotonic

from PySide6.QtCore import QTimer

from chat_controls import chat_model_title
from chat_delegation import CLOSE, OPEN, Delegation, fit_reports, instructions, parse_request, result_message
from ollama_chat import OllamaChatClient
from provider_chat import ProviderChatClient


def _identity(page, tag):
    profile = tag.get("api_profile") or {}
    version = getattr(page.provider_store, "credential_version", None)
    return (page.model_identity(tag), tag.get("digest"), profile.get("account_ref"),
            version(profile["id"]) if profile and version else None)


def _capabilities(tag):
    return (tag.get("tools_supported"), tag.get("thinking_supported"), tag.get("thinking_required"))


def _label(tag):
    profile = tag.get("api_profile") or {}
    label = chat_model_title(tag)
    if profile.get("model") and profile["model"] not in label:
        label += " · " + profile["model"]
    return " ".join(label.split())[:120]


def _schema(choices):
    return {"type": "function", "function": {
        "name": "delegate_task",
        "description": "Assign a complex subtask to one independent text-only subagent. Wait for its answer.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "properties": {"model": {"type": "string", "enum": list(choices)},
                                      "task": {"type": "string", "description": "A self-contained assignment."}},
                       "required": ["model", "task"]}}}


def _native_request(event):
    calls = event.get("tool_calls") or []
    if not any(c["function"]["name"] == "delegate_task" for c in calls):
        return None
    if len(calls) != 1 or OPEN in (event.get("text") or ""):
        raise ValueError("Request one subagent at a time.")
    return OPEN + json.dumps(calls[0]["function"]["arguments"], ensure_ascii=False) + CLOSE


def visible_delta(pending, text):
    if not pending or not pending.get("_workers"):
        return text
    prefix = pending.pop("_worker_prefix", "") + text
    stripped = prefix.lstrip()
    if OPEN.startswith(stripped) or stripped.startswith(OPEN):
        pending["_worker_prefix"] = OPEN if stripped.startswith(OPEN) else prefix
        return ""
    return prefix


class ChatWorkers:
    """One reusable budget per submitted message. Only one model runs at a time."""
    def __init__(self, page):
        self.page = page
        self.pending = page.pending
        self.session = page.active_session_id
        self.parent = _identity(page, page.tag)
        self.tags = {"m" + str(i): deepcopy(tag) for i, tag in enumerate(page.delegation_menu.selected())}
        self.choices = {key: _label(t) for key, t in self.tags.items()}
        self.routes = {k: _identity(page, t) for k, t in self.tags.items()}
        self.limit = page.delegation_menu.limit
        self.tree = Delegation(self.choices, self.limit, self._generate, self._progress, native=self._uses_functions)
        self.running = {}
        self.reports = []
        self.stopped = False
        self.native = False

    def current(self):
        p = self.page
        if (self.stopped or p.pending is not self.pending or p.active_session_id != self.session
                or p._stopping or p.external_busy or p.swarm_blocks_generation or not p.private_route_ok()
                or self.parent != _identity(p, p.tag) or self.limit != p.delegation_menu.limit):
            return False
        selected = [(_identity(p, t), _capabilities(t)) for t in p.delegation_menu.selected()]
        return all((route, _capabilities(self.tags[key])) in selected for key, route in self.routes.items())

    def available(self):
        data = self.pending
        return bool(self.choices and not self.stopped and self.tree.remaining and
                    not any(data.get(k) for k in ("tool_rounds", "tool_runs", "account_activity", "receipt_only",
                                                  "research", "research_report", "question_prompt", "_device_proposal")))

    def offer(self):
        return instructions(self.choices, self.tree.remaining, native=self.native) if self.available() else ""

    def native_offer(self, options):
        # Prefer native functions for explicit subagent requests. For general
        # tasks the model may independently choose the portable text action.
        self.native = bool(self.available() and self.page.client is self.page.ollama_client
                           and self.page.native_tools_supported and not self.reports
                           and all(t["function"]["name"] == "ask_user" for t in options.get("tools") or ())
                           and re.search(r"(?i)\b(?:delegat(?:e|ion)|sub[ -]?agents?)\b", self.pending["prompt"]))
        if self.native:
            options["tools"] = [*(options.get("tools") or ()), _schema(self.choices)]

    def _progress(self, depth, key, task, status):
        rows = self.pending.setdefault("delegations", [])
        if status == "running":
            row = dict(depth=depth, model=self.choices[key], task=" ".join(task.split())[:240],
                       status=status, seconds=0.0)
            rows.append(row)
            self.running[depth] = row, monotonic()
        else:
            row, start = self.running.pop(depth)
            row.update(status=status, seconds=round(monotonic()-start, 3))
        if self.page.pending is self.pending:
            self.page.render_transcript()
            self.page.update_controls()

    def _uses_functions(self, key):
        tag = self.tags[key]
        return tag.get("backend", "ollama") == "ollama" and bool(
            tag.get("tools_supported", self.routes[key] == self.parent and self.page.native_tools_supported))

    def _generate(self, key, messages, done):
        """Keep connection material out of all model messages. Reuse a native checkpoint serially."""
        if not self.current():
            raise ValueError("The model selection changed.")
        p, tag = self.page, self.tags[key]
        route = tag.get("backend", "ollama")
        profile = tag.get("api_profile")
        context = self.pending["profile"]["context"]
        limit = min(2048, self.pending["profile"]["max_new_tokens"] or 2048)
        settings = {"thinking": False, "context_overflow": "stop", "response_format": "text"}
        native = self._uses_functions(key) and len(self.running) == 1 and self.tree.remaining > 0
        tools = [_schema(self.choices)] if native else []
        if len(messages) > 2:
            from history_context import available_for_reports
            from local_tool_protocol import tool_catalog_bytes
            budget = 2 * (context - limit) - tool_catalog_bytes(tools)
            room = available_for_reports(messages[:2], budget, compact=False)
            pairs = [messages[i:i+2] for i in range(2, len(messages), 2)]
            nested, _ = fit_reports(pairs, room, synthesize=False)
            messages = messages[:2] + nested
        if route == "api":
            if not p.provider_store or profile not in p.provider_store.profiles():
                raise ValueError("Worker connection changed.")
            secret = p.provider_store.api_key(profile["id"])
            model = profile["model"]
            client = ProviderChatClient(p)
            client.configure(profile, secret)
        elif route == "local":
            if self.routes[key] != self.parent or p.local_client.busy:
                raise ValueError("This checkpoint is not available.")
            model, client = tag["path"], p.local_client
            settings["chat_template"] = self.pending["profile"]["chat_template"]
            p._worker_owns_checkpoint = True
        elif route == "ollama":
            model = tag["name"]
            client = OllamaChatClient(p, p.ollama_client.endpoint)
            same = self.routes[key] == self.parent
            client.thinking_required = bool(tag.get("thinking_required", same and p.ollama_client.thinking_required))
            client.thinking_supported = bool(client.thinking_required or
                                             tag.get("thinking_supported", same and p.thinking_supported))
        else:
            raise ValueError("Unknown worker provider.")

        active = True

        def retire(text="", error="", cancel=False):
            nonlocal active
            if not active:
                return
            active = False
            client.event.disconnect(receive)
            client.failed.disconnect(failed)
            if client is p.local_client:
                if cancel and client.busy:
                    client.cancel()
                p._worker_owns_checkpoint = False
            else:
                client.close()
                client.deleteLater()
            if not cancel:
                def deliver():
                    if self.stopped or p.pending is not self.pending:
                        return
                    if not self.current():
                        p.on_error("The subagent model or session changed. Its response was discarded.")
                    else:
                        done(text, error)
                QTimer.singleShot(0, p, deliver)

        def failed(_):
            retire(error="The worker request failed.")

        def receive(event):
            if event.get("type") != "done":
                return
            try:
                request = _native_request(event) if native else None
            except ValueError:
                failed(None)
                return
            if (event.get("cancelled") or (event.get("tool_calls") and not request)
                    or (event.get("metrics") or {}).get("hit_token_limit")):
                failed(None)
            else:
                retire(text=request or event.get("text", ""))

        client.event.connect(receive)
        client.failed.connect(failed)
        try:
            started = client.generate(model, messages, context=context, max_new_tokens=limit,
                                      temperature=0.25, profile=settings,
                                      **({"tools": tools} if tools else {}))
        except Exception:
            retire(cancel=True)
            raise
        if not started:
            failed(None)
        return lambda: retire(cancel=True)

    def handle(self, event):
        if event.get("cancelled"):
            return False
        p, data = self.page, self.pending
        try:
            native = _native_request(event) if self.native else None
            text = native or event.get("text") or ""
            if not text.lstrip().startswith(OPEN):
                return False
            if (not self.available() or not self.current() or self.tree.busy or
                    (event.get("tool_calls") and not native) or (event.get("metrics") or {}).get("hit_token_limit")):
                raise ValueError("The subagent request was incomplete or unavailable. No new worker ran.")
            request = parse_request(text, self.choices)
            # No device action, retrieval, memory lookup or question can follow an untrusted report.
            data.update(tools=[], tool_context={}, tool_queue=[], account_command_access=False,
                        account_tool_names=frozenset(), account_access_mode=None, account_manual=False,
                        research_sources=(), allow_question=False)
            data["round_metrics"].append(event.get("metrics") or {})
            data["thinking_prefix"] = p.current_thinking
            for key in ("_worker_prefix", "_research_prefix", "_question_prefix"):
                data.pop(key, None)
            p.tool_active = True
            p.frame_stream = None
            p.machine_check = p.text_tool_protocol = False
            p.new_file = p.partial = ""
            self.tree.start(request, lambda answer, error: self._resume(request, answer, error))
        except ValueError as exc:
            p.on_error(str(exc))
        return True

    def _resume(self, request, answer, error):
        p, data = self.page, self.pending
        if not self.current():
            if not self.stopped and p.pending is data:
                p.on_error("The conversation or model changed during delegation.")
            return
        self.reports.append([{"role": "assistant", "content": OPEN + json.dumps(request, ensure_ascii=False) + CLOSE},
                             result_message(self.choices[request["model"]], answer, error)])
        profile = data["profile"]
        messages = [m.copy() for m in data["transport"]]
        # Dispatch budgets reports after composing the actual system message.
        # They are evidence for this request, never prior conversation turns.
        path = p.tag.get("path") or p.tag["name"]
        opts = dict(depth=p.depth.currentIndex(), context=profile["context"], max_new_tokens=profile["max_new_tokens"],
                    temperature=p.temperature.value(), profile=profile)
        if not p.generate_with_tools(path, messages, **opts) and p.pending is data:
            p.on_error("Chat could not resume after the subagent finished.")

    def cancel(self):
        self.stopped = True
        self.tree.cancel()
