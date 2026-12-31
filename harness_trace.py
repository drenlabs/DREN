# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in, bounded diagnostics. All projections happen before retention on the UI thread."""

from collections import deque
import difflib
import hashlib
import json
import math
import os
import re
from time import monotonic

from PySide6.QtCore import QObject, Signal

SECTIONS = ("Request", "Instructions", "Context", "Tools", "Execution", "Response")
COUNTERS = (
    "openrouter_cost",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "time_to_first_token",
    "generation_seconds",
    "tokens_per_second",
    "total_seconds",
    "load_seconds",
    "dropped_history_turns",
    "hit_token_limit",
    "generated_tokens_include_thinking",
)
PARAMS = frozenset(
    """
stream store format type temperature top_p top_k min_p typical_p repeat_penalty repetition_penalty
display speed include_reasoning limit_hint format_requested
max_tokens max_output_tokens max_completion_tokens max_new_tokens num_predict num_ctx num_gpu context
thinking effort reasoning_effort reasoning service_tier serviceTierForTurn text verbosity think
budget_tokens output_config options stream_options include_usage reasoning_format response_format
context_overflow stop stop_strings seed shift truncate profile adapter keep_alive frequency_penalty
presence_penalty enable_thinking reasoning_budget include_thoughts max_completion_tokens depth
no_repeat_ngram_size generationConfig thinkingConfig thinkingLevel thinkingBudget streamThinking
extra_body google exclude enabled max_output_tokens completion_status cache_control parallel_tool_calls
""".split()
)
_SECRET = re.compile(
    r"(?i)authorization|bearer\s|cookie\b|token\s*[:=]|session[_ -]?id|password|credential[s]?|secret|passw(?:or)?d|passphrase|"
    r"private.?key|api[ _-]?key|access.?token|refresh.?token|session.?token|auth.?token|"
    r"sk[-_][a-z0-9_-]{6}|gh[pousr]_|AIza|xox[bpars]-|eyJ[a-z0-9_-]{12}|"
    r"\b[A-Z_][A-Z0-9_.-]{1,}\s*=|(?:https?|file)://|/(?:home|users|root|tmp)/|"
    r"<(?:think|analysis|dren_tool_call|tool_call)\b|[a-z0-9/+_-]{36,}"
)
_ID = re.compile(r"[a-zA-Z0-9_.:/+-]{1,100}\Z")
_HASH_KEY = os.urandom(16)


def pretty(value):
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)


def identifier(value):
    if isinstance(value, str) and _ID.fullmatch(value) and not _SECRET.search(value):
        return value
    return "withheld"


def number(value):
    return type(value) in (int, float, bool) and math.isfinite(value)


def params(values):
    result = {}
    for name, value in values.items():
        if name not in PARAMS or value is None:
            continue
        if name in ("stop", "stop_strings"):
            result[name] = {"count": len(value) if isinstance(value, list) else 1}
        elif isinstance(value, dict):
            result[name] = params(value)
        elif number(value):
            result[name] = value
        elif isinstance(value, str):
            result[name] = identifier(value)
    return result


def describe(text, show=False, size=3000):
    """An opaque per-process comparison tag also allows comparison when text is withheld."""
    if not isinstance(text, str):
        return None
    v = {
        "characters": len(text),
        "tag": hashlib.blake2b(text.encode("utf8", "replace"), key=_HASH_KEY, digest_size=8).hexdigest(),
    }
    if show and not _SECRET.search(text):
        v["preview"] = text[:size] + ("…" if len(text) > size else "")
    return v


def schemas(definitions):
    # Only call with trusted registry definitions. Examples, defaults, enums, argument values and results are private.
    def schema(p, depth=0):
        if not isinstance(p, dict) or depth > 5:
            return {}
        s = {"type": identifier(p.get("type", "object"))}
        if isinstance(p.get("properties"), dict):
            s["properties"] = {identifier(k): schema(v, depth + 1) for k, v in p["properties"].items()}
        if "items" in p:
            s["items"] = schema(p["items"], depth + 1)
        if isinstance(p.get("required"), list):
            s["required"] = [identifier(k) for k in p["required"]]
        return s

    out = {}
    for tool in definitions or ():
        if isinstance(tool, dict):
            t = tool.get("function", tool)
            out[identifier(t.get("name"))] = dict(
                description=describe(t.get("description"), True, 600),
                schema=schema(t.get("parameters", t.get("inputSchema"))),
            )
    return out


def messages_view(messages, known=()):
    out = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        row = {"role": identifier(m.get("role", "input")), "content": describe(m.get("content", m.get("text")))}
        if m.get("tool_calls"):
            row["calls"] = len(m["tool_calls"])
        if row["role"] == "tool":
            row["tool"] = identifier(m.get("tool_name")) if m.get("tool_name") in known else "unavailable"
            row["result"] = "withheld"
        if m.get("images") or m.get("attachments"):
            row["images"] = len(m.get("images") or m.get("attachments"))
        out.append(row)
    return out


def sanitized(value):
    """Exports never contain free-text previews or local equality tags."""
    if isinstance(value, dict):
        return {k: sanitized(v) for k, v in value.items() if k not in {"preview", "tag"}}
    if isinstance(value, list):
        return [sanitized(v) for v in value]
    return value


def diff(left, right):
    def lines(row):
        return pretty({k: row[k] for k in SECTIONS}).splitlines(keepends=True)

    return "".join(difflib.unified_diff(lines(left), lines(right), fromfile="A", tofile="B", n=2))


class Recorder(QObject):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.rows = deque(maxlen=40)
        self.serial = 0
        self.epoch = 0
        self._turn_starts = {}

    def enable(self, enabled):
        if self.enabled != bool(enabled):
            self.epoch += 1
        if self.enabled and not enabled:
            for row in self.rows:
                if row["Response"]["status"] == "running":
                    row["Response"]["status"] = "recording stopped"
        self.enabled = bool(enabled)
        self.changed.emit()

    def clear(self):
        self.rows.clear()
        self._turn_starts.clear()
        self.changed.emit()

    def get(self, key):
        return next((row for row in reversed(self.rows) if row["id"] == key), None)

    def timeline(self, row):
        """Merge overlapping role and tool requests on a common, turn-relative clock."""
        entries = []
        for member in self.rows:
            if member["turn"] != row["turn"]:
                continue
            execution = member["Execution"]
            for event in execution["events"]:
                entries.append(
                    {
                        **event,
                        "request": member["id"],
                        "role": member["Request"]["role"],
                        "at_s": execution["turn_offset_s"] + event["at_s"],
                    }
                )
        return sorted(entries, key=lambda event: event["at_s"])

    def start(
        self,
        *,
        provider,
        model,
        role,
        env,
        parts,
        messages,
        settings,
        tools=(),
        registered=(),
        history=None,
        group=None,
        private=False,
        preferences=None,
        memories=False,
    ):
        if not self.enabled:
            return None
        self.serial += 1
        key = self.serial
        env = {**env}
        if "cwd" in env:
            env["cwd"] = "withheld"
        names = [identifier(s) for s in env.get("tools", ())]
        env["tools"] = names
        env["collaborators"] = [identifier(k) for k in env.get("collaborators", ())]
        source = [
            {
                "source": k,
                "body": describe(
                    t, k != "Runtime" and k != "Custom profile" and (k != "Role / profile" or not private), 6500
                ),
            }
            for k, t in parts
        ]
        settings_view = params(settings)
        prompt_bytes = sum(len(x.get("content", "").encode("utf-8")) for x in messages)
        context = dict(
            history={k: v for k, v in (history or {}).items() if number(v)},
            messages=messages_view(messages, names),
            memory_included=bool(memories),
            estimated_input_tokens=(prompt_bytes + 2) // 3,
            estimate_basis="UTF-8 bytes / 3, excluding schema, images and template",
        )
        req = dict(
            provider=identifier(provider),
            model=identifier(model),
            role=identifier(role),
            requested=settings_view,
            preferences={identifier(k): identifier(str(v)) for k, v in (preferences or {}).items()},
            applied=None,
        )
        row = {
            "id": key,
            "turn": group or key,
            "Request": req,
            "Instructions": {"order": source, "runtime": env, "developer": "none separately supplied"},
            "Context": context,
            "Tools": {
                "registered": [identifier(k) for k in sorted(registered)],
                "available": names,
                "deferred": [],
                "functions": schemas(tools),
                "history": [],
                "access": env.get("access"),
                "filesystem": env.get("filesystem"),
            },
            "Execution": {"events": [], "elapsed_seconds": None},
            "Response": {
                "status": "running",
                "provider": None,
                "parsed": None,
                "rendered": None,
                "reported": {k: None for k in COUNTERS},
                "stop_reason": None,
            },
        }
        self.rows.append(row)
        capture = Capture(self, key, private)
        active = {item["turn"] for item in self.rows}
        self._turn_starts = {turn: t for turn, t in self._turn_starts.items() if turn in active}
        origin = self._turn_starts.setdefault(row["turn"], capture.start)
        row["Execution"]["turn_offset_s"] = round(capture.start - origin, 9)
        capture.mark("request")
        return capture

    def export(self, keys):
        return pretty(
            {
                "schema": "dren.harness.1",
                "traces": [sanitized(self.get(k)) for k in dict.fromkeys(keys) if self.get(k)],
            }
        )


class Capture:
    """Handles carry no prompt or captured text. A cleared trace cannot be restored by a late event."""

    def __init__(self, owner, key, private):
        self.owner, self.key, self.start, self.private = owner, key, monotonic(), private
        self.first = False
        self.epoch = owner.epoch

    @property
    def row(self):
        return self.owner.get(self.key) if self.owner.enabled and self.epoch == self.owner.epoch else None

    def mark(self, event, detail=None):
        row = self.row
        if row is None:
            return
        entry = {"at_s": round(monotonic() - self.start, 9), "event": event}
        if detail:
            entry["name"] = identifier(detail)
        row["Execution"]["events"].append(entry)
        self.owner.changed.emit()

    def wire(self, body):
        row = self.row
        if row is None:
            return
        view = params(body)
        for k in ("input", "messages"):
            if isinstance(body.get(k), list):
                view[k] = messages_view(body[k], row["Tools"]["available"])
        for k in ("instructions", "system", "baseInstructions"):
            if k in body:
                view[k] = describe(body[k])
        for k in ("dynamicTools", "tools"):
            if isinstance(body.get(k), list):
                view[k] = [identifier(t.get("function", t).get("name")) for t in body[k]]
                if k == "dynamicTools":
                    row["Tools"]["functions"].update(schemas(body[k]))
        if "adapter_tool" in body:
            self.tool(body["adapter_tool"], body.get("tool_status", "requested"))
            return
        if "model" in body:
            view["model"] = identifier(body["model"])
        if "baseInstructions" in body:
            row["Instructions"]["adapter_prefix"] = describe(body["baseInstructions"])
        if "method" in body:
            row["Request"].setdefault("adapter_calls", []).append({identifier(body["method"]): view})
        else:
            row["Request"]["applied"] = view
        self.mark("dispatched", body.get("method"))

    def calls(self, event):
        if self.row is None:
            return
        response = self.row["Response"]
        response["status"] = "tool request"
        response["parsed"] = describe(event.get("text", ""))
        response["calls"] = [
            self._known(call.get("function", {}).get("name")) for call in event.get("tool_calls", [])
        ]
        for name in response["calls"]:
            self.mark("requested", name)

    def failure(self, message):
        # Provider errors may echo the prompt or a credential. Report a category, never their body.
        if self.row is not None:
            low = str(message).lower()
            category = next(
                (
                    tag
                    for tag in (
                        "context",
                        "token limit",
                        "timeout",
                        "disconnect",
                        "interrupted",
                        "stream",
                        "tool",
                        "permission",
                        "quota",
                        "cancel",
                        "connection",
                        "credential",
                        "rate limit",
                    )
                    if tag in low
                ),
                "other",
            )
            self.row["Response"]["error_category"] = category
            self.end("failed")

    def _known(self, name):
        tools = self.row["Tools"]
        if (
            self.row["Request"]["provider"] == "chatgpt"
            and isinstance(name, str)
            and "dren_" + name in tools["available"]
        ):
            return "dren_" + name
        return identifier(name) if name in tools["available"] or name in tools["registered"] else "unavailable"

    def tool(self, name, status):
        if self.row is not None:
            name = self._known(name)
            self.private = True
            self.row["Tools"]["history"].append({"tool": identifier(name), "status": identifier(status)})
            self.mark("tool " + identifier(status), name)

    def raw(self, text):
        if self.row is not None:
            self.row["Response"]["provider"] = describe(text)
            self.row["Response"]["text_source"] = "adapter output"

    def event(self, event):
        row = self.row
        if row is None:
            return
        kind = event.get("type")
        if kind == "delta" and not self.first and event.get("text"):
            self.first = True
            self.mark("first visible delta")
        if kind == "started":
            row["Context"]["dropped_history_turns"] = event.get("dropped_history_turns", 0)
        if kind != "done":
            return
        res = row["Response"]
        metrics = event.get("metrics") or {}
        res["reported"].update({k: metrics[k] for k in COUNTERS if number(metrics.get(k))})
        reason = metrics.get("stop_reason")
        res["stop_reason"] = (
            reason
            if reason
            in (
                "length",
                "stop",
                "max_output_tokens",
                "max_tokens",
                "end_turn",
                "stop_sequence",
                "model_length",
                "model_context_window_exceeded",
                "completed",
                "refusal",
            )
            else None
        )
        if metrics.get("limit_source") in (
            "explicit",
            "model metadata",
            "published fallback",
            "compatibility fallback",
            "provider default",
        ):
            row["Request"]["limit_source"] = metrics["limit_source"]
        out = event.get("text", "")
        if event.get("tool_calls"):
            self.private = True
        if res["provider"] is None:
            self.raw(out)
            res["text_source"] = "first available completion"
        res["parsed"] = describe(out)
        res["estimated_visible_tokens"] = (len(out.encode("utf-8")) + 2) // 3
        context = row["Request"]["requested"].get("context")
        used = metrics.get("input_tokens")
        if context and number(used):
            row["Context"]["remaining_after_input"] = context - used
            row["Context"]["input_percent"] = round(used * 100 / context, 2)
        limit = metrics.get("hit_token_limit")
        res["truncated"] = (
            limit if type(limit) is bool and metrics.get("completion_status") != "unknown" else None
        )
        status = (
            "cancelled"
            if event.get("cancelled")
            else "limited"
            if res["truncated"]
            else "tool request"
            if event.get("tool_calls")
            else metrics.get("completion_status", "complete")
        )
        if status not in ("complete", "cancelled", "tool request", "incomplete", "refused", "limited"):
            status = "unknown"
        self.end(status)

    def end(self, status):
        if self.row is not None:
            self.row["Response"]["status"] = status
            self.row["Execution"]["elapsed_seconds"] = round(monotonic() - self.start, 4)
            self.mark(status)

    def render(self, text):
        if self.row is not None:
            res = self.row["Response"]
            res["rendered"] = describe(text)
            res["estimated_visible_tokens"] = (len(text.encode("utf-8")) + 2) // 3
            if res.get("provider") and res["rendered"]:
                res["unchanged"] = res["provider"]["tag"] == res["rendered"]["tag"]
            self.mark("rendered")


recorder = Recorder()


def observe(client, capture):
    client.trace_request = capture.wire if capture else None
    client.trace_response = capture.raw if capture else None


def standalone(client, role, model, messages, settings, *, benchmark=False):
    """Isolated proposals have their own schema. Comparisons retain the literal profile prompt."""
    from harness_context import compose, environment

    env = environment(
        mode="comparison" if benchmark else "local proposal",
        role=role,
        tools=(),
        state="literal benchmark" if benchmark else "structured proposal",
    )
    if benchmark:
        parts = [("Custom profile", m["content"]) for m in messages if m["role"] == "system"]
    else:
        messages, parts = compose(messages, env)
    trace = recorder.start(
        provider="local" if benchmark else "ollama",
        model=model,
        role=role,
        env=env,
        parts=parts,
        messages=messages,
        settings=settings,
        private=True,
    )
    observe(client, trace)
    return messages, trace
