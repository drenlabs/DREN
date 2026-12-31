# SPDX-License-Identifier: GPL-3.0-only
"""Isolated text-only Live turns for Chat's native checkpoint or approved provider."""
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal

from chat_backend import LocalChatClient
from live_assist import action_schema
from provider_chat import ProviderChatClient


# Only the locally defined grammar is trusted as system text. The runtime
# schema's launch.name enum can contain arbitrary desktop launcher titles.
_TEXT_ACTIONS = {
    option["properties"]["action"]["const"]: option
    for verifying in (False, True)
    for option in action_schema(guide=False, text_only=True, verifying=verifying)["oneOf"]
}


def _wire_grammar(schema):
    """Select this phase's actions without promoting any observation into instructions."""
    names = [row["properties"]["action"]["const"] for row in schema["oneOf"]]
    if not names or any(name not in _TEXT_ACTIONS for name in names):
        raise ValueError("Live needs a supported text-only decision schema.")
    if "click_label" in names and "launch" not in names:
        mode = "Desktop search. Click only the matched result, ask a question or answer."
    elif "click_label" in names:
        mode = ("Control. DREN can move the pointer to a visible label, click, type, press keys, "
                "scroll and open apps after its checks. Propose the next action when requested.")
    elif "mark_label" in names:
        mode = "Guide is view-only. You can mark a visible label, but cannot send mouse or keyboard input."
    else:
        mode = "Verify the last result. No mouse, keyboard or launch action can run during verification."
    lines = [mode + " You receive screen text only. Never guess coordinates.",
             'Return one flat JSON object without Markdown. Set "action" to one row name and put its fields '
             'alongside "action". No extra keys or nested arguments. Values are strings unless marked otherwise. '
             'A ? marks an optional field.']
    for name in names:
        option = _TEXT_ACTIONS[name]
        fields = []
        for key, rule in option["properties"].items():
            if key == "action":
                continue
            field = key if key in option["required"] else key + "?"
            if "enum" in rule:
                field += "=" + "|".join(rule["enum"])
            elif rule.get("type") == "integer":
                field += f"=nonzero integer {rule['minimum']} to {rule['maximum']}"
            fields.append(field)
        lines.append(name + " → " + (", ".join(fields) or "no other fields"))
    return "\n".join(lines)


@dataclass(frozen=True, repr=False)
class _Route:
    backend: str
    target: str
    profile: dict
    store: object = None
    credential: object = None


def chat_route(page):
    """Snapshot Chat's validated target without fetching or storing credentials."""
    tag = page.tag or {}
    if tag.get("backend") == "local" and tag.get("path"):
        client = page.local_client
        if client.runtime.get("weights_modified", client.runtime.get("revision")) or client.weight_operation:
            raise ValueError("Live cannot use unsaved weight edits. Finish editing and select a saved checkpoint.")
        return _Route("local", tag["path"], {
            "adapter_path": page.profile.get("adapter_path", ""),
            "adapter_scale": page.profile.get("adapter_scale", 1.0),
        })
    if tag.get("backend") == "api":
        profile = dict(tag.get("api_profile") or {})
        store = page.provider_store
        if not store or not profile.get("id") or not profile.get("model") or profile not in store.profiles():
            raise ValueError("The connection changed. Select the model again in Chat.")
        version = getattr(store, "credential_version", None)
        return _Route("api", profile["model"], profile, store, version(profile["id"]) if callable(version) else None)
    raise ValueError("Select an available model in Chat before starting Live.")


def _text_messages(messages, schema):
    items = messages() if callable(messages) else messages
    if not isinstance(items, list) or not items or any(
        not isinstance(m, dict) or set(m) != {"role", "content"}
        or m["role"] not in ("system", "user", "assistant") or not isinstance(m["content"], str)
        for m in items
    ):
        raise ValueError("Live can send only plain text to this model. Images and attachments are blocked.")
    data = [dict(m) for m in items]
    grammar = _wire_grammar(schema)
    if data[0]["role"] == "system":
        data[0]["content"] += "\n" + grammar
    else:
        data.insert(0, {"role": "system", "content": grammar})
    return data


class LiveChatModel(QObject):
    """The panel owns screen-sharing consent and pins the route in is_current."""

    completed = Signal(str)
    failed = Signal(str)
    unavailable = Signal(str)
    busy_changed = Signal(bool)

    def __init__(self, page, parent=None):
        super().__init__(parent)
        self.page = page
        self.client = self.pending = None
        self._closed = False
        self._serial = 0

    @property
    def busy(self):
        return self.pending is not None

    def _current(self, request):
        endpoint, model, is_current, route = request
        try:
            return is_current(endpoint, model) and chat_route(self.page) == route
        except (ValueError, KeyError, OSError, RuntimeError, TypeError):
            return False

    def start(self, endpoint, model, messages, is_current, *, max_new_tokens=768, context_size=4096,
              live_schema=None, live_text_only=False):
        if self.busy or self._closed:
            return False
        if not live_text_only or not isinstance(live_schema, dict) or not live_schema:
            self.failed.emit("This Chat model needs a text-only Live observation.")
            return False
        if not model or not is_current(endpoint, model):
            self.failed.emit("The Chat selection changed. Restart Live.")
            return False
        try:
            route = chat_route(self.page)
        except ValueError as error:
            self.failed.emit(str(error))
            return False
        self._serial += 1
        request = self.pending = endpoint, model, is_current, route
        self.busy_changed.emit(True)
        if self.pending is not request:
            return False
        try:
            payload = _text_messages(messages, live_schema)
            if self.pending is not request:
                return False
            if not self._current(request):
                return self._changed()
            # Keep a native worker warm across observations. Never reuse Chat's
            # event stream, tools, history, traces or authenticated HTTP client.
            if route.backend == "api":
                self._release()
            if self.client is None:
                self.client = ProviderChatClient(self) if route.backend == "api" else LocalChatClient(self)
                self.client.event.connect(self._event)
                self.client.failed.connect(self._client_error)
            options = {}
            if route.backend == "api":
                self.client.configure(route.profile, route.store.api_key(route.profile["id"]))
                # ProviderChatClient translates this to each protocol's supported
                # format. Messages/CLI routes use instructions for plain JSON.
                settings = {"response_format": "json"}
                if route.profile["provider"] == "chatgpt":
                    options["account_live"] = True
            else:
                settings = {**route.profile, "thinking": False, "context_overflow": "stop"}
            if self.pending is not request:
                return False
            if not self._current(request):
                return self._changed()
            started = self.client.generate(route.target, payload, context=context_size, max_new_tokens=max_new_tokens,
                                           temperature=0, profile=settings, **options)
        except (KeyError, OSError, TypeError, ValueError, RuntimeError):
            if self.pending is request:
                self._fail("Live could not prepare a text-only request. Check the model and connection in Chat.")
            return False
        if not started and self.pending is request:
            self._fail("The selected Chat model could not start.")
        return started

    def _client_error(self, message):
        if self.sender() is self.client and self.busy:
            self._fail(message)

    def _event(self, event):
        if self.sender() is not self.client or not self.busy or event.get("type") not in ("ready", "done"):
            return
        request = self.pending
        # Native workers emit ready immediately before sending a queued prompt.
        if not self._current(request):
            return self._changed()
        if event["type"] == "ready":
            return
        text = event.get("text")
        metrics = event.get("metrics") or {}
        if (event.get("cancelled") or event.get("tool_calls") or metrics.get("hit_token_limit")
                or metrics.get("completion_status") in ("refused", "incomplete", "cancelled")
                or metrics.get("json_status", "valid") != "valid" or not isinstance(text, str) or not text.strip()):
            self._fail("The selected Chat model did not return a complete Live decision.")
            return
        # The panel's parse_action validates each decision against the current
        # guide/control mode and observation before any desktop input.
        serial = self._serial
        self.pending = None
        if request[3].backend == "api":
            self._release()
        self.busy_changed.emit(False)
        if self._serial == serial and self._current(request):
            self.completed.emit(text)

    def _changed(self):
        model = self.pending[1]
        self._fail("The Chat model or connection changed. Restart Live.")
        self.unavailable.emit(model)
        return False

    def _fail(self, message):
        self.cancel()
        self.failed.emit(message)

    def _release(self):
        client, self.client = self.client, None
        if client is not None:
            client.close()
            client.deleteLater()

    def cancel(self):
        self._serial += 1
        active = self.busy
        self.pending = None
        self._release()
        if active:
            self.busy_changed.emit(False)

    def close(self):
        self._closed = True
        self.cancel()
