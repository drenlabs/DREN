# SPDX-License-Identifier: GPL-3.0-only
"""One opt-in, verified local model request for lab assistants."""
from datetime import datetime, timezone

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtNetwork import QNetworkProxy, QNetworkRequest

from backend import OllamaClient, loopback_endpoint
from ollama_chat import OllamaChatClient


def transport_endpoint(endpoint):
    if not isinstance(endpoint, str) or not endpoint:
        return ""
    url = QUrl(endpoint, QUrl.StrictMode)
    if (not url.isValid() or url.scheme() not in ("http", "https") or
            url.userInfo() or url.hasQuery() or url.hasFragment() or not loopback_endpoint(endpoint)):
        return ""
    if url.host().rstrip(".").lower() == "localhost":
        url.setHost("127.0.0.1")
    return url.toString().rstrip("/")


def _direct(client):
    client.manager.setProxy(QNetworkProxy(QNetworkProxy.NoProxy))
    client.manager.setRedirectPolicy(QNetworkRequest.ManualRedirectPolicy)


def _resident_lease(data, model):
    """Return seconds for a known lease, 0 for cold, or None to use the app default."""
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        return None

    def tag(name):
        return name if not isinstance(name, str) or ":" in name.split("/")[-1] else name + ":latest"

    for row in data["models"]:
        if not isinstance(row, dict) or not isinstance(row.get("name") or row.get("model"), str):
            return None
        if tag(model) not in (tag(row.get("name")), tag(row.get("model"))):
            continue
        try:
            expiry = datetime.fromisoformat(row["expires_at"].replace("Z", "+00:00"))
            if expiry.tzinfo is None:
                return None
            remaining = max(0, round((expiry - datetime.now(timezone.utc)).total_seconds()))
            return -1 if remaining > 9223372036 else remaining
        except (KeyError, ValueError, TypeError, AttributeError):
            return None
    return 0


def _success(reply):
    status = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
    return type(status) is int and 200 <= status < 300


class VerifiedLocalModel(QObject):
    completed = Signal(str)
    failed = Signal(str)
    unavailable = Signal(str)
    busy_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pending = self.probe = self.client = None
        self.metadata_reply = self.chat_reply = None

    @property
    def busy(self):
        return self.pending is not None

    def start(self, endpoint, model, messages, is_current, *, max_new_tokens=768, context_size=4096,
              live_schema=None, live_text_only=False):
        if self.busy:
            return False
        if live_text_only and not (isinstance(live_schema, dict) and live_schema):
            self.failed.emit("Text-only Live requires a structured response schema.")
            return False
        address = transport_endpoint(endpoint)
        if (not address or not isinstance(model, str) or not model.strip() or model.lower().endswith((":cloud", "-cloud"))
                or not is_current(endpoint, model)):
            self.failed.emit("Choose an installed text model on the current local server.")
            return False
        self.pending = (endpoint, model, messages, is_current, max_new_tokens, context_size)
        self.live_schema = live_schema
        self.live_text_only = live_text_only
        self.probe = OllamaClient(address, self)
        _direct(self.probe)
        self.keep_alive = None
        self.probe.finished.connect(self._verified)
        self.busy_changed.emit(True)
        if not self.busy:
            return False
        if not self.probe.request("residency", "/api/ps", timeout_ms=4000):
            self._fail("The local model check could not start.")
            return False
        self.metadata_reply = self.probe.pending.get("residency", {}).get("reply")
        return True

    def _verified(self, key, data, error):
        if not self.pending or self.sender() is not self.probe:
            return
        endpoint, model, messages, is_current, limit, context = self.pending
        if key == "residency":
            if not is_current(endpoint, model):
                self._fail("The selected local model changed during verification.")
                return
            if not error and self.metadata_reply is not None and _success(self.metadata_reply):
                self.keep_alive = _resident_lease(data, model)
            if not self.probe.request("verify", "/api/show", {"model": model}, 12000):
                self._fail("The local model check could not start.")
                return
            self.metadata_reply = self.probe.pending.get("verify", {}).get("reply")
            return
        caps = data.get("capabilities") if isinstance(data, dict) else None
        if self.metadata_reply is not None and not _success(self.metadata_reply):
            missing = self.metadata_reply.attribute(QNetworkRequest.HttpStatusCodeAttribute) == 404
            self._fail("The local model server rejected or redirected the metadata request.",
                       unavailable=model if missing else "")
            return
        if error or not is_current(endpoint, model):
            self._fail(error or "The selected model is no longer a verified local text model.")
            return
        if (not isinstance(caps, list) or "completion" not in caps or
                data.get("remote_model") or data.get("remote_host")):
            self._fail("The selected model is no longer a verified local text model.", unavailable=model)
            return
        if self.live_schema is not None and not self.live_text_only and "vision" not in caps:
            self._fail("This model no longer supports vision. Choose another local Live model.", unavailable=model)
            return
        try:
            payload = messages() if callable(messages) else messages
        except (OSError, ValueError, TypeError) as exc:
            self._fail(str(exc))
            return
        # A text-only observation can include visible labels in its JSON text.
        # Reject any image or attachment even if the model also advertises vision,
        # before constructing a request or making a harness trace.
        if self.live_text_only and (
            not isinstance(payload, list) or not payload or any(
                not isinstance(m, dict) or set(m) != {"role", "content"}
                or m["role"] not in ("system", "user", "assistant") or not isinstance(m["content"], str)
                for m in payload
            )
        ):
            self._fail("Text-only Live requires plain messages without images or attachments.")
            return
        self.client = OllamaChatClient(self, transport_endpoint(endpoint))
        _direct(self.client)
        self.client.thinking_supported = "thinking" in caps
        self.client.json_schema = self.live_schema
        self.client.vision_supported = bool(self.live_schema) and not self.live_text_only and "vision" in caps
        if self.keep_alive is not None:
            self.client.keep_alive = self.keep_alive
        if self.live_schema and self.keep_alive != -1:
            # A cold one-shot assistant is normally released immediately. A live
            # task needs the next observation on the same warm worker.
            self.client.keep_alive = max(90, self.keep_alive or 0)
        self.client.failed.connect(self._client_error)
        self.client.event.connect(self._event)
        from harness_trace import standalone
        payload,self._capture = standalone(self.client,"live" if self.live_schema else "assistant",model,payload,
                                          {"response_format":"json","thinking":False,"max_new_tokens":limit,
                                           "context":context,"temperature":0})
        if not self.client.generate(model, payload, context=context, max_new_tokens=limit, temperature=0,
                                    profile={"response_format": "json", "thinking": False}) and self.busy:
            self._fail("The selected local model could not start.")
        elif self.busy:
            self.chat_reply = self.client.reply

    def _client_error(self, error):
        if self.sender() is self.client and self.busy:
            self._fail(error)

    def _event(self, event):
        if self.sender() is not self.client or not self.pending:
            return
        if self._capture:
            self._capture.event(event)
        if event.get("type") != "done":
            return
        if self.chat_reply is not None and not _success(self.chat_reply):
            self._fail("The local model server rejected or redirected the generation request.")
            return
        if event.get("cancelled") or event.get("tool_calls") or event.get("metrics", {}).get("hit_token_limit"):
            self._fail("The local model did not return a complete JSON proposal.")
            return
        text = event["text"]
        self.cancel()
        self.completed.emit(text)

    def _fail(self, message, *, unavailable=""):
        if getattr(self, "_capture", None):
            self._capture.failure(message)
        self.cancel()
        self.failed.emit(message)
        if unavailable:
            self.unavailable.emit(unavailable)

    def cancel(self):
        if getattr(self, "_capture", None) and self._capture.row and self._capture.row["Response"]["status"]=="running":
            self._capture.end("cancelled")
        self._capture = None
        active = self.busy
        self.pending = None
        clients = (self.probe, self.client)
        self.probe = self.client = None
        self.metadata_reply = self.chat_reply = None
        for client in clients:
            if client:
                client.close()
                client.deleteLater()
        if active:
            self.busy_changed.emit(False)
