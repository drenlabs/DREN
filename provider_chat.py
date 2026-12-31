# SPDX-License-Identifier: GPL-3.0-only
"""Text-only, streaming provider client for the DREN chat and swarm event interfaces."""
import json
from time import monotonic
from urllib.parse import quote

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest

import api_controls
import claude_controls
from cli_provider_specs import CLI_PROVIDERS
from chat_images import SESSION_MAX_BYTES
from model_settings import MAX_REPLY_TOKENS, validate_message_budget
from ollama_chat import json_reply_status
from provider_settings import auth_method, loopback_url, requires_api_key, set_api_headers, validated_base_url, wire_protocol


STREAM_LIMIT = 16 * 1024 * 1024
EVENT_LIMIT = 2 * 1024 * 1024
# Messages requires max_tokens even for servers without model metadata.
MESSAGES_FALLBACK_TOKENS = 4096
_LIMITS = {"length", "max_output_tokens", "max_tokens", "model_length", "model_context_window_exceeded"}
_STOPS = {"stop", "end_turn", "stop_sequence", "completed"}
_UNSUPPORTED = {"tool_use", "tool_calls", "function_call"}
_INTERRUPTIONS = {"error", "aborted", "insufficient_system_resource", "pause_turn", "content_filter",
                  "schema_enforcement_failed"}


def _openai_options(protocol, settings, model):
    """Translate explicit per-turn selections. Omission keeps the project's defaults."""
    options = {}
    effort = settings.get("openai_effort")
    tier = settings.get("openai_service_tier")
    spec = api_controls.openai_spec(model, protocol)
    known = bool(spec["efforts"] or spec["service_tiers"])
    if effort is not None:
        if (effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max")
                or known and effort not in spec["efforts"]):
            raise ValueError("Choose a supported OpenAI reasoning effort.")
        if protocol == "responses":
            options["reasoning"] = {"effort": effort}
        else:
            options["reasoning_effort"] = effort
    if tier is not None:
        if tier not in ("auto", "default", "flex", "priority", "fast") and not (
                protocol == "responses" and tier == "ultrafast"):
            raise ValueError("Choose a supported OpenAI processing speed for this API.")
        if known and tier not in ("auto", "default") and (
                "priority" if tier == "fast" else tier) not in spec["service_tiers"]:
            raise ValueError("Choose a supported OpenAI processing speed for this model.")
        options["service_tier"] = tier
    return options


def request_payload(provider, model, messages, limit, json_reply, protocol=None):
    protocol = protocol or wire_protocol({"provider": provider})
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Choose a provider model in API connections.")
    validate_message_budget(messages)
    if limit is not None and (type(limit) is not int or not 1 <= limit <= MAX_REPLY_TOKENS):
        raise ValueError("Choose a valid maximum output token count.")
    system = []
    conversation = []
    for message in messages:
        if (not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant")
                or not isinstance(message.get("content"), str)):
            raise ValueError("API connections support text conversations.")
        if message.get("attachments") or "images" in message or "tool_calls" in message:
            raise ValueError("Use a text-only conversation with an API connection.")
        if protocol == "messages" and message["role"] == "system":
            if conversation:
                raise ValueError("Claude requires system instructions before the conversation.")
            system.append(message["content"])
        else:
            conversation.append({"role": message["role"], "content": message["content"]})
    if protocol == "responses":
        if provider == "openai" and limit is not None and limit < 16:
            raise ValueError("OpenAI Responses requires a limit of at least 16 output tokens.")
        body = {"model": model, "input": conversation, "store": False, "stream": True}
        if limit is not None:
            body["max_output_tokens"] = limit
        if json_reply:
            body["text"] = {"format": {"type": "json_object"}}
            body["instructions"] = "Return exactly one JSON object following the requested structure."
        return body
    body = {"model": model, "messages": conversation, "stream": True}
    if protocol == "messages":
        ceiling = claude_controls.output_ceiling(model) if provider == "anthropic" else None
        body["max_tokens"] = limit if limit is not None else (ceiling or MESSAGES_FALLBACK_TOKENS)
        if system:
            body["system"] = "\n\n".join(system)
        if not conversation or conversation[0]["role"] != "user":
            raise ValueError("Start the conversation with a user message for Claude.")
    else:
        known_groq = provider == "groq" and api_controls.spec(provider, model)["efforts"]
        if limit is not None:
            body["max_completion_tokens" if provider == "openai" or known_groq else "max_tokens"] = limit
        if known_groq and model.startswith("openai/gpt-oss-"):
            body["include_reasoning"] = False
        elif known_groq and model == "qwen/qwen3.8-27b":
            body["reasoning_format"] = "hidden"
        if provider in ("openai", "gemini", "llamacpp"):
            body["stream_options"] = {"include_usage": True}
        if json_reply:
            body["response_format"] = {"type": "json_object"}
    return body


def http_error(status):
    detail = {
        400: "Check the model ID, token limit and request settings.",
        401: "Check the API key for this connection.",
        402: "Check your provider account balance or billing settings.",
        403: "Check the key’s permissions and access to this model.",
        404: "Check the API base URL and model ID.",
        413: "Reduce the message or conversation size.",
        429: "Check the account quota or try again after the rate limit resets.",
    }.get(status, "Try again later." if status >= 500 else "Check the provider connection.")
    return f"The API returned HTTP {status}. {detail}"


class ProviderChatClient(QObject):
    event = Signal(object)
    quota = Signal(int, object)
    account_command_requested = Signal(str, str)
    account_tool_requested = Signal(str, str, object)
    progress = Signal(str)
    state_changed = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.manager = QNetworkAccessManager(self)
        self.manager.setRedirectPolicy(QNetworkRequest.ManualRedirectPolicy)
        self.local_manager = QNetworkAccessManager(self)
        self.local_manager.setProxy(QNetworkProxy(QNetworkProxy.NoProxy))
        self.local_manager.setRedirectPolicy(QNetworkRequest.ManualRedirectPolicy)
        self.reply = None
        self.account_turn = None
        self.state = "unloaded"
        self.runtime = {}
        self.model_path = ""
        self.context = 0
        self.logs = ""
        self.profile = {}
        self._key = ""
        self.serial = 0
        self.closing = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self._abort(
            f"The API stream was idle for {self.timer.interval() // 60000} minutes."))

    @property
    def busy(self):
        return self.reply is not None or self.account_turn is not None

    def configure(self, profile, api_key):
        if self.busy:
            raise ValueError("Wait for the active API request before changing the connection.")
        self.profile = dict(profile or {})
        self._key = "" if self.profile.get("provider") == "chatgpt" else api_key or ""

    def _state(self, state):
        self.state = state
        if not self.closing:
            self.state_changed.emit(state)

    def generate(self, model, messages, depth=0, context=4096, max_new_tokens=512, temperature=.7, profile=None, tools=None,
                 *, account_command_access=False, account_swarm_actions=False, account_live=False, account_tool_names=(),
                 account_access_mode=None, account_manual=False):
        if self.busy or self.closing:
            return False
        self.runtime = {}
        provider = self.profile.get("provider")
        try:
            if tools or (account_tool_names and provider != "chatgpt"):
                raise ValueError("API connections support text generation only.")
            if profile is not None and not isinstance(profile, dict):
                raise ValueError("Choose valid request settings for this model.")
            settings = profile or {}
            self.json_reply = settings.get("response_format") == "json"
            self.model_path = self.profile.get("model", "")
            if provider == "chatgpt" or provider in CLI_PROVIDERS:
                payload = request_payload(provider, self.model_path, messages, max_new_tokens, self.json_reply)
                if provider in CLI_PROVIDERS:
                    from cli_provider_chat import CliTurn
                    turn = CliTurn(provider, self.model_path, payload["messages"], max_new_tokens, self.json_reply, self)
                else:
                    from codex_account_chat import AccountTurn
                    turn = AccountTurn(self.model_path, self.profile.get("account_ref"), payload["messages"],
                                       max_new_tokens, self.json_reply, self, command_access=account_command_access is True,
                                       swarm_actions=account_swarm_actions is True, live=account_live is True,
                                       tool_names=account_tool_names,
                                       access_mode=account_access_mode, manual_entry=account_manual,
                                       effort=settings.get("openai_effort"),
                                       service_tier=settings.get("openai_service_tier"))
                    turn.command_requested.connect(self.account_command_requested)
                    turn.tool_requested.connect(self.account_tool_requested)
                    turn.progress.connect(self._account_progress)
                self.account_turn = turn
                turn.trace_request = getattr(self, "trace_request", None)
                turn.trace_response = getattr(self, "trace_response", None)
                if callable(turn.trace_request):
                    turn.trace_request({"adapter": provider, "model": self.model_path,
                                        "messages": payload["messages"], "limit_hint": max_new_tokens,
                                        "format_requested": "json" if self.json_reply else "text"})
                self.serial += 1
                self.context = context
                turn.delta.connect(self._account_delta)
                turn.finished.connect(self._account_finished)
                turn.failed.connect(self._account_failed)
                self._state("generating")
                turn.start()
                return self.account_turn is not None
            base = validated_base_url(provider, self.profile.get("base_url", ""))
            if not isinstance(self._key, str) or len(self._key)>8192 or any(not 33 <= ord(ch) <= 126 for ch in self._key):
                raise ValueError("Enter an API key without whitespace or control characters.")
            if requires_api_key(provider) and not self._key:
                raise ValueError("Enter the API key for this connection.")
            self.protocol = wire_protocol(self.profile)
            auth_method(self.profile)
            body = request_payload(provider, self.model_path, messages, max_new_tokens, self.json_reply, self.protocol)
            headers = {}
            effort = speed = None
            if provider == "openai" or provider in api_controls.PROVIDERS:
                effort, speed = (settings.get(key) for key in api_controls.fields(provider))
                if provider == "openai":
                    body.update(_openai_options(self.protocol, settings, self.model_path))
                else:
                    headers = api_controls.apply(provider, self.model_path, body, settings)
            api_controls.apply_verbosity(provider, self.model_path, self.protocol, body,
                                         settings.get("response_verbosity"))
            if provider == "llamacpp":
                if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
                    raise ValueError("Choose a temperature between 0 and 2.")
                body["temperature"] = temperature
            encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            if len(encoded) > SESSION_MAX_BYTES:
                raise ValueError("API request exceeds 8 MiB. Reduce the conversation size.")
        except (TypeError, ValueError, UnicodeError) as error:
            self.failed.emit(str(error))
            return False

        method = {"responses": "/responses", "messages": "/messages", "chat": "/chat/completions"}[self.protocol]
        request = QNetworkRequest(QUrl(base.rstrip("/") + method))
        request.setHeader(QNetworkRequest.ContentTypeHeader, "application/json")
        request.setRawHeader(b"Accept", b"text/event-stream")
        for attribute in (QNetworkRequest.CookieLoadControlAttribute, QNetworkRequest.CookieSaveControlAttribute,
                          QNetworkRequest.AuthenticationReuseAttribute):
            request.setAttribute(attribute, QNetworkRequest.Manual)
        set_api_headers(request, self.profile, self._key)
        self.serial += 1
        self.context = context
        self.provider = provider
        self._has_model_options = (effort is not None or speed is not None or "verbosity" in body
                                   or "verbosity" in body.get("text", {}))
        # Allow slower reasoning and Flex requests time to produce the first
        # event. Recompute on every turn, including switches to other providers.
        extended = effort in ("high", "xhigh", "max") or speed == "flex"
        self.timer.setInterval((15 if extended else 3) * 60000)
        self.buffer = b""
        self.data_lines = []
        self.event_size = 0
        self.total_bytes = 0
        self.seen_end = self.cancelled = False
        self.refused = False
        self.stop_reason = ""
        self.parts = []
        self._response_summary = ""
        self.input_tokens = self.output_tokens = None
        self.cached_tokens = self.cache_write_tokens = self.reasoning_tokens = None
        self.generation_seconds = self.openrouter_cost = None
        self._limit_source = "explicit" if max_new_tokens is not None else "provider default"
        if self.protocol == "messages" and max_new_tokens is None:
            self._limit_source = ("published fallback" if body["max_tokens"] != MESSAGES_FALLBACK_TOKENS
                                  else "compatibility fallback")
        self.started_at = monotonic()
        self.first_token_at = None
        self.error = ""
        manager = self.local_manager if loopback_url(base) else self.manager
        if self.protocol == "messages" and max_new_tokens is None and self.model_path not in (".", ".."):
            # Messages has no omitted/unlimited setting. Use this model's published
            # maximum when available, including aliases resolved by the server.
            info = QNetworkRequest(request)
            info.setUrl(QUrl(base.rstrip("/") + "/models/" + quote(self.model_path, safe="")))
            info.setRawHeader(b"Accept", b"application/json")
            info.setTransferTimeout(10000)
            reply = manager.get(info)
            self.reply = reply
            size_limit = 64 * 1024
            reply.setReadBufferSize(size_limit + 1)
            def check_size():
                if reply.bytesAvailable() > size_limit:
                    reply.abort()
            def finish_lookup():
                reply.deleteLater()
                if reply is not self.reply:
                    return
                if self.cancelled or self.error:
                    # A cancelled/failed lookup must never start generation.
                    self.reply = None
                    self.timer.stop()
                    self._state("unloaded" if self.error else "ready")
                    if self.error:
                        self.failed.emit(self.error)
                    else:
                        self._done("", {"backend": provider, "hit_token_limit": False}, True)
                    return
                status = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
                if status == 200 and reply.error() == QNetworkReply.NoError and reply.bytesAvailable() <= size_limit:
                    try:
                        metadata = json.loads(bytes(reply.readAll()))
                    except (ValueError, RecursionError):
                        metadata = None
                    ceiling = metadata.get("max_tokens") if isinstance(metadata, dict) else None
                    if type(ceiling) is int and ceiling > 0:
                        body["max_tokens"] = ceiling
                        self._limit_source = "model metadata"
                self._start_stream(manager, request, json.dumps(body, ensure_ascii=False, allow_nan=False).encode(), headers)
            reply.readyRead.connect(check_size)
            reply.finished.connect(finish_lookup)
            self.timer.start()
        else:
            self._start_stream(manager, request, encoded, headers)
        self._state("generating")
        return True

    def _start_stream(self, manager, request, encoded, headers):
        for name, value in headers.items():
            request.setRawHeader(name.encode("ascii"), value.encode("ascii"))
        if callable(getattr(self, "trace_request", None)):
            # A body-only copy, after any asynchronous model lookup. Never pass
            # a request object, headers, a URL or a mutable reference to the POST.
            self.trace_request(json.loads(encoded))
        reply = manager.post(request, encoded)
        def quota():
            if reply is not self.reply or reply.property("quotaReported"):
                return
            status = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
            if status is not None:
                reply.setProperty("quotaReported", True)
                limits = {bytes(name).lower(): bytes(value) for name, value in reply.rawHeaderPairs()
                          if bytes(name).lower().startswith((b"x-ratelimit-", b"anthropic-ratelimit-", b"retry-after"))}
                self.quota.emit(int(status), limits)
        reply.metaDataChanged.connect(quota)
        reply.finished.connect(quota)
        reply.setReadBufferSize(EVENT_LIMIT)
        self.reply = reply
        reply.readyRead.connect(lambda: self._read(reply))
        reply.finished.connect(lambda: self._finish(reply))
        self.timer.start()

    def _read(self, reply, final=False):
        if reply is not self.reply or self.cancelled or self.error:
            return
        status = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
        if status is not None and not 200 <= status < 300:
            reason = "The API redirected the request. Check its base URL." if 300 <= status < 400 else http_error(status)
            if self._has_model_options and status in (400, 403, 422):
                reason += " Check whether the model and account support the selected effort and speed or verbosity."
            self._abort(reason)
            return
        chunk = bytes(reply.readAll())
        self.total_bytes += len(chunk)
        if self.total_bytes > STREAM_LIMIT:
            self._abort("The API stream exceeded 16 MiB.")
            return
        if chunk:
            self.timer.start()
        lines = (self.buffer + chunk).split(b"\n")
        self.buffer = b"" if final else lines.pop()
        if final:
            lines.append(b"")
        try:
            if len(self.buffer) > EVENT_LIMIT:
                raise ValueError("The API stream contained an oversized event.")
            for line in lines:
                if self.cancelled or reply is not self.reply:
                    break
                line = line.removesuffix(b"\r")
                if line.startswith(b"data:") or line == b"data":
                    self.event_size += len(line)
                    if self.event_size > EVENT_LIMIT:
                        raise ValueError("The API stream contained an oversized event.")
                    self.data_lines.append(line[5:].removeprefix(b" "))
                elif not line and self.data_lines:
                    data = b"\n".join(self.data_lines)
                    self.data_lines.clear()
                    self.event_size = 0
                    if data.strip():
                        self._consume(data)
        except (UnicodeError, json.JSONDecodeError, KeyError, TypeError, AttributeError, RecursionError):
            self._abort("The API returned an invalid stream event.")
        except ValueError as error:
            self._abort(str(error))

    def _consume(self, data):
        if self.seen_end:
            raise ValueError("The API sent more data after the stream ended.")
        if data.strip() == b"[DONE]" and self.protocol == "chat":
            self.seen_end = True
            return
        frame = json.loads(data)
        if not isinstance(frame, dict):
            raise ValueError("The API returned an invalid stream event.")
        if frame.get("error") or frame.get("type") == "error":
            # An upstream message can quote the prompt or credentials.
            raise ValueError("The provider reported an error during streaming. Check the model and account quota.")
        usage = frame.get("usage") or {}
        text = None
        if self.protocol == "responses":
            kind = frame.get("type")
            if kind in ("response.output_text.delta", "response.refusal.delta"):
                text = frame["delta"]
                self.refused |= kind == "response.refusal.delta"
            elif kind in ("response.completed", "response.incomplete", "response.failed"):
                response = frame.get("response")
                if not isinstance(response, dict):
                    raise ValueError("The API returned an invalid response event.")
                if kind == "response.failed" or response.get("error"):
                    raise ValueError("The provider could not complete the response. Check the model and account quota.")
                if kind == "response.incomplete":
                    reason = (response.get("incomplete_details") or {}).get("reason")
                    if reason != "max_output_tokens":
                        raise ValueError("The provider stopped before completing the response.")
                    self.stop_reason = reason
                else:
                    self.stop_reason = "completed"
                # Only the provider's published summary belongs in the UI.
                # Never parse raw reasoning, encrypted data or signature fields.
                self._response_summary = "\n\n".join(
                    part["text"] for item in response.get("output") or ()
                    if isinstance(item, dict) and item.get("type") == "reasoning"
                    and isinstance(item.get("summary"), list)
                    for part in item["summary"] if isinstance(part, dict)
                    and part.get("type") == "summary_text" and isinstance(part.get("text"), str)
                )[:16384]
                text = self._response_suffix(response)
                self.seen_end = True
                usage = response.get("usage") or {}
            elif kind in ("response.output_item.added", "response.output_item.done"):
                if frame["item"].get("type") in ("function_call", "custom_tool_call", "computer_call", "shell_call"):
                    raise ValueError("The provider requested a tool during a text-only conversation.")
        elif self.protocol == "messages":
            kind = frame.get("type")
            if kind == "message_start":
                usage = frame["message"].get("usage") or {}
            elif kind == "content_block_start":
                block = frame["content_block"]
                if block["type"] == "text":
                    text = block.get("text")
                elif block["type"] in ("tool_use", "server_tool_use"):
                    raise ValueError("The provider requested a tool during a text-only conversation.")
            elif kind == "content_block_delta":
                delta = frame["delta"]
                if delta["type"] == "text_delta":
                    text = delta["text"]
            elif kind == "message_delta":
                self.stop_reason = frame["delta"].get("stop_reason") or self.stop_reason
            elif kind == "message_stop":
                self.seen_end = True
        else:
            if self.provider == "groq" and not usage:
                usage = (frame.get("x_groq") or {}).get("usage") or {}
            for choice in frame["choices"]:
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                if delta.get("tool_calls") or delta.get("function_call"):
                    raise ValueError("The provider requested a tool during a text-only conversation.")
                text = delta.get("content") or delta.get("refusal")
                self.refused |= bool(delta.get("refusal"))
                if self.provider == "mistral" and isinstance(text, list):
                    # Only answer text belongs in the chat transcript or the
                    # next worker's input. Reasoning chunks are separate.
                    fragments = []
                    for chunk in text:
                        if chunk.get("type") == "thinking":
                            continue
                        if chunk.get("type") != "text" or not isinstance(chunk.get("text"), str):
                            raise ValueError("The API returned an invalid text fragment.")
                        fragments.append(chunk["text"])
                    text = "".join(fragments)
                self.stop_reason = choice.get("finish_reason") or self.stop_reason
                break
        if self.stop_reason in _UNSUPPORTED:
            raise ValueError("The provider requested a tool during a text-only conversation.")
        if self.stop_reason in _INTERRUPTIONS:
            raise ValueError(f"The API stopped before completing the response ({self.stop_reason}).")
        self._usage(usage)
        if text is not None and not isinstance(text, str):
            raise ValueError("The API returned an invalid text fragment.")
        if text:
            if self.first_token_at is None:
                self.first_token_at = monotonic()
            self.parts.append(text)
            self.event.emit({"type": "delta", "id": self.serial, "text": text})

    def _response_suffix(self, response):
        """Honor final visible text even if a proxy coalesced stream deltas."""
        final = []
        for item in response.get("output") or ():
            if item.get("type") != "message" or item.get("role") != "assistant":
                continue
            for part in item.get("content") or ():
                if part.get("type") == "output_text":
                    final.append(part["text"])
                elif part.get("type") == "refusal":
                    final.append(part["refusal"])
                    self.refused = True
        if not final:
            return None
        complete = "".join(final)
        streamed = "".join(self.parts)
        if not complete.startswith(streamed):
            raise ValueError("The API’s final text differs from the stream. Retry before using this answer.")
        return complete[len(streamed):]

    def _usage(self, usage):
        """Only consume numeric counters. Repeated stream usage is cumulative."""
        if not usage:
            return
        incoming, outgoing = (("prompt_tokens", "completion_tokens") if self.protocol == "chat"
                              else ("input_tokens", "output_tokens"))
        input_details = usage.get(incoming + "_details") or {}
        output_details = usage.get(outgoing + "_details") or {}
        values = {
            "input_tokens": usage.get(incoming),
            "output_tokens": usage.get(outgoing),
            "cached_tokens": input_details.get("cached_tokens", usage.get("prompt_cache_hit_tokens")),
            "cache_write_tokens": input_details.get("cache_write_tokens"),
            "reasoning_tokens": output_details.get("reasoning_tokens"),
        }
        if self.protocol == "messages":
            values.update(cached_tokens=usage.get("cache_read_input_tokens"),
                          cache_write_tokens=usage.get("cache_creation_input_tokens"),
                          reasoning_tokens=output_details.get("thinking_tokens"))
        if self.provider == "groq":
            duration = usage.get("completion_time")
            if type(duration) in (int, float) and 1e-9 <= duration < 2**63:
                self.generation_seconds = duration
        elif self.provider == "openrouter":
            cost = usage.get("cost")
            if type(cost) in (int, float) and 0 <= cost < 2**63:
                self.openrouter_cost = cost
        for attr, value in values.items():
            if value is not None:
                if type(value) is not int or not 0 <= value < 2**63:
                    raise ValueError("The API returned an invalid token count.")
                setattr(self, attr, value)

    def _abort(self, reason):
        if self.reply and not self.error:
            self.error = reason
            self.reply.abort()

    def _finish(self, reply):
        if reply is not self.reply:
            reply.deleteLater()
            return
        if reply.property("finishing"):
            return
        reply.setProperty("finishing", True)
        self._read(reply, final=True)
        error = self.error
        if not self.cancelled and not error:
            if reply.error() != QNetworkReply.NoError:
                error = "Could not complete the API connection. Check the network, TLS certificate and base URL."
            elif not self.seen_end and not (self.protocol == "chat" and self.stop_reason):
                error = "The API disconnected before completing the response."
        self.reply = None
        self.timer.stop()
        reply.deleteLater()
        self._state("unloaded" if error else "ready")
        if self.closing:
            return
        text = "".join(self.parts)
        if callable(getattr(self, "trace_response", None)):
            # Only the visible text channel. Provider envelopes can contain
            # sensitive fields that never belong in a diagnostic record.
            self.trace_response(text)
        if error:
            self.failed.emit(error)
            return
        limited = self.stop_reason in _LIMITS
        reason = self.stop_reason if self.stop_reason in _STOPS | _LIMITS | {"refusal"} else None
        status = ("cancelled" if self.cancelled else "incomplete" if limited else
                  "refused" if self.refused or reason == "refusal" else "complete" if reason else "unknown")
        total_input = self.input_tokens
        if self.protocol == "messages" and total_input is not None:
            # Claude's input_tokens excludes both cache reads and writes.
            total_input += (self.cached_tokens or 0) + (self.cache_write_tokens or 0)
        metrics = {"backend": self.provider, "input_tokens": total_input, "output_tokens": self.output_tokens,
                   "cached_tokens": self.cached_tokens, "cache_write_tokens": self.cache_write_tokens,
                   "reasoning_tokens": self.reasoning_tokens, "stop_reason": reason,
                   "completion_status": status, "limit_source": self._limit_source,
                   "time_to_first_token": self.first_token_at - self.started_at if self.first_token_at else None,
                   "total_seconds": monotonic() - self.started_at, "hit_token_limit": limited}
        if self.generation_seconds is not None and self.output_tokens is not None:
            metrics.update(generation_seconds=self.generation_seconds,
                           tokens_per_second=self.output_tokens / self.generation_seconds)
        if self.openrouter_cost is not None:
            metrics["openrouter_cost"] = self.openrouter_cost
        if self._response_summary:
            metrics["reasoning_summary"] = self._response_summary
            self._response_summary = ""
        self._done(text, metrics, self.cancelled)

    def _account_progress(self, text):
        if self.sender() is self.account_turn:
            self.progress.emit(text)

    def _account_delta(self, text):
        if self.sender() is self.account_turn:
            self.event.emit({"type": "delta", "id": self.serial, "text": text})

    def _account_finished(self, text, metrics, cancelled):
        if self.sender() is not self.account_turn:
            return
        observation = None
        if not cancelled and text.lstrip().startswith(("<dren_sleep>", "{")):
            observation = getattr(self.account_turn, "resume_measurement", None)
        self.account_turn.deleteLater()
        self.account_turn = None
        self._state("ready")
        self._done(text, metrics, cancelled, observation=observation)

    def _done(self, text, metrics, cancelled, *, observation=None):
        if self.json_reply:
            metrics["json_status"] = "cancelled" if cancelled else json_reply_status(text, metrics["hit_token_limit"])
        self.runtime = {k: v for k, v in metrics.items() if k != "reasoning_summary"}
        self.event.emit({"type": "done", "id": self.serial, "text": text, "thinking": "", "metrics": metrics,
                         **({"_before_sleep": observation} if observation else {}),
                         "insights": {}, "tool_calls": [], "assistant_message": {"role": "assistant", "content": text},
                         "cancelled": cancelled})

    def _account_failed(self, error):
        if self.sender() is not self.account_turn:
            return
        self.account_turn.deleteLater()
        self.account_turn = None
        self._state("unloaded")
        self.failed.emit(error)

    def answer_account_command(self, token, text, share, *, success=True):
        if self.account_turn and self.profile.get("provider") == "chatgpt":
            self.account_turn.answer_command(token, text, share, success=success)

    def cancel(self):
        if self.account_turn:
            self._state("stopping")
            self.account_turn.cancel()
            return
        if self.reply:
            self.cancelled = True
            self._state("stopping")
            self.reply.abort()

    def unload(self):
        if self.account_turn:
            turn, self.account_turn = self.account_turn, None
            turn.shutdown()
            turn.deleteLater()
        reply, self.reply = self.reply, None
        self.timer.stop()
        if reply:
            reply.abort()
        self.runtime = {}
        self._key = ""
        self._state("unloaded")

    def close(self):
        self.closing = True
        self.unload()
