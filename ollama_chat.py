# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Streaming Ollama chat with distinct model-emitted thinking and answer events."""
import json
import re
from io import BytesIO, StringIO
from time import monotonic

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from model_settings import normalize_profile
from backend import local_ollama_options, loopback_endpoint
from chat_images import attachment_images, SESSION_MAX_BYTES


MAX_TOOL_CALLS = 16
MAX_TOOL_BYTES = 64 * 1024
MAX_RECORD_BYTES = 2 * 1024**2
REQUEST_SIZE_ERROR = "Chat request exceeds 8 MiB; remove images or reduce the retained history."
TOOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,127}\Z")


def requires_thinking_stream(metadata):
    """Recognize the legacy Qwen3 template that opens thinking unconditionally."""
    if not isinstance(metadata, dict) or not isinstance(metadata.get("details"), dict):
        return False
    template = metadata.get("template")
    caps = metadata.get("capabilities")
    if (metadata["details"].get("family") != "qwen3" or not isinstance(caps, list)
            or "thinking" not in caps or not isinstance(template, str)):
        return False
    return bool(re.search(
        r'{{-?\s*if and \(ne \.Role "assistant"\) \$last\s*-?}}\s*<\|im_start\|>assistant\s*'
        r'<think>\s*{{-?\s*end\s*-?}}\s*{{-?\s*end\s*-?}}\s*\Z', template
    )) and not re.search(r"\.Think\b", template)


def thinking_options(metadata):
    """Preserve advertised choices and avoid offering Off for fixed Qwen templates."""
    info = metadata.get("thinking")
    if isinstance(info, dict) and isinstance(info.get("values"), list) and info["values"]:
        return info
    return {"values": [True]} if requires_thinking_stream(metadata) else None


def _tool_name(value):
    if not isinstance(value, str) or not TOOL_NAME.fullmatch(value):
        raise ValueError("Tool names must contain 1 to 128 letters, digits, underscores or hyphens and begin with a letter or underscore.")
    return value


def _bounded_tool_json(value, description):
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        raise ValueError(f"Invalid {description} JSON.") from error
    if len(encoded) > MAX_TOOL_BYTES:
        raise ValueError(f"{description.capitalize()} exceeds 64 KiB.")


def unique_json_fields(items):
    """Reject repeated fields before a model response can lose an earlier value."""
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("A JSON object cannot repeat a field.")
    return fields


def normalize_tool_calls(calls):
    """Validate complete native Ollama calls without executing model output."""
    if not isinstance(calls, list) or len(calls) > MAX_TOOL_CALLS:
        raise ValueError("Ollama tool_calls must be a list containing at most 16 calls.")
    normalized = []
    seen_ids = set()
    for call in calls:
        if (not isinstance(call, dict) or call.get("type", "function") != "function"
                or set(call) - {"type", "id", "index", "function"}):
            raise ValueError("Invalid Ollama function tool call.")
        function = call.get("function")
        if (not isinstance(function, dict) or not isinstance(function.get("arguments"), dict)
                or set(function) - {"name", "arguments", "index"}):
            raise ValueError("Ollama tool calls require a named function and an arguments object.")
        arguments = function["arguments"]
        _bounded_tool_json(arguments, "tool arguments")
        outgoing = {"function": {"name": _tool_name(function.get("name")), "arguments": arguments}}
        if "type" in call:
            outgoing["type"] = "function"
        if "id" in call:
            if not isinstance(call["id"], str) or not 1 <= len(call["id"]) <= 128:
                raise ValueError("Invalid Ollama tool call id.")
            # A call may be replayed in a later stream chunk. The entire
            # accumulated response is validated before the first dispatch.
            if call["id"] in seen_ids:
                raise ValueError("Ollama repeated a tool call ID. No calls in this batch ran.")
            seen_ids.add(call["id"])
            outgoing["id"] = call["id"]
        for original, destination in ((call, outgoing), (function, outgoing["function"])):
            if "index" in original:
                if type(original["index"]) is not int or not 0 <= original["index"] < 10000:
                    raise ValueError("Invalid Ollama tool call index.")
                destination["index"] = original["index"]
        normalized.append(outgoing)
    _bounded_tool_json(normalized, "tool calls")
    return normalized


def normalize_tools(tools):
    if tools is None:
        return []
    if not isinstance(tools, list) or len(tools) > 32:
        raise ValueError("Chat tools must be a list containing at most 32 functions.")
    _bounded_tool_json(tools, "tool schemas")
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise ValueError("Each chat tool must define a function.")
        function = tool["function"]
        name = _tool_name(function.get("name"))
        if name in names:
            raise ValueError("Chat tool names must be unique.")
        names.add(name)
        if "description" in function and not isinstance(function["description"], str):
            raise ValueError("Tool descriptions must be text.")
        parameters = function.get("parameters")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise ValueError("Tool parameters must define an object schema.")
        if "properties" in parameters and not isinstance(parameters["properties"], dict):
            raise ValueError("Tool parameter properties must be an object.")
        if "required" in parameters and (not isinstance(parameters["required"], list)
                or any(not isinstance(value, str) for value in parameters["required"])):
            raise ValueError("Required tool parameters must be a list of names.")
    return tools


def json_reply_status(text, hit_limit):
    def reject_constant(value):
        raise ValueError(f"{value} is outside the JSON grammar")
    try:
        json.loads(text, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return "truncated" if hit_limit else "invalid"
    return "valid"


class OllamaChatClient(QObject):
    event = Signal(object)
    state_changed = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None, endpoint="http://127.0.0.1:11434"):
        super().__init__(parent)
        self.endpoint = endpoint.rstrip("/")
        self.manager = QNetworkAccessManager(self)
        self.reply = None
        self.state = "unloaded"
        self.runtime = {}
        self.model_path = ""
        self.context = 0
        self.logs = ""
        self.thinking_supported = False
        self.thinking_required = False
        self.json_schema = None
        self.vision_supported = False
        self.allow_diagnostic_calls = False
        self.keep_alive = "5m"
        self.closing = False
        self.serial = 0
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self.abort("Ollama stopped responding for three minutes."))

    @property
    def busy(self):
        return self.reply is not None

    def set_state(self, state):
        self.state = state
        if not self.closing:
            self.state_changed.emit(state)

    def generate(self, model, messages, depth=0, context=4096, max_new_tokens=512, temperature=.7, profile=None, tools=None):
        if self.busy or self.closing:
            return False
        try:
            if not isinstance(messages, list) or not messages:
                raise ValueError("Chat requires at least one message.")
            # Write each validated message once. Long image histories can exceed
            # the request budget before all thumbnails have even been decoded.
            wire = BytesIO()
            wire.write(b'{"messages":[')
            for index, message in enumerate(messages):
                if (not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant", "tool")
                        or not isinstance(message.get("content"), str)):
                    raise ValueError("Invalid chat message.")
                if wire.tell() + len(message["content"]) > SESSION_MAX_BYTES:
                    raise ValueError(REQUEST_SIZE_ERROR)
                # Raw images would bypass portable attachment validation and must
                # never be forwarded simply because a caller supplied them.
                if "images" in message:
                    raise ValueError("Use validated image attachments instead of a raw images field.")
                role = message["role"]
                if role == "tool" and any(field in message for field in ("attachments", "sources")):
                    raise ValueError("Tool results cannot contain image attachments or document sources.")
                images = attachment_images(message.get("attachments", []))
                if images and role != "user":
                    raise ValueError("Only user messages may contain image attachments.")
                if images and not self.vision_supported:
                    raise ValueError("This model does not support images. Select an Ollama vision model or remove the images.")
                outgoing = {"role": role, "content": message["content"]}
                if images:
                    outgoing["images"] = images
                if "thinking" in message:
                    if role != "assistant" or not isinstance(message["thinking"], str):
                        raise ValueError("Only assistant messages may contain thinking text.")
                    outgoing["thinking"] = message["thinking"]
                if "tool_calls" in message:
                    if role != "assistant":
                        raise ValueError("Only assistant messages may contain tool calls.")
                    outgoing["tool_calls"] = normalize_tool_calls(message["tool_calls"])
                if role == "tool":
                    outgoing["tool_name"] = _tool_name(message.get("tool_name"))
                elif "tool_name" in message:
                    raise ValueError("Only tool results may contain a tool_name.")
                entry = json.dumps(outgoing, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                if wire.tell() + len(entry) + 1 > SESSION_MAX_BYTES:
                    raise ValueError(REQUEST_SIZE_ERROR)
                if index:
                    wire.write(b",")
                wire.write(entry)
            schemas = normalize_tools(tools)
            options_profile = dict(profile or {})
            effort = options_profile.pop("ollama_effort", None)
            if effort is not None and (not self.thinking_supported or self.thinking_required
                    or not isinstance(effort, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", effort)):
                raise ValueError("Choose a thinking level supported by this Ollama model.")
            settings = normalize_profile({**options_profile, "context": context,
                                          "max_new_tokens": max_new_tokens, "temperature": temperature},
                                         allow_model_reply_length=True)
            if settings["adapter_path"] or settings["chat_template"]:
                raise ValueError("Custom templates and LoRA folders apply to the local checkpoint. Clear them for Ollama chat.")
            if settings["no_repeat_ngram_size"] or settings["typical_p"] != 1:
                raise ValueError("This Ollama chat path does not support typical-p or no-repeat n-grams; use their defaults.")
            cap = settings["max_new_tokens"]
            options = {"num_ctx": settings["context"], "num_predict": -1 if cap is None else cap,
                       "temperature": settings["temperature"],
                       "top_p": settings["top_p"], "top_k": settings["top_k"], "min_p": settings["min_p"],
                       "repeat_penalty": settings["repetition_penalty"]}
            if settings["seed"] is not None:
                options["seed"] = settings["seed"]
            if settings["stop_strings"]:
                options["stop"] = settings["stop_strings"]
            allow_truncation = settings["context_overflow"] == "drop_oldest"
            payload = {"model": model, "stream": True, "keep_alive": self.keep_alive,
                       "truncate": allow_truncation, "shift": allow_truncation, "options": options}
            if settings["response_format"] == "json":
                if schemas:
                    raise ValueError("Automatic tool calls are paused for JSON replies.")
                payload["format"] = self.json_schema or "json"
            if schemas:
                payload["tools"] = schemas
            if self.thinking_supported:
                payload["think"] = effort if effort is not None else self.thinking_required or settings["thinking"]
            placement = getattr(self, "swarm_placement", "auto")
            if placement in ("vram", "mixed") and loopback_endpoint(self.endpoint):
                # Per-run override. In mixed mode the server chooses the split.
                if placement == "vram":
                    payload["options"]["num_gpu"] = 999
            else:
                payload = local_ollama_options(self.endpoint, payload)
            options_json = json.dumps(payload, ensure_ascii=False,
                                      separators=(",", ":")).encode("utf-8")
            wire.write(b"],")
            wire.write(options_json[1:])
            if wire.tell() > SESSION_MAX_BYTES:
                raise ValueError(REQUEST_SIZE_ERROR)
            encoded = wire.getvalue()
        except (ValueError, TypeError, UnicodeError, RecursionError) as error:
            self.failed.emit(str(error))
            return False
        self.serial += 1
        self.model_path, self.context = model, context
        self.json_reply = settings["response_format"] == "json"
        self.buffer = bytearray()
        self.answer_buffer = StringIO()
        self.thought_buffer = StringIO()
        self.show_thinking = settings["thinking"]
        self.received_thinking = False
        self.error = ""
        self.tool_calls = []
        self.total_bytes = 0
        self.completed = self.cancelled = False
        self.result = {}
        self.started_at = monotonic()
        self.first_token_at = None
        request = QNetworkRequest(QUrl(self.endpoint + "/api/chat"))
        if loopback_endpoint(self.endpoint) and self.manager.redirectPolicy() != QNetworkRequest.ManualRedirectPolicy:
            request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.SameOriginRedirectPolicy)
        request.setHeader(QNetworkRequest.ContentTypeHeader, "application/json")
        if callable(getattr(self, "trace_request", None)):
            self.trace_request(json.loads(encoded))
        reply = self.manager.post(request, encoded)
        reply.setReadBufferSize(MAX_RECORD_BYTES + 1)
        self.reply = reply
        reply.readyRead.connect(lambda: self.read(reply))
        reply.finished.connect(lambda: self.finish(reply))
        self.timer.start(180000)
        self.set_state("generating")
        return True

    def read(self, reply):
        if reply is not self.reply:
            return
        chunk = bytes(reply.readAll())
        if self.error or self.cancelled:
            return
        self.total_bytes += len(chunk)
        if self.total_bytes > 16*1024**2:
            self.abort("Ollama response exceeds 16 MiB.")
            return
        lines = chunk.split(b"\n")
        tail = lines.pop()
        for line in lines:
            if reply is not self.reply or self.cancelled or self.error:
                return
            self.buffer.extend(line)
            if len(self.buffer) > MAX_RECORD_BYTES:
                self.abort("An Ollama stream record exceeds 2 MiB.")
                return
            record, self.buffer = self.buffer, bytearray()
            if record and not record.isspace() and not self.consume(record):
                return
        self.buffer.extend(tail)
        if len(self.buffer) > MAX_RECORD_BYTES:
            self.abort("An Ollama stream record exceeds 2 MiB.")

    def consume(self, line):
        try:
            item = json.loads(line, object_pairs_hook=unique_json_fields)
            if not isinstance(item, dict):
                raise ValueError("expected an object")
            if item.get("error"):
                raise ValueError(str(item["error"]))
            if self.completed:
                raise ValueError("received data after the completion record")
            message = item.get("message", {})
            if not isinstance(message, dict):
                raise ValueError("invalid message object")
            if "tool_calls" in message:
                calls = normalize_tool_calls(message["tool_calls"])
                if calls and self.json_reply and not self.allow_diagnostic_calls:
                    raise ValueError("Unexpected tool call in a JSON reply.")
                if len(self.tool_calls) + len(calls) > MAX_TOOL_CALLS:
                    raise ValueError("Ollama returned more than 16 tool calls in one response.")
                # Native Ollama sends complete calls in each record. They are
                # accumulated, not interpreted as OpenAI argument fragments.
                self.tool_calls = normalize_tool_calls(self.tool_calls + calls)
            for field, kind in (("thinking", "thinking_delta"), ("content", "delta")):
                text = message.get(field, "")
                if not isinstance(text, str):
                    raise ValueError(f"invalid {field} stream")
                if text:
                    if self.first_token_at is None:
                        self.first_token_at = monotonic()
                    if field == "thinking":
                        self.received_thinking = True
                        if not self.show_thinking:
                            continue
                        self.thought_buffer.write(text)
                    else:
                        self.answer_buffer.write(text)
                    self.event.emit({"type": kind, "id": self.serial, "text": text})
            if item.get("done") is True:
                for key in ("eval_duration", "eval_count", "prompt_eval_count", "load_duration"):
                    if key in item and (type(item[key]) is not int or not 0 <= item[key] < 10**18):
                        raise ValueError("invalid timing or token count")
                self.completed = True
                self.result = {key: item[key] for key in ("eval_duration", "eval_count", "prompt_eval_count",
                                                         "load_duration", "done_reason") if key in item}
            self.timer.start(180000)
            return True
        except (ValueError, UnicodeError, TypeError, RecursionError) as error:
            self.abort("Ollama stream error: " + str(error)[:500])
            return False

    def finish(self, reply):
        if reply is not self.reply:
            reply.deleteLater()
            return
        if reply.property("drenFinishing"):
            return
        reply.setProperty("drenFinishing", True)
        self.read(reply)
        if self.buffer.strip() and not self.error and not self.cancelled:
            self.consume(self.buffer)
        self.buffer = b""
        self.timer.stop()
        self.reply = None
        error = self.error
        if not error and not self.cancelled and reply.error() != QNetworkReply.NoError:
            error = reply.errorString()
        if not error and not self.cancelled and not self.completed:
            error = "Ollama disconnected before completing the response. The message has not been added to history."
        reply.deleteLater()
        text, thinking = self.answer_buffer.getvalue(), self.thought_buffer.getvalue()
        self.answer_buffer.close()
        self.thought_buffer.close()
        self.set_state("ready" if self.completed or self.cancelled else "unloaded")
        if self.closing:
            return
        if error:
            self.failed.emit(error)
            return
        if callable(getattr(self, "trace_response", None)):
            self.trace_response(text)
        result = self.result
        duration = result["eval_duration"]/1e9 if "eval_duration" in result else None
        tokens = result.get("eval_count")
        metrics = {"context": self.context, "input_tokens": result.get("prompt_eval_count"),
                   "output_tokens": tokens, "generation_seconds": duration,
                   "tokens_per_second": tokens/duration if tokens is not None and duration else None,
                   "load_seconds": result["load_duration"]/1e9 if "load_duration" in result else None,
                   "total_seconds": monotonic()-self.started_at,
                   "time_to_first_token": self.first_token_at-self.started_at if self.first_token_at else None,
                   "hit_token_limit": result.get("done_reason") == "length", "backend": "ollama",
                   "stop_reason": result.get("done_reason"),
                   "generated_tokens_include_thinking": self.received_thinking,
                   "thinking_hidden": self.received_thinking and not self.show_thinking}
        if self.json_reply:
            metrics["json_status"] = ("cancelled" if self.cancelled else
                                      json_reply_status(text, metrics["hit_token_limit"]))
        if metrics["stop_reason"] not in ("stop", "length"):
            metrics.update(stop_reason=None, completion_status="unknown")
        self.runtime = metrics
        calls = [] if self.cancelled else self.tool_calls
        assistant_message = {"role": "assistant", "content": text}
        if thinking:
            assistant_message["thinking"] = thinking
        if calls:
            assistant_message["tool_calls"] = calls
        self.event.emit({"type": "done", "id": self.serial, "text": text, "thinking": thinking,
                         "tool_calls": calls, "assistant_message": assistant_message,
                         "cancelled": self.cancelled, "metrics": metrics, "insights": {}})

    def abort(self, message):
        if self.reply and not self.error:
            self.error = message
            self.reply.abort()

    def cancel(self):
        if self.reply:
            self.cancelled = True
            self.set_state("stopping")
            self.reply.abort()

    def unload(self):
        # Releasing this HTTP client does not unload a shared server model.
        # The application's explicit Unload action uses Ollama's keep_alive=0.
        reply, self.reply = self.reply, None
        self.timer.stop()
        if reply:
            reply.abort()
            self.answer_buffer.close()
            self.thought_buffer.close()
            self.buffer = b""
        self.tool_calls = []
        self.result = {}
        self.runtime = {}
        self.set_state("unloaded")

    def close(self):
        self.closing = True
        self.unload()
