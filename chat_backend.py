# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Qt process transport for the offline, persistent model worker."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from runtime_paths import worker_python, worker_script, worker_environment, start_external_process
from inference_placement import load_policy
from model_settings import MAX_CHAT_BYTES, MAX_CONTEXT, MIN_CONTEXT, normalize_profile, numeric, validate_message_budget
from local_tool_protocol import (ToolFrameStream, is_machine_check, normalize_local_tools,
                                 parse_local_tool_response, prepare_local_tool_messages, recover_user_proposal, requested_new_file)


class LocalChatClient(QObject):
    event = Signal(object)
    weight_event = Signal(object)
    state_changed = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None, python=None, worker=None):
        super().__init__(parent)
        self.python = Path(python) if python is not None else worker_python()
        self.worker = worker_script(worker or "local_worker.py")
        self.process = None
        self.state = "unloaded"
        self.model_path = ""
        self.context = 0
        self.adapter_path = ""
        self.placement_policy = None
        self.swarm_placement = "auto"
        self.runtime = {}
        self.serial = 0
        self.current_id = None
        self.pending = None
        self.buffer = b""
        self.logs = ""
        self.closing = False
        self.active_tool_names = ()
        self.tool_stream = None
        self.machine_check = False
        self.new_file = ""
        self.weight_operation = None
        self.load_timer = QTimer(self)
        self.load_timer.setSingleShot(True)
        self.load_timer.timeout.connect(lambda: self.abort("Local model loading timed out."))
        self.weight_timer = QTimer(self)
        self.weight_timer.setSingleShot(True)
        self.weight_timer.timeout.connect(lambda: self.abort("Live weight operation timed out; the model was released."))

    @property
    def busy(self):
        return self.state in ("loading", "generating", "stopping", "inspecting", "editing")

    def set_state(self, state):
        self.state = state
        if not self.closing:
            self.state_changed.emit(state)

    def write(self, command):
        if self.process and self.process.state() == QProcess.Running:
            self.process.write((json.dumps(command, ensure_ascii=False)+"\n").encode())

    def load(self, path, context=4096, adapter_path=""):
        if self.busy:
            return False
        try:
            context = numeric(context, MIN_CONTEXT, MAX_CONTEXT, "Execution context", True)
        except ValueError as error:
            self.failed.emit(str(error))
            return False
        try:
            placement = load_policy()
            if self.swarm_placement in ("vram", "mixed"):
                placement = {**placement, "mode": "gpu" if self.swarm_placement == "vram" else "hybrid"}
        except (OSError, ValueError) as error:
            self.failed.emit(f"Cannot read native device selection: {error}")
            return False
        if sys.platform == "darwin" and placement["mode"] in ("gpu", "hybrid"):
            self.failed.emit("CUDA placement is unavailable on Mac. Use Auto in Swarm and choose "
                             "Automatic, Metal or CPU in Local Hardware.")
            return False
        if (self.state == "ready" and str(path) == self.model_path and context <= self.context
                and adapter_path == self.adapter_path and placement == self.placement_policy):
            return True
        if self.state == "ready" and self.runtime.get("weights_modified", self.runtime.get("revision")):
            self.failed.emit("The loaded model has live weight edits. Unload it explicitly to discard them before changing the model, adapter, context capacity or device.")
            return False
        self.unload()
        if not self.python.is_file() or not self.worker.is_file():
            self.failed.emit(f"Local runtime is missing: {self.python}. Configure DREN_WORKER_PYTHON or workerPython in runtime.json.")
            return False
        self.model_path, self.context = str(path), context
        self.adapter_path = adapter_path
        self.placement_policy = placement
        self.buffer, self.logs = b"", ""
        self.serial += 1
        self.current_id = self.serial
        process = QProcess(self)
        self.process = process
        env = QProcessEnvironment()
        for key, value in worker_environment().items():
            env.insert(key, value)
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(self.worker.parent))
        process.readyReadStandardOutput.connect(lambda: self.read_output(process))
        process.readyReadStandardError.connect(lambda: self.read_logs(process))
        process.started.connect(lambda: self.write({"command": "load", "id": self.current_id,
                                                   "path": self.model_path, "context": self.context,
                                                   "adapter_path": self.adapter_path, "placement": self.placement_policy}))
        process.errorOccurred.connect(lambda error: self.process_error(process, error))
        process.finished.connect(lambda code, status: self.process_finished(process, code))
        self.set_state("loading")
        self.load_timer.start(180000)
        try:
            start_external_process(process, self.python, ["-u", str(self.worker)])
        except OSError as error:
            if self.process is process:
                self.abort(str(error))
            return False
        return self.process is process

    def generate(self, path, messages, depth=0, context=4096, max_new_tokens=512, temperature=0.7, profile=None, tools=None):
        if self.busy:
            return False
        try:
            validate_message_budget(messages)
            enabled_tools = normalize_local_tools(tools)
            if enabled_tools:
                transport_messages, tool_names = prepare_local_tool_messages(messages, tools)
            else:
                # Preserve the existing text-only transport when tools are off.
                tool_names, transport_messages = (), []
                for message in messages:
                    if (not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant")
                            or not isinstance(message.get("content"), str)):
                        raise ValueError("Invalid chat message.")
                    if message.get("attachments") or message.get("images"):
                        raise ValueError("The local checkpoint supports text only. Select an Ollama vision model or remove the images.")
                    if "attachments" in message and not isinstance(message["attachments"], list):
                        raise ValueError("Invalid image attachment list.")
                    transport_messages.append({"role": message["role"], "content": message["content"]})
            settings = normalize_profile({**(profile or {}), "context": context, "max_new_tokens": max_new_tokens,
                                          "temperature": temperature}, allow_model_reply_length=True)
            if settings["response_format"] == "json":
                raise ValueError("JSON replies require an Ollama model.")
            if tool_names:
                # Dropping ordinary user/assistant pairs could separate a call
                # from its result after tool roles are translated to text.
                settings["context_overflow"] = "stop"
        except ValueError as error:
            self.failed.emit(str(error))
            return False
        request = {"command": "generate", "messages": transport_messages, "depth": depth,
                   "max_new_tokens": max_new_tokens, "temperature": temperature, "profile": settings,
                   "_dren_tool_names": tool_names, "_dren_machine_check": bool(tool_names and is_machine_check(messages)),
                   "_dren_new_file": requested_new_file(messages, tool_names)}
        if len(json.dumps(request, ensure_ascii=False).encode()) > MAX_CHAT_BYTES - 1024:
            self.failed.emit("Chat request exceeds 8 MiB; reduce the retained history.")
            return False
        if not self.load(path, context, settings["adapter_path"]):
            return False
        if self.state == "loading":
            self.pending = request
        else:
            self.send_generation(request)
        return True

    def send_generation(self, request):
        if callable(getattr(self, "trace_request", None)):
            self.trace_request(request)
        self.serial += 1
        self.current_id = self.serial
        self.pending = None
        self.active_tool_names = tuple(request.get("_dren_tool_names", ()))
        self.machine_check = request.get("_dren_machine_check", False)
        self.new_file = request.get("_dren_new_file", "")
        self.tool_stream = ToolFrameStream(hold_initial_json=bool(self.new_file)) if self.active_tool_names else None
        self.set_state("generating")
        self.write({**{key: value for key, value in request.items() if not key.startswith("_dren_")}, "id": self.current_id})

    def request_weights(self, operation, payload=None):
        """Request one bounded operation on the currently loaded, idle model."""
        try:
            if operation not in ("list", "read", "apply", "undo"):
                raise ValueError("Unknown live weight operation.")
            if self.state != "ready" or not self.process or self.process.state() != QProcess.Running:
                raise ValueError("Load the model and wait for it to become idle before inspecting or editing weights.")
            payload = {} if payload is None else payload
            if not isinstance(payload, dict):
                raise ValueError("Live weight arguments must be an object.")
            encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
            if len(encoded.encode("utf-8")) > 64*1024:
                raise ValueError("Live weight arguments exceed 64 KiB.")
            payload = json.loads(encoded)
        except (ValueError, TypeError, UnicodeError, RecursionError) as error:
            self.weight_event.emit({"type": "weights_error", "id": None, "operation": operation,
                                    "message": str(error)})
            return False
        self.serial += 1
        self.current_id = self.serial
        self.weight_operation = operation
        self.set_state("editing" if operation in ("apply", "undo") else "inspecting")
        self.weight_timer.start(30000)
        self.write({"command": "weights_"+operation, "id": self.current_id, "payload": payload})
        return True

    def generation_delta(self, event):
        """Keep protocol framing out of the transcript while preserving plain streaming."""
        text = event.get("text", "")
        visible = self.tool_stream.feed(text) if self.tool_stream else text
        if visible:
            self.event.emit({**event, "text": visible})

    def read_output(self, process):
        if process is not self.process:
            return
        self.buffer += bytes(process.readAllStandardOutput())
        if len(self.buffer) > 8*1024**2:
            self.abort("Worker protocol exceeded its message limit.")
            return
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Expected an object")
            except (ValueError, UnicodeError):
                self.abort("Invalid local worker response. " + line[:150].decode("utf-8", "replace"))
                return
            if event.get("id") != self.current_id:
                continue
            kind = event.get("type")
            if kind in ("weights_result", "weights_error"):
                if not self.weight_operation or event.get("operation") != self.weight_operation:
                    continue
                self.weight_timer.stop()
                self.weight_operation = None
                if kind == "weights_error" and event.get("fatal"):
                    self.unload()
                    self.weight_event.emit(event)
                    return
                result = event.get("result", {})
                if kind == "weights_result" and isinstance(result, dict):
                    for key in ("model_id", "session_id", "revision", "undo_token", "weights_modified"):
                        if key in result:
                            self.runtime[key] = result[key]
                self.set_state("ready")
                self.weight_event.emit(event)
            elif self.weight_operation:
                if kind == "error":
                    operation, self.weight_operation = self.weight_operation, None
                    self.weight_timer.stop()
                    self.set_state("ready")
                    self.weight_event.emit({"type": "weights_error", "id": self.current_id,
                                            "operation": operation, "message": event.get("message", "Live weight operation failed.")})
                # Weight commands never leak into the chat transcript.
                continue
            elif kind == "ready":
                self.load_timer.stop()
                self.runtime = event
                self.set_state("ready")
                self.event.emit(event)
                if self.pending:
                    self.send_generation(self.pending)
            elif kind == "done":
                self.runtime.update(event.get("metrics", {}))
                stopped = self.state == "stopping" or bool(event.get("cancelled"))
                if callable(getattr(self, "trace_response", None)):
                    self.trace_response(event.get("text", ""))
                # Only this client's validated complete frame may produce a
                # tool call; never forward incidental worker-side fields.
                event = {key: value for key, value in event.items() if key not in ("tool_calls", "assistant_message")}
                if stopped:
                    event["cancelled"] = True
                    if self.tool_stream:
                        event["text"] = ToolFrameStream(hold_initial_json=bool(self.new_file)).feed(event.get("text", ""))
                try:
                    parsed = None
                    if not stopped:
                        text = event.get("text", "")
                        if self.machine_check or self.new_file:
                            parsed = recover_user_proposal(text, self.active_tool_names, filename=self.new_file)
                        parsed = parsed or parse_local_tool_response(text, self.active_tool_names)
                except ValueError as error:
                    self.active_tool_names = ()
                    self.tool_stream = None
                    self.set_state("ready")
                    self.failed.emit(str(error))
                    continue
                if parsed:
                    event.update(parsed)
                self.active_tool_names = ()
                self.tool_stream = None
                self.set_state("ready")
                self.event.emit(event)
            elif kind == "error":
                self.load_timer.stop()
                self.pending = None
                self.active_tool_names = ()
                self.tool_stream = None
                if self.state == "loading":
                    self.unload()
                else:
                    self.set_state("ready")
                self.failed.emit(event.get("message", "Unknown local inference error"))
            elif kind == "delta":
                self.generation_delta(event)
            else:
                self.event.emit(event)

    def read_logs(self, process):
        self.logs = (self.logs + bytes(process.readAllStandardError()).decode("utf-8", "replace"))[-12000:]

    def process_error(self, process, error):
        if process is self.process and error == QProcess.FailedToStart:
            self.abort(process.errorString())
            process.deleteLater()

    def process_finished(self, process, code):
        if process is self.process:
            self.read_output(process)
            was_busy = self.busy
            self.process = None
            self.load_timer.stop()
            self.pending = None
            self.weight_timer.stop()
            operation, self.weight_operation = self.weight_operation, None
            self.active_tool_names = ()
            self.tool_stream = None
            self.runtime = {}
            self.set_state("unloaded")
            if was_busy and not self.closing:
                message = f"Local worker exited (code {code}). " + self.logs[-1000:]
                if operation:
                    self.weight_event.emit({"type": "weights_error", "id": self.current_id,
                                            "operation": operation, "message": message})
                else:
                    self.failed.emit(message)
        process.deleteLater()

    def cancel(self):
        if self.weight_operation:
            operation, request_id = self.weight_operation, self.current_id
            self.unload()
            self.weight_event.emit({"type": "weights_error", "id": request_id, "operation": operation,
                                    "cancelled": True, "message": "Live weight operation cancelled; the model was released and in-memory edits were reset."})
        elif self.state == "loading":
            self.abort("Model loading cancelled.")
        elif self.state == "generating":
            request_id = self.current_id
            self.set_state("stopping")
            self.write({"command": "cancel"})
            QTimer.singleShot(5000, lambda: self.abort("Generation cancelled; worker released.")
                             if self.current_id == request_id and self.state == "stopping" else None)

    def abort(self, message):
        operation, request_id = self.weight_operation, self.current_id
        self.unload()
        if not self.closing:
            if operation:
                self.weight_event.emit({"type": "weights_error", "id": request_id, "operation": operation, "message": message})
            else:
                self.failed.emit(message)

    def unload(self):
        self.load_timer.stop()
        self.weight_timer.stop()
        self.weight_operation = None
        self.pending = None
        self.active_tool_names = ()
        self.tool_stream = None
        process, self.process = self.process, None
        if process and process.state() != QProcess.NotRunning:
            process.terminate()
            if not process.waitForFinished(500):
                process.kill()
                process.waitForFinished(500)
        self.runtime = {}
        self.set_state("unloaded")

    def close(self):
        self.closing = True
        self.unload()
