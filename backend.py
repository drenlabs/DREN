# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Bounded asynchronous Ollama HTTP and NVIDIA telemetry for the desktop UI."""
from __future__ import annotations

import json
import platform
import sys
from time import time

from PySide6.QtCore import QObject, QProcess, QTimer, QUrl, Signal
from PySide6.QtNetwork import QHostAddress, QNetworkAccessManager, QNetworkReply, QNetworkRequest

from model_data import parse_gpu_csv, parse_process_csv, system_memory
from ollama_placement import read_gpu_layers
from runtime_paths import nvidia_smi


def loopback_endpoint(endpoint):
    host = QUrl(endpoint).host().lower().rstrip(".")
    return host == "localhost" or QHostAddress(host).isLoopback()


def local_ollama_options(endpoint, payload):
    if not loopback_endpoint(endpoint):
        return payload
    layers = read_gpu_layers()
    if layers is None:
        return payload
    return {**payload, "options": {**payload.get("options", {}), "num_gpu": layers}}


class OllamaClient(QObject):
    finished = Signal(str, object, str)

    def __init__(self, endpoint="http://127.0.0.1:11434", parent=None):
        super().__init__(parent)
        self.endpoint = endpoint.rstrip("/")
        self.manager = QNetworkAccessManager(self)
        self.pending = {}
        self.serial = 0
        self.closing = False

    def request(self, key, path, payload=None, timeout_ms=6000):
        if key in self.pending or self.closing:
            return False
        if path in ("/api/generate", "/api/chat") and payload is not None:
            unloading = payload.get("keep_alive") == 0 and not (payload.get("prompt") or payload.get("messages"))
            if not unloading:
                try:
                    payload = local_ollama_options(self.endpoint, payload)
                except ValueError as error:
                    self.finished.emit(key, None, str(error))
                    return False
        request = QNetworkRequest(QUrl(self.endpoint + path))
        request.setHeader(QNetworkRequest.ContentTypeHeader, "application/json")
        request.setRawHeader(b"User-Agent", b"DREN-Model-Insights/1.0")
        reply = (self.manager.get(request) if payload is None else
                 self.manager.post(request, json.dumps(payload).encode()))
        timer = QTimer(reply)
        timer.setSingleShot(True)
        record = {"reply": reply, "timer": timer, "reason": ""}
        self.pending[key] = record

        def abort(reason):
            record["reason"] = reason
            reply.abort()

        timer.timeout.connect(lambda: abort("Request timed out"))
        reply.downloadProgress.connect(lambda received, total:
                                       abort("Response exceeds the 64 MiB metadata limit")
                                       if received > 64 * 1024**2 else None)

        def complete():
            timer.stop()
            self.pending.pop(key, None)
            payload, error = None, record["reason"]
            raw = bytes(reply.readAll())
            if not error and reply.error() != QNetworkReply.NoError:
                error = reply.errorString()
                try:
                    message = json.loads(raw).get("error")
                    if message:
                        error = str(message)
                except (ValueError, AttributeError):
                    pass
            if not error:
                try:
                    payload = json.loads(raw)
                    if not isinstance(payload, dict):
                        raise ValueError("Expected a JSON object")
                    if payload.get("error"):
                        error = str(payload["error"])
                except (ValueError, UnicodeError) as exception:
                    error = "Invalid Ollama response: " + str(exception)
            reply.deleteLater()
            if not self.closing:
                self.finished.emit(key, payload, error[:600])

        reply.finished.connect(complete)
        timer.start(timeout_ms)
        return True

    def cancel(self, key):
        record = self.pending.get(key)
        if record:
            record["reason"] = "Cancelled"
            record["reply"].abort()

    def close(self):
        self.closing = True
        for record in list(self.pending.values()):
            record["reply"].abort()


class HardwareProbe(QObject):
    updated = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = QProcess(self)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.timed_out)
        self.process.finished.connect(self.complete)
        self.process.errorOccurred.connect(self.process_error)
        self.running = False
        self.stage = ""
        self.result = {}
        self.closing = False
        self.with_processes = False
        self.executable = None if sys.platform == "darwin" else nvidia_smi()

    def refresh(self, with_processes=False):
        if self.running or self.closing:
            return
        self.result = {"timestamp": time(), "memory": system_memory(), "gpus": [], "processes": [], "error": ""}
        if sys.platform == "darwin":
            self.result["unified"] = platform.machine() == "arm64"
            self.updated.emit(self.result)
            return
        if not self.executable:
            self.result["error"] = "nvidia-smi is not available"
            self.updated.emit(self.result)
            return
        self.running = True
        self.with_processes = with_processes
        self.stage = "gpu"
        self.process.start(self.executable, [
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit,driver_version",
            "--format=csv,noheader,nounits",
        ])
        self.timer.start(3500)

    def process_error(self, error):
        if error == QProcess.FailedToStart and self.running:
            self.timer.stop()
            self.result["error"] = self.process.errorString()
            self.publish()

    def timed_out(self):
        self.result["error"] = "GPU telemetry request timed out"
        self.process.kill()

    def complete(self, code, status):
        self.timer.stop()
        if not self.running:
            return
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        error = bytes(self.process.readAllStandardError()).decode("utf-8", "replace").strip()
        if code != 0:
            self.result["error"] = self.result["error"] or error[:400] or "GPU telemetry unavailable"
            self.publish()
            return
        if self.stage == "gpu":
            self.result["gpus"] = parse_gpu_csv(text)
            if self.with_processes:
                self.stage = "processes"
                self.process.start(self.executable, ["--query-compute-apps=pid,process_name,used_gpu_memory",
                                                    "--format=csv,noheader,nounits"])
                self.timer.start(3500)
                return
        else:
            self.result["processes"] = parse_process_csv(text)
        self.publish()

    def publish(self):
        self.running = False
        if not self.closing:
            self.updated.emit(self.result)

    def close(self):
        self.closing = True
        self.timer.stop()
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()
            self.process.waitForFinished(500)
