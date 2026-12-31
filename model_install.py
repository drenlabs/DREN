# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Install an official library model on the user's selected Ollama server."""
import json
import re

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest


MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?::[A-Za-z0-9_][A-Za-z0-9_.-]*)?")
MAX_RECORD = 64 * 1024


class ModelInstaller(QObject):
    # Counts are per layer. Python objects preserve sizes greater than 2 GiB.
    progress = Signal(str, object, object)
    finished = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.manager = QNetworkAccessManager(self)
        self.reply = None
        self.model = ""
        self.endpoint = ""
        self._success = False
        self._closed = False

    @property
    def busy(self):
        return self.reply is not None

    def start(self, endpoint, model):
        if self.busy or self._closed:
            return False
        if not isinstance(model, str) or len(model) > 512 or not MODEL_NAME.fullmatch(model):
            self.finished.emit(model if isinstance(model, str) else "", "Choose a valid Ollama library model.")
            return False
        url = QUrl(endpoint, QUrl.StrictMode)
        if (not url.isValid() or url.scheme() not in ("http", "https") or not url.host()
                or url.userInfo() or url.hasQuery() or url.hasFragment()):
            self.finished.emit(model, "Enter a valid HTTP(S) Ollama server address.")
            return False
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self._success = False
        request = QNetworkRequest(QUrl(self.endpoint + "/api/pull"))
        request.setHeader(QNetworkRequest.ContentTypeHeader, "application/json")
        request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.ManualRedirectPolicy)
        request.setTransferTimeout(15 * 60 * 1000)
        reply = self.manager.post(request, json.dumps({"model": model, "stream": True}).encode())
        # Leave room for a newline and detection of an oversized partial record.
        reply.setReadBufferSize(MAX_RECORD + 2)
        self.reply = reply
        reply.readyRead.connect(lambda: self._read(reply))
        reply.finished.connect(lambda: self._end(reply))
        return True

    def _read(self, reply):
        while self.reply is reply and reply.canReadLine():
            self._record(reply, bytes(reply.readLine(MAX_RECORD + 2)))
        if self.reply is reply and reply.bytesAvailable() > MAX_RECORD:
            self._finish("Ollama returned an oversized progress record.")

    def _record(self, reply, raw):
        if len(raw.rstrip(b"\r\n")) > MAX_RECORD:
            self._finish("Ollama returned an oversized progress record.")
            return
        if not raw.strip():
            return
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Expected an object.")
            if data.get("error"):
                self._finish(str(data["error"])[:600])
                return
            if self._success:
                raise ValueError("Unexpected data after success.")
            status = data.get("status")
            if not isinstance(status, str) or not status.strip():
                raise ValueError("Missing installation status.")
            completed, total = data.get("completed"), data.get("total")
            for count in (completed, total):
                if count is not None and (type(count) is not int or not 0 <= count < 2**63):
                    raise ValueError("Invalid layer byte count.")
            self._success = status == "success"
            if not self._success:
                self.progress.emit(status[:256], completed, total)
        except (ValueError, RecursionError) as error:
            http = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
            message = (f"Ollama returned HTTP {http}." if http and http != 200 else
                       "Invalid Ollama install response: " + str(error)[:300])
            self._finish(message)

    def _end(self, reply):
        if self.reply is not reply:
            return
        self._read(reply)
        if self.reply is reply and reply.bytesAvailable():
            self._record(reply, bytes(reply.readAll()))
        if self.reply is not reply:
            return
        http = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
        if reply.error() != QNetworkReply.NoError:
            self._finish(reply.errorString())
        elif http != 200:
            self._finish(f"Ollama returned HTTP {http}.")
        elif not self._success:
            self._finish("Ollama disconnected before confirming the installation.")
        else:
            self._finish("")

    def _finish(self, error):
        reply, self.reply = self.reply, None
        if reply is None:
            return
        if not reply.isFinished():
            reply.abort()
        reply.deleteLater()
        if not self._closed:
            self.finished.emit(self.model, error)

    def cancel(self):
        self._finish("Cancelled")

    def close(self):
        self._closed = True
        self.cancel()
