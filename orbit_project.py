# SPDX-License-Identifier: GPL-3.0-only
"""Orbit, an offline website repair exercise for DREN's local Ollama client."""
from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QObject, Signal

from backend import loopback_endpoint
from ollama_chat import OllamaChatClient, unique_json_fields

PAGE = Path(__file__).with_name("orbit.html")
BUTTONS = ("previous", "next", "save")
HANDLERS = ("back", "forward", "flip", "clear", "home")
LIMIT = 1024
WORKER_LIMIT = 192
SEED = 42


def brief():
    return PAGE.read_text(encoding="utf-8").split('<script id="brief" type="text/plain">', 1)[1].split('</script>', 1)[0].strip()


def eligible(model):
    name = model.get("name")
    return (model.get("backend", "ollama") == "ollama" and isinstance(name, str)
            and bool(name and model.get("digest")) and not name.lower().endswith((":cloud", "-cloud"))
            and not any(model.get(key) for key in ("remote_host", "remote_model", "_unverified")))


def local_route(window):
    """Only use the selected, verified local Ollama tag. Never fall back to an API."""
    page = window.chat_page
    endpoint = page.ollama_client.endpoint
    if (not page.tag or not eligible(page.tag) or page.client is not page.ollama_client
            or not page.uses_local_inference()
            or not loopback_endpoint(endpoint)
            or endpoint.rstrip("/") != window.endpoint.rstrip("/")):
        return None
    for model in window.delegation_catalog():
        if (eligible(model) and model["name"] == page.tag["name"]
                and model["digest"] == page.tag["digest"]):
            return model
    return None


def read_patch(text, keys):
    patch = json.loads(text, object_pairs_hook=unique_json_fields)
    if (not isinstance(patch, dict) or set(patch) != set(keys)
            or any(value not in HANDLERS for value in patch.values())):
        raise ValueError("Expected one existing handler for each requested button.")
    return patch


class RepairRun(QObject):
    """A fixed team of three independent specialists and a reviewer, or one agent."""
    progress = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.client = None

    def start(self, endpoint, model, team):
        if (self.client is not None or team not in (1, 4)
                or not loopback_endpoint(endpoint) or not eligible(model)):
            return False
        self.task = brief()
        # Match the recording's bounded JSON configuration. Leave Chat and its
        # thinking preferences untouched.
        client = self.client = OllamaChatClient(self, endpoint)
        client.thinking_supported = bool(model.get("thinking_supported"))

        # A restarted client can reuse the serial of a cancelled request.
        def receive(event):
            if self.client is client:
                self._receive(event)

        def fail(message):
            if self.client is client:
                self._fail(message)

        self.connections = (client.failed.connect(fail), client.event.connect(receive))
        self.model = model["name"]
        self.team = team
        self.records = []
        self.started = monotonic()
        self._next()
        return True

    def _next(self):
        index = len(self.records)
        question = self.task
        if self.team == 1:
            role, keys, budget = "Solo", BUTTONS, LIMIT
        elif index < len(BUTTONS):
            key = BUTTONS[index]
            role, keys, budget = key.capitalize(), (key,), WORKER_LIMIT
            question += f"\nYour only assignment is {key}. Return a JSON object with just that key."
        else:
            role, keys, budget = "Lead", BUTTONS, LIMIT - len(BUTTONS) * WORKER_LIMIT
            votes = [record["patch"] for record in self.records]
            question += ("\nIndependently check the three proposals. Correct any mistakes and return "
                         "the complete patch. Proposals: " + json.dumps(votes, separators=(",", ":")))
        self.role, self.keys, self.budget = role, keys, budget
        client = self.client
        self.progress.emit(role)
        if client is None or client is not self.client:
            return
        # Constrain the vocabulary only. Any binding, including the original bugs, is legal.
        client.json_schema = {"type": "object", "required": list(keys), "additionalProperties": False,
                              "properties": {key: {"type": "string", "enum": list(HANDLERS)} for key in keys}}
        sent = client.generate(self.model, [{"role": "user", "content": question}],
                               context=4096, max_new_tokens=budget, temperature=0.0,
                               profile={"response_format": "json", "seed": SEED, "thinking": False})
        if not sent and self.client is client:
            self._fail("The local model could not start.")

    def _receive(self, event):
        # Each specialist has a different serial even though they share a client.
        if (self.client is None or event.get("type") != "done"
                or event.get("id") != self.client.serial):
            return
        metrics = event["metrics"]
        if event.get("cancelled") or metrics.get("hit_token_limit"):
            self._fail("The model stopped before it returned a complete repair.")
            return
        try:
            patch = read_patch(event["text"], self.keys)
        except (ValueError, TypeError, RecursionError):
            self._fail("The model returned an invalid repair. The page was left untouched.")
            return
        self.records.append(dict(role=self.role, patch=patch, limit=self.budget,
                                 input=metrics.get("input_tokens"), output=metrics.get("output_tokens"),
                                 seconds=round(metrics["total_seconds"], 3)))
        if len(self.records) == self.team:
            result = dict(model=self.model, steps=self.records, seconds=round(monotonic()-self.started, 3))
            self.cancel()
            self.finished.emit(result)
        else:
            self._next()

    def _fail(self, message):
        if self.client is not None:
            self.cancel()
            self.failed.emit(message)

    def cancel(self):
        client, self.client = self.client, None
        if client is not None:
            for connection in self.connections:
                QObject.disconnect(connection)
            self.connections = ()
            client.close()
            client.deleteLater()


def open_project(window):
    """Open a bundled page. There is no web-to-Python bridge or model tool access."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from popup_widgets import GlassDialog

    class OfflinePage(QWebEnginePage):
        def acceptNavigationRequest(self, url, kind, main_frame):
            return main_frame and url.scheme() == "data" and self.url().isEmpty()

    dialog = GlassDialog(window)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.setWindowTitle("Fix a sample website")
    screen = window.screen().availableGeometry()
    width = min(1080, screen.width()-36)
    dialog.resize(width, min(660 if width >= 940 else 600, screen.height()-70))
    body = dialog.backdrop_layout()
    view = QWebEngineView(dialog)
    view.setAccessibleName("Orbit website repair")
    view.setContextMenuPolicy(Qt.NoContextMenu)
    view.setAcceptDrops(False)
    profile = QWebEngineProfile(view)
    page = OfflinePage(profile, profile)
    page.setBackgroundColor(QColor("#0a0910"))
    view.setPage(page)
    for setting in (QWebEngineSettings.JavascriptCanOpenWindows, QWebEngineSettings.JavascriptCanAccessClipboard,
                    QWebEngineSettings.LocalContentCanAccessFileUrls, QWebEngineSettings.LocalContentCanAccessRemoteUrls):
        page.settings().setAttribute(setting, False)
    page.permissionRequested.connect(lambda permission: permission.deny())
    profile.downloadRequested.connect(lambda request: request.cancel())
    body.addWidget(view, 1)
    bar = QHBoxLayout()
    bar.setContentsMargins(16, 6, 16, 12)
    status = QLabel("Opening Orbit…")
    status.setTextFormat(Qt.PlainText)
    status.setWordWrap(True)
    bar.addWidget(status, 1)
    single = QPushButton("Run 1 agent")
    team = QPushButton("Run 4 agents")
    stop = QPushButton("Stop")
    close = QPushButton("Close")
    for button in (single, team, stop, close):
        button.setAutoDefault(False)
        bar.addWidget(button)
    body.addLayout(bar)
    runner = RepairRun(dialog)
    model = local_route(window)
    endpoint = window.chat_page.ollama_client.endpoint
    missing = "Select a local Ollama model in Chat, then reopen this project."
    explanation = ("Play a recorded Qwen3 4B repair or use your local model below."
                   if model else "Play either recording to repair the gallery and test the buttons.")
    ready = False

    def show(kind, data):
        # Serialize as data. The bundled page further validates each binding.
        page.runJavaScript("fromDesktop(" + json.dumps(kind) + "," + json.dumps(data) + ")")

    def controls(active=False):
        single.setVisible(bool(model) and not active)
        team.setVisible(bool(model) and not active)
        single.setEnabled(ready and bool(model))
        team.setEnabled(ready and bool(model))
        stop.setVisible(active)
        if ready and not active:
            status.setText("Local model: " + model["name"] if model else missing)

    def loaded(ok):
        nonlocal ready
        ready = ok
        controls()
        if ok:
            show("desktop", explanation)
        else:
            status.setText("Orbit could not load. Close this window and try again.")

    def run(count):
        if not ready or not model or runner.client is not None:
            return
        if local_route(window) != model or window.chat_page.ollama_client.endpoint != endpoint:
            status.setText("The model changed. Close and reopen Orbit.")
            return
        if window.ollama_model_in_use(model["name"]):
            status.setText("The model is busy. Try again after the other task finishes.")
            return
        controls(True)
        runner.start(endpoint, model, count)

    def working(role):
        status.setText(model["name"])
        show("progress", role + (" agent" if role in ("Lead", "Solo") else " specialist"))

    def finish(kind, data):
        controls()
        show(kind, data)

    def cancel():
        runner.cancel()
        finish("stopped", "Cancelled. No repair was applied.")

    single.clicked.connect(lambda: run(1))
    team.clicked.connect(lambda: run(4))
    stop.clicked.connect(cancel)
    close.clicked.connect(dialog.reject)
    runner.progress.connect(working)
    runner.failed.connect(lambda message: finish("stopped", message))
    runner.finished.connect(lambda data: finish("done", data))
    dialog.finished.connect(lambda _: runner.cancel())
    controls()
    view.loadFinished.connect(loaded)
    view.setHtml(PAGE.read_text(encoding="utf-8"))
    dialog.open()
    return dialog
