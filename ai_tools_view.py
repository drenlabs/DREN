# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Native tool controls and bounded asynchronous execution for local AI tools."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
import threading
from time import monotonic

from PySide6.QtCore import QObject, QRunnable, QSize, QThreadPool, Qt, Signal, Slot
from PySide6.QtGui import QImageReader, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout,
    QDoubleSpinBox, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox,
    QSizePolicy, QVBoxLayout, QWidget,
)

from ai_tools import ToolRegistry
from image_tools import gallery_file
from interface_detail import detail_index
from popup_widgets import GlassMenu
from search_tools import PROVIDERS
from ai_tools import FULL_ACCESS_TOOLS
from widgets import glass_panel, label

DEFAULT_MODEL_TOOLS = frozenset({"calculate", "search_documents", "inspect_model", "inspect_json", "inspect_dataset"})


class _ToolSignals(QObject):
    result = Signal(int, object)


class _ToolTask(QRunnable):
    def __init__(self, token, registry, name, arguments, context, cancelled, signals):
        super().__init__()
        # Python/GUI ownership avoids deleting a runnable's QObject relay on a
        # pool thread while its queued completion is still being delivered.
        self.setAutoDelete(False)
        from turn_activity import ProcessPreview
        self.preview = ProcessPreview()
        self.token, self.registry, self.name = token, registry, name
        self.arguments, self.context, self.cancelled = arguments, context, cancelled
        self.signals = signals

    def run(self):
        start = monotonic()
        run = {"name": self.name, "arguments": self.arguments, "result": {}}
        try:
            if not self.cancelled.is_set():
                self.context["_cancel_event"] = self.cancelled
                if self.name in ("run_command", "curl"):
                    self.context["_process_preview"] = self.preview
                if self.name == "curl":
                    self.context["_command_receipt"] = []
                run["result"] = self.registry.execute(self.name, self.arguments, self.context)
        except Exception as error:
            run["error"] = str(error)[:1000] or type(error).__name__
        run["seconds"] = monotonic() - start
        if self.name == "curl" and self.context.get("_command_receipt"):
            # An ephemeral UI receipt. Never part of the result given to a model.
            run["_command_argv"] = self.context["_command_receipt"]
        # Cancelled jobs still report completion so their GUI-held references
        # are released. The runner discards their results by token.
        try:
            self.signals.result.emit(self.token, run)
        except RuntimeError:
            # The GUI-owned relay can be deleted during application shutdown.
            pass


class ToolRunner(QObject):
    result = Signal(object)
    busy_changed = Signal(bool)

    def __init__(self, registry, parent=None):
        super().__init__(parent)
        self.registry, self.busy, self.token = registry, False, 0
        self.cancelled = threading.Event()
        self.task = None
        self._tasks, self._events = {}, set()
        self.signals = _ToolSignals(self)
        self.signals.result.connect(self._result)
        self.destroyed.connect(lambda *_, events=self._events: [event.set() for event in tuple(events)])

    def start(self, name, arguments, context):
        if self.busy:
            return False
        self.token += 1
        self.cancelled = threading.Event()
        task = _ToolTask(self.token, self.registry, name, copy.deepcopy(arguments), copy.deepcopy(context), self.cancelled, self.signals)
        self._tasks[self.token] = task
        self._events.add(self.cancelled)
        self.task, self.busy = task, True
        self.busy_changed.emit(True)
        QThreadPool.globalInstance().start(task)
        return True

    @Slot(int, object)
    def _result(self, token, result):
        task = self._tasks.pop(token, None)
        if task is not None:
            self._events.discard(task.cancelled)
        if token != self.token or self.cancelled.is_set():
            return
        self.task, self.busy = None, False
        self.busy_changed.emit(False)
        self.result.emit(result)

    def cancel(self):
        self.cancelled.set()
        self.token += 1
        was_busy, self.busy, self.task = self.busy, False, None
        if was_busy:
            self.busy_changed.emit(False)


class ToolsPanel(QWidget):
    busy_changed = Signal(bool)
    policy_changed = Signal()
    use_result = Signal(str)
    browse_image_models = Signal()

    def __init__(self, registry, context_provider, parent=None):
        super().__init__(parent)
        self.detail_index = 2
        self.shown_result_status = None
        self.registry, self.context_provider = registry, context_provider
        self.runner = ToolRunner(registry, self)
        self.runner.result.connect(self.record_run)
        self.runner.busy_changed.connect(self._manual_state)
        self.runs, self.inputs = [], {}
        self.form_drafts, self.form_tool = {}, None
        self.locked, self.external_locked, self.supported = False, False, False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        body = QVBoxLayout(content)
        body.setContentsMargins(4, 4, 4, 4)
        self.body = body
        # These tools require an explicit, conversation-bound Full access grant.
        self.definitions = [tool for tool in registry.definitions()
                            if tool["function"]["name"] not in {"host_run_command", *FULL_ACCESS_TOOLS}]
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a tool…")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search tools")
        self.category = QComboBox()
        self.category.addItem("All tools", "")
        for category in dict.fromkeys(item["function"].get("category", "General") for item in self.definitions):
            self.category.addItem(category, category)
        self.category.setAccessibleName("Tool category")
        filters.addWidget(self.search, 1)
        filters.addWidget(self.category)
        body.addLayout(filters)
        policy, layout = glass_panel("Model tools", "Choose which tools the model may use.")
        self.policy_panel = policy
        self.automatic = QCheckBox("Allow model tool calls")
        self.automatic.toggled.connect(self.policy_changed)
        layout.addWidget(self.automatic)
        self.capability_note = label("Select a model to enable tool calls.", "SmallMuted", True)
        layout.addWidget(self.capability_note)
        self.selection_note = label("", "SmallMuted", True)
        layout.addWidget(self.selection_note)
        self.enabled = {}
        self.policy_scroll = QScrollArea()
        self.policy_scroll.setWidgetResizable(True)
        self.policy_scroll.setMaximumHeight(190)
        self.policy_scroll.setMinimumHeight(44)
        policy_content = QWidget()
        policy_layout = QVBoxLayout(policy_content)
        policy_layout.setContentsMargins(2, 2, 2, 2)
        self.policy_scroll.setWidget(policy_content)
        layout.addWidget(self.policy_scroll)
        for definition in self.definitions:
            function = definition["function"]
            check = QCheckBox(function.get("title", function["name"].replace("_", " ").title()))
            check.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            check.setToolTip(function["description"])
            check.setChecked(function["name"] in DEFAULT_MODEL_TOOLS and not function.get("requires_confirmation", False))
            check.toggled.connect(self.policy_changed)
            self.enabled[function["name"]] = check
            policy_layout.addWidget(check)
        policy_layout.addStretch()
        self.choose_permissions = QPushButton("Choose allowed tools…")
        self.choose_permissions.setCheckable(True)
        self.choose_permissions.hide()
        self.choose_permissions.toggled.connect(self._update_policy_disclosure)
        layout.insertWidget(layout.indexOf(self.policy_scroll), self.choose_permissions, 0, Qt.AlignLeft)
        self.policy_changed.connect(self._update_policy_disclosure)
        self.policy_changed.connect(self.update_selection_note)
        self.update_selection_note()
        self.no_matches = label("No tools match this filter.", "SmallMuted", True)
        layout.addWidget(self.no_matches)
        self.no_matches.hide()
        body.addWidget(policy)
        manual, controls = glass_panel("Run a tool")
        self.manual_panel = manual
        self.choice = QComboBox()
        for definition in self.definitions:
            function = definition["function"]
            self.choice.addItem(function.get("title", function["name"].replace("_", " ").title()), function["name"])
        self.choice.currentIndexChanged.connect(self.build_form)
        controls.addWidget(self.choice)
        self.description = label("", "SmallMuted", True)
        controls.addWidget(self.description)
        self.source_hint = label("Uses the model and dataset selected in Fine-tune.", "SmallMuted", True)
        controls.addWidget(self.source_hint)
        self.form = QFormLayout()
        self.form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        controls.addLayout(self.form)
        self.dataset_row = QWidget()
        dataset_row = QHBoxLayout(self.dataset_row)
        dataset_row.setContentsMargins(0, 0, 0, 0)
        self.dataset = QLineEdit()
        self.dataset.setReadOnly(True)
        self.dataset.setPlaceholderText("Dataset for dataset and training tools")
        self.choose_dataset = QPushButton("Choose JSONL…")
        self.choose_dataset.clicked.connect(self.pick_dataset)
        dataset_row.addWidget(self.dataset, 1)
        dataset_row.addWidget(self.choose_dataset)
        controls.addWidget(self.dataset_row)
        self.image_source_paths = {"image_input": "", "diffusion_model_dir": ""}
        self.pipeline_options = {}
        self.pending_pipeline = ""
        self.pipeline_menu = GlassMenu(self)
        self.image_source_row = QWidget()
        image_row = QHBoxLayout(self.image_source_row)
        image_row.setContentsMargins(0, 0, 0, 0)
        self.choose_image_source = QPushButton()
        self.choose_image_source.clicked.connect(self.pick_image_source)
        self.image_source_name = label("", "SmallMuted")
        self.image_source_name.setTextFormat(Qt.PlainText)
        self.image_source_name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.clear_image_source = QPushButton("Clear")
        self.clear_image_source.clicked.connect(self.clear_selected_image_source)
        image_row.addWidget(self.choose_image_source)
        image_row.addWidget(self.image_source_name, 1)
        image_row.addWidget(self.clear_image_source)
        controls.insertWidget(controls.indexOf(self.source_hint) + 1, self.image_source_row)
        actions = QHBoxLayout()
        self.run_button = QPushButton("Run tool")
        self.run_button.setObjectName("Primary")
        self.run_button.clicked.connect(self.run_tool)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.runner.cancel)
        actions.addWidget(self.run_button)
        actions.addWidget(self.stop_button)
        controls.addLayout(actions)
        body.addWidget(manual)
        output, results = glass_panel("Tool results")
        self.history = QComboBox()
        self.history.currentIndexChanged.connect(self.show_run)
        results.addWidget(self.history)
        self.image_preview = QLabel()
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setAccessibleName("Tool image preview")
        self.image_preview.hide()
        results.addWidget(self.image_preview)
        self.reopen_preview = QPushButton("Preview saved image")
        self.reopen_preview.clicked.connect(self.preview_selected_result)
        self.reopen_preview.hide()
        results.addWidget(self.reopen_preview)
        self.save_image = QPushButton("Save image as…")
        self.save_image.clicked.connect(self.export_image)
        self.save_image.hide()
        results.addWidget(self.save_image)
        self.preview_id = ""
        self.fresh_image_ids = set()
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumHeight(150)
        results.addWidget(self.output)
        self.status = label("No tool has run.", "SmallMuted", True)
        results.addWidget(self.status)
        copy_button = QPushButton("Copy result")
        copy_button.clicked.connect(lambda: QApplication.clipboard().setText(self.output.toPlainText()))
        self.use_button = QPushButton("Use result in prompt")
        self.use_button.clicked.connect(lambda: self.use_result.emit(self.output.toPlainText()) if self.output.toPlainText() else None)
        results.addWidget(copy_button)
        results.addWidget(self.use_button)
        body.addWidget(output)
        self.build_form()
        self.search.textChanged.connect(self.filter_tools)
        self.category.currentIndexChanged.connect(self.filter_tools)
        self.set_model_supported(False)

    def set_interface_detail(self, level):
        self.detail_index = detail_index(level)
        self.category.setVisible(self.detail_index > 0 or bool(self.category.currentData()))
        self._update_policy_disclosure()
        if self.status.text() == self.shown_result_status:
            self._result_presentation()

    def _update_policy_disclosure(self, *_):
        if not hasattr(self, "choose_permissions"):
            return
        matches = self.choice.count() > 0
        collapse = (self.detail_index < 2 and not self.automatic.isChecked()
                    and not self.search.text() and not self.category.currentData())
        self.choose_permissions.setVisible(collapse and matches)
        self.choose_permissions.setText("Hide tool list" if self.choose_permissions.isChecked() else "Choose allowed tools…")
        self.policy_scroll.setVisible(matches and (not collapse or self.choose_permissions.isChecked()))

    def _result_presentation(self):
        index = self.history.currentIndex()
        if not 0 <= index < len(self.runs):
            return
        run = self.runs[index]
        error = run.get("error")
        status = ("error" if error else
                  {"requires_review": "review required", "requires_permission": "approval required",
                   "requires_live_weights": "pending"}.get(run.get("result", {}).get("status", ""), "complete"))
        title = self.tool_title(run["name"])
        timing = f" in {run.get('seconds', 0):.3f} seconds" if self.detail_index >= 2 else ""
        self.shown_result_status = f"{title} ({status}{timing})"
        self.status.setText(self.shown_result_status)

    def set_action_review(self, widget):
        """Install the controller-owned review UI above the direct tool form."""
        self.body.insertWidget(self.body.indexOf(self.manual_panel), widget)

    def filter_tools(self, *_):
        previous = self.choice.currentData()
        query, category = self.search.text().strip().casefold(), self.category.currentData()
        matches = []
        for item in self.definitions:
            function = item["function"]
            haystack = " ".join(str(function.get(key, "")) for key in ("name", "title", "description")).casefold()
            visible = (not category or function.get("category", "General") == category) and (not query or query in haystack)
            self.enabled[function["name"]].setVisible(visible)
            if visible:
                matches.append(function)
        self.choice.blockSignals(True)
        self.choice.clear()
        for function in matches:
            self.choice.addItem(function.get("title", function["name"]), function["name"])
        restored = self.choice.findData(previous)
        self.choice.setCurrentIndex(restored if restored >= 0 else 0)
        self.choice.blockSignals(False)
        self.no_matches.setVisible(not matches)
        self.category.setVisible(self.detail_index > 0 or bool(self.category.currentData()))
        self._update_policy_disclosure()
        self.policy_scroll.setFixedHeight(min(190, max(44, len(matches)*25+8)))
        self.build_form()
        self.set_busy(self.external_locked)

    @property
    def manual_busy(self):
        return self.runner.busy

    def enabled_names(self):
        return [name for name, check in self.enabled.items() if check.isChecked()]

    def update_selection_note(self):
        self.selection_note.setText(f"{len(self.enabled_names())} of {len(self.enabled)} enabled for model calls")

    def model_tools(self):
        return self.registry.definitions(self.enabled_names()) if self.supported and self.automatic.isChecked() else []

    def set_model_supported(self, supported):
        self.supported = bool(supported)
        self.capability_note.setText("Enabled tools may run during a response. Stop cancels the active request."
                                     if supported else "Select a model to enable automatic calls. Direct tools remain available.")
        self.set_busy(self.external_locked)

    def set_busy(self, busy):
        self.external_locked = bool(busy)
        busy = self.external_locked or self.runner.busy
        self.locked = busy
        self.automatic.setEnabled(self.supported and not busy)
        for check in self.enabled.values():
            check.setEnabled(not busy)
        for control in (self.choice, self.category, self.search, self.choose_dataset, self.choose_image_source,
                        self.clear_image_source, self.run_button, self.use_button):
            control.setEnabled(not busy)
        self.run_button.setEnabled(not busy and self.choice.currentIndex() >= 0 and self.has_image_source())
        for control in self.inputs.values():
            control.setEnabled(not busy)
        self.stop_button.setEnabled(self.runner.busy)
        if not busy and self.pending_pipeline:
            pending, self.pending_pipeline = self.pending_pipeline, ""
            self.select_installed_pipeline(pending)

    def _manual_state(self, busy):
        self.status.setText("Running tool…" if busy else "Tool stopped." if self.runner.cancelled.is_set() else "Tool finished.")
        self.set_busy(self.external_locked)
        self.busy_changed.emit(busy)

    def pick_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Dataset to inspect", "", "JSONL (*.jsonl)")
        if path:
            self.dataset.setText(path)

    def image_context(self):
        return {key: value for key, value in self.image_source_paths.items() if value}

    def image_source_key(self):
        if self.form_tool == "image_generate":
            return "diffusion_model_dir"
        if self.form_tool in {"image_inspect", "image_transform"}:
            return "image_input"
        return ""

    def has_image_source(self):
        key = self.image_source_key()
        return not key or bool(self.image_source_paths[key])

    def update_image_source(self):
        key = self.image_source_key()
        self.image_source_row.setVisible(bool(key))
        if not key:
            return
        src = self.image_source_paths[key]
        folder = key == "diffusion_model_dir"
        self.choose_image_source.setText("Choose image model…" if folder else "Choose image…")
        self.image_source_name.setText(Path(src).name if src else ("No model selected" if folder else "No image selected"))
        self.image_source_name.setToolTip(src)
        self.clear_image_source.setVisible(bool(src))
        self.run_button.setEnabled(not self.locked and bool(src))

    def set_installed_pipelines(self, pipelines):
        self.pipeline_options = dict(pipelines)

    def select_installed_pipeline(self, name):
        if name not in self.pipeline_options:
            return
        if self.locked:
            self.pending_pipeline = name
            return
        self.image_source_paths["diffusion_model_dir"] = str(self.pipeline_options[name])
        self.update_image_source()

    def choose_pipeline_folder(self):
        value = QFileDialog.getExistingDirectory(self, "Choose a local Diffusers model")
        if value:
            self.image_source_paths["diffusion_model_dir"] = value
            self.update_image_source()

    def pick_image_source(self):
        key = self.image_source_key()
        if not key:
            return
        if key == "diffusion_model_dir":
            self.pipeline_menu.clear()
            for name, path in sorted(self.pipeline_options.items()):
                action = self.pipeline_menu.addAction(name)
                action.setCheckable(True)
                action.setChecked(str(path) == self.image_source_paths[key])
                action.triggered.connect(lambda _checked=False, repo=name: self.select_installed_pipeline(repo))
            if self.pipeline_options:
                self.pipeline_menu.addSeparator()
            self.pipeline_menu.addAction("Download image model…", self.browse_image_models.emit)
            self.pipeline_menu.addAction("Choose folder…", self.choose_pipeline_folder)
            self.pipeline_menu.popup(self.choose_image_source.mapToGlobal(self.choose_image_source.rect().bottomLeft()))
            return
        else:
            value, _ = QFileDialog.getOpenFileName(self, "Choose image", "", "Images (*.png *.jpg *.jpeg *.webp *.PNG *.JPG *.JPEG *.WEBP)")
        if value:
            self.image_source_paths[key] = value
            self.update_image_source()

    def clear_selected_image_source(self):
        if key := self.image_source_key():
            self.image_source_paths[key] = ""
            self.update_image_source()

    def update_edit_fields(self):
        op = self.inputs["operation"].currentData()
        visible = {"operation"} | ({"width", "height", "left", "top"} if op == "crop" else {"width"} if op == "resize" else set())
        for key, widget in self.inputs.items():
            self.form.setRowVisible(widget, key in visible)

    def build_form(self):
        if self.form_tool:
            self.form_drafts[self.form_tool] = {key: self.input_value(widget) for key, widget in self.inputs.items()}
        while self.form.rowCount():
            self.form.removeRow(0)
        self.inputs = {}
        self.input_schemas = {}
        definition = next((item["function"] for item in self.definitions if item["function"]["name"] == self.choice.currentData()), None)
        self.form_tool = definition["name"] if definition else None
        self.update_image_source()
        self.run_button.setEnabled(not self.locked and bool(definition) and self.has_image_source())
        if definition is None:
            self.description.setText("Choose another category or search term.")
            self.dataset_row.hide()
            self.source_hint.hide()
            self.run_button.setEnabled(False)
            return
        review = definition.get("requires_confirmation", False)
        self.dataset_row.setVisible(definition["name"] in ("inspect_dataset", "dataset_quality", "dataset_fingerprint"))
        self.source_hint.setVisible(definition.get("category") == "Training" or definition["name"] == "preview_dataset_split")
        if self.form_tool in PROVIDERS:
            self.run_button.setText("Search " + PROVIDERS[self.form_tool][1])
        elif self.form_tool == "shared_context":
            self.run_button.setText("Read local shared memory")
        else:
            self.run_button.setText("Prepare action for review" if review else "Run tool")
        self.description.setText(definition["description"])
        for key, schema in definition["parameters"].get("properties", {}).items():
            if "enum" in schema:
                widget = QComboBox()
                for value in schema["enum"]:
                    widget.addItem("Add to queue" if value == "enqueue" else str(value).replace("_", " ").capitalize(), value)
                widget.setCurrentIndex(max(0, widget.findData(schema.get("default"))))
            elif schema.get("type") == "integer" and schema.get("maximum", 1000) > 2**31-1:
                widget = QLineEdit(str(schema.get("default", schema.get("minimum", 0))))
            elif schema.get("type") == "integer":
                widget = QSpinBox()
                widget.setRange(schema.get("minimum", 0), schema.get("maximum", 1000))
                widget.setValue(schema.get("default", schema.get("minimum", 0)))
            elif schema.get("type") == "number":
                widget = QDoubleSpinBox()
                widget.setDecimals(7)
                widget.setRange(schema.get("minimum", 0), schema.get("maximum", 1e9))
                widget.setSingleStep(.01)
                widget.setValue(schema.get("default", schema.get("minimum", 0)))
            elif schema.get("type") == "boolean":
                widget = QCheckBox()
                widget.setChecked(schema.get("default", False))
            elif schema.get("type") in ("object", "array"):
                widget = QPlainTextEdit()
                widget.setMaximumHeight(110)
                widget.setPlaceholderText("JSON object, for example {}" if schema["type"] == "object" else "JSON array, for example [0, 1]")
                if "default" in schema:
                    widget.setPlainText(json.dumps(schema["default"], ensure_ascii=False))
            elif key in ("text", "json", "content"):
                widget = QPlainTextEdit()
                widget.setMaximumHeight(110)
                widget.setPlainText(str(schema.get("default", "")))
            else:
                widget = QLineEdit(str(schema.get("default", "")))
            widget.setToolTip(schema.get("description", ""))
            widget.setAccessibleName(schema.get("title", key.replace("_", " ").title()))
            draft = self.form_drafts.get(self.form_tool, {})
            if key in draft:
                value = draft[key]
                if isinstance(widget, QPlainTextEdit):
                    widget.setPlainText(value)
                elif isinstance(widget, QComboBox):
                    widget.setCurrentIndex(max(0, widget.findData(value)))
                elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                    widget.setValue(value)
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(value)
                else:
                    widget.setText(value)
            self.inputs[key] = widget
            self.input_schemas[key] = schema
            self.form.addRow(schema.get("title", key.replace("_", " ").title()), widget)
        if self.form_tool == "image_transform":
            self.inputs["operation"].currentIndexChanged.connect(self.update_edit_fields)
            self.update_edit_fields()

    def run_tool(self):
        if self.locked or self.runner.busy or self.choice.currentIndex() < 0:
            return
        arguments = {}
        try:
            for key, widget in self.inputs.items():
                if self.form_tool == "image_transform" and not self.form.isRowVisible(widget):
                    continue
                value = self.input_value(widget)
                if value != "" or (self.form_tool == "workspace_write_file" and key == "content"):
                    if self.input_schemas[key].get("type") == "integer" and isinstance(value, str):
                        try:
                            value = int(value)
                        except ValueError as error:
                            raise ValueError(f"{self.input_schemas[key].get('title', key)} must be a whole number.") from error
                    elif self.input_schemas[key].get("type") in ("object", "array"):
                        try:
                            value = json.loads(value)
                        except (ValueError, RecursionError) as error:
                            raise ValueError(f"{self.input_schemas[key].get('title', key)} must be valid JSON.") from error
                    arguments[key] = value
        except ValueError as error:
            self.status.setText(str(error))
            return
        name = self.choice.currentData()
        # The named manual action grants access to one provider for this run.
        if name in PROVIDERS:
            context = {"enabled_search_tools": [name]}
        elif name == "shared_context":
            context = {"memory_enabled": True}
        else:
            context = self.context_provider()
        self.runner.start(name, arguments, context)

    @staticmethod
    def input_value(widget):
        return (widget.toPlainText() if isinstance(widget, QPlainTextEdit) else widget.currentData() if isinstance(widget, QComboBox)
                else widget.value() if isinstance(widget, (QSpinBox, QDoubleSpinBox))
                else widget.isChecked() if isinstance(widget, QCheckBox) else widget.text())

    def record_run(self, run, *, restored=False):
        image_id = (run.get("result") or {}).get("image_id")
        if not restored and run.get("name") in {"image_draw", "image_transform", "image_generate"} and isinstance(image_id, str):
            self.fresh_image_ids.add(image_id)
        self.runs.append(run)
        self.runs = self.runs[-8:]
        self.fresh_image_ids.intersection_update(
            item["result"]["image_id"] for item in self.runs if isinstance((item.get("result") or {}).get("image_id"), str))
        self.history.blockSignals(True)
        self.history.clear()
        for index, item in enumerate(self.runs):
            status = "error" if item.get("error") else {"requires_review": "review required",
                "requires_permission": "approval required", "requires_live_weights": "pending"}.get(item.get("result", {}).get("status"), "complete")
            self.history.addItem(f"{index+1}. {self.tool_title(item['name'])} ({status})")
        self.history.blockSignals(False)
        self.history.setCurrentIndex(len(self.runs)-1)
        self.show_run()

    def restore_runs(self, runs):
        self.runs = []
        self.fresh_image_ids.clear()
        self.reset_image_preview()
        self.history.clear()
        self.output.clear()
        self.shown_result_status = None
        self.status.setText("No tool has run.")
        for run in runs[-8:]:
            self.record_run(run, restored=True)

    def show_run(self, *_):
        self.reset_image_preview()
        index = self.history.currentIndex()
        if 0 <= index < len(self.runs):
            run = self.runs[index]
            self.output.setPlainText(json.dumps({"error": run["error"]} if run.get("error") else run["result"], indent=2, ensure_ascii=False))
            self._result_presentation()

            image_id = (run.get("result") or {}).get("image_id")
            if (run.get("name") in {"image_draw", "image_transform", "image_generate"} and not run.get("error")
                    and isinstance(image_id, str) and re.fullmatch(r"[0-9a-f]{32}", image_id)):
                if image_id in self.fresh_image_ids:
                    self.show_image_preview(image_id)
                else:
                    self.reopen_preview.show()

    def preview_selected_result(self):
        index = self.history.currentIndex()
        if 0 <= index < len(self.runs):
            self.show_image_preview(self.runs[index]["result"].get("image_id"))

    def reset_image_preview(self):
        self.preview_id = ""
        self.image_preview.clear()
        self.reopen_preview.hide()
        self.image_preview.hide()
        self.save_image.hide()

    def show_image_preview(self, image_id):
        try:
            reader = QImageReader(str(gallery_file(image_id)), b"png")
            bounds = reader.size()
            if bounds.isEmpty() or max(bounds.width(), bounds.height()) > 8192 or bounds.width() * bounds.height() > 16 * 1024**2:
                raise ValueError("Image preview unavailable.")
            if bounds.width() > 640 or bounds.height() > 240:
                reader.setScaledSize(bounds.scaled(QSize(640, 240), Qt.KeepAspectRatio))
            image = reader.read()
            if image.isNull():
                raise ValueError("Image preview unavailable.")
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self.preview_id = image_id
        self.reopen_preview.hide()
        self.image_preview.setPixmap(QPixmap.fromImage(image))
        self.image_preview.show()
        self.save_image.show()

    def export_image(self):
        if not self.preview_id:
            return
        target, _ = QFileDialog.getSaveFileName(self, "Save image", "dren-image.png", "PNG (*.png)")
        if not target:
            return
        path = Path(target)
        if path.suffix.lower() != ".png":
            path = Path(str(path) + ".png")
        try:
            with gallery_file(self.preview_id).open("rb") as source, path.open("xb") as destination:
                try:
                    shutil.copyfileobj(source, destination)
                except OSError:
                    destination.close()
                    path.unlink(missing_ok=True)
                    raise
            self.status.setText("Image saved.")
        except FileExistsError:
            self.status.setText("That file already exists. Choose a new name.")
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

    def tool_title(self, name):
        return next((item["function"].get("title", name) for item in self.definitions if item["function"]["name"] == name), name)

    def close_runner(self):
        self.runner.cancel()
