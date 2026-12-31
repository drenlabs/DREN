# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Review and export bounded LoRA tensor edits without changing the source."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QVBoxLayout, QWidget, QSpinBox)

from job_backend import LocalJob
from weight_programming import normalize_recipe, parse_json, normalize_live_edit, preview_numeric_edit
from motion_widgets import GlassTabWidget
from widgets import glass_panel, label


class WeightProgrammingPage(QWidget):
    adapter_created = Signal(str)
    busy_changed = Signal(bool)
    focus_requested = Signal()

    def __init__(self, chat=None, parent=None):
        super().__init__(parent)
        self.chat = chat
        self.local_client = getattr(chat, "local_client", None)
        self.live_snapshot = self.live_preview = None
        self.undo_snapshot = self.undo_after = self.undo_token = None
        self._live_pending = None
        self._tool_callback = None
        self._tool_edit = None
        self._live_approval = "apply"
        self._applying_before = None
        self._reported_busy = False
        self.preview = None
        self.inventory = None
        self.external_busy = False
        self.tag, self.payload = {}, {}
        self.worker = LocalJob("weight_worker.py", self, timeout_ms=600000)
        self.worker.result.connect(self.received)
        self.worker.failed.connect(self.failed)
        self.worker.progress.connect(self.progress)
        self.worker.busy_changed.connect(self.busy_update)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.modes = GlassTabWidget()
        outer.addWidget(self.modes)
        live_scroll = QScrollArea()
        live_scroll.setWidgetResizable(True)
        live_page = QWidget()
        live_scroll.setWidget(live_page)
        live_layout = QVBoxLayout(live_page)
        live_layout.setContentsMargins(4, 10, 4, 4)
        self.build_live_controls(live_layout)
        self.modes.addTab(live_scroll, "Loaded model")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.modes.addTab(scroll, "Adapter copies")
        content = QWidget()
        scroll.setWidget(content)
        body = QVBoxLayout(content)
        body.setContentsMargins(4, 10, 4, 4)
        body.setSpacing(14)
        source_panel, source_layout = glass_panel("Adapter weights")
        paths = QFormLayout()
        paths.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.source = QLineEdit()
        self.source.setReadOnly(True)
        self.source.setPlaceholderText("Choose a LoRA adapter")
        self.source.textChanged.connect(self.invalidate)
        self.source_button = QPushButton("Choose adapter…")
        self.source_button.clicked.connect(self.choose_source)
        source_row = QHBoxLayout()
        source_row.addWidget(self.source, 1)
        source_row.addWidget(self.source_button)
        paths.addRow("Source", source_row)
        self.output = QLineEdit(str(Path.home()/"Models/DREN-adapters"))
        self.output.setReadOnly(True)
        self.output.textChanged.connect(self.invalidate)
        self.output_button = QPushButton("Choose folder…")
        self.output_button.clicked.connect(self.choose_output)
        output_row = QHBoxLayout()
        output_row.addWidget(self.output, 1)
        output_row.addWidget(self.output_button)
        paths.addRow("Save copies to", output_row)
        source_layout.addLayout(paths)
        self.source_note = label("Floating LoRA A/B weights only. Base-model and packed quantized weights are not editable here.", "SmallMuted", True)
        source_layout.addWidget(self.source_note)
        body.addWidget(source_panel)

        recipe_panel, recipe_layout = glass_panel("Recipe")
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.tensor = QComboBox()
        self.tensor.setMinimumContentsLength(20)
        self.tensor.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.tensor.setAccessibleName("Exact adapter tensor")
        form.addRow("Tensor", self.tensor)
        self.operation = QComboBox()
        for title, operation in (("Scale", "scale"), ("Add", "add"), ("Clamp", "clamp"), ("Zero", "zero")):
            self.operation.addItem(title, operation)
        self.operation.currentIndexChanged.connect(self.operation_changed)
        form.addRow("Operation", self.operation)
        self.value = QDoubleSpinBox()
        self.value.setRange(-1e6, 1e6)
        self.value.setDecimals(7)
        self.value.setValue(1.0)
        self.value.setAccessibleName("Scale, addition or clamp minimum")
        self.maximum = QDoubleSpinBox()
        self.maximum.setRange(-1e6, 1e6)
        self.maximum.setDecimals(7)
        self.maximum.setValue(1.0)
        self.maximum.setAccessibleName("Clamp maximum")
        values = QHBoxLayout()
        values.addWidget(self.value)
        self.maximum_label = label("Maximum", "SmallMuted")
        values.addWidget(self.maximum_label)
        values.addWidget(self.maximum)
        form.addRow("Value / minimum", values)
        recipe_layout.addLayout(form)
        self.add_button = QPushButton("Add operation")
        self.add_button.clicked.connect(self.add_operation)
        recipe_layout.addWidget(self.add_button)
        self.editor = QPlainTextEdit()
        self.editor.setAccessibleName("Weight recipe JSON")
        self.editor.setMinimumHeight(150)
        self.editor.setMaximumHeight(230)
        self.editor.setPlainText(json.dumps({"version": 1, "operations": []}, indent=2))
        self.editor.textChanged.connect(self.invalidate)
        recipe_layout.addWidget(self.editor)
        row = QHBoxLayout()
        self.import_button = QPushButton("Import recipe…")
        self.import_button.clicked.connect(self.import_recipe)
        self.export_button = QPushButton("Export recipe…")
        self.export_button.clicked.connect(self.export_recipe)
        row.addWidget(self.import_button)
        row.addWidget(self.export_button)
        row.addStretch()
        recipe_layout.addLayout(row)
        recipe_layout.addWidget(label("Operations run in order. Scaling both A and B scales their combined contribution twice. To scale one module’s contribution, scale B only.", "SmallMuted", True))
        body.addWidget(recipe_panel)

        review_panel, review_layout = glass_panel("Review changes")
        self.results = QTableWidget(0, 4)
        self.results.setHorizontalHeaderLabels(["Tensor", "Changed values", "Delta L2", "Largest change"])
        self.results.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results.setMinimumHeight(120)
        self.results.setMaximumHeight(220)
        self.results.verticalHeader().hide()
        self.results.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for column in (1, 2, 3):
            self.results.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        review_layout.addWidget(self.results)
        self.status = label("Preview a recipe to calculate its exact saved-weight changes.", "SmallMuted", True)
        review_layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.preview_button = QPushButton("Preview changes")
        self.preview_button.setObjectName("Primary")
        self.preview_button.clicked.connect(self.preview_changes)
        self.apply_button = QPushButton("Create edited adapter")
        self.apply_button.clicked.connect(self.apply_changes)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.worker.cancel)
        actions.addWidget(self.preview_button)
        actions.addWidget(self.apply_button)
        actions.addWidget(self.stop_button)
        review_layout.addLayout(actions)
        review_layout.addWidget(label("The source stays unchanged. New adapters contain weights and configuration, not optimizer state; continue training with Warm start.", "SmallMuted", True))
        body.addWidget(review_panel)
        body.addStretch()
        self.operation_changed()
        self.update_controls()
        if self.local_client is not None:
            self.local_client.weight_event.connect(self.live_event)
            self.local_client.state_changed.connect(self.live_runtime_changed)
        self.update_live_controls()

    def build_live_controls(self, layout):
        panel, body = glass_panel("Numerical weights")
        search = QHBoxLayout()
        self.live_filter = QLineEdit()
        self.live_filter.setPlaceholderText("Filter tensor names")
        self.live_refresh = QPushButton("Find tensors")
        self.live_refresh.clicked.connect(self.list_live_tensors)
        self.live_filter.returnPressed.connect(self.list_live_tensors)
        search.addWidget(self.live_filter, 1)
        search.addWidget(self.live_refresh)
        body.addLayout(search)
        self.live_tensor = QComboBox()
        self.live_tensor.setMinimumContentsLength(20)
        self.live_tensor.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.live_tensor.setAccessibleName("Loaded model tensor")
        self.live_tensor.currentIndexChanged.connect(self.invalidate_live)
        body.addWidget(self.live_tensor)
        window = QHBoxLayout()
        window.addWidget(label("Flat offset", "SmallMuted"))
        self.live_offset = QLineEdit("0")
        self.live_offset.setMaximumWidth(170)
        self.live_offset.setAccessibleName("Flat numerical weight offset")
        self.live_offset.textChanged.connect(self.invalidate_live)
        window.addWidget(self.live_offset)
        window.addWidget(label("Count", "SmallMuted"))
        self.live_count = QSpinBox()
        self.live_count.setRange(1, 512)
        self.live_count.setValue(32)
        self.live_count.valueChanged.connect(self.invalidate_live)
        window.addWidget(self.live_count)
        self.live_read = QPushButton("Read values")
        self.live_read.clicked.connect(self.read_live_values)
        window.addWidget(self.live_read)
        window.addStretch()
        body.addLayout(window)
        self.live_table = QTableWidget(0, 3)
        self.live_table.setHorizontalHeaderLabels(["Flat index", "Current value", "Proposed value"])
        self.live_table.verticalHeader().hide()
        self.live_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.live_table.setMinimumHeight(180)
        self.live_table.itemChanged.connect(self.live_values_changed)
        body.addWidget(self.live_table, 1)
        self.live_status = label("Load a local model, then inspect its actual numerical weights. Floating parameters can be edited between responses; packed quantized tensors cannot.", "SmallMuted", True)
        body.addWidget(self.live_status)
        row = QHBoxLayout()
        self.live_review_button = QPushButton("Review changes")
        self.live_review_button.clicked.connect(self.preview_live_changes)
        self.live_apply_button = QPushButton("Apply to loaded model")
        self.live_apply_button.setObjectName("Primary")
        self.live_apply_button.clicked.connect(self.apply_live_changes)
        self.live_discard_button = QPushButton("Discard")
        self.live_discard_button.clicked.connect(self.discard_live_changes)
        self.live_undo_button = QPushButton("Undo last edit")
        self.live_undo_button.clicked.connect(self.prepare_live_undo)
        for button in (self.live_review_button, self.live_apply_button, self.live_discard_button, self.live_undo_button):
            row.addWidget(button)
        body.addLayout(row)
        body.addWidget(label("Changes affect subsequent responses in this loaded session. Source checkpoint files stay unchanged. Undo covers the most recent edit; reloading restores the saved model.", "SmallMuted", True))
        panel.setMinimumHeight(530)
        layout.addWidget(panel, 1)

    def _live_ready(self):
        return (self.local_client is not None and self.local_client.state == "ready"
                and not self.worker.busy and (not self.external_busy or self._tool_callback is not None))

    def _finish_live_tool(self, result=None, error=None):
        callback, self._tool_callback = self._tool_callback, None
        self._tool_edit = None
        self._emit_busy()
        if callback is not None:
            callback({"result": result or {}, **({"error": error} if error else {})})

    def _request_live(self, operation, arguments, purpose):
        if self._live_pending or not self._live_ready():
            message = "Load a local model and wait for its current operation to finish."
            self.live_status.setText(message)
            self._finish_live_tool(error=message)
            return False
        self._live_pending = {"operation": operation, "purpose": purpose}
        self._emit_busy()
        accepted = self.local_client.request_weights(operation, copy.deepcopy(arguments))
        if not accepted and self._live_pending is not None:
            self._live_pending = None
            self._finish_live_tool(error="The loaded model did not accept the weight request.")
        self.update_live_controls()
        return accepted

    def list_live_tensors(self):
        return self._request_live("list", {"filter": self.live_filter.text(), "offset": 0, "limit": 50}, "list")

    def request_live_read(self, arguments, purpose="read"):
        request = dict(arguments)
        if "model_id" not in request and self.local_client is not None:
            model_id = self.local_client.runtime.get("model_id")
            if model_id:
                request["model_id"] = model_id
        return self._request_live("read", request, purpose)

    def read_live_values(self):
        try:
            offset = int(self.live_offset.text())
            if offset < 0 or not self.live_tensor.currentData():
                raise ValueError("Choose a tensor and a nonnegative flat offset")
            return self.request_live_read({"tensor": self.live_tensor.currentData(), "offset": offset,
                                           "count": self.live_count.value()})
        except ValueError as error:
            self.live_status.setText(str(error))
            return False

    def _show_live_snapshot(self, snapshot, proposed=None):
        self.live_snapshot = copy.deepcopy(snapshot)
        self.live_preview = None
        self._live_approval = "apply"
        self.live_table.blockSignals(True)
        self.live_table.setRowCount(len(snapshot["values"]))
        for index, value in enumerate(snapshot["values"]):
            for column, text in enumerate((str(snapshot["offset"]+index), repr(value),
                                            repr((proposed or snapshot["values"])[index]))):
                item = QTableWidgetItem(text)
                if column != 2:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.live_table.setItem(index, column, item)
        self.live_table.blockSignals(False)
        self.live_status.setText(f"Read {len(snapshot['values'])} {snapshot['dtype']} values from {snapshot['tensor']} "
                                 f"with shape {snapshot['shape']} in the loaded model.")
        self.update_live_controls()

    def invalidate_live(self, *_):
        if not hasattr(self, "live_table"):
            return
        self.live_snapshot = self.live_preview = None
        self.live_table.setRowCount(0)
        if self._tool_callback is not None and self._live_pending is None:
            self._finish_live_tool(error="The user changed the numerical selection before approval.")
        self.update_live_controls()

    def live_values_changed(self, item):
        if item.column() == 2:
            self.live_preview = None
            self._live_approval = "apply"
            if self._tool_callback is not None and self._live_pending is None:
                self._finish_live_tool(error="The proposed numerical edit was changed before approval.")
            self.update_live_controls()

    def _proposed_live_values(self):
        return [parse_json(self.live_table.item(index, 2).text()) for index in range(self.live_table.rowCount())]

    def preview_live_changes(self):
        try:
            values = self._proposed_live_values()
            self.live_preview = preview_numeric_edit(self.live_snapshot, values)
            statistics = self.live_preview["statistics"]
            self.live_table.blockSignals(True)
            for index, value in enumerate(self.live_preview["values"]):
                self.live_table.item(index, 2).setText(repr(value))
            self.live_table.blockSignals(False)
            self.live_status.setText(
                f"The edit changes {statistics['changed_elements']} {'weight' if statistics['changed_elements'] == 1 else 'weights'} with an L2 delta of {statistics['delta_l2']:.6g}. "
                f"The largest absolute change is {statistics['max_abs_delta']:.6g}. "
                f"DREN rounded {statistics['rounded_elements']} {'value' if statistics['rounded_elements'] == 1 else 'values'} to {self.live_snapshot['dtype']}. "
                "Review the exact values before applying.")
            self.update_live_controls()
            return True
        except (ValueError, TypeError, AttributeError) as error:
            self.live_preview = None
            self.live_status.setText(str(error))
            self.update_live_controls()
            return False

    def prepare_live_edit(self, arguments):
        try:
            request = normalize_live_edit(arguments)
            self._tool_edit = request
            return self.request_live_read({"model_id": request["model_id"], "tensor": request["tensor"],
                                          "offset": request["offset"], "count": len(request["values"])}, "prepare_edit")
        except ValueError as error:
            self.live_status.setText(str(error))
            self._finish_live_tool(error=str(error))
            return False

    def apply_live_changes(self):
        if self.live_preview is None or not self._live_ready() or self._live_pending:
            return False
        if self._live_approval == "undo":
            return self._request_live("undo", {"model_id": self.live_snapshot["model_id"], "undo_token": self.undo_token}, "undo")
        self._applying_before = copy.deepcopy(self.live_preview["before"])
        return self._request_live("apply", self.live_preview["apply_request"], "apply")

    def prepare_live_undo(self, model_id=None):
        if not self.undo_token or self.undo_snapshot is None or self.undo_after is None:
            message = "There is no numerical edit from this session to undo."
            self.live_status.setText(message)
            self._finish_live_tool(error=message)
            return False
        if isinstance(model_id, str) and model_id != self.undo_after["model_id"]:
            self._finish_live_tool(error="The requested model session no longer matches the undo record.")
            return False
        return self.request_live_read({"model_id": self.undo_after["model_id"], "tensor": self.undo_after["tensor"],
            "offset": self.undo_after["offset"], "count": len(self.undo_after["values"])}, "prepare_undo")

    def discard_live_changes(self):
        self.live_preview = None
        if self.live_snapshot:
            self._show_live_snapshot(self.live_snapshot)
        self.live_status.setText("Numerical edit discarded. The loaded weights were not changed.")
        self._finish_live_tool(error="The user declined the numerical weight edit.")
        self.update_live_controls()

    def run_live_tool(self, name, arguments, callback):
        if self._tool_callback is not None or self._live_pending is not None:
            return False
        self._tool_callback = callback
        self._emit_busy()
        if name == "weights_list":
            self._request_live("list", arguments, "tool_list")
        elif name == "weights_read":
            self.request_live_read(arguments, "tool_read")
        elif name == "weights_edit":
            self.prepare_live_edit(arguments)
        elif name == "weights_undo":
            self.prepare_live_undo(arguments.get("model_id"))
        else:
            self._finish_live_tool(error="Unknown live weight tool")
        # Accepted callbacks own completion, even for a synchronous refusal.
        return True

    def cancel_tool_request(self):
        self._tool_callback = self._tool_edit = None
        pending, self._live_pending = self._live_pending, None
        self.live_preview = None
        self._applying_before = None
        self._emit_busy()
        if pending and self.local_client is not None and self.local_client.state in ("inspecting", "editing"):
            self.local_client.cancel()
        if hasattr(self, "live_status"):
            self.live_status.setText("Weight tool request cancelled.")
            self.update_live_controls()

    def live_event(self, event):
        pending = self._live_pending
        if pending is None or event.get("operation") != pending["operation"]:
            return
        self._live_pending = None
        if event.get("type") == "weights_error":
            message = event.get("message", "The live weight operation failed")
            self.live_preview = None
            self._applying_before = None
            self.live_status.setText(message)
            self._finish_live_tool(error=message)
            self.update_live_controls()
            return
        result = event.get("result", {})
        purpose = pending["purpose"]
        try:
            if pending["operation"] == "list":
                self.live_tensor.blockSignals(True)
                self.live_tensor.clear()
                for tensor in result.get("tensors", []):
                    self.live_tensor.addItem(tensor["name"] + (" — " + tensor.get("reason", "read only") if not tensor.get("editable", True) else ""), tensor["name"])
                    self.live_tensor.setItemData(self.live_tensor.count()-1, tensor, Qt.UserRole+1)
                self.live_tensor.blockSignals(False)
                self.live_snapshot = self.live_preview = None
                self.live_table.setRowCount(0)
                self.live_status.setText(f"{self.live_tensor.count()} tensors listed. Use the filter to find a specific layer or parameter.")
            elif pending["operation"] == "read":
                snapshot = result["snapshot"]
                self._show_live_snapshot(snapshot)
                if purpose == "prepare_edit":
                    request = self._tool_edit
                    if request is None or snapshot["slice_id"] != request["expected_slice_id"] or snapshot["model_id"] != request["model_id"]:
                        raise ValueError("The numerical values changed since the AI read them. Read them again before requesting an edit.")
                    self._show_live_snapshot(snapshot, request["values"])
                    self._live_approval = "apply"
                    if not self.preview_live_changes():
                        raise ValueError(self.live_status.text())
                    if not self.live_preview["statistics"]["changed_elements"]:
                        self.live_preview = None
                        self.live_status.setText("The proposed values round to the current weights. Nothing was changed.")
                        self._finish_live_tool(result={"status": "no_change", "snapshot": snapshot})
                        self.update_live_controls()
                        return
                    self.modes.setCurrentIndex(0)
                    self.focus_requested.emit()
                elif purpose == "prepare_undo":
                    if snapshot["slice_id"] != self.undo_after["slice_id"]:
                        raise ValueError("The edited numerical slice changed; the saved undo no longer applies.")
                    self._show_live_snapshot(snapshot, self.undo_snapshot["values"])
                    self._live_approval = "undo"
                    if not self.preview_live_changes():
                        raise ValueError(self.live_status.text())
                    self.modes.setCurrentIndex(0)
                    self.focus_requested.emit()
            elif pending["operation"] == "apply":
                self.undo_snapshot, self._applying_before = self._applying_before, None
                self.undo_token = result.get("undo_token")
                self.undo_after = copy.deepcopy(result["snapshot"])
                self._show_live_snapshot(result["snapshot"])
                self.live_status.setText("Numerical weights changed in the loaded model. Subsequent responses use these values. The source files are unchanged.")
            elif pending["operation"] == "undo":
                self.undo_token = self.undo_snapshot = self.undo_after = None
                self._show_live_snapshot(result["snapshot"])
                self.live_status.setText("The last numerical weight edit was undone.")
            if purpose not in ("prepare_edit", "prepare_undo"):
                self._finish_live_tool(result=result)
        except (ValueError, KeyError, TypeError) as error:
            self.live_preview = None
            self.live_status.setText(str(error))
            self._finish_live_tool(error=str(error))
        self.update_live_controls()
        self._emit_busy()

    def live_runtime_changed(self, state):
        if state == "unloaded":
            self.live_snapshot = self.live_preview = None
            self.undo_token = self.undo_snapshot = self.undo_after = None
            self._live_pending = None
            self._applying_before = None
            self.live_tensor.blockSignals(True)
            self.live_tensor.clear()
            self.live_tensor.blockSignals(False)
            self.live_table.setRowCount(0)
            self.live_status.setText("Load a local model to inspect its numerical weights.")
            self._finish_live_tool(error="The model was released before the weight operation finished.")
        self.update_live_controls()
        self._emit_busy()

    def update_live_controls(self):
        if not hasattr(self, "live_apply_button"):
            return
        ready = self._live_ready() and self._live_pending is None
        for control in (self.live_filter, self.live_tensor, self.live_offset, self.live_count):
            control.setEnabled(ready and self._tool_callback is None)
        self.live_refresh.setEnabled(ready and self._tool_callback is None)
        selected = self.live_tensor.currentData(Qt.UserRole+1) or {}
        self.live_read.setEnabled(ready and self.live_tensor.count() > 0 and selected.get("editable", True)
                                  and self._tool_callback is None)
        self.live_table.setEnabled(ready)
        self.live_review_button.setEnabled(ready and self.live_snapshot is not None and self._tool_callback is None)
        self.live_apply_button.setEnabled(ready and self.live_preview is not None
                                         and bool(self.live_preview["statistics"]["changed_elements"]))
        self.live_apply_button.setText("Undo last weight edit" if self._live_approval == "undo" else "Apply to loaded model")
        self.live_discard_button.setEnabled(ready and (self.live_preview is not None or self._tool_callback is not None))
        self.live_undo_button.setEnabled(ready and self.undo_token is not None and self._tool_callback is None)

    @property
    def busy(self):
        return self.worker.busy or self._live_pending is not None or self._tool_callback is not None

    def _emit_busy(self):
        busy = self.busy
        if busy != self._reported_busy:
            self._reported_busy = busy
            self.busy_changed.emit(busy)
        if hasattr(self, "apply_button"):
            self.update_controls()

    def set_model(self, tag, payload):
        self.tag, self.payload = copy.deepcopy(tag or {}), copy.deepcopy(payload or {})

    def set_external_busy(self, busy):
        self.external_busy = bool(busy)
        self.update_controls()
        self.update_live_controls()

    def context_snapshot(self):
        try:
            recipe, error = self.current_recipe(), ""
        except ValueError as exception:
            recipe, error = None, str(exception)
        return {"weight_source_dir": self.source.text(), "weight_output_root": self.output.text(),
                "weight_recipe": recipe, "weight_recipe_error": error,
                "weight_proposal_id": self.preview.get("proposal_id") if self.preview else None,
                "weight_busy": self.busy, "live_weight_snapshot": copy.deepcopy(self.live_snapshot),
                "live_weight_proposal_id": self.live_preview.get("proposal_id") if self.live_preview else None}

    def current_recipe(self):
        raw = self.editor.toPlainText()
        if len(raw.encode("utf-8")) > 65536:
            raise ValueError("Weight recipes are limited to 64 KiB")
        try:
            return normalize_recipe(parse_json(raw))
        except (ValueError, TypeError, RecursionError) as error:
            raise ValueError("Invalid weight recipe: " + str(error)) from error

    def invalidate(self, *_):
        if self.preview is not None:
            self.status.setText("Selection or recipe changed. Preview again before creating an adapter.")
        self.preview = None
        self.results.setRowCount(0)
        self.update_controls()

    def operation_changed(self, *_):
        kind = self.operation.currentData()
        self.maximum.setVisible(kind == "clamp")
        self.maximum_label.setVisible(kind == "clamp")
        self.value.setEnabled(kind != "zero" and not self.busy and not self.external_busy)

    def add_operation(self):
        if self.busy or self.external_busy or not self.tensor.currentData():
            return
        try:
            recipe = parse_json(self.editor.toPlainText())
            if not isinstance(recipe, dict) or not isinstance(recipe.get("operations"), list):
                raise ValueError("Start with a recipe containing an operations list")
            operation = {"tensor": self.tensor.currentData(), "op": self.operation.currentData()}
            if operation["op"] in ("scale", "add"):
                operation["value"] = self.value.value()
            elif operation["op"] == "clamp":
                operation.update(min=self.value.value(), max=self.maximum.value())
            recipe["operations"].append(operation)
            self.editor.setPlainText(json.dumps(normalize_recipe(recipe), indent=2))
        except (ValueError, TypeError) as error:
            self.failed(str(error))

    def choose_source(self):
        path = QFileDialog.getExistingDirectory(self, "Source LoRA adapter", self.source.text())
        if path:
            self.source.setText(path)
            self.inventory = None
            self.tensor.clear()
            self.worker.start({"task": "inspect", "source_dir": path})

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Folder for edited adapters", self.output.text())
        if path:
            self.output.setText(path)

    def prepare_recipe(self, values):
        if self.busy or self.external_busy:
            self.status.setText("Finish the active operation before preparing a weight recipe.")
            return False
        try:
            self.modes.setCurrentIndex(1)
            self.editor.setPlainText(json.dumps(normalize_recipe(values), indent=2))
            return self.preview_changes()
        except ValueError as error:
            self.failed(str(error))
            return False

    def preview_changes(self):
        if self.busy or self.external_busy:
            return False
        try:
            recipe = self.current_recipe()
            if not self.source.text():
                raise ValueError("Choose a source LoRA adapter first")
            self.invalidate()
            self.status.setText("Calculating exact changes…")
            return self.worker.start({"task": "preview", "source_dir": self.source.text(),
                                      "output_root": self.output.text(), "recipe": recipe})
        except ValueError as error:
            self.failed(str(error))
            return False

    def apply_changes(self):
        if self.busy or self.external_busy or self.preview is None:
            return False
        preview = copy.deepcopy(self.preview)
        try:
            recipe = self.current_recipe()
            self.preview = None
            self.status.setText("Rechecking the preview and creating a new adapter…")
            return self.worker.start({"task": "apply", "source_dir": self.source.text(), "output_root": self.output.text(),
                                      "recipe": recipe, "preview": preview})
        except ValueError as error:
            self.failed(str(error))
            return False

    def received(self, result):
        status = result.get("status")
        if status == "inventory":
            self.inventory = copy.deepcopy(result)
            self.tensor.clear()
            for row in result["tensors"]:
                self.tensor.addItem(f"{row['name']}  {row['shape']}  {row['dtype']}", row["name"])
            self.source_note.setText(f"The rank {result['rank']} adapter uses {result['weights_bytes']/1024**2:.1f} MiB across {len(result['tensors']):,} tensors.")
            self.status.setText("Choose exact tensors or import an AI-authored JSON recipe, then preview it.")
        elif status == "preview":
            self.preview = copy.deepcopy(result)
            self.results.setRowCount(len(result["statistics"]))
            for index, row in enumerate(result["statistics"]):
                values = (row["tensor"], f"{row['changed_elements']:,} / {row['elements']:,}",
                          f"{row['delta_l2']:.6g}", f"{row['max_abs_delta']:.6g}")
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setToolTip(value)
                    self.results.setItem(index, column, item)
            self.status.setText("Preview ready. These are numeric weight changes; model quality has not been evaluated.")
        elif status == "complete":
            self.preview = None
            self.status.setText("Created " + result["adapter_path"] + ". The source adapter is unchanged.")
            self.adapter_created.emit(result["adapter_path"])
        elif status == "cancelled":
            self.preview = None
            self.status.setText(result.get("message", "Weight operation cancelled."))
        self.update_controls()

    def progress(self, event):
        completed, total = event.get("completed"), event.get("total")
        self.status.setText(f"Processing tensor {completed} of {total}…" if total else event.get("message", "Working…"))

    def failed(self, message):
        self.preview = None
        self.status.setText(message)
        self.update_controls()

    def busy_update(self, busy):
        self.update_controls()
        self.update_live_controls()
        self._emit_busy()

    def update_controls(self):
        idle = not self.busy and not self.external_busy
        for control in (self.source_button, self.output_button, self.editor, self.tensor, self.operation,
                        self.value, self.maximum, self.import_button, self.export_button):
            control.setEnabled(idle)
        self.add_button.setEnabled(idle and self.tensor.count() > 0)
        self.preview_button.setEnabled(idle and bool(self.source.text()))
        self.apply_button.setEnabled(idle and self.preview is not None)
        self.stop_button.setEnabled(self.busy)
        self.operation_changed()

    def import_recipe(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import weight recipe", "", "JSON (*.json)")
        if not path:
            return
        try:
            source = Path(path)
            if source.stat().st_size > 65536:
                raise ValueError("Weight recipes are limited to 64 KiB")
            self.editor.setPlainText(json.dumps(normalize_recipe(parse_json(source.read_text(encoding="utf-8"))), indent=2))
            self.status.setText("Recipe imported. Preview it before creating an edited adapter.")
        except (ValueError, OSError, UnicodeError) as error:
            self.failed(str(error))

    def export_recipe(self):
        try:
            recipe = self.current_recipe()
            path, _ = QFileDialog.getSaveFileName(self, "Export weight recipe", "weight-recipe.json", "JSON (*.json)")
            if path:
                Path(path).write_text(json.dumps(recipe, indent=2)+"\n", encoding="utf-8")
        except (ValueError, OSError) as error:
            self.failed(str(error))

    def close_jobs(self):
        self.cancel_tool_request()
        self.worker.close()
