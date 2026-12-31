# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Native dataset building and sequential experiment controls."""
import json
from pathlib import Path
import time

from interface_detail import detail_index, show_detail_tabs
from popup_widgets import GlassMenu
from motion_widgets import GlassTabWidget
from PySide6.QtCore import Qt, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
    QPlainTextEdit, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)
from chat_view import table, fill
from comparison_view import ComparisonPage
from job_backend import LocalJob
from local_models import read_json
from run_queue import TrainingQueue
from widgets import glass_panel, label, number_box


class DatasetBuilder(QWidget):
    busy_changed = Signal(bool)
    dataset_ready = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.job = LocalJob("inspection_worker.py", self, timeout_ms=300000)
        self.job.result.connect(self.finished)
        self.job.failed.connect(self.error)
        self.job.busy_changed.connect(self.update_busy)
        self.last_result = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll, 1)
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 4, 0)
        scroll.setWidget(content)
        source, source_layout = glass_panel("Dataset builder", "Combine up to eight JSONL files of conversations or documents.")
        self.sources = table(["Input file", "Requested rows (0 = all)"])
        self.sources.setMinimumHeight(180)
        source_layout.addWidget(self.sources)
        actions = QHBoxLayout()
        self.add_button = QPushButton("Add JSONL sources")
        self.add_button.clicked.connect(self.add_sources)
        self.remove_button = QPushButton("Remove selected source")
        self.remove_button.clicked.connect(lambda: self.sources.removeRow(self.sources.currentRow()) if self.sources.currentRow() >= 0 else None)
        actions.addWidget(self.add_button)
        actions.addWidget(self.remove_button)
        source_layout.addLayout(actions)
        self.options_toggle = QPushButton("Dataset settings")
        self.options_toggle.setCheckable(True)
        self.options_toggle.setAccessibleName("Show dataset settings")
        source_layout.addWidget(self.options_toggle, 0, Qt.AlignLeft)
        self.options_panel = QWidget()
        options = QHBoxLayout(self.options_panel)
        options.setContentsMargins(0, 0, 0, 0)
        self.options_toggle.toggled.connect(self.options_panel.setVisible)
        self.options_toggle.hide()
        left, right = QFormLayout(), QFormLayout()
        self.seed = number_box(0, 2**31-1, 42)
        self.minimum = number_box(0, 1000000, 0)
        self.maximum = number_box(0, 1000000, 64000, 1000)
        self.cap = number_box(0, 100000, 0, 100)
        self.cap.setSpecialValueText("All selected rows")
        self.fraction = number_box(0, .4, .1, .05, 2)
        self.dedup = QCheckBox("Remove exact duplicate examples")
        self.dedup.setChecked(True)
        self.shuffle = QCheckBox("Shuffle with the chosen seed")
        self.shuffle.setChecked(True)
        self.replacement = QCheckBox("Allow sampling with replacement")
        self.newlines = QCheckBox("Normalize line endings")
        self.newlines.setChecked(True)
        for name, widget in (("Seed", self.seed), ("Minimum characters", self.minimum), ("Maximum characters", self.maximum),
                             ("Output row cap", self.cap), ("Held-out fraction", self.fraction)):
            left.addRow(name, widget)
        for widget in (self.dedup, self.shuffle, self.replacement, self.newlines):
            right.addRow(widget)
        options.addLayout(left, 1)
        options.addLayout(right, 1)
        source_layout.addWidget(self.options_panel)
        self.sampling_note = label("Sampling is per file. Splits keep each conversation context or document source group together. Document copies with different source IDs are retained to preserve those groups.", "SmallMuted", True)
        source_layout.addWidget(self.sampling_note)
        body.addWidget(source)
        output, output_layout = glass_panel("Exported dataset", "Produces combined, training, validation and provenance files under a new name.")
        row = QHBoxLayout()
        self.folder = QLineEdit(str(Path.home()/"Documents/DREN-datasets"))
        choose = QPushButton("Output folder")
        choose.clicked.connect(self.choose_folder)
        row.addWidget(self.folder, 1)
        row.addWidget(choose)
        output_layout.addLayout(row)
        self.name = QLineEdit("dataset-"+time.strftime("%Y%m%d-%H%M%S"))
        output_layout.addWidget(self.name)
        actions = QHBoxLayout()
        self.build_button = QPushButton("Build dataset")
        self.build_button.setObjectName("Primary")
        self.build_button.clicked.connect(self.build)
        self.cancel_button = QPushButton("Cancel build")
        self.cancel_button.clicked.connect(self.job.cancel)
        self.use_button = QPushButton("Use combined dataset in Fine-tune")
        self.use_button.clicked.connect(lambda: self.dataset_ready.emit(self.last_result))
        open_button = QPushButton("Open output folder")
        open_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder.text())))
        for button in (self.build_button, self.cancel_button, self.use_button, open_button):
            actions.addWidget(button)
        output_layout.addLayout(actions)
        self.status = label("No dataset built.", "Muted", True)
        output_layout.addWidget(self.status)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(180)
        output_layout.addWidget(self.report)
        body.addWidget(output)
        self.update_busy()

    def add_sources(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose JSONL inputs", str(Path.home()), "JSONL (*.jsonl)")
        for path in paths:
            if self.sources.rowCount() >= 8:
                self.error("At most eight input files are supported")
                break
            row = self.sources.rowCount()
            self.sources.insertRow(row)
            item = QTableWidgetItem(path)
            item.setToolTip(path)
            self.sources.setItem(row, 0, item)
            self.sources.setCellWidget(row, 1, number_box(0, 100000, 0, 100))

    def choose_folder(self):
        if self.job.busy:
            return
        folder = QFileDialog.getExistingDirectory(self, "Dataset output folder", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def build(self):
        if self.job.busy:
            return
        request = {"task": "build_dataset", "sources": [{"path": self.sources.item(i, 0).text(), "rows": self.sources.cellWidget(i, 1).value()} for i in range(self.sources.rowCount())],
                   "seed": self.seed.value(), "min_characters": self.minimum.value(), "max_characters": self.maximum.value(),
                   "max_rows": self.cap.value(), "eval_fraction": self.fraction.value(), "deduplicate": self.dedup.isChecked(),
                   "shuffle": self.shuffle.isChecked(), "replacement": self.replacement.isChecked(),
                   "normalize_newlines": self.newlines.isChecked(), "name": self.name.text(), "output_folder": self.folder.text()}
        self.last_result = None
        self.status.setText("Reading and building the local dataset…")
        self.job.start(request)

    def finished(self, result):
        if result.get("status") == "cancelled":
            self.status.setText("Build cancelled.")
        else:
            self.last_result = result
            noun = "documents" if result.get("dataset_kind") == "documents" else "examples"
            self.status.setText(f"Combined {result['rows']:,} {noun} into {result['train_rows']:,} for training and {result['validation_rows']:,} for validation.")
            self.report.setPlainText(json.dumps(result, indent=2, ensure_ascii=False))
        self.update_busy()

    def error(self, message):
        self.status.setText(message)

    def update_busy(self, *_):
        busy = self.job.busy
        for control in (self.add_button, self.remove_button, self.sources, self.build_button, self.seed, self.minimum,
                        self.maximum, self.cap, self.fraction, self.dedup, self.shuffle, self.replacement, self.newlines, self.folder, self.name):
            control.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.use_button.setEnabled(not busy and self.last_result is not None)
        self.busy_changed.emit(busy)


class QueuePage(QWidget):
    focus_requested = Signal()

    def __init__(self, controller, training, parent=None):
        super().__init__(parent)
        self.controller, self.training = controller, training
        controller.changed.connect(self.refresh)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        box, controls = glass_panel("Training run queue", "Recipes are captured as snapshots. Runs are sequential, and restored queues always start stopped.")
        row = QHBoxLayout()
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("Optional job label")
        add = QPushButton("Queue current recipe")
        add.clicked.connect(self.add_current)
        row.addWidget(self.label_edit, 1)
        row.addWidget(add)
        controls.addLayout(row)
        row = QHBoxLayout()
        self.sweep_field = QComboBox()
        self.sweep_field.addItems(["learning_rate", "rank", "alpha", "dropout", "seed", "gradient_accumulation"])
        self.sweep_values = QLineEdit()
        self.sweep_values.setPlaceholderText("Comma-separated values, e.g. 0.0001, 0.0002")
        sweep = self.sweep_button = QPushButton("Build parameter sweep")
        sweep.clicked.connect(self.add_sweep)
        row.addWidget(self.sweep_field)
        row.addWidget(self.sweep_values, 1)
        row.addWidget(sweep)
        controls.addLayout(row)
        row = QHBoxLayout()
        self.start_button = QPushButton("Start queue")
        self.start_button.clicked.connect(self.start)
        row.addWidget(self.start_button)
        self.pause_button = QPushButton("Pause queue after current")
        self.pause_button.clicked.connect(controller.pause)
        row.addWidget(self.pause_button)
        self.cancel_button = QPushButton("Cancel active job")
        self.cancel_button.clicked.connect(controller.cancel_current)
        row.addWidget(self.cancel_button)
        controls.addLayout(row)
        row = QHBoxLayout()
        self.stop_errors = QCheckBox("Stop queue on a failed run")
        self.stop_errors.setChecked(True)
        self.stop_errors.toggled.connect(lambda checked: setattr(controller, "stop_on_error", checked))
        row.addWidget(self.stop_errors, 1)
        for caption, callback in (("Import queue", self.import_queue), ("Export queue", self.export_queue)):
            button = QPushButton(caption)
            button.clicked.connect(callback)
            row.addWidget(button)
        controls.addLayout(row)
        self.status = label(controller.notice, "Muted", True)
        controls.addWidget(self.status)
        layout.addWidget(box)
        self.jobs = table(["Job", "Status", "Steps", "Held-out loss", "Result / error"])
        self.jobs.setSelectionBehavior(QTableWidget.SelectRows)
        self.jobs.setSelectionMode(QTableWidget.SingleSelection)
        self.jobs.itemSelectionChanged.connect(self.selected)
        layout.addWidget(self.jobs, 1)
        actions = QHBoxLayout()
        for caption, callback in (("Move up", lambda: self.move_selected(-1)), ("Move down", lambda: self.move_selected(1)),
                                  ("Requeue / resume selected", self.requeue), ("Remove queue item", self.remove)):
            button = QPushButton(caption)
            button.clicked.connect(callback)
            actions.addWidget(button)
        layout.addLayout(actions)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(180)
        layout.addWidget(self.detail)
        self.refresh()

    def current_id(self):
        row = self.jobs.currentRow()
        item = self.jobs.item(row, 0) if row >= 0 else None
        return item.data(Qt.UserRole) if item else None

    def add_current(self, request=None):
        try:
            if not isinstance(request, dict):
                request = {"model_path": self.training.tag.get("path"), "plan": self.training.collect_plan()}
            self.controller.add(request["model_path"], request["plan"], self.label_edit.text())
            self.focus_requested.emit()
        except (ValueError, OSError, TypeError) as error:
            self.status.setText(str(error))

    def add_sweep(self):
        try:
            plan = self.training.collect_plan()
            if plan["resume_checkpoint"] or plan["warm_start_adapter"]:
                raise ValueError("Clear continuation mode before making a fresh-adapter parameter sweep")
            values = [float(value.strip()) for value in self.sweep_values.text().split(",") if value.strip()]
            if not 1 <= len(values) <= 12 or len(self.controller.jobs)+len(values) > 32:
                raise ValueError("Use 1–12 sweep values, with at most 32 total queue jobs")
            field = self.sweep_field.currentText()
            from workspace_data import make_queue_entry
            from model_data import model_specs
            staged = [make_queue_entry(self.training.tag["path"], {**plan, field: value}, f"{field}={value:g}", model_specs(self.training.payload)["layers"] or 36) for value in values]
            if not self.controller.acquire_writer():
                raise ValueError(self.controller.notice)
            if len(self.controller.jobs)+len(staged) > 32:
                raise ValueError("The current saved queue has no room for this sweep")
            self.controller.jobs.extend(staged)
            self.controller.publish()
        except (ValueError, OSError, KeyError) as error:
            self.status.setText(str(error))

    def start(self):
        try:
            self.controller.start()
        except ValueError as error:
            self.status.setText(str(error))

    def refresh(self):
        self.pause_button.setEnabled(self.controller.running)
        self.cancel_button.setEnabled(self.controller.current() is not None)
        identity = self.current_id()
        rows = []
        for item in self.controller.jobs:
            result = item.get("result") or {}
            loss = result.get("final_eval_loss")
            rows.append((item["label"], item["status"], result.get("steps"), f"{loss:.6g}" if isinstance(loss, (int, float)) else "—",
                         item.get("error") or result.get("adapter_path") or result.get("checkpoint_path") or ""))
        self.jobs.blockSignals(True)
        fill(self.jobs, rows)
        for index, job in enumerate(self.controller.jobs):
            self.jobs.item(index, 0).setData(Qt.UserRole, job["id"])
        index = next((i for i, item in enumerate(self.controller.jobs) if item["id"] == identity), 0)
        if rows:
            self.jobs.selectRow(index)
        self.jobs.blockSignals(False)
        completed = sum(job["status"] == "complete" for job in self.controller.jobs)
        self.status.setText(f"Completed {completed} of {len(rows)} jobs. " + self.controller.notice)
        if self.controller.storage_error:
            self.status.setText(self.status.text()+" Auto-save is disabled; Export queue can save this queue separately.")
        self.selected()

    def selected(self):
        identity = self.current_id()
        job = next((item for item in self.controller.jobs if item["id"] == identity), None)
        self.detail.setPlainText(json.dumps(job, indent=2, ensure_ascii=False) if job else "")

    def move_selected(self, offset):
        if self.current_id():
            self.controller.move(self.current_id(), offset)

    def requeue(self):
        if self.current_id():
            try:
                self.controller.requeue(self.current_id())
            except (ValueError, OSError, KeyError) as error:
                self.status.setText(str(error))

    def remove(self):
        if self.current_id():
            try:
                self.controller.remove(self.current_id())
            except ValueError as error:
                self.status.setText(str(error))

    def export_queue(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export queue", str(Path.home()/"Documents/dren-queue.json"), "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps(self.controller.document(), indent=2, ensure_ascii=False)+"\n")
            except OSError as error:
                self.status.setText(str(error))

    def import_queue(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import queue", str(Path.home()/"Documents"), "JSON (*.json)")
        if path:
            try:
                self.controller.restore(read_json(path, 4*1024**2))
            except (ValueError, OSError) as error:
                self.status.setText(str(error))


class ExperimentsPage(QWidget):
    planner_requested = Signal()
    report_requested = Signal()
    busy_changed = Signal(bool)
    focus_requested = Signal()

    def __init__(self, chat, training, parent=None, persist=True):
        super().__init__(parent)
        self.chat, self.training = chat, training
        self.queue = TrainingQueue(training, chat, self, persist=persist)
        def gpu_available():
            return not getattr(chat, "busy", chat.client.busy) and not training.swarm_gpu_busy

        self.comparison = ComparisonPage(chat, lambda: not training.busy and not self.queue.busy and gpu_available(), self)
        self.queue.can_start = lambda: gpu_available() and not self.comparison.active
        self.builder = DatasetBuilder(self)
        self.queue_view = QueuePage(self.queue, training, self)
        self.queue_view.focus_requested.connect(self.focus_queue)
        self.builder.dataset_ready.connect(self.use_dataset)
        for signal in (self.comparison.busy_changed, self.builder.busy_changed, self.queue.busy_changed):
            signal.connect(lambda *_: self.busy_changed.emit(self.busy))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 10, 0, 0)
        self.tabs = GlassTabWidget()
        self.research_button = QPushButton("Research tools")
        menu = GlassMenu(self.research_button)
        menu.addAction("Research Goal Planner", self.planner_requested.emit)
        menu.addAction("Experiment Report Generator", self.report_requested.emit)
        self.research_button.setMenu(menu)
        self.tabs.setCornerWidget(self.research_button, Qt.TopRightCorner)
        self.comparison_container = QScrollArea()
        self.comparison_container.setWidgetResizable(True)
        self.comparison_container.setWidget(self.comparison)
        self.queue_container = QScrollArea()
        self.queue_container.setWidgetResizable(True)
        self.queue_container.setWidget(self.queue_view)
        self.tabs.addTab(self.comparison_container, "Paired comparison")
        self.tabs.addTab(self.builder, "Dataset builder")
        self.tabs.addTab(self.queue_container, "Training queue")
        layout.addWidget(self.tabs)
        self.detail_level = "super-deep"
        self.tabs.currentChanged.connect(self._update_detail_tabs)
        self.comparison.views.currentChanged.connect(self._update_detail_tabs)
        self.queue.changed.connect(self._update_detail_tabs)

    def _update_detail_tabs(self, *_):
        show_detail_tabs(self.tabs, (0, 0, 0 if self.queue.jobs else 1), self.detail_level)
        show_detail_tabs(self.comparison.views, (0, 2, 1), self.detail_level)

    def set_interface_detail(self, level):
        self.detail_level = level
        depth = detail_index(level)
        self.research_button.setVisible(depth >= 1)
        self.tabs.setTabText(0, "Compare answers" if depth < 2 else "Paired comparison")
        self.queue_view.detail.setVisible(depth >= 2)
        self._update_detail_tabs()
        self.comparison.set_interface_detail(level)
        self.builder.options_toggle.setVisible(depth < 2)
        self.builder.options_panel.setVisible(depth >= 2 or self.builder.options_toggle.isChecked())
        self.builder.sampling_note.setVisible(depth >= 2)
        self.builder.report.setVisible(depth >= 1)
        for widget in (self.queue_view.sweep_field, self.queue_view.sweep_values, self.queue_view.sweep_button):
            widget.setVisible(depth >= 3)

    @property
    def gpu_busy(self):
        return self.comparison.active or self.queue.busy

    @property
    def busy(self):
        return self.gpu_busy or self.builder.job.busy

    def set_model(self, tag):
        self.comparison.set_model(tag)

    def focus_queue(self):
        self.tabs.setCurrentWidget(self.queue_container)
        self.focus_requested.emit()

    def use_dataset(self, report):
        if self.queue.busy or self.training.busy:
            self.builder.error("Finish or pause the current training workflow first")
            return
        try:
            plan = self.training.collect_plan(require_dataset=False)
            plan.update(dataset=report["paths"]["combined"], seed=int(report["options"].get("seed", 42)),
                        eval_fraction=float(report["options"].get("eval_fraction", .1)),
                        deduplicate=bool(report["options"].get("deduplicate", True)), resume_checkpoint="")
            self.training.load_recipe(plan)
            self.builder.status.setText("Built dataset loaded into Fine-tune; validation is running there.")
        except ValueError as error:
            self.builder.error(str(error))

    def close_jobs(self):
        self.queue.close()
        self.comparison.close_jobs()
        self.builder.job.close()
