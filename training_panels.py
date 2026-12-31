# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Measured training curves and saved-run/checkpoint inspection widgets."""
from pathlib import Path
import json
import math

from motion_widgets import GlassTabWidget
from PySide6.QtCore import QPointF, QRectF, Qt, Signal, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFileDialog, QGridLayout, QHBoxLayout, QLineEdit, QPlainTextEdit, QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget, QTableWidget

from chat_view import table, fill
from glass_theme import theme
from job_backend import LocalJob
from training_data import compare_runs
from widgets import label


class TrainingCurve(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.series = {"Training": [], "Validation": []}
        self.setMinimumHeight(220)
        theme().changed.connect(self.update)

    def add(self, name, step, value):
        if value is not None and math.isfinite(value):
            self.series[name].append((float(step), float(value)))
            self.series[name] = self.series[name][-500:]
            self.update()

    def clear(self):
        self.series = {"Training": [], "Validation": []}
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        colors = theme().colors
        box = QRectF(self.rect()).adjusted(48, 28, -18, -30)
        values = [pair for points in self.series.values() for pair in points]
        painter.setPen(QColor(colors["muted"]))
        if not values:
            painter.drawText(box, Qt.AlignCenter, "Observed training and validation losses appear here")
            return
        max_step = max(1, max(x for x, y in values))
        max_loss = max(1, max(y for x, y in values)*1.1)
        for row in range(4):
            y = box.top()+box.height()*row/3
            painter.setPen(QColor(colors["line"]))
            painter.drawLine(QPointF(box.left(), y), QPointF(box.right(), y))
            painter.setPen(QColor(colors["muted"]))
            painter.drawText(QRectF(0, y-10, 42, 20), Qt.AlignRight | Qt.AlignVCenter, f"{max_loss*(1-row/3):.2f}")
        for index, (name, points) in enumerate(self.series.items()):
            color = QColor(colors["accent"] if index == 0 else colors["secondary"])
            painter.setPen(QPen(color, 2))
            path = QPainterPath()
            for n, (step, loss) in enumerate(points):
                point = QPointF(box.left()+step/max_step*box.width(), box.bottom()-loss/max_loss*box.height())
                path.moveTo(point) if n == 0 else path.lineTo(point)
            painter.drawPath(path)
            painter.setBrush(color)
            for step, loss in points:
                painter.drawEllipse(QPointF(box.left()+step/max_step*box.width(), box.bottom()-loss/max_loss*box.height()), 2.5, 2.5)
            painter.drawText(50+index*145, 17, name)
        painter.setPen(QColor(colors["muted"]))
        painter.drawText(48, self.height()-7, f"Global optimizer steps 0 to {max_step:g} with the last 500 points per curve")


class RunHistory(QWidget):
    busy_changed = Signal(bool)
    resume_selected = Signal(str)
    adapter_selected = Signal(str)
    recipe_selected = Signal(object)

    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.records = []
        self.checkpoints = []
        self.kind = "runs"
        self.scanner = LocalJob("inspection_worker.py", self)
        self.scanner.result.connect(self.received)
        self.scanner.failed.connect(self.error)
        self.scanner.busy_changed.connect(self.busy_changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        controls = QHBoxLayout()
        self.root = QLineEdit(root)
        browse = QPushButton("Run folder")
        browse.clicked.connect(self.browse)
        self.refresh_button = QPushButton("Refresh runs")
        self.refresh_button.clicked.connect(self.refresh)
        controls.addWidget(self.root, 1)
        controls.addWidget(browse)
        controls.addWidget(self.refresh_button)
        layout.addLayout(controls)
        self.note = label("Saved manifests, metrics and full-state checkpoints in the chosen folder.", "Muted", True)
        layout.addWidget(self.note)
        self.runs = table(["Run", "Status", "Steps", "Train loss", "Held-out loss"])
        self.runs.setSelectionBehavior(QTableWidget.SelectRows)
        self.runs.setSelectionMode(QTableWidget.ExtendedSelection)
        self.runs.itemSelectionChanged.connect(self.selected)
        self.runs.setMinimumHeight(170)
        layout.addWidget(self.runs)
        actions = self.action_layout = QGridLayout()
        self.action_buttons = []
        self._action_columns = None
        for caption, callback in (("Load recipe", self.load_recipe), ("Use adapter", self.use_adapter),
                                  ("Compare selected runs", self.compare), ("Inspect adapter weights", self.adapter_stats),
                                  ("Open run folder", self.open_folder)):
            button = QPushButton(caption)
            button.clicked.connect(callback)
            self.action_buttons.append(button)
        layout.addLayout(actions)
        self.detail_tabs = GlassTabWidget()
        self.detail_tabs.setMinimumHeight(260)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.checkpoint_table = table(["Checkpoint", "Step", "Planned endpoint"])
        self.checkpoint_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.checkpoint_table.setSelectionMode(QTableWidget.SingleSelection)
        checkpoints_page = QWidget()
        checkpoint_layout = QVBoxLayout(checkpoints_page)
        checkpoint_layout.addWidget(self.checkpoint_table)
        resume = self.resume_button = QPushButton("Resume selected full-state checkpoint")
        resume.clicked.connect(self.resume)
        checkpoint_layout.addWidget(resume)
        self.weights = table(["Adapter tensor", "Shape", "L2 norm", "RMS", "Nonzero %", "First values"])
        self.comparison = QPlainTextEdit()
        self.comparison.setReadOnly(True)
        self.detail_tabs.addTab(self.report, "Manifest / settings")
        self.detail_tabs.addTab(checkpoints_page, "Checkpoints")
        self.detail_tabs.addTab(self.weights, "Adapter weights")
        self.detail_tabs.addTab(self.comparison, "Run comparison")
        layout.addWidget(self.detail_tabs, 1)
        self.layout_actions()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "action_buttons"):
            self.layout_actions()

    def layout_actions(self):
        columns = 3 if self.width() < 1000 else 5
        if self._action_columns == columns:
            return
        self._action_columns = columns
        for button in self.action_buttons:
            self.action_layout.removeWidget(button)
        for index, button in enumerate(self.action_buttons):
            self.action_layout.addWidget(button, index // columns, index % columns)
        for column in range(5):
            self.action_layout.setColumnStretch(column, 1 if column < columns else 0)

    @property
    def busy(self):
        return self.scanner.busy

    def browse(self):
        directory = QFileDialog.getExistingDirectory(self, "Training run folder", self.root.text())
        if directory:
            self.root.setText(directory)
            self.refresh()

    def refresh(self):
        if self.scanner.busy:
            self.scanner.cancel()
            return
        self.kind = "runs"
        self.scanner.start({"task": "runs", "path": self.root.text()})

    def received(self, result):
        if result.get("status") == "cancelled":
            self.note.setText("Inspection cancelled.")
            return
        if self.kind == "runs":
            self.records = result["runs"]
            format_value = lambda x: "—" if x is None else f"{x:.5g}"
            fill(self.runs, [(Path(r["path"]).name, r.get("status"), r.get("steps"),
                              format_value(r.get("training_loss")), format_value(r.get("final_eval_loss"))) for r in self.records])
            self.note.setText(f"{len(self.records)} saved runs. Select two rows to compare their settings and evaluation provenance.")
            if self.records:
                self.runs.selectRow(0)
        else:
            fill(self.weights, [(row["name"], str(row["shape"]), f"{row['l2']:.6g}", f"{row['rms']:.6g}",
                                  f"{row['nonzero_fraction']*100:.2f}", ", ".join(f"{x:.9g}" for x in row["sample"])) for row in result["tensors"]])
            self.note.setText(f"Inspected {result['elements']:,} parameters in {result['tensor_count']} saved adapter tensors on the CPU.")
            self.detail_tabs.setCurrentWidget(self.weights)

    def current(self):
        row = self.runs.currentRow()
        return self.records[row] if 0 <= row < len(self.records) else None

    def selected(self):
        record = self.current()
        if record:
            self.report.setPlainText(json.dumps(record, indent=2, ensure_ascii=False))
            self.checkpoints = record.get("checkpoints", [])
            fill(self.checkpoint_table, [(Path(x["path"]).name, x["step"], x["planned_steps"]) for x in self.checkpoints])

    def load_recipe(self):
        record = self.current()
        if record:
            plan = record.get("plan", record.get("recipe", {}).get("plan"))
            if plan:
                self.recipe_selected.emit(plan)
            else:
                self.error("No saved recipe is available for this run")

    def use_adapter(self):
        record = self.current()
        if record and record.get("adapter_path"):
            self.adapter_selected.emit(record["adapter_path"])
        else:
            self.error("Select a completed run with a saved adapter")

    def resume(self):
        row = self.checkpoint_table.currentRow()
        if 0 <= row < len(self.checkpoints):
            self.resume_selected.emit(self.checkpoints[row]["path"])
        else:
            self.error("Select a full-state checkpoint")

    def compare(self):
        rows = sorted({index.row() for index in self.runs.selectedIndexes()})
        try:
            comparison = compare_runs([self.records[index] for index in rows])
            self.comparison.setPlainText(json.dumps(comparison, indent=2, ensure_ascii=False))
            self.detail_tabs.setCurrentWidget(self.comparison)
        except ValueError as error:
            self.error(str(error))

    def adapter_stats(self):
        record = self.current()
        if record and record.get("adapter_path") and not self.scanner.busy:
            self.kind = "adapter"
            self.scanner.start({"task": "adapter_stats", "path": record["adapter_path"]})
        else:
            self.error("Select a completed adapter, and wait for any active inspection")

    def open_folder(self):
        record = self.current()
        if record:
            QDesktopServices.openUrl(QUrl.fromLocalFile(record["path"]))

    def error(self, message):
        self.note.setText(message)

    def close_jobs(self):
        self.scanner.close()
