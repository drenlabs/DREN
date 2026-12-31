# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Inspect a single paired result and test alternative expectations offline."""
import json
import math
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from chat_view import fill, table
from glass_theme import GlassBackdrop
from motion_widgets import GlassTabWidget
from popup_widgets import GlassChoiceBox, GlassDialog
from widgets import label
from workspace_data import literal_checks, write_utf8_atomic


def recorded_metric(result, key):
    """A missing/invalid measurement never becomes zero in an aggregate."""
    metrics = (result or {}).get("metrics") or {}
    value = metrics.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return value
    if key == "tokens_per_second" and value is None:
        tokens, seconds = recorded_metric(result, "output_tokens"), recorded_metric(result, "generation_seconds")
        if tokens is not None and seconds is not None and seconds > 0:
            return tokens / seconds
    return None


def recorded_checks(record, side):
    result = record.get(side) or {}
    if result.get("status") != "complete":
        return None
    checks = result.get("literal_checks")
    # Derive checks for older saved results, without modifying the original record.
    if checks is None and record.get("expected") is not None and isinstance(result.get("text"), str):
        checks = literal_checks(result["text"], record["expected"])
    return checks if isinstance(checks, dict) else None


SIDES = ("base", "adapter")
CHECKS = (("exact_trimmed", "Exact after trimming"), ("contains", "Contains expected text"))
METRICS = (
    ("input_tokens", "Input tokens", ""),
    ("output_tokens", "Output tokens", ""),
    ("time_to_first_token", "First token", " s"),
    ("generation_seconds", "Generation time", " s"),
    ("total_seconds", "Total time", " s"),
    ("tokens_per_second", "Throughput", " tok/s"),
)


def _status(record, side):
    return (record.get(side) or {}).get("status", "pending")


def check_rows(checks):
    rows = []
    for key, title in CHECKS:
        base, adapter = ((check or {}).get(key) for check in checks)
        values = ["Pass" if val is True else "Fail" if val is False else None for val in (base, adapter)]
        change = None
        if isinstance(base, bool) and isinstance(adapter, bool):
            change = "Same" if base == adapter else "Gained match" if adapter else "Lost match"
        rows.append((title, *values, change))
    return rows


def measurement_rows(record):
    rows = []
    complete = all(_status(record, side) == "complete" for side in SIDES)
    for key, title, unit in METRICS:
        base, adapter = (recorded_metric(record.get(side), key) for side in SIDES)
        values = [None if value is None else f"{value:,.3f}".rstrip("0").rstrip(".") + unit
                  for value in (base, adapter)]
        delta = None
        if complete and base is not None and adapter is not None:
            delta = f"{adapter - base:+,.3f}".rstrip("0").rstrip(".") + unit
        rows.append((title, *values, delta))
    return rows


def open_case_debugger(record, parent):
    if not isinstance(record.get("prompt"), str) or not isinstance(record.get("id"), str):
        raise ValueError("This case needs a recorded ID and prompt to open in the debugger.")
    if record.get("expected") is not None and not isinstance(record["expected"], str):
        raise ValueError("The expected text in this case is invalid.")
    for side in SIDES:
        result = record.get(side) or {}
        if any(key in result and not isinstance(result[key], str) for key in ("status", "text", "error")):
            raise ValueError(f"The {side} pass contains invalid status or text.")
    dialog = ComparisonDebugDialog(record, parent)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.open()
    return dialog


class ComparisonDebugDialog(GlassDialog):
    def __init__(self, record, parent=None):
        super().__init__(parent)
        self.record = record
        self.setWindowTitle(f"Debug case {record['id']}")
        self.resize(720, 610)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        surface = GlassBackdrop()
        outer.addWidget(surface)
        layout = QVBoxLayout(surface)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(label(str(record["id"]), "SectionTitle"))
        self.tabs = GlassTabWidget()
        layout.addWidget(self.tabs, 1)

        evidence = QWidget()
        evidence_layout = QVBoxLayout(evidence)
        self.observations = table(["Observation", "Base", "Adapter", "Adapter change"])
        self.observations.setStyleSheet("QTableWidget::item { padding: 2px 8px; }")
        self.observations.horizontalHeaderItem(3).setToolTip("Numeric changes are adapter minus base.")
        check_results = [recorded_checks(record, side) for side in SIDES]
        rows = [("Pass status", *(_status(record, side).capitalize() for side in SIDES), None)]
        fill(self.observations, rows + check_rows(check_results) + measurement_rows(record))
        row_height = self.observations.fontMetrics().height() + 9
        self.observations.verticalHeader().setMinimumSectionSize(row_height)
        for row in range(self.observations.rowCount()):
            self.observations.setRowHeight(row, row_height)
        first_metric_row = len(rows) + len(CHECKS)
        for offset, (key, _, _) in enumerate(METRICS):
            for column, side in enumerate(SIDES, 1):
                result = record.get(side) or {}
                if recorded_metric(result, key) is None:
                    raw = (result.get("metrics") or {}).get(key)
                    hint = (f"Invalid recorded value: {raw!r}. Expected a finite, nonnegative number."
                            if raw is not None else "This pass did not supply a measurement.")
                    self.observations.item(first_metric_row + offset, column).setToolTip(hint)
        evidence_layout.addWidget(self.observations, 5)
        evidence_layout.addWidget(label("Timing on the first pass can include warm-up.", "SmallMuted"))
        evidence_header = QHBoxLayout()
        evidence_header.addWidget(label("Inspect", "SectionTitle"))
        evidence_header.addStretch()
        self.source = GlassChoiceBox()
        self.source.setAccessibleName("Recorded evidence to inspect")
        self.source.addItem("Expected text", "expected")
        for side in SIDES:
            self.source.addItem(f"{side.capitalize()} output", side)
            if isinstance((record.get(side) or {}).get("profile"), dict):
                self.source.addItem(f"{side.capitalize()} settings", side + "_settings")
            if (record.get(side) or {}).get("error"):
                self.source.addItem(f"{side.capitalize()} error", side + "_error")
        for side in SIDES:
            if (record.get(side) or {}).get("error"):
                self.source.setCurrentIndex(self.source.findData(side + "_error"))
                break
        evidence_header.addWidget(self.source)
        evidence_layout.addLayout(evidence_header)
        self.recorded_text = QPlainTextEdit()
        self.recorded_text.setReadOnly(True)
        self.recorded_text.setAccessibleName("Recorded text")
        evidence_layout.addWidget(self.recorded_text, 1)
        self.source.currentIndexChanged.connect(self.show_recorded_text)
        self.show_recorded_text()
        self.tabs.addTab(evidence, "Evidence")

        variation = QWidget()
        variation_layout = QVBoxLayout(variation)
        variation_layout.addWidget(label("Prompt for the new case", "SmallMuted"))
        self.prompt = QPlainTextEdit(record["prompt"])
        self.original_prompt_display = self.prompt.toPlainText()
        self.prompt.setAccessibleName("Prompt for the new case")
        variation_layout.addWidget(self.prompt, 1)
        self.use_expected = QCheckBox("Check against expected text")
        self.use_expected.setChecked(record.get("expected") is not None)
        variation_layout.addWidget(self.use_expected)
        self.expected = QPlainTextEdit(record.get("expected") or "")
        self.original_expected_display = self.expected.toPlainText()
        self.expected.setAccessibleName("Expected text for the new case")
        variation_layout.addWidget(self.expected, 1)
        self.preview = table(["On recorded output", "Base", "Adapter", "Change"])
        self.preview.setAccessibleName("Literal checks on recorded outputs")
        self.preview.setFixedHeight(self.preview.horizontalHeader().sizeHint().height() + 86)
        variation_layout.addWidget(self.preview)
        self.note = label("", "SmallMuted", True)
        variation_layout.addWidget(self.note)
        self.save_button = QPushButton("Save case as prompt suite…")
        self.save_button.clicked.connect(self.save_suite)
        variation_layout.addWidget(self.save_button)
        self.tabs.addTab(variation, "Test a variation")
        for signal in (self.prompt.textChanged, self.expected.textChanged, self.use_expected.toggled):
            signal.connect(self.refresh_variation)
        self.refresh_variation()

        close_row = QHBoxLayout()
        close_row.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        close_row.addWidget(close)
        layout.addLayout(close_row)

    def show_recorded_text(self):
        key = self.source.currentData()
        if key == "expected":
            value = self.record.get("expected")
            empty = "No expected text was supplied." if value is None else "The expected text is empty."
        elif key.endswith("_settings"):
            side = key.split("_")[0]
            value = json.dumps(self.record[side]["profile"], ensure_ascii=False, indent=2)
            empty = ""
        else:
            side = key.split("_")[0]
            result = self.record.get(side) or {}
            value = result.get("error" if key.endswith("_error") else "text")
            empty = f"No text recorded for the {side} pass."
        self.recorded_text.setPlaceholderText(empty)
        self.recorded_text.setPlainText(value or "")

    def variation(self):
        # Keep exact source text if Qt normalized whitespace for display.
        prompt = self.prompt.toPlainText()
        if prompt == self.original_prompt_display:
            prompt = self.record["prompt"]
        expected = None
        if self.use_expected.isChecked():
            expected = self.expected.toPlainText()
            if expected == self.original_expected_display and self.record.get("expected") is not None:
                expected = self.record["expected"]
        return {"id": self.record["id"], "prompt": prompt, "expected": expected}

    def refresh_variation(self):
        draft = self.variation()
        self.expected.setEnabled(self.use_expected.isChecked())
        checks = []
        for side in SIDES:
            result = self.record.get(side) or {}
            text = result.get("text")
            checks.append(literal_checks(text, draft["expected"])
                          if result.get("status") == "complete" and isinstance(text, str) else None)
        fill(self.preview, check_rows(checks))
        valid = True
        if not draft["prompt"].strip() or len(draft["prompt"]) > 64000:
            note = "Enter a prompt of up to 64,000 characters."
            valid = False
        elif len(draft["expected"] or "") > 64000:
            note = "Limit the expected text to 64,000 characters."
            valid = False
        else:
            note = "Checks use the original outputs. Load the saved suite in Paired comparison to generate fresh outputs."
        self.note.setText(note)
        self.save_button.setEnabled(valid)

    def save_suite(self):
        if not self.save_button.isEnabled():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save case as prompt suite",
                                               str(Path.home() / "Documents" / "comparison-case.jsonl"), "JSONL (*.jsonl)")
        if not path:
            return
        # Use ASCII escaping so Unicode line separators survive the JSONL reader.
        try:
            write_utf8_atomic(path, json.dumps(self.variation(), ensure_ascii=True) + "\n")
        except OSError as error:
            self.note.setText(f"Could not save the suite. {error}")
            return
        self.note.setText(f"Saved {Path(path).name}. Choose Load prompt suite in Paired comparison to run it.")
