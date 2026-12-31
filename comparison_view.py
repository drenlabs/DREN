# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Paired local responses with identical prompts and zero/trained adapter contribution."""
import copy
import csv
import difflib
import io
import json
from pathlib import Path

from interface_detail import detail_index
from motion_widgets import GlassTabWidget
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLineEdit, QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget
from PySide6.QtCore import Qt

from comparison_debug import open_case_debugger, recorded_checks, recorded_metric
from chat_backend import LocalChatClient
from chat_view import table, fill
from model_settings import conversation_messages, normalize_profile
from workspace_data import load_cases, literal_checks
from widgets import glass_panel, label, number_box


SIDES = ("base", "adapter")
TOTAL_METRICS = ("input_tokens", "output_tokens", "generation_seconds", "total_seconds")
PAIRED_METRICS = (*TOTAL_METRICS, "time_to_first_token", "tokens_per_second")


def comparison_summary(records):
    """Describe observed paired runs; literal checks do not grade answer quality."""
    completed_pairs = [row for row in records if all((row.get(side) or {}).get("status") == "complete" for side in SIDES)]
    summary = {"cases": len(records), "completed_pairs": len(completed_pairs), "passes": {}, "literal_checks": {},
               "metrics": {}, "paired_deltas": {}}
    for side in SIDES:
        counts = dict.fromkeys(("complete", "failed", "cancelled", "running", "pending", "other"), 0)
        for row in records:
            status = (row.get(side) or {}).get("status", "pending")
            counts[status if status in counts else "other"] += 1
        summary["passes"][side] = counts
        complete = [row[side] for row in records if (row.get(side) or {}).get("status") == "complete"]
        totals = {}
        for key in TOTAL_METRICS:
            values = [value for result in complete if (value := recorded_metric(result, key)) is not None]
            totals[key] = {"total": sum(values) if values else None, "measured_passes": len(values)}
        timed = [(tokens, seconds) for result in complete
                 if (tokens := recorded_metric(result, "output_tokens")) is not None
                 and (seconds := recorded_metric(result, "generation_seconds")) is not None and seconds > 0]
        totals["tokens_per_second"] = {"value": sum(tokens for tokens, _ in timed) / sum(seconds for _, seconds in timed) if timed else None,
                                      "measured_passes": len(timed)}
        summary["metrics"][side] = totals
    for key in ("exact_trimmed", "contains"):
        checks = {}
        for side in SIDES:
            values = [value for row in records if (check := recorded_checks(row, side)) is not None
                      and isinstance((value := check.get(key)), bool)]
            checks[side] = {"passed": sum(values), "checked": len(values)}
        paired = [(base[key], adapter[key]) for row in completed_pairs
                  if (base := recorded_checks(row, "base")) is not None and (adapter := recorded_checks(row, "adapter")) is not None
                  and isinstance(base.get(key), bool) and isinstance(adapter.get(key), bool)]
        checks["paired"] = {"checked_pairs": len(paired), "base_passed": sum(base for base, _ in paired),
                            "adapter_passed": sum(adapter for _, adapter in paired),
                            "adapter_only": sum(not base and adapter for base, adapter in paired),
                            "base_only": sum(base and not adapter for base, adapter in paired),
                            "both_passed": sum(base and adapter for base, adapter in paired),
                            "neither_passed": sum(not base and not adapter for base, adapter in paired),
                            "delta_percentage_points": 100 * sum(int(adapter)-int(base) for base, adapter in paired) / len(paired) if paired else None}
        summary["literal_checks"][key] = checks
    for key in PAIRED_METRICS:
        deltas = [adapter-base for row in completed_pairs if (base := recorded_metric(row["base"], key)) is not None
                  and (adapter := recorded_metric(row["adapter"], key)) is not None]
        summary["paired_deltas"][key] = {"mean_adapter_minus_base": sum(deltas)/len(deltas) if deltas else None,
                                         "measured_pairs": len(deltas)}
    return summary


def comparison_csv(records):
    """One case per row, with blanks for absent checks/metrics and complete raw metrics."""
    columns = ["case_id", "prompt", "expected"]
    for side in SIDES:
        columns.extend([f"{side}_{field}" for field in ("status", "text", "error", "exact_trimmed", "contains", *PAIRED_METRICS, "metrics_json")])
    columns.extend(f"delta_{key}_adapter_minus_base" for key in PAIRED_METRICS)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for record in records:
        row = {"case_id": record.get("id", ""), "prompt": record.get("prompt", ""), "expected": record.get("expected")}
        for side in SIDES:
            result = record.get(side) or {}
            checks = recorded_checks(record, side) or {}
            row.update({f"{side}_status": result.get("status", "pending"), f"{side}_text": result.get("text", ""),
                        f"{side}_error": result.get("error", ""), f"{side}_exact_trimmed": checks.get("exact_trimmed"),
                        f"{side}_contains": checks.get("contains"),
                        f"{side}_metrics_json": json.dumps(result.get("metrics", {}), ensure_ascii=False, allow_nan=False)})
            row.update({f"{side}_{key}": recorded_metric(result, key) for key in PAIRED_METRICS})
        paired = all((record.get(side) or {}).get("status") == "complete" for side in SIDES)
        for key in PAIRED_METRICS:
            base, adapter = recorded_metric(record.get("base"), key), recorded_metric(record.get("adapter"), key)
            row[f"delta_{key}_adapter_minus_base"] = adapter-base if paired and base is not None and adapter is not None else None
        # Prompt/response text can be opened in a spreadsheet without executing formulas.
        for key, value in row.items():
            if isinstance(value, str) and (value.lstrip(" \t\r\n").startswith(("=", "+", "-", "@"))
                                           or value.startswith(("\t", "\r", "\n"))):
                row[key] = "'" + value
        writer.writerow(row)
    return output.getvalue()


class ComparisonPage(QWidget):
    busy_changed = Signal(bool)
    completed = Signal(object)

    def __init__(self, chat, can_start, parent=None, client=None):
        super().__init__(parent)
        self.detail_level = "super-deep"
        self.chat, self.can_start = chat, can_start
        self.client = client or LocalChatClient(self)
        self.client.event.connect(self.on_event)
        self.client.failed.connect(self.error)
        self.tag = {}
        self.active = False
        self.cases = None
        self.records = []
        self.tasks = []
        self.task_index = 0
        self.partial = ""
        self.profile = {}
        self.comparison_model_path = ""
        self.render_pending = False
        self.single_draft = ""
        self.visible_indices = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        box, controls = glass_panel("Base / adapter comparison", "Each prompt runs independently with the same profile and seed. Scale 0 gives the base contribution; the other pass uses your chosen adapter strength.")
        self.setup_box = box
        self.setup_title, self.setup_description = (controls.itemAt(i).widget() for i in (0, 1))
        self.full_description = self.setup_description.text()
        row = QHBoxLayout()
        self.adapter = QLineEdit()
        self.adapter.setReadOnly(True)
        self.adapter.setPlaceholderText("Choose a trained LoRA adapter")
        choose = QPushButton("Choose adapter")
        choose.clicked.connect(self.choose_adapter)
        active = QPushButton("Use active adapter")
        active.clicked.connect(lambda: self.adapter.setText(self.chat.profile["adapter_path"]) if not self.active else None)
        row.addWidget(self.adapter, 1)
        row.addWidget(choose)
        row.addWidget(active)
        controls.addLayout(row)
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("One comparison prompt, or load a JSONL suite with prompt / optional expected fields")
        self.prompt.setMaximumHeight(95)
        controls.addWidget(self.prompt)
        self.options_toggle = QPushButton("Comparison settings")
        self.options_toggle.setCheckable(True)
        self.options_toggle.setVisible(False)
        controls.addWidget(self.options_toggle, 0, Qt.AlignLeft)
        self.options_panel = QWidget()
        row = QHBoxLayout(self.options_panel)
        row.setContentsMargins(0, 0, 0, 0)
        self.options_toggle.toggled.connect(self.options_panel.setVisible)
        self.expected = QLineEdit()
        self.expected.setPlaceholderText("Optional expected text (literal checks, not an AI correctness grade)")
        self.strength = number_box(0, 2, 1, .1, 2)
        self.greedy = QCheckBox("Greedy comparison")
        self.greedy.setChecked(True)
        self.order = QComboBox()
        self.order.addItem("Base → adapter", ["base", "adapter"])
        self.order.addItem("Adapter → base", ["adapter", "base"])
        row.addWidget(self.expected, 1)
        row.addWidget(label("Strength", "SmallMuted"))
        row.addWidget(self.strength)
        row.addWidget(self.greedy)
        row.addWidget(self.order)
        controls.addWidget(self.options_panel)
        row = QHBoxLayout()
        suite = self.suite_button = QPushButton("Load prompt suite")
        suite.clicked.connect(self.load_suite)
        single = self.single_button = QPushButton("Single prompt")
        single.clicked.connect(self.clear_suite)
        self.start_button = QPushButton("Run paired comparison")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Stop comparison")
        self.stop_button.clicked.connect(self.stop)
        self.export_button = QPushButton("Export JSON / CSV")
        self.export_button.clicked.connect(self.export)
        for button in (suite, single):
            row.addWidget(button)
        controls.addLayout(row)
        layout.addWidget(box)
        actions = QHBoxLayout()
        self.setup_toggle = QPushButton("Hide setup")
        self.setup_toggle.clicked.connect(lambda: self.set_setup_visible(not self.setup_box.isVisible()))
        for button in (self.start_button, self.stop_button, self.export_button, self.setup_toggle):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.status = label("No comparison run. The first pass can include kernel warm-up.", "Muted", True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.summary_line = label("No recorded cases. Literal checks compare text; they do not grade correctness.", "SmallMuted", True)
        layout.addWidget(self.summary_line)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search case, prompt, expected text, responses or errors…")
        self.search.setClearButtonEnabled(True)
        self.case_filter = QComboBox()
        for title, value in (("All cases", "all"), ("Complete pairs", "complete"), ("Failed / cancelled", "interrupted"),
                             ("Pending / running", "pending"), ("Literal check differs", "changed"), ("Literal check fails", "failed_check")):
            self.case_filter.addItem(title, value)
        self.case_count = label("0 / 0 cases", "SmallMuted")
        filters.addWidget(self.search, 1)
        filters.addWidget(self.case_filter)
        filters.addWidget(self.case_count)
        layout.addLayout(filters)
        self.results = table(["Case", "Base", "Adapter", "Exact\nBase / Adapter", "Contains\nBase / Adapter"])
        self.results.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results.setSelectionMode(QAbstractItemView.SingleSelection)
        self.results.setMaximumHeight(110)
        self.results.itemSelectionChanged.connect(self.render_result)
        layout.addWidget(self.results)
        self.prompt_summary = label("", "SmallMuted", True)
        case_actions = QHBoxLayout()
        case_actions.addWidget(self.prompt_summary, 1)
        self.debug_button = QPushButton("Debug case…")
        self.debug_button.clicked.connect(self.debug_case)
        case_actions.addWidget(self.debug_button)
        layout.addLayout(case_actions)
        self.views = GlassTabWidget()
        responses = QSplitter(Qt.Horizontal)
        left, left_layout = glass_panel("Base model at adapter scale 0")
        right, right_layout = glass_panel("Adapter contribution")
        self.response_titles = (left_layout.itemAt(0).widget(), right_layout.itemAt(0).widget())
        self.base_text = QPlainTextEdit()
        self.tuned_text = QPlainTextEdit()
        for editor in (self.base_text, self.tuned_text):
            editor.setReadOnly(True)
        left_layout.addWidget(self.base_text)
        right_layout.addWidget(self.tuned_text)
        responses.addWidget(left)
        responses.addWidget(right)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.summary_text = QPlainTextEdit()
        self.summary_text.setReadOnly(True)
        self.views.addTab(responses, "Responses")
        self.views.addTab(self.detail, "Difference && metrics")
        self.views.addTab(self.summary_text, "Suite summary")
        self.views.setMinimumHeight(280)
        self.views.currentChanged.connect(self.render_result)
        layout.addWidget(self.views, 1)
        self.adapter.textChanged.connect(self.update_controls)
        self.prompt.textChanged.connect(self.update_controls)
        self.search.textChanged.connect(self.refresh_table)
        self.case_filter.currentIndexChanged.connect(self.refresh_table)
        self.update_controls()
        self.refresh_table()

    def set_interface_detail(self, level):
        self.detail_level = level
        depth = detail_index(level)
        simple = depth < 2
        self.setup_title.setText("Compare two answers" if simple else "Base / adapter comparison")
        self.setup_description.setText("Ask the same question with and without a trained adapter to see what changed."
                                       if simple else self.full_description)
        self.prompt.setPlaceholderText("What would you like to ask the model?" if simple else
                                      "One comparison prompt, or load a JSONL suite with prompt / optional expected fields")
        self.options_toggle.setVisible(simple)
        self.options_panel.setVisible(not simple or self.options_toggle.isChecked())
        self.response_titles[0].setText("Original answer" if simple else "Base model at adapter scale 0")
        self.response_titles[1].setText("Answer with the adapter" if simple else "Adapter contribution")
        self.debug_button.setVisible(depth >= 2)
        self.export_button.setVisible(depth >= 1)
        self.results.setColumnHidden(3, simple)
        self.results.setColumnHidden(4, simple)
        self.start_button.setText("Compare answers" if simple else "Run paired comparison")
        self.update_detail_results()

    def update_detail_results(self):
        depth = detail_index(self.detail_level)
        suite_controls = depth >= 1 or self.cases is not None
        self.suite_button.setVisible(suite_controls)
        self.single_button.setVisible(suite_controls)
        for widget in (self.search, self.case_filter, self.case_count):
            widget.setVisible(depth >= 2 or len(self.records) > 1 or bool(self.search.text()) or self.case_filter.currentIndex() > 0)
        self.summary_line.setVisible(depth >= 1 or len(self.records) > 1)
        self.results.setVisible(depth >= 1 or len(self.records) > 1)
        if not self.records and not self.active and self.status.text() in ("No comparison run. The first pass can include kernel warm-up.", ""):
            self.status.setText("" if depth == 0 else "No comparison run. The first pass can include kernel warm-up.")

    def set_model(self, tag):
        self.tag = tag
        self.update_controls()

    def choose_adapter(self):
        if not self.active:
            path = QFileDialog.getExistingDirectory(self, "Comparison adapter", str(Path.home()/"Models"))
            if path:
                self.adapter.setText(path)

    def load_suite(self):
        if self.active:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Prompt comparison suite", str(Path.home()), "JSONL (*.jsonl)")
        if path:
            try:
                self.cases = load_cases(path)
                self.single_draft = self.prompt.toPlainText()
                self.prompt.setReadOnly(True)
                self.prompt.setPlainText(self.cases[0]["prompt"])
                self.status.setText(f"Loaded {len(self.cases)} independent prompts from {Path(path).name}")
            except (ValueError, OSError) as error:
                self.status.setText(str(error))
        self.update_controls()

    def clear_suite(self):
        if not self.active:
            self.cases = None
            self.prompt.setReadOnly(False)
            self.prompt.setPlainText(self.single_draft)
            self.status.setText("Single-prompt comparison")

    def start(self):
        if self.active:
            return
        try:
            if self.tag.get("backend") != "local" or not self.can_start():
                raise ValueError("Finish the current GPU operation or stop the training queue first")
            directory = Path(self.adapter.text()).expanduser()
            if not (directory/"adapter_model.safetensors").is_file() or not (directory/"adapter_config.json").is_file():
                raise ValueError("Choose a valid LoRA adapter folder")
            cases = self.cases or [{"id": "single", "prompt": self.prompt.toPlainText().strip(), "expected": self.expected.text() or None}]
            if not cases[0]["prompt"]:
                raise ValueError("Enter a comparison prompt")
            self.profile = self.chat.effective_profile()
            self.profile["adapter_path"] = str(directory.resolve())
            self.profile["adapter_scale"] = self.strength.value()
            if self.greedy.isChecked():
                self.profile["temperature"] = 0
            if self.profile["seed"] is None:
                self.profile["seed"] = 42
            self.profile = normalize_profile(self.profile)
            self.comparison_model_path = self.tag["path"]
            self.chat.client.unload()
            self.records = [{**case, "base": None, "adapter": None} for case in cases]
            self.tasks = [(index, side) for index in range(len(cases)) for side in self.order.currentData()]
            self.task_index, self.partial = 0, ""
            self.active = True
            self.set_setup_visible(False)
            self.progress.setRange(0, len(self.tasks))
            self.progress.setValue(0)
            self.refresh_table()
            self.results.selectRow(0)
            self.update_controls()
            self.busy_changed.emit(True)
            QTimer.singleShot(0, self.next_pass)
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

    def next_pass(self):
        if not self.active:
            return
        if self.task_index == len(self.tasks):
            self.finish("Comparison complete.")
            self.completed.emit(self.document())
            return
        index, side = self.tasks[self.task_index]
        self.partial = ""
        settings = {**self.profile, "adapter_scale": 0 if side == "base" else self.strength.value()}
        self.current_settings = settings
        case = self.records[index]
        self.status.setText(f"Running the {side} pass for {case['id']}\nPass {self.task_index+1} of {len(self.tasks)}")
        self.records[index][side] = {"status": "running", "text": "", "profile": settings}
        self.refresh_table()
        from harness_trace import standalone
        messages,self._capture = standalone(self.client,side,Path(self.comparison_model_path).name,
                                  conversation_messages([], case["prompt"], settings),settings,benchmark=True)
        started = self.client.generate(self.comparison_model_path, messages,
            depth=1, context=settings["context"], max_new_tokens=settings["max_new_tokens"], temperature=settings["temperature"], profile=settings)
        if not started and self.active:
            self.error("Comparison request could not start")

    def on_event(self, event):
        if not self.active or self.task_index >= len(self.tasks):
            return
        index, side = self.tasks[self.task_index]
        if getattr(self, "_capture", None):
            self._capture.event(event)
            if event["type"]=="done":
                self._capture.render(event["text"])
        if event["type"] == "delta":
            self.partial += event["text"]
            self.records[index][side]["text"] = self.partial
            if not self.render_pending:
                self.render_pending = True
                QTimer.singleShot(80, self.render_result)
        elif event["type"] == "done":
            cancelled = event.get("cancelled", False)
            self.records[index][side] = {"status": "cancelled" if cancelled else "complete", "text": event["text"],
                "metrics": event.get("metrics", {}), "profile": self.current_settings,
                "literal_checks": None if cancelled else literal_checks(event["text"], self.records[index]["expected"])}
            self.task_index += 1
            self.progress.setValue(self.task_index)
            self.refresh_table()
            if cancelled:
                self.finish("Comparison cancelled.")
            else:
                QTimer.singleShot(0, self.next_pass)

    def error(self, message):
        if getattr(self,"_capture",None):
            self._capture.failure(message)
        if self.active and self.task_index < len(self.tasks):
            index, side = self.tasks[self.task_index]
            self.records[index][side] = {**(self.records[index][side] or {}),
                                         "status": "failed", "text": self.partial, "error": message}
        self.finish(message)
        self.refresh_table()

    def stop(self):
        if self.client.busy:
            self.client.cancel()
        else:
            self.finish("Comparison stopped.")

    def finish(self, message):
        self.active = False
        self.client.unload()
        self.status.setText(message)
        self.update_controls()
        self.refresh_table()
        self.busy_changed.emit(False)

    def case_matches(self, record):
        query = self.search.text().strip().casefold()
        if query:
            fields = [record.get("id", ""), record.get("prompt", ""), record.get("expected", "")]
            for side in SIDES:
                result = record.get(side) or {}
                fields.extend((result.get("text", ""), result.get("error", "")))
            if query not in "\n".join(str(value or "") for value in fields).casefold():
                return False
        mode = self.case_filter.currentData()
        statuses = [(record.get(side) or {}).get("status", "pending") for side in SIDES]
        if mode == "complete":
            return all(status == "complete" for status in statuses)
        if mode == "interrupted":
            return any(status in ("failed", "cancelled") for status in statuses)
        if mode == "pending":
            return any(status in ("pending", "running") for status in statuses)
        checks = [recorded_checks(record, side) or {} for side in SIDES]
        if mode == "changed":
            return any(isinstance(checks[0].get(key), bool) and isinstance(checks[1].get(key), bool)
                       and checks[0][key] != checks[1][key] for key in ("exact_trimmed", "contains"))
        if mode == "failed_check":
            return any(check.get(key) is False for check in checks for key in ("exact_trimmed", "contains"))
        return True

    def selected_record_index(self):
        row = self.results.currentRow()
        return self.visible_indices[row] if 0 <= row < len(self.visible_indices) else None

    def refresh_table(self, *_):
        selected = self.selected_record_index()
        self.results.blockSignals(True)
        rows = []
        self.visible_indices = [index for index, row in enumerate(self.records) if self.case_matches(row)]
        for index in self.visible_indices:
            row = self.records[index]
            checks = [recorded_checks(row, side) or {} for side in SIDES]
            display = lambda key: " / ".join("Pass" if check.get(key) is True else "Fail" if check.get(key) is False else "—" for check in checks)
            rows.append((row["id"], (row.get("base") or {}).get("status", "pending"),
                         (row.get("adapter") or {}).get("status", "pending"), display("exact_trimmed"), display("contains")))
        fill(self.results, rows)
        if self.visible_indices:
            self.results.selectRow(self.visible_indices.index(selected) if selected in self.visible_indices else 0)
        self.results.blockSignals(False)
        self.case_count.setText(f"{len(self.visible_indices)} / {len(self.records)} cases")
        self.export_button.setEnabled(bool(self.records))
        self.render_summary()
        self.render_result()

    def render_summary(self):
        summary = comparison_summary(self.records)
        counts = {status: sum(summary["passes"][side][status] for side in SIDES)
                  for status in ("complete", "failed", "cancelled", "pending", "running")}
        self.summary_line.setText(f"{summary['completed_pairs']} / {summary['cases']} complete pairs\n"
                                  f"{counts['complete']} passes complete, {counts['failed']} failed, {counts['cancelled']} cancelled, "
                                  f"{counts['pending']} pending and {counts['running']} running")
        lines = [f"{summary['completed_pairs']} complete pairs across {summary['cases']} cases", "",
                 "All recorded cases are included; table filters only change the visible cases.",
                 "A literal pass compares text, not factual or semantic correctness.",
                 "The first pass may include warm-up. Timing differences are observations, not a controlled benchmark.", "", "PASS STATUS"]
        lines.append(f"{'Status':<12}{'Base':>10}{'Adapter':>10}")
        for status, base in summary["passes"]["base"].items():
            adapter = summary["passes"]["adapter"][status]
            if status != "other" or base or adapter:
                lines.append(f"{status.capitalize():<12}{base:>10}{adapter:>10}")
        percent = lambda passed, checked: f"{passed}/{checked} ({100*passed/checked:.1f}%)" if checked else "0/0 (not checked)"
        for key, title in (("exact_trimmed", "EXACT TRIMMED TEXT"), ("contains", "CONTAINS EXPECTED TEXT")):
            data = summary["literal_checks"][key]
            paired = data["paired"]
            lines.extend(["", title])
            lines.append("Completed passes")
            lines.extend(f"  {side.title()} {percent(data[side]['passed'], data[side]['checked'])}" for side in SIDES)
            count = paired["checked_pairs"]
            lines.extend([f"Same {count} checked pairs", f"  Base {percent(paired['base_passed'], count)}",
                          f"  Adapter {percent(paired['adapter_passed'], count)}"])
            delta = paired["delta_percentage_points"]
            lines.append(f"Adapter − base: {delta:+.1f} percentage points" if delta is not None else "Adapter − base: — (no checked pairs)")
            lines.extend([f"  Adapter only {paired['adapter_only']}", f"  Base only {paired['base_only']}",
                          f"  Both pass {paired['both_passed']}", f"  Neither passes {paired['neither_passed']}"])
        lines.extend(["", "RECORDED TOTALS FOR COMPLETE PASSES", "Each total includes only passes with a recorded measurement."])
        for side in SIDES:
            total = summary["passes"][side]["complete"]
            lines.append(side.title())
            for key in TOTAL_METRICS:
                data = summary["metrics"][side][key]
                value = data["total"]
                formatted = "—" if value is None else f"{value:,.3f} s" if key.endswith("seconds") else f"{value:,}"
                lines.append(f"  {key.replace('_', ' ').capitalize()} {formatted} across {data['measured_passes']} of {total} passes")
            data = summary["metrics"][side]["tokens_per_second"]
            value = data["value"]
            rate = "—" if value is None else f"{value:.2f} tokens/s"
            lines.append(f"  Pooled generation throughput {rate} across {data['measured_passes']} of {total} passes with output tokens and positive generation time")
        lines.extend(["", "PAIRED DELTAS", "Mean adapter minus base differences for complete pairs with both measurements."])
        for key in PAIRED_METRICS:
            data = summary["paired_deltas"][key]
            value = data["mean_adapter_minus_base"]
            formatted = "—" if value is None else f"{value:+.3f}"
            unit = " s" if "seconds" in key or key == "time_to_first_token" else " tokens/s" if key == "tokens_per_second" else " tokens"
            lines.append(f"{key.replace('_', ' ').capitalize()} {formatted}{unit if value is not None else ''} across {data['measured_pairs']} of {summary['completed_pairs']} complete pairs")
        self.summary_text.setPlainText("\n".join(lines))

    def render_result(self, *_):
        self.render_pending = False
        index = self.selected_record_index()
        self.debug_button.setEnabled(index is not None and not self.active)
        if index is None:
            self.prompt_summary.setText("No cases match these filters." if self.records else "Run a paired comparison to inspect responses and metrics.")
            self.prompt_summary.setToolTip("")
            for editor in (self.base_text, self.tuned_text, self.detail):
                editor.clear()
            return
        row = self.records[index]
        self.prompt_summary.setText("Prompt: " + row["prompt"][:300] + ("…" if len(row["prompt"]) > 300 else ""))
        self.prompt_summary.setToolTip(row["prompt"])
        base, tuned = row.get("base") or {}, row.get("adapter") or {}
        self.base_text.setPlainText(base.get("text", ""))
        self.tuned_text.setPlainText(tuned.get("text", ""))
        if self.views.currentWidget() is self.detail:
            difference = "\n".join(difflib.unified_diff(base.get("text", "").splitlines(), tuned.get("text", "").splitlines(), fromfile="base-scale-0", tofile="adapter", lineterm=""))
            self.detail.setPlainText("Prompt:\n"+row["prompt"]+"\n\nText difference:\n"+difference+"\n\nRecorded results:\n"+json.dumps(row, indent=2, ensure_ascii=False))

    def debug_case(self):
        index = self.selected_record_index()
        if index is None or self.active:
            return
        open_case_debugger(self.records[index], self)

    def document(self):
        return {"format": "dren-paired-comparison", "version": 1, "model_path": self.comparison_model_path,
                "profile": self.profile, "completed_passes": self.task_index, "planned_passes": len(self.tasks),
                "first_pass_may_include_warmup": True, "results": copy.deepcopy(self.records),
                "summary": comparison_summary(self.records)}

    def set_setup_visible(self, visible):
        self.setup_box.setVisible(visible)
        self.setup_toggle.setText("Hide setup" if visible else "Show setup")

    def export(self):
        if not self.records:
            return
        path, selected_filter = QFileDialog.getSaveFileName(self, "Export all recorded comparison cases", str(Path.home()/"Documents/dren-comparison.json"), "JSON (*.json);;CSV (*.csv)")
        if path:
            try:
                csv_export = Path(path).suffix.lower() == ".csv" or (Path(path).suffix.lower() != ".json" and selected_filter.startswith("CSV"))
                if not Path(path).suffix:
                    path += ".csv" if csv_export else ".json"
                content = comparison_csv(self.records) if csv_export else json.dumps(self.document(), indent=2, ensure_ascii=False, allow_nan=False)+"\n"
                Path(path).write_text(content, encoding="utf-8", newline="")
                self.status.setText(f"Exported all {len(self.records)} recorded cases to {Path(path).name}" + ("\nCSV uses spreadsheet-safe text. JSON preserves the original text." if csv_export else ""))
            except (OSError, ValueError) as error:
                self.status.setText(str(error))

    def update_controls(self):
        self.update_detail_results()
        self.start_button.setEnabled(not self.active and self.tag.get("backend") == "local"
                                     and bool(self.adapter.text()) and self.can_start())
        self.stop_button.setEnabled(self.active)
        for widget in (self.adapter, self.prompt, self.expected, self.strength, self.greedy, self.order):
            widget.setEnabled(not self.active)

    def close_jobs(self):
        self.active = False
        self.client.close()
