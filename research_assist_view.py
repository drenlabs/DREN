# SPDX-License-Identifier: GPL-3.0-only
"""Desktop workflows for experiment design, preflight and reporting."""
from html import escape
import json
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QPlainTextEdit, QPushButton,
    QTextBrowser, QVBoxLayout,
)

from glass_theme import GlassBackdrop
from local_assist_model import VerifiedLocalModel, transport_endpoint
from local_models import read_json
from popup_widgets import GlassChoiceBox, GlassDialog
from research_assist import experiment_report, model_recipe, preflight_recipe, propose_recipe, recipe_messages, research_plan
from widgets import label
from workspace_data import write_utf8_atomic


def _body(dialog, title):
    dialog.setWindowTitle(title)
    dialog.resize(720, 600)
    outer = QVBoxLayout(dialog)
    outer.setContentsMargins(0, 0, 0, 0)
    backdrop = GlassBackdrop()
    outer.addWidget(backdrop)
    layout = QVBoxLayout(backdrop)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(10)
    layout.addWidget(label(title, "ModelTitle"))
    return layout


def _input(hint):
    editor = QPlainTextEdit()
    editor.setPlaceholderText(hint)
    editor.setAccessibleName(hint)
    editor.setTabChangesFocus(True)
    editor.setMaximumHeight(84)
    return editor


def _reader(name):
    widget = QTextBrowser()
    widget.setAccessibleName(name)
    widget.setOpenLinks(False)
    widget.setOpenExternalLinks(False)
    return widget


def _save(parent, name, extension, data):
    target, _ = QFileDialog.getSaveFileName(parent, name, "", extension)
    if target:
        write_utf8_atomic(target, data)
    return bool(target)


class ResearchPlannerDialog(GlassDialog):
    open_workspace = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        body = _body(self, "Research Goal Planner")
        self.goal = _input("What should the model do better?")
        body.addWidget(self.goal)
        self.generate = QPushButton("Plan experiments")
        self.generate.setObjectName("Primary")
        self.generate.clicked.connect(self.make_plan)
        body.addWidget(self.generate, 0, Qt.AlignRight)
        self.preview = _reader("Proposed experiments")
        body.addWidget(self.preview, 1)
        controls = QHBoxLayout()
        self.steps = QComboBox()
        self.steps.setAccessibleName("Experiment step")
        self.open_step = QPushButton("Open workspace")
        self.open_step.clicked.connect(self._open_step)
        self.save_suite = QPushButton("Save starter suite…")
        self.save_suite.clicked.connect(self._save_suite)
        self.save_plan = QPushButton("Save plan…")
        self.save_plan.clicked.connect(self._save_plan)
        for control in (self.steps, self.open_step, self.save_suite, self.save_plan):
            controls.addWidget(control)
        body.addLayout(controls)
        self.status = label("", "Muted", True)
        body.addWidget(self.status)
        self.goal.textChanged.connect(self._reset)
        self._reset()

    def _reset(self):
        self.plan = None
        self.steps.clear()
        self.preview.clear()
        self.status.clear()
        self.generate.setEnabled(bool(self.goal.toPlainText().strip()))
        for control in (self.steps, self.open_step, self.save_suite, self.save_plan):
            control.setEnabled(False)

    def make_plan(self):
        try:
            plan = research_plan(self.goal.toPlainText())
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.plan = plan
        self.steps.clear()
        html = [f"<h2>{escape(plan['goal'])}</h2><p><b>Primary measure</b><br>{escape(plan['metric'])}</p>"]
        for i, step in enumerate(plan["steps"], 1):
            self.steps.addItem(f"{i}. {step['title']}", step["workspace"])
            html.append(f"<h3>{i}. {escape(step['title'])}</h3><p>{escape(step['experiment'])}</p><p>{escape(step['decision'])}</p>")
        self.preview.setHtml("".join(html))
        self.status.clear()
        for control in (self.steps, self.open_step, self.save_plan):
            control.setEnabled(True)
        self.save_suite.setEnabled(bool(plan["cases"]))

    def _open_step(self):
        if self.plan:
            self.open_workspace.emit(self.steps.currentData())

    def _save_suite(self):
        if self.plan and self.plan["cases"]:
            try:
                lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.plan["cases"])
                if _save(self, "Save comparison suite", "JSONL (*.jsonl)", lines):
                    self.status.setText("Starter cases saved. Load the suite in Paired comparison.")
            except OSError as error:
                self.status.setText(str(error))

    def _save_plan(self):
        if self.plan:
            try:
                if _save(self, "Save experiment plan", "Text (*.txt)", self.preview.toPlainText() + "\n"):
                    self.status.setText("Plan saved.")
            except OSError as error:
                self.status.setText(str(error))


class _Finished(QObject):
    checked = Signal(int, object, str)


class _Check(QRunnable):
    def __init__(self, generation, proposal, context, stopped):
        super().__init__()
        self.generation, self.proposal, self.context = generation, proposal, context
        self.stopped = stopped
        self.signals = _Finished()

    def run(self):
        result, error = None, ""
        try:
            if not self.stopped.is_set():
                result = preflight_recipe(self.proposal, dict(self.context, _cancel_event=self.stopped))
        except (ValueError, OSError, RuntimeError) as exc:
            error = str(exc)
        self.signals.checked.emit(self.generation, result, error)


class RecipeBuilderDialog(GlassDialog):
    apply_requested = Signal(dict)
    model_busy = Signal(bool)

    def __init__(self, context_provider, parent=None, *, model_context=None):
        super().__init__(parent)
        self.context_provider = context_provider
        self.model_context = model_context
        self.endpoint, self.names = "", ()
        self.pending = None
        self.analyst = VerifiedLocalModel(self)
        self.analyst.completed.connect(self._interpreted)
        self.analyst.failed.connect(self._model_failed)
        self.analyst.busy_changed.connect(self.model_busy)
        self.generation = 0
        self.stopped = Event()
        self.proposal = self.checked = None
        self.snapshot = ""
        body = _body(self, "Natural-Language Recipe Builder")
        self.request = _input("Describe the QLoRA run, e.g. a short pilot with rank 8 and 10% held out.")
        body.addWidget(self.request)
        self.propose = QPushButton("Propose and check")
        self.propose.setObjectName("Primary")
        self.propose.clicked.connect(self.build)
        row = QHBoxLayout()
        self.model = QComboBox()
        self.model.setPlaceholderText("Choose a local model")
        self.model.setAccessibleName("Recipe interpretation model")
        self.interpret = QPushButton("Interpret with model")
        self.interpret.setToolTip("Send your request to the selected local model, then check its proposed settings.")
        self.interpret.clicked.connect(self.ask_model)
        row.addWidget(self.model, 1)
        row.addWidget(self.interpret)
        row.addStretch()
        row.addWidget(self.propose)
        body.addLayout(row)
        self.preview = _reader("Proposed recipe changes")
        body.addWidget(self.preview, 1)
        self.status = label("", "Muted", True)
        body.addWidget(self.status)
        self.apply = QPushButton("Load into Fine-tune")
        self.apply.clicked.connect(self._apply)
        body.addWidget(self.apply, 0, Qt.AlignRight)
        self.request.textChanged.connect(self._reset)
        self.model.currentIndexChanged.connect(self._reset)
        if model_context:
            self.set_model_context(*model_context())
        self._reset()

    def set_model_context(self, endpoint, names):
        candidates = tuple(sorted({name for name in names if isinstance(name, str) and name.strip() and
                                   not name.lower().endswith((":cloud", "-cloud"))}, key=str.casefold)) if transport_endpoint(endpoint) else ()
        if (endpoint, candidates) == (self.endpoint, self.names):
            return
        old_endpoint, selected = self.endpoint, self.model.currentText()
        self.endpoint, self.names = endpoint, candidates
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItems(candidates)
        preserved = selected in candidates and old_endpoint == endpoint
        self.model.setCurrentIndex(self.model.findText(selected) if preserved else -1)
        self.model.blockSignals(False)
        if self.pending and not preserved:
            self._reset()
            self.status.setText("The local interpretation model changed. Choose a model and try again.")
        self._controls()

    def _controls(self):
        has_request = bool(self.request.toPlainText().strip())
        self.model.setVisible(bool(self.names))
        self.interpret.setVisible(bool(self.names))
        self.interpret.setEnabled(has_request and self.model.currentIndex() >= 0 and self.pending is None)
        self.propose.setEnabled(has_request and self.pending is None)

    def _reset(self):
        self.stopped.set()
        self.generation += 1
        self.pending = None
        self.analyst.cancel()
        self.proposal = self.checked = None
        self.preview.clear()
        self.status.clear()
        self.apply.setEnabled(False)
        self._controls()

    def _current(self, endpoint, name):
        current, names = self.model_context() if self.model_context else (self.endpoint, self.names)
        return endpoint == current and name in names

    def ask_model(self):
        if self.pending or self.model.currentIndex() < 0:
            return
        self._reset()
        request = self.request.toPlainText()
        try:
            messages = recipe_messages(request)
            context = self.context_provider()
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        model = self.model.currentText()
        self.pending = request, context, model
        self.status.setText(f"Interpreting the request with {model}…")
        self._controls()
        self.analyst.start(self.endpoint, model, messages, self._current)

    def _model_failed(self, error):
        self.pending = None
        self._controls()
        self.status.setText(error)

    def _interpreted(self, text):
        if not self.pending:
            return
        request, context, model = self.pending
        self.pending = None
        self._controls()
        if context.get("snapshot_id") != self.context_provider().get("snapshot_id"):
            self.status.setText("The training selection changed. Request a new proposal.")
            return
        try:
            self.proposal = model_recipe(request, text, context)
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self._check(context, model)

    def build(self):
        self._reset()
        try:
            context = self.context_provider()
            self.proposal = propose_recipe(self.request.toPlainText(), context)
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self._check(context)

    def _check(self, context, model=""):
        self.snapshot = context.get("snapshot_id")
        lines = ["<h3>Proposed settings</h3><table cellpadding='5'><tr><th>Setting</th><th>Value</th><th>Basis</th></tr>"]
        names = {"lr_scheduler_type": "Learning-rate schedule", "save_total_limit": "Checkpoint retention", "eval_fraction": "Held-out fraction"}
        for key, value in self.proposal["overrides"].items():
            name = names.get(key, key.replace("_", " ").capitalize())
            lines.append(f"<tr><td>{escape(name)}</td><td>{escape(str(value))}</td><td>{escape(self.proposal['reasons'][key])}</td></tr>")
        lines.append("</table><p>The proposal keeps the other settings from your current recipe. Review the interpreted changes before loading.</p>")
        if self.proposal["unmapped_numbers"]:
            note = "Numbers to cross-check" if model else "Unmapped numbers from the request"
            lines.append("<p><b>" + note + "</b><br>" + escape(", ".join(self.proposal["unmapped_numbers"])) + "</p>")
        if self.proposal["unmapped"]:
            lines.append("<p><b>Unmapped requests</b><br>" + escape(", ".join(self.proposal["unmapped"])) + "</p>")
        if model:
            lines.append("<p>Interpreted by " + escape(model) + "</p>")
        self.preview.setHtml("".join(lines))
        self.status.setText("Checking the selected dataset, split, model and GPUs…")
        self.propose.setEnabled(False)
        self.stopped = Event()
        self.worker = _Check(self.generation, self.proposal, context, self.stopped)
        self.worker.signals.checked.connect(self._checked)
        QThreadPool.globalInstance().start(self.worker)

    def _checked(self, generation, result, error):
        if generation != self.generation:
            return
        self.propose.setEnabled(True)
        self.checked = result
        ready = bool(result and result.get("ready_for_worker_checks"))
        if ready:
            self.status.setText("Preflight passed. CUDA allocation and token checks take place at training launch.")
        else:
            self.status.setText("Preflight blocked. " + (error or " ".join((result or {}).get("issues", []))))
        self.apply.setEnabled(ready)

    def _apply(self):
        if not self.checked or not self.checked.get("ready_for_worker_checks"):
            return
        if self.context_provider().get("snapshot_id") != self.snapshot:
            self.checked = None
            self.apply.setEnabled(False)
            self.status.setText("The selected model, dataset or recipe changed. Run preflight again.")
            return
        self.apply_requested.emit(self.checked["plan"].copy())
        self.apply.setEnabled(False)

    def reject(self):
        self._reset()
        super().reject()

    def closeEvent(self, event):
        self._reset()
        super().closeEvent(event)


class ExperimentReportDialog(GlassDialog):
    def __init__(self, run=None, comparison=None, parent=None):
        super().__init__(parent)
        self.training_run, self.comparison = run, comparison
        body = _body(self, "Experiment Report Generator")
        row = QHBoxLayout()
        self.open_run = QPushButton("Open training run…")
        self.open_run.clicked.connect(lambda: self._choose("run"))
        self.open_comparison = QPushButton("Open comparison…")
        self.open_comparison.clicked.connect(lambda: self._choose("comparison"))
        row.addWidget(self.open_run)
        row.addWidget(self.open_comparison)
        self.inspect_case = GlassChoiceBox()
        self.inspect_case.setPlaceholderText("Debug case…")
        self.inspect_case.setAccessibleName("Debug a comparison case")
        self.inspect_case.setMaximumWidth(160)
        self.inspect_case.activated.connect(self._debug_case)
        row.addWidget(self.inspect_case)
        row.addStretch()
        self.save = QPushButton("Save HTML report…")
        self.save.setObjectName("Primary")
        self.save.clicked.connect(self._save)
        row.addWidget(self.save)
        body.addLayout(row)
        self.preview = _reader("Reproducibility report")
        self.preview.setStyleSheet("QTextBrowser { background: #fcfbff; color: #222131; padding: 10px; }")
        body.addWidget(self.preview, 1)
        self.status = label("", "Muted", True)
        body.addWidget(self.status)
        self.refresh()

    def refresh(self):
        self.document = ""
        try:
            self.document = experiment_report(self.training_run, self.comparison)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            self.status.setText(str(error))
        else:
            self.status.setText("The report includes recorded paths, fingerprints and recipe settings.")
        self.preview.setHtml(self.document)
        self.save.setEnabled(bool(self.document))
        self.inspect_case.clear()
        if self.document and self.comparison:
            for index, case in enumerate(self.comparison["results"]):
                self.inspect_case.addItem(str(case.get("id", f"Case {index + 1}")))
        self.inspect_case.setCurrentIndex(-1)
        self.inspect_case.setVisible(self.inspect_case.count() > 0)

    def _debug_case(self, index):
        from comparison_debug import open_case_debugger
        self.inspect_case.setCurrentIndex(-1)
        if self.comparison and 0 <= index < self.inspect_case.count():
            try:
                open_case_debugger(self.comparison["results"][index], self)
            except ValueError as error:
                self.status.setText(str(error))

    def _choose(self, kind):
        path, _ = QFileDialog.getOpenFileName(self, "Open DREN " + kind, "", "JSON (*.json)")
        if not path:
            return
        try:
            record = read_json(path, 16 * 1024**2)
            if kind == "run":
                if record.get("format") != "dren-training-run" and not ("output_path" in record and "status" in record):
                    raise ValueError("Choose a DREN run.json or training-result.json.")
                experiment_report(record, self.comparison)
                self.training_run = record
            else:
                experiment_report(self.training_run, record)
                self.comparison = record
            self.refresh()
        except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
            self.status.setText(str(error))

    def _save(self):
        if self.document:
            try:
                if _save(self, "Save reproducibility report", "HTML (*.html)", self.document):
                    self.status.setText("Report saved.")
            except OSError as error:
                self.status.setText(str(error))
