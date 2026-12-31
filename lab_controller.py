# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""GUI-thread review of model-proposed lab actions; tools themselves never mutate jobs."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QPushButton

from model_data import model_specs
from model_settings import normalize_training
from runtime_paths import worker_python
from widgets import glass_panel, label
from workspace_data import dataset_signature


ACTION_LABELS = {
    "training_start": "Start training", "training_enqueue": "Add to queue",
    "training_pause": "Pause training", "training_cancel": "Cancel training",
    "queue_start": "Start queue", "queue_pause": "Pause queue",
    "queue_cancel": "Cancel current job",
}


def snapshot_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def model_file_signature(model_path):
    """Cheap local identity for approvals; the worker still verifies file hashes."""
    if not model_path:
        return {}
    root = Path(model_path)
    names = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "added_tokens.json", "tokenizer.model", "merges.txt", "vocab.json",
             "chat_template.jinja", "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin.index.json")
    result = {}
    for name in names:
        path = root/name
        try:
            stat = path.stat()
            result[name] = {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                            "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino}
        except FileNotFoundError:
            result[name] = None
        except OSError as error:
            result[name] = {"error": type(error).__name__}
    return result


class LabController(QObject):
    """Bind explicit approvals to a selected model, recipe, dataset and job identity.

    Proposals are transient: session imports and restored tool history cannot
    recreate approvals. A changed selection, dataset stat or queue invalidates
    an outstanding proposal. Starting training validates the approved dataset
    asynchronously, then checks the exact approved recipe again before launch.
    """
    action_finished = Signal(object)

    def __init__(self, chat, training, experiments, parent=None):
        super().__init__(parent)
        self.chat, self.training, self.experiments = chat, training, experiments
        self.queue = experiments.queue
        self.proposals = []
        self.pending_start = None
        self.validation_result = None
        self.run_generation = 0
        self.closed = False
        self.widget, body = glass_panel("Review action")
        self.summary = label("", "Muted", True)
        body.addWidget(self.summary)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(180)
        self.details.hide()
        body.addWidget(self.details)
        row = QHBoxLayout()
        self.detail_button = QPushButton("Show details")
        self.detail_button.clicked.connect(self.toggle_details)
        self.approve_button = QPushButton("Apply")
        self.approve_button.setObjectName("Primary")
        self.approve_button.clicked.connect(self.approve)
        self.discard_button = QPushButton("Discard")
        self.discard_button.clicked.connect(self.discard)
        for button in (self.detail_button, self.discard_button, self.approve_button):
            row.addWidget(button)
        body.addLayout(row)
        self.status = label("", "SmallMuted", True)
        body.addWidget(self.status)
        self.widget.hide()
        chat.lab_context_provider = self.context
        chat.tools_panel.set_action_review(self.widget)
        chat.tools_panel.runner.result.connect(self.receive)
        chat.tool_runner.result.connect(self.receive)
        training.validator.result.connect(self.validated)
        training.validator.failed.connect(self.validation_failed)
        training.validator.busy_changed.connect(self.validation_busy)
        training.trainer.busy_changed.connect(self.training_busy)
        chat.runtime_changed.connect(self.update_controls)

    def toggle_details(self):
        visible = not self.details.isVisible()
        self.details.setVisible(visible)
        self.detail_button.setText("Hide details" if visible else "Show details")

    def training_busy(self, busy):
        if busy:
            self.run_generation += 1
        self.update_controls()

    def context(self):
        training = self.training
        try:
            plan = training.collect_plan(require_dataset=False)
            plan_error = ""
        except (ValueError, OSError) as error:
            plan, plan_error = {}, str(error)
        try:
            signature = dataset_signature(plan["dataset"]) if plan.get("dataset") else None
        except (ValueError, OSError):
            signature = None
        model_path = training.tag.get("path", "") if training.tag.get("backend") == "local" else ""
        queue = self.queue.document()
        stable = {"model_path": model_path, "model_files": model_file_signature(model_path), "plan": plan, "dataset": signature,
                  "queue": queue, "queue_running": self.queue.running,
                  "queue_current": self.queue.current_id, "trainer_busy": training.trainer.busy,
                  "run_generation": self.run_generation}
        return {"training_plan": plan, "training_plan_error": plan_error,
                "training_model_path": model_path, "run_root": plan.get("output_root", ""),
                "training_dataset_signature": signature, "queue": queue,
                "training_status": {"busy": training.trainer.busy, "pausable": training.is_training,
                    "queue_running": self.queue.running, "queue_current": self.queue.current_id,
                    "message": training.status.text(), "progress": copy.deepcopy(training.monitor_values),
                    "last_result": copy.deepcopy(training.last_result)},
                "runtime_python": str(worker_python()), "snapshot_id": snapshot_digest(stable),
                "model_config": copy.deepcopy(training.payload.get("model_info", {})),
                "layer_count": model_specs(training.payload)["layers"] or 36}

    def receive(self, run):
        if self.closed or run.get("error"):
            return
        result = run.get("result", {})
        action = result.get("action") if isinstance(result, dict) else None
        if (not isinstance(result, dict) or result.get("status") != "requires_review" or not isinstance(action, dict)
                or action.get("kind") not in ACTION_LABELS):
            return
        if len(self.proposals) >= 8:
            self.status.setText("Eight actions are awaiting review. Discard or apply one before requesting more.")
            return
        self.proposals.append(copy.deepcopy(action))
        self.render_review()

    def render_review(self):
        if not self.proposals:
            self.summary.setText("No action awaiting approval.")
            self.details.clear()
            self.approve_button.setEnabled(False)
            self.discard_button.setEnabled(False)
            return
        action = self.proposals[0]
        text = ACTION_LABELS[action["kind"]]
        plan = action.get("plan")
        if plan:
            duration = f"{plan['max_steps']} steps" if plan.get("max_steps") else f"{plan.get('epochs')} epochs"
            strategy = "Split across GPUs" if plan.get("gpu_strategy") == "model_parallel" else "On GPU"
            text += (f"\n{Path(action.get('model_path', '')).name} with {Path(plan.get('dataset', '')).name}"
                     f"\n{strategy} {', '.join(map(str, plan.get('gpu_ids', [0])))} for {duration}")
        if action["kind"] == "training_cancel":
            text += "\nStop the active run. Only previously saved checkpoints are guaranteed."
        elif action["kind"] == "queue_start":
            text += "\nRun the pending recipes sequentially after validation."
        elif action["kind"] == "queue_pause":
            text += "\nStop dispatching new jobs; the active job may finish."
        self.summary.setText(text)
        self.details.setPlainText(json.dumps(action, indent=2, ensure_ascii=False))
        self.approve_button.setText(ACTION_LABELS[action["kind"]])
        self.discard_button.setEnabled(True)
        self.status.setText(f"{len(self.proposals)} awaiting review. Nothing has run.")
        self.widget.show()
        self.update_controls()

    def update_controls(self, *_):
        self.approve_button.setEnabled(not self.closed and bool(self.proposals) and self.pending_start is None and not self.chat.busy)

    def discard(self):
        if self.proposals:
            self.proposals.pop(0)
        self.render_review()
        if not self.proposals:
            self.status.setText("Action discarded.")

    def _idle(self):
        if (self.chat.busy or self.training.busy or self.queue.busy
                or self.experiments.comparison.active or self.experiments.builder.job.busy):
            raise ValueError("Finish the active workflow before starting another training operation.")

    def approve(self):
        if self.closed or not self.proposals or self.chat.busy or self.pending_start is not None:
            return False
        action = self.proposals.pop(0)
        self.render_review()
        try:
            context = self.context()
            if not action.get("snapshot_id") or action["snapshot_id"] != context["snapshot_id"]:
                raise ValueError("The model, recipe, dataset or jobs changed. Request a fresh action and review it again.")
            kind = action["kind"]
            if kind in ("training_start", "training_enqueue"):
                self._idle()
                if not context["training_model_path"] or action.get("model_path") != context["training_model_path"]:
                    raise ValueError("Select the local training model again.")
                plan = normalize_training(action["plan"], context["layer_count"])
                for key in ("dataset", "output_root", "warm_start_adapter", "resume_checkpoint"):
                    if plan[key] != context["training_plan"][key]:
                        raise ValueError("Action paths must match the selected training recipe.")
                if kind == "training_enqueue":
                    entry = self.queue.add(action["model_path"], plan)
                    return self.finish({"status": "queued", "job_id": entry["id"], "message": "Added to queue. The queue remains stopped."})
                signature = dataset_signature(plan["dataset"])
                self.pending_start = {"model_path": action["model_path"], "plan": plan, "signature": signature}
                self.validation_result = None
                self.training.load_recipe(plan)
                if self.pending_start is None:
                    return False  # A synchronous worker-start failure already reported its reason.
                self.pending_start["snapshot_id"] = self.context()["snapshot_id"]
                self.status.setText("Validating the approved recipe before starting…")
                QTimer.singleShot(0, self.continue_start)
                self.update_controls()
                return True
            if kind == "training_pause":
                if not self.training.trainer.busy or not self.training.is_training:
                    raise ValueError("The active run has not reached a pausable training step.")
                if not self.training.trainer.pause():
                    raise ValueError("The worker could not receive the pause request.")
                return self.finish({"status": "pause_requested", "message": "Pause requested. Wait for the saved checkpoint."})
            if kind == "training_cancel":
                if not self.training.trainer.busy:
                    raise ValueError("No training run is active.")
                if self.queue.current_id:
                    self.queue.cancel_current()
                else:
                    self.training.trainer.cancel()
                return self.finish({"status": "cancel_requested", "message": "Cancellation requested."})
            if kind == "queue_start":
                self._idle()
                if not any(job.get("status") == "pending" for job in self.queue.jobs):
                    raise ValueError("There are no pending jobs to start.")
                self.queue.start()
                return self.finish({"status": "queue_started", "message": "Queue started; each recipe is validated before dispatch."})
            if kind == "queue_pause":
                self.queue.pause()
                return self.finish({"status": "queue_paused", "message": "Queue paused. An active job may finish."})
            if kind == "queue_cancel":
                if not self.queue.current_id:
                    raise ValueError("No queue job is active.")
                self.queue.cancel_current()
                return self.finish({"status": "cancel_requested", "message": "Queue stopped; cancellation requested for its current job."})
        except (KeyError, TypeError, ValueError, OSError) as error:
            self.pending_start = None
            self.finish({"status": "blocked", "message": str(error)})
        return False

    def validated(self, result):
        if self.pending_start:
            self.validation_result = copy.deepcopy(result)
            QTimer.singleShot(0, self.continue_start)

    def validation_failed(self, message):
        if self.pending_start:
            self.pending_start = None
            self.finish({"status": "blocked", "message": "Training was not started: " + message})

    def validation_busy(self, busy):
        if not busy and self.pending_start:
            QTimer.singleShot(0, self.continue_start)

    def continue_start(self):
        pending = self.pending_start
        if self.closed or not pending or self.training.validator.busy:
            return
        self.pending_start = None
        try:
            self._idle()
            if not self.validation_result or self.validation_result.get("status") == "cancelled":
                raise ValueError("Dataset validation did not finish. Training was not started.")
            if (self.training.tag.get("path") != pending["model_path"]
                    or self.training.collect_plan() != pending["plan"]
                    or dataset_signature(pending["plan"]["dataset"]) != pending["signature"]
                    or self.context()["snapshot_id"] != pending["snapshot_id"]
                    or self.training.validated_dataset != pending["signature"]["path"]):
                raise ValueError("The approved model, dataset, recipe or jobs changed during validation. Training was not started.")
            if not self.training.start_training(dataset_snapshot=pending["signature"]):
                raise ValueError(self.training.status.text() or "Training could not start.")
            self.finish({"status": "starting", "message": "Training worker started. Follow progress in Fine-tune."})
        except (ValueError, OSError) as error:
            self.finish({"status": "blocked", "message": str(error)})

    def finish(self, outcome):
        self.status.setText(outcome["message"])
        self.widget.show()
        self.update_controls()
        self.action_finished.emit(outcome)
        return outcome["status"] != "blocked"

    def close(self):
        self.closed = True
        self.pending_start = None
        self.proposals.clear()
        self.widget.hide()
        self.update_controls()
