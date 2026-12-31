# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Sequential, explicit-start training queue using the native trainer lifecycle."""
import copy
import json
from pathlib import Path
import time

from PySide6.QtCore import QObject, QLockFile, QTimer, Signal
from local_models import read_json
from runtime_paths import mac_cuda_notice, state_dir
from model_data import model_specs
from training_data import checkpoint_info, write_json
from workspace_data import dataset_signature, make_queue_entry, normalize_queue


class TrainingQueue(QObject):
    changed = Signal()
    busy_changed = Signal(bool)
    failed = Signal(str)

    def __init__(self, training, chat, parent=None, persist=True, storage_path=None):
        super().__init__(parent)
        self.training, self.chat = training, chat
        self.jobs = []
        self.running = False
        self.current_id = None
        self.phase = ""
        self.outcome = None
        self.error = ""
        self.stop_on_error = True
        self.can_start = lambda: not chat.client.busy
        self.notice = "Queue is stopped. Starting it is explicit."
        self.storage = Path(storage_path) if persist and storage_path else state_dir()/"queue.json" if persist else None
        self.lock = None
        self.read_only = False
        self.storage_error = False
        if self.storage:
            try:
                self.storage.parent.mkdir(parents=True, exist_ok=True)
                self.lock = QLockFile(str(self.storage)+".lock")
                self.lock.setStaleLockTime(0)
                self.read_only = not self.lock.tryLock(0)
                if self.storage.exists():
                    saved = read_json(self.storage, 4*1024**2)
                    self.jobs = normalize_queue(saved)
                    if self.read_only:
                        for job, original in zip(self.jobs, saved["jobs"]):
                            if original.get("status") in ("running", "validating"):
                                job["status"] = original["status"]
                    self.notice = "Saved queue restored in stopped state."
                if self.read_only:
                    self.notice = "Another DREN window owns the saved queue. Close that window before managing this queue."
            except (ValueError, OSError) as error:
                self.storage_error = True
                self.notice = f"Saved queue could not be loaded: {error}. It has not been overwritten."
        training.validator.result.connect(self.validation_result)
        training.validator.failed.connect(self.job_error)
        training.trainer.result.connect(self.training_result)
        training.trainer.failed.connect(self.job_error)
        training.busy_changed.connect(lambda *_: QTimer.singleShot(0, self.pump))

    @property
    def busy(self):
        return self.running or self.current_id is not None

    def current(self):
        return next((job for job in self.jobs if job["id"] == self.current_id), None)

    def document(self):
        return {"format": "dren-training-queue", "version": 1, "jobs": copy.deepcopy(self.jobs)}

    def acquire_writer(self):
        if not self.read_only:
            return True
        if self.lock and self.lock.tryLock(0):
            self.read_only = False
            try:
                self.jobs = normalize_queue(read_json(self.storage, 4*1024**2)) if self.storage.exists() else []
                self.storage_error = False
                self.notice = "Queue ownership acquired; saved jobs restored stopped."
            except (ValueError, OSError) as error:
                self.storage_error = True
                self.jobs = []
                self.notice = f"Saved queue is unreadable: {error}. Export new jobs separately."
            self.changed.emit()
            return True
        return False

    def publish(self):
        self.training.queue_owned = self.busy
        self.training.update_controls()
        if self.storage and not self.read_only and not self.storage_error:
            try:
                write_json(self.storage, self.document())
            except OSError as error:
                self.notice = f"Queue auto-save failed: {error}"
        self.changed.emit()
        self.busy_changed.emit(self.busy)

    def add(self, model_path, plan, label=""):
        if not self.acquire_writer():
            raise ValueError(self.notice)
        if len(self.jobs) >= 32:
            raise ValueError("Queues support at most 32 jobs")
        entry = make_queue_entry(model_path, plan, label, model_specs(self.training.payload)["layers"] or 36)
        self.jobs.append(entry)
        self.notice = "Recipe snapshot added. Dataset modifications are checked before dispatch."
        self.publish()
        return entry

    def restore(self, document):
        if self.busy or not self.acquire_writer():
            raise ValueError("Stop the queue before importing another queue")
        self.jobs = normalize_queue(document)
        self.notice = "Queue imported in stopped state; prior running entries are marked interrupted."
        self.publish()

    def start(self):
        if notice := mac_cuda_notice("Queued QLoRA training"):
            raise ValueError(notice)
        if not self.acquire_writer():
            raise ValueError(self.notice)
        if self.training.busy or not self.can_start():
            raise ValueError("Finish the current GPU/inspection operation before starting the queue")
        self.running = True
        self.notice = "Running pending recipes sequentially."
        self.publish()
        QTimer.singleShot(0, self.pump)

    def pause(self):
        self.running = False
        self.notice = "Queue paused; an already-running training job may finish."
        self.publish()
        QTimer.singleShot(0, self.pump)

    def cancel_current(self):
        if not self.current():
            return
        self.running = False
        if self.training.trainer.busy:
            self.training.trainer.cancel()
        elif self.training.validator.busy:
            self.training.validator.cancel()
        elif self.phase == "validating":
            # Validation finished, but pump() has not dispatched training.
            self.outcome = {"status": "cancelled"}
            QTimer.singleShot(0, self.pump)
        self.publish()

    def validation_result(self, result):
        if self.current_id and self.phase == "validating":
            if result.get("status") == "cancelled":
                self.outcome = {"status": "cancelled"}
                self.running = False
            QTimer.singleShot(0, self.pump)

    def training_result(self, result):
        if self.current_id and self.phase == "running":
            keys = ("status", "adapter_path", "output_path", "checkpoint_path", "latest_checkpoint", "steps",
                    "planned_steps", "training_loss", "final_eval_loss", "baseline_eval_loss", "forced", "message")
            self.outcome = {key: result.get(key) for key in keys if key in result}
            QTimer.singleShot(0, self.pump)

    def job_error(self, message):
        if self.current_id:
            self.error = message
            QTimer.singleShot(0, self.pump)

    def finish_job(self, status, message=""):
        job = self.current()
        if job:
            job.update(status=status, result=self.outcome, error=message, finished_at=time.time())
        self.current_id, self.phase, self.outcome, self.error = None, "", None, ""
        if status in ("paused", "cancelled", "blocked") or status == "failed" and self.stop_on_error:
            self.running = False
            self.notice = f"Queue stopped after a {status} job. Remaining entries are pending."
        self.publish()
        if self.running:
            QTimer.singleShot(0, self.pump)

    def pump(self):
        job = self.current()
        if job:
            if self.training.busy:
                return
            if self.error:
                self.finish_job("failed", self.error)
                return
            if self.phase == "validating" and self.outcome and self.outcome.get("status") == "cancelled":
                self.finish_job("cancelled")
                return
            if self.phase == "running":
                if self.outcome is not None:
                    self.finish_job(self.outcome.get("status", "failed"))
                return
            if not self.running:
                job["status"] = "pending"
                self.current_id = None
                self.phase = ""
                self.publish()
                return
            try:
                if dataset_signature(job["plan"]["dataset"]) != job["dataset_signature"]:
                    raise ValueError("Dataset changed since this job was queued; review it and requeue")
                if self.training.validated_dataset != str(Path(job["plan"]["dataset"]).resolve()):
                    raise ValueError("Dataset validation did not complete successfully")
                if self.training.collect_plan() != job["plan"]:
                    raise ValueError("The loaded recipe differs from the queued snapshot")
                self.phase = job["status"] = "running"
                self.publish()
                if not self.training.start_training(from_queue=True, dataset_snapshot=job["dataset_signature"]):
                    raise ValueError(self.training.status.text() or "Training could not start")
            except (ValueError, OSError) as error:
                self.finish_job("blocked", str(error))
            return
        if not self.running or self.training.busy:
            return
        job = next((item for item in self.jobs if item["status"] == "pending"), None)
        if job is None:
            self.running = False
            self.notice = "No pending jobs remain."
            self.publish()
            return
        try:
            if job["model_path"] != self.training.tag.get("path"):
                raise ValueError("Queued model does not match the selected local model")
            if dataset_signature(job["plan"]["dataset"]) != job["dataset_signature"]:
                raise ValueError("Dataset changed since queue capture; review and requeue this job")
            self.current_id, self.phase = job["id"], "validating"
            job.update(status="validating", started_at=time.time())
            self.outcome, self.error = None, ""
            self.training.load_recipe(job["plan"], from_queue=True)
            self.publish()
            if not self.training.validator.busy:
                QTimer.singleShot(0, self.pump)
        except (ValueError, OSError) as error:
            self.current_id = job["id"]
            self.finish_job("blocked", str(error))

    def requeue(self, identity):
        if not self.acquire_writer() or identity == self.current_id:
            raise ValueError("The active queue item cannot be changed")
        job = next((item for item in self.jobs if item["id"] == identity), None)
        if job is None:
            raise ValueError("The saved queue changed; select a current entry")
        plan = job["plan"]
        if job["status"] == "paused" and (job.get("result") or {}).get("checkpoint_path"):
            info = checkpoint_info(job["result"]["checkpoint_path"])
            plan = {**info["plan"], "resume_checkpoint": info["path"], "pause_after_steps": 0}
        signature = dataset_signature(plan["dataset"])
        job.update(plan=plan, status="pending", error="", result=None, dataset_signature=signature)
        job.pop("started_at", None)
        job.pop("finished_at", None)
        self.publish()

    def remove(self, identity):
        if not self.acquire_writer() or identity == self.current_id:
            raise ValueError("The active queue item cannot be removed")
        self.jobs = [job for job in self.jobs if job["id"] != identity]
        self.publish()

    def move(self, identity, offset):
        if not self.acquire_writer() or identity == self.current_id:
            return
        index = next((i for i, job in enumerate(self.jobs) if job["id"] == identity), None)
        if index is None:
            return
        target = max(0, min(len(self.jobs)-1, index+offset))
        self.jobs.insert(target, self.jobs.pop(index))
        self.publish()

    def close(self):
        self.running = False
        if self.current():
            self.current()["status"] = "interrupted"
        self.current_id = None
        self.publish()
        if self.lock and not self.read_only:
            self.lock.unlock()
