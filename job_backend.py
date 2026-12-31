# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Bounded Qt subprocess transport for inspection and training jobs."""
import json
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal
from runtime_paths import worker_python, worker_script, worker_environment, start_external_process


class LocalJob(QObject):
    result = Signal(object)
    progress = Signal(object)
    failed = Signal(str)
    busy_changed = Signal(bool)

    def __init__(self, worker, parent=None, python=None, timeout_ms=120000):
        super().__init__(parent)
        self.worker = str(worker_script(worker))
        self.cooperative = Path(self.worker).name in ("training_worker.py", "weight_worker.py")
        self.python = str(python if python is not None else worker_python())
        self.process = None
        self.buffer = b""
        self.logs = ""
        self.completed = False
        self.cancelled = False
        self.forced_stop = False
        self.closing = False
        self.timeout_ms = timeout_ms
        self.deadline = QTimer(self)
        self.deadline.setSingleShot(True)
        self.deadline.timeout.connect(self.timed_out)

    @property
    def busy(self):
        return self.process is not None

    def start(self, request):
        if self.busy:
            return False
        if not Path(self.python).is_file() or not Path(self.worker).is_file():
            self.failed.emit(f"Local runtime is missing: {self.python}. Configure DREN_WORKER_PYTHON or workerPython in runtime.json.")
            return False
        process = QProcess(self)
        self.process = process
        self.buffer, self.logs = b"", ""
        self.completed = self.cancelled = self.forced_stop = False
        env = QProcessEnvironment()
        for key, value in worker_environment().items():
            env.insert(key, value)
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(Path(self.worker).parent))
        def started():
            process.write((json.dumps(request)+"\n").encode())
            if self.cancelled and self.cooperative:
                self.send_control("cancel")
        process.started.connect(started)
        process.readyReadStandardOutput.connect(lambda: self.read_output(process))
        process.readyReadStandardError.connect(lambda: self.read_logs(process))
        process.finished.connect(lambda code, status: self.finished(process, code))
        process.errorOccurred.connect(lambda error: self.start_error(process, error))
        self.busy_changed.emit(True)
        if self.timeout_ms:
            self.deadline.start(self.timeout_ms)
        try:
            start_external_process(process, self.python, ["-u", self.worker])
        except OSError as error:
            if self.process is process:
                self.completed = True
                self.failed.emit(str(error))
                process.kill()
                if self.process is process:
                    self.finished(process, -1)
            return False
        return self.process is process

    def read_output(self, process):
        if process is not self.process:
            return
        data = bytes(process.readAllStandardOutput())
        if self.completed or self.closing:
            return
        self.buffer += data
        if len(self.buffer) > 8*1024**2:
            self.completed = True
            self.failed.emit("Worker output exceeded its limit")
            self.cancel()
            return
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            try:
                event = json.loads(line)
                kind = event["type"]
                if kind == "result":
                    self.completed = True
                    self.result.emit(event["result"])
                    return
                elif kind == "error":
                    self.completed = True
                    self.failed.emit(event["message"])
                    return
                elif kind == "progress":
                    self.progress.emit(event)
            except (ValueError, KeyError, TypeError):
                self.completed = True
                self.failed.emit("Invalid worker response")
                self.cancel()
                return

    def read_logs(self, process):
        if process is not self.process:
            return
        self.logs = (self.logs + bytes(process.readAllStandardError()).decode("utf-8", "replace"))[-12000:]

    def start_error(self, process, error):
        if process is self.process and error == QProcess.FailedToStart:
            self.completed = True
            self.failed.emit(process.errorString())
            self.finished(process, -1)

    def finished(self, process, code):
        if process is self.process:
            self.deadline.stop()
            self.read_output(process)
            # An idle listener may synchronously start a new process. Finish
            # this one's result before handing the worker back to the UI.
            if not self.closing and not self.completed:
                self.completed = True
                if self.cancelled:
                    self.result.emit({"status": "cancelled", "forced": self.forced_stop,
                                      "message": "Worker was forcibly stopped; no new checkpoint is guaranteed."
                                      if self.forced_stop else "Job cancelled."})
                else:
                    self.failed.emit(f"Worker exited ({code}). " + self.logs[-1200:])
            self.process = None
            if not self.closing:
                self.busy_changed.emit(False)
        process.deleteLater()

    def timed_out(self):
        if self.process:
            if not self.completed:
                self.completed = True
                self.failed.emit("Local inspection timed out. The worker is being stopped.")
            self.cancel()

    def send_control(self, command):
        process = self.process
        if not self.cooperative or not process or process.state() != QProcess.Running:
            return False
        return process.write((json.dumps({"command": command}) + "\n").encode("utf-8")) >= 0

    def force_stop(self, process):
        if self.process is process and process.state() != QProcess.NotRunning:
            self.forced_stop = True
            process.kill()

    def cancel(self):
        process = self.process
        if process:
            self.cancelled = True
            if self.cooperative:
                self.send_control("cancel")
                # The engine checks between safe training stages/optimizer steps.
                QTimer.singleShot(30000, lambda: self.force_stop(process))
            else:
                process.terminate()
                QTimer.singleShot(8000, lambda: self.force_stop(process))

    def pause(self):
        # Native Windows and Unix both use the same cooperative stdin protocol.
        return self.send_control("pause")

    def close(self):
        self.closing = True
        self.deadline.stop()
        process = self.process
        if process:
            self.cancelled = True
            if self.cooperative:
                self.send_control("cancel")
                process.waitForBytesWritten(500)
            else:
                process.terminate()
            if not process.waitForFinished(500):
                self.force_stop(process)
                process.waitForFinished(500)
            self.process = None
