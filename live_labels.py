# SPDX-License-Identifier: GPL-3.0-only
"""Cancellable local screen-label recognition with an isolated native decoder."""
import json
import sys

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal
from PySide6.QtGui import QImage

from live_labels_worker import MAX_LABELS, MAX_LABEL_LENGTH, MAX_LABEL_CHARS
from runtime_paths import start_external_process, worker_environment, worker_python, worker_script


def _decode_result(raw, reading):
    """The two worker reply types are deliberately not interchangeable."""
    if len(raw) > 8192:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, list):
        return None
    if reading:
        if (len(data) <= MAX_LABELS and all(
                isinstance(label, str) and 0 < len(label) <= MAX_LABEL_LENGTH
                and label.isprintable() and label == label.strip() for label in data)
                and len("\n".join(data)) <= MAX_LABEL_CHARS):
            return data
    elif len(data) == 2 and all(type(n) is int and 0 <= n <= 1000 for n in data):
        return tuple(data)
    return None


class LabelLocator(QObject):
    found = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = None
        self._deadline = QTimer(self)
        self._deadline.setSingleShot(True)
        self._deadline.timeout.connect(lambda: self._finish(self._process))

    @property
    def busy(self):
        return self._process is not None

    def start(self, image, phrase):
        """Look up an exact label. Emit one verified point or None."""
        self._start(image, phrase if isinstance(phrase, str) else "")

    def find_app(self, image, name):
        self._start(image, {"app_result": name})

    def read(self, image):
        """Read compact labels asynchronously. Emit a list of strings or None."""
        self._start(image, None)

    def _start(self, image, phrase):
        self.cancel()
        process = QProcess(self)
        self._process = process
        reading = phrase is None
        if image.isNull() or (isinstance(phrase, str) and not phrase.strip()):
            self._deadline.start(0)
            return
        frame = image.convertToFormat(QImage.Format_Grayscale8)
        header = json.dumps([frame.width(), frame.height(), frame.bytesPerLine(), phrase])
        env = QProcessEnvironment()
        for key, value in worker_environment().items():
            env.insert(key, value)
        env.insert("OMP_THREAD_LIMIT", "1")
        process.setProcessEnvironment(env)
        process.setStandardErrorFile(QProcess.nullDevice())

        def send():
            nonlocal frame
            if self._process is process:
                process.write((header + "\n").encode())
                process.write(bytes(frame.constBits()))
                frame = QImage()
                process.closeWriteChannel()

        def result(code, status):
            if self._process is not process:
                return
            reply = None
            if code == 0 and status == QProcess.NormalExit:
                reply = _decode_result(bytes(process.read(8193)), reading)
            self._finish(process, reply)

        process.started.connect(send)
        process.finished.connect(result)
        process.finished.connect(process.deleteLater)
        process.errorOccurred.connect(lambda *_: self._finish(process))
        self._deadline.start(3000)
        python = worker_python() if getattr(sys, "frozen", False) else sys.executable
        try:
            start_external_process(process, python, ["-B", str(worker_script("live_labels_worker.py"))])
        except OSError:
            self._finish(process)

    def _finish(self, process, reply=None):
        if process is not None and process is self._process:
            self.cancel()
            self.found.emit(reply)

    def cancel(self):
        self._deadline.stop()
        process, self._process = self._process, None
        if process is not None:
            if process.state() == QProcess.NotRunning:
                process.deleteLater()
            else:
                process.kill()
