# SPDX-License-Identifier: GPL-3.0-only
"""Keep local context and dataset I/O off the Qt thread."""
from concurrent.futures import ThreadPoolExecutor
from PySide6.QtCore import QObject, QTimer

_POOL = ThreadPoolExecutor(3, thread_name_prefix="dren-memory")
class LocalJob(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.future = None
        self.done = None
        self.timer = QTimer(self, interval=25)
        self.timer.timeout.connect(self.poll)

    @property
    def busy(self):
        return self.future is not None

    def start(self, fn, done):
        if self.busy:
            return False
        self.done = done
        self.future = _POOL.submit(fn)
        self.timer.start()
        return True

    def cancel(self):
        self.timer.stop()
        if self.future:
            self.future.cancel()
        self.future = self.done = None

    def poll(self):
        if self.future is None or not self.future.done():
            return
        future, done = self.future, self.done
        self.cancel()
        try:
            value = future.result()
        except Exception as exc:
            done(None, str(exc)[:300] or "Local operation failed.")
        else:
            done(value, "")

