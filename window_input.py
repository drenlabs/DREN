# SPDX-License-Identifier: GPL-3.0-only
"""Observe DREN input without wrapping private Chromium objects in Python."""
import shiboken6
from PySide6.QtCore import QObject, Slot
from PySide6.QtWidgets import QApplication


class WindowInput(QObject):
    """Follow the active native input window and explicitly watched widgets.

    A Python event filter on QApplication wraps *every* Qt event receiver.
    On PySide 6.11 even a no-op filter can crash while wrapping WebEngine's
    private RenderWidgetHostViewQtDelegateItem. Filter the input surfaces
    themselves, including widget-directed key events and detached panels.
    """
    def __init__(self, listener):
        super().__init__(listener)
        self._watched = set()
        self._fixed = None
        app = QApplication.instance()
        app.focusWindowChanged.connect(self._update)
        app.focusChanged.connect(self._update)

    def start(self, *widgets):
        self._fixed = widgets
        self._update()

    def stop(self):
        self._fixed = None
        self._replace(set())

    @Slot()
    def _update(self):
        if self._fixed is None:
            return
        targets = (*self._fixed, QApplication.activeWindow(), QApplication.focusWindow(),
                   QApplication.focusWidget())
        self._replace({w for w in targets if w is not None and shiboken6.isValid(w)})

    def _replace(self, targets):
        for obj in self._watched - targets:
            if shiboken6.isValid(obj):
                obj.removeEventFilter(self)
        for obj in targets - self._watched:
            obj.installEventFilter(self)
        self._watched = targets

    def eventFilter(self, obj, event):
        return self.parent().eventFilter(obj, event)
