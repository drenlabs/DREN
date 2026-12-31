# SPDX-License-Identifier: GPL-3.0-only
"""Optional daily activity count. Only the fixed event name leaves this profile."""
from datetime import date, datetime, timezone
from pathlib import Path

from PySide6.QtCore import (QEvent, QFileSystemWatcher, QLockFile, QObject, QSettings,
                            QStandardPaths, Qt, QTimer, QUrl)
from PySide6.QtGui import QWindow
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QMenu, QMessageBox, QPushButton, QWidget

from popup_widgets import GlassDialog
from window_input import WindowInput


ENDPOINT = "https://script.google.com/macros/s/AKfycbztQ5XiMtONh3VZb-3g_fvraIfPZvc-jVTvn6MuRulkCzkxqw9azZT8Ff5nlnhNYfmG9Q/exec"
OPT_IN = "activityCounts/shareDaily"
LAST_DAY = "activityCounts/lastAttemptUTC"
_INPUT = (QEvent.KeyPress, QEvent.MouseButtonPress, QEvent.TouchBegin, QEvent.TabletPress, QEvent.Wheel)


def _today():
    return datetime.now(timezone.utc).date()


def _confirm(parent):
    dialog = GlassDialog(parent)
    dialog.setWindowTitle("Daily activity")
    dialog.setMinimumWidth(360)
    dialog.resize(440, 240)
    body = dialog.backdrop_layout()
    body.setContentsMargins(22, 18, 22, 18)
    body.setSpacing(12)
    for style, text in (
        ("SectionTitle", "Share daily activity?"),
        ("Muted", "On days you use DREN, it sends only the text “app_active” to DREN Labs through "
                  "Google Apps Script, once per profile per UTC day."),
        ("Muted", "Google receives connection details such as your IP address. DREN sends no chats, "
                  "model names or persistent IDs. Turn this off anytime in Settings."),
    ):
        label = QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        label.setObjectName(style)
        body.addWidget(label)
    actions = QHBoxLayout()
    actions.addStretch()
    cancel, share = QPushButton("Cancel"), QPushButton("Share activity")
    share.setObjectName("Primary")
    cancel.setDefault(True)
    cancel.clicked.connect(dialog.reject)
    share.clicked.connect(dialog.accept)
    actions.addWidget(cancel)
    actions.addWidget(share)
    body.addLayout(actions)
    try:
        return dialog.exec() == QDialog.Accepted
    finally:
        dialog.deleteLater()


class ActivityCounts(QObject):
    def __init__(self, window, settings):
        super().__init__(window)
        self.window = window
        self.enabled = False
        self.reply = self.manager = None
        self.action = None
        self.day = None
        self.pending = QTimer(self, singleShot=True, interval=0)
        self.pending.timeout.connect(self._submit)
        if not getattr(window, "persist", True):
            return
        # Never inherit consent from a system-wide or organization fallback.
        if settings.organizationName() and settings.applicationName():
            self.store = QSettings(settings.format(), settings.scope(), settings.organizationName(),
                                   settings.applicationName(), self)
        else:
            self.store = QSettings(settings.fileName(), settings.format(), self)
        self.store.setFallbacksEnabled(False)
        self.watch = QFileSystemWatcher(self)
        self.watch.fileChanged.connect(self._settings_changed)
        self.watch.directoryChanged.connect(self._settings_changed)
        # Registry-backed settings have no file to watch. Recheck consent while
        # a request is outstanding, even if this window is in the background.
        self.in_flight = QTimer(self, interval=250)
        self.in_flight.timeout.connect(self._refresh)
        self._settings_changed()
        self._input = WindowInput(self)
        self._input.start(window)

    def _settings_changed(self):
        # QSettings can replace the file atomically. Reattach to its new inode,
        # or watch for first creation without writing an empty profile.
        path = Path(self.store.fileName())
        if path.is_absolute() and not self.watch.files():
            if path.is_file() and self.watch.addPath(str(path)):
                if self.watch.directories():
                    self.watch.removePaths(self.watch.directories())
            elif path.parent.is_dir() and not self.watch.directories():
                self.watch.addPath(str(path.parent))
        self._refresh()

    def add_to(self, menu):
        if not hasattr(self, "store"):
            return
        self.action = menu.addAction("Share daily activity")
        self.action.setCheckable(True)
        self.action.setChecked(self.enabled)
        self.action.setToolTip("Count this profile once on days you use DREN.")
        self.action.triggered.connect(self._toggle)
        menu.aboutToShow.connect(self._refresh)
        return self.action

    def _sync(self):
        self.store.sync()
        return self.store.status() == QSettings.NoError and self.store.isWritable()

    def _refresh(self):
        self.enabled = False
        try:
            if self._sync():
                value = self.store.value(OPT_IN)
                self.enabled = value is True or value == "true"
        except (ValueError, OSError, RuntimeError):
            pass
        if self.action:
            self.action.setChecked(self.enabled)
        if not self.enabled:
            self.pending.stop()
            if self.reply is not None:
                self.reply.abort()

    def _toggle(self, checked):
        self.action.setChecked(self.enabled)
        if checked and not _confirm(self.window):
            return
        self.enabled = False
        self.pending.stop()
        if self.reply is not None:
            self.reply.abort()
        try:
            self.store.setValue(OPT_IN, checked)
            if self._sync():
                self._refresh()
                return
        except (ValueError, RuntimeError, OSError):
            pass
        self.action.setChecked(False)
        QMessageBox.warning(self.window, "Daily activity",
                            "DREN couldn’t save this setting. Sharing is off in this window.")

    def _owns_window(self, top):
        if isinstance(top, QMenu):
            return False
        # Detached Live has a direct owner. Chat and Swarm have a controller.
        return (top is self.window or self.window.isAncestorOf(top)
                or getattr(top, "owner", None) is self.window
                or getattr(getattr(top, "controller", None), "owner", None) is self.window)

    def _foreground(self, target):
        return (isinstance(target, QWidget) and target.isVisible() and target.isActiveWindow()
                and QApplication.applicationState() == Qt.ApplicationActive
                and self._owns_window(target.window()))

    def eventFilter(self, target, event):
        kind = event.type()
        if kind != QEvent.WindowActivate and kind not in _INPUT:
            return False
        if isinstance(target, QWindow):
            active = QApplication.activeWindow()
            if active is None or active.windowHandle() is not target:
                return False
            target = active
        if (kind == QEvent.WindowActivate and isinstance(target, QWidget)
                and target.isWindow() and self._owns_window(target)):
            self._settings_changed()
        if (self.enabled and kind in _INPUT and event.spontaneous()
                and self.reply is None and not self.pending.isActive()
                and (self.day is None or _today() > self.day) and self._foreground(target)):
            self.pending.start()
        return False

    def _reserve(self, day):
        # Serialize the read/check/write across simultaneous app windows and
        # processes. The lock is separate from Qt's own settings write lock.
        directory = QStandardPaths.writableLocation(QStandardPaths.GenericConfigLocation)
        if not directory:
            return False
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(path / "dren-activity.lock"))
        if not lock.tryLock(0):
            return False
        try:
            self._refresh()
            if not self.enabled:
                return False
            if self.store.contains(LAST_DAY):
                self.day = date.fromisoformat(self.store.value(LAST_DAY))
                if self.day >= day:
                    return False
            # Reserve before dispatch. Never retry an ambiguous network failure.
            self.store.setValue(LAST_DAY, day.isoformat())
            # A different instance can opt out while this reservation commits.
            self._refresh()
            if not self.enabled or self.store.value(LAST_DAY) != day.isoformat():
                return False
            self.day = day
            return True
        finally:
            lock.unlock()

    def _submit(self):
        try:
            if not self.enabled or self.reply is not None or not self._reserve(_today()):
                return
            request = QNetworkRequest(QUrl(ENDPOINT))
            request.setHeader(QNetworkRequest.ContentTypeHeader, "text/plain")
            request.setRawHeader(b"User-Agent", b"DREN")
            request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.ManualRedirectPolicy)
            request.setAttribute(QNetworkRequest.CacheLoadControlAttribute, QNetworkRequest.AlwaysNetwork)
            request.setAttribute(QNetworkRequest.CacheSaveControlAttribute, False)
            for attr in (QNetworkRequest.CookieLoadControlAttribute, QNetworkRequest.CookieSaveControlAttribute,
                         QNetworkRequest.AuthenticationReuseAttribute):
                request.setAttribute(attr, QNetworkRequest.Manual)
            request.setTransferTimeout(5000)
            if self.manager is None:
                self.manager = QNetworkAccessManager(self)
            reply = self.reply = self.manager.post(request, b"app_active")
            reply.setReadBufferSize(1024)
            timeout = QTimer(reply, singleShot=True, interval=5000)
            timeout.timeout.connect(reply.abort)
            reply.finished.connect(self._finished)
            self.in_flight.start()
            timeout.start()
        except (OSError, ValueError, RuntimeError, TypeError):
            # Unusable storage, invalid dates or failed transport never interrupt Chat.
            return

    def _finished(self):
        self.in_flight.stop()
        if self.reply is not None:
            self.reply.deleteLater()
            self.reply = None
