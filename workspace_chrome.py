# SPDX-License-Identifier: GPL-3.0-only
"""Shared presentation for the native file and browser workspaces."""
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QPushButton, QTabBar, QVBoxLayout, QWidget

from glass_theme import _mix, _rgba, theme
from motion_widgets import selection_motion
from popup_widgets import GlassReveal


def workspace_icon(kind):
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.transparent)
    with QPainter(pixmap) as p:
        p.scale(2, 2)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(theme().colors["ink"]), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if kind == "web":
            p.drawEllipse(QRectF(3.5, 3.5, 17, 17))
            p.drawEllipse(QRectF(8, 3.5, 8, 17))
            p.drawLine(4, 12, 20, 12)
        elif kind == "tabs":
            p.drawRoundedRect(QRectF(3, 7, 14, 14), 3, 3)
            p.drawPolyline([QPointF(7, 4), QPointF(7, 3), QPointF(20, 3),
                            QPointF(21, 4), QPointF(21, 16)])
        elif kind == "folder":
            path = QPainterPath(QPointF(5, 5))
            for x, y in ((10, 5), (12, 7), (19, 7)):
                path.lineTo(x, y)
            path.quadTo(21, 7, 21, 9)
            path.lineTo(21, 17)
            path.quadTo(21, 19, 19, 19)
            path.lineTo(5, 19)
            path.quadTo(3, 19, 3, 17)
            path.lineTo(3, 7)
            path.quadTo(3, 5, 5, 5)
            p.drawPath(path)
            p.drawLine(3, 10, 21, 10)
        elif kind == "search":
            p.drawEllipse(QRectF(4, 4, 12.5, 12.5))
            p.drawLine(15, 15, 20, 20)
        elif kind == "arrow":
            p.drawLine(5, 12, 19, 12)
            p.drawPolyline([QPointF(13, 6), QPointF(19, 12), QPointF(13, 18)])
        elif kind == "close":
            p.drawLine(6, 6, 18, 18)
            p.drawLine(6, 18, 18, 6)
        elif kind == "code":
            p.drawPolyline([QPointF(7, 7), QPointF(2, 12), QPointF(7, 17)])
            p.drawLine(14, 4, 10, 20)
            p.drawPolyline([QPointF(17, 7), QPointF(22, 12), QPointF(17, 17)])
        else:
            path = QPainterPath(QPointF(6, 3))
            for x, y in ((14, 3), (19, 8), (19, 21), (6, 21), (6, 3)):
                path.lineTo(x, y)
            p.drawPath(path)
            p.drawPolyline([QPointF(14, 3), QPointF(14, 8), QPointF(19, 8)])
            p.drawLine(9, 13, 16, 13)
            p.drawLine(9, 16, 14, 16)
    pixmap.setDevicePixelRatio(2)
    return QIcon(pixmap)


def workspace_style():
    c = theme().colors
    canvas = _mix("#17171c", c["field"], .35)
    chrome = _mix("#232327", c["raised"], .38)
    line = _rgba(c["ink"], 30)
    level = theme().intensity
    glass = c.get("glass_start", c["raised"])
    return f"""
    QTabWidget#WorkTabs {{ background: {chrome}; border: 1px solid {line}; border-radius: 13px; }}
    QTabWidget#WorkTabs::pane {{ background: {canvas}; border: none; border-top: 1px solid {line}; margin-top: 0; }}
    QTabWidget#WorkTabs::tab-bar {{ alignment: left; }}
    QTabBar#WorkStrip {{ background: transparent; border: none; }}
    QTabBar#WorkStrip::tab {{ background: transparent; color: {c['muted']}; border: none; border-radius: 9px;
       padding: 7px 5px; margin: 3px 1px; min-width: 20px; }}
    QTabBar#WorkStrip::tab:hover {{ background: {_rgba(c['ink'], 13)}; color: {c['ink']}; }}
    QTabBar#WorkStrip::tab:selected {{ background: {_rgba(c['ink'], 22)}; color: {c['ink']}; }}
    QTabBar#WorkStrip::tear {{ width: 0; border: none; }}
    QTabBar#WorkStrip QToolButton {{ background: {chrome}; padding: 0; margin: 0;
       min-height: 0; border: none; border-radius: 5px; }}
    QTabBar#WorkStrip QToolButton:hover {{ background: {_mix(chrome, c['ink'], .12)}; }}
    QWidget#FileSurface {{ background: {canvas}; border: none; }}
    QFrame#BrowserSurface {{
       background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
           stop:0 {_mix(canvas, glass, .35*level)}, stop:.52 {_mix(canvas, c['raised'], .25*level)},
           stop:1 {_mix(canvas, c['field'], .65*level)});
       border: 1px solid {_rgba(c['tint'], 42*level)}; border-radius: 16px;
    }}
    QTextBrowser#FileReading, QPlainTextEdit#FileSource {{ background: {canvas}; color: {c['ink']};
       border: none; padding: 2px 3px; selection-background-color: {c['selection']}; }}
    QLineEdit#WorkspaceAddress {{ background: {_mix(chrome, c['field'], .55*level)};
       border: 1px solid {line}; border-radius: 14px;
       padding: 4px 10px; color: {c['ink']}; min-height: 18px; }}
    QLineEdit#WorkspaceAddress:focus {{ border-color: {_rgba(c['tint'], 150)}; }}
    QLineEdit#WorkspaceAddress QToolButton {{ padding: 0; min-height: 0; border: none; background: transparent; }}
    QToolButton#WorkspaceStructure:checked {{ background: {_rgba(c['tint'], 42)}; }}
    QWidget#WorkspaceStart QLineEdit#WorkspaceAddress {{
       padding: 9px 8px; min-height: 26px; border-radius: 22px;
       background: {_mix(chrome, c['raised'], .4*level)};
    }}
    QPushButton#WorkspaceFiles {{ background: {_rgba(c['ink'], 12)}; border: 1px solid {line};
       padding: 7px 14px; border-radius: 15px; color: {c['ink']}; }}
    QPushButton#WorkspaceFiles:hover, QPushButton#WorkspaceFiles:focus {{
       background: {_rgba(c['tint'], 30)}; border-color: {_rgba(c['tint'], 140)}; }}
    """


class WorkspaceStart(QWidget):
    """Native New tab surface. The address control follows the first navigation."""
    files_requested = Signal()
    files_dropped = Signal(list)

    def __init__(self, address):
        super().__init__()
        self.setObjectName("WorkspaceStart")
        self.setAcceptDrops(True)
        self.address = address
        self.address.setAcceptDrops(False)
        self.search = address.addAction(workspace_icon("search"), QLineEdit.LeadingPosition)
        self.search.triggered.connect(lambda: address.setFocus())
        self.search.setToolTip("Focus address")
        self.go = address.addAction(workspace_icon("arrow"), QLineEdit.TrailingPosition)
        self.go.setToolTip("Go")
        self.go.triggered.connect(lambda: address.returnPressed.emit())
        self.files = QPushButton("Open files")
        self.files.setObjectName("WorkspaceFiles")
        self.files.setIconSize(QSize(18, 18))
        self.files.setToolTip("Preview local files in tabs. You can also drop files here.")
        self.files.setCursor(Qt.PointingHandCursor)
        self.files.clicked.connect(self.files_requested)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 0, 8, 0)
        center = QWidget()
        center.setMaximumWidth(490)
        row.addWidget(center, 1)
        layout = QVBoxLayout(center)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        layout.addStretch(2)
        layout.addWidget(address)
        layout.addWidget(self.files, 0, Qt.AlignHCenter)
        layout.addStretch(3)
        theme().material_applied.connect(self._refresh_icons)
        self._refresh_icons()

    def _refresh_icons(self):
        self.search.setIcon(workspace_icon("search"))
        self.go.setIcon(workspace_icon("arrow"))
        self.files.setIcon(workspace_icon("folder"))

    def release_address(self):
        self.address.setAcceptDrops(True)
        self.address.removeAction(self.search)
        self.address.removeAction(self.go)
        self.search.deleteLater()
        self.go.deleteLater()

    @staticmethod
    def _paths(event):
        urls = event.mimeData().urls()
        if urls and all(url.isLocalFile() and not url.host() for url in urls):
            return [url.toLocalFile() for url in urls]
        return []

    def dragEnterEvent(self, event):
        if self._paths(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = self._paths(event)
        if paths:
            event.setDropAction(Qt.CopyAction)
            event.accept()
            self.files_dropped.emit(paths)


class WorkspaceEntry(QObject):
    """Slide inside the existing split. Never resize or filter a live web page."""
    def __init__(self, tabs):
        super().__init__(tabs)
        self.tabs = tabs
        self.target = None
        self.whole = False
        self.deferred = False
        self.pending = QTimer(self, singleShot=True)
        self.pending.timeout.connect(self._start)
        self.motion = selection_motion(self)
        self.motion.setStartValue(0.)
        self.motion.setEndValue(1.)
        self.motion.valueChanged.connect(self._frame)
        self.motion.finished.connect(self.finish)
        theme().changed.connect(self.finish)
        tabs.installEventFilter(self)
        tabs.currentChanged.connect(self._selection_changed)

    def _selection_changed(self):
        # During the initial split the new tab may still be getting inserted.
        if not (self.whole and self.pending.isActive()):
            self.finish()

    def request(self, *, whole=False):
        # A single action can open the split, add a tab and enter full view.
        # Wait for that layout pass, then use its final size for every frame.
        self.whole = whole or (self.pending.isActive() and self.whole)
        self.settle_active()
        if theme().motion and theme().intensity > 0:
            # Qt can paint the settled layout before a zero timer fires.
            if self.tabs.updatesEnabled():
                self.tabs.setUpdatesEnabled(False)
                self.deferred = True
            self.pending.start(0)

    def _resume_updates(self):
        if self.deferred:
            self.deferred = False
            self.tabs.setUpdatesEnabled(True)

    def _start(self):
        self._resume_updates()
        pane = self.tabs.currentWidget()
        if pane is None or not pane.isVisible() or self.tabs.window().isMinimized():
            return
        from local_browser import LocalBrowserPane

        self.target = self.tabs if self.whole else pane
        self.origin = self.target.pos()
        self.distance = min(340, self.target.width() * (.64 if self.whole else .32))
        self.effect = None
        # File previews also have a page attribute (their page-number control).
        if not isinstance(pane, LocalBrowserPane) or pane.page is None:
            # Move the painted surface instead of fighting layout passes.
            self.effect = GlassReveal()
            self.effect.slide_from_right = self.distance
            self.target.setGraphicsEffect(self.effect)
        self.motion.setCurrentTime(0)
        self.motion.setDuration(270 if self.whole else 220)
        self._frame(0.)
        self.motion.start()

    def _frame(self, progress):
        if self.effect is not None:
            self.effect.setOpacity(.12 + .88 * progress)
        else:
            self.target.move(self.origin.x() + round(self.distance * (1. - progress)), self.origin.y())

    def settle_active(self):
        if self.target is not None:
            self.finish()

    def finish(self):
        self.pending.stop()
        self._resume_updates()
        self.motion.stop()
        if self.target is not None:
            if self.effect is not None:
                self.target.setGraphicsEffect(None)
                self.effect = None
            else:
                self.target.move(self.origin)
            self.target = None

    def eventFilter(self, watched, event):
        resizing = event.type() == QEvent.Resize and self.target is not None and self.motion.currentTime() > 0
        if event.type() == QEvent.Hide or resizing:
            self.finish()
        return False


class WorkspaceTabBar(QTabBar):
    """Keep Qt's tab dragging, scrolling and keyboard controls beneath a moving underline."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WorkStrip")
        self.setExpanding(False)
        self._mark = QRectF()
        self._motion = selection_motion(self)
        self._motion.valueChanged.connect(self._advance)
        self.currentChanged.connect(self._select)
        self.tabMoved.connect(lambda *_: self._motion.stop())
        theme().changed.connect(self._reset)

    def tabSizeHint(self, index):
        size = super().tabSizeHint(index)
        # Leave room for both the file icon and the always-visible close button.
        size.setWidth(min(232, size.width() + 12))
        return size

    def _reset(self):
        self._motion.stop()
        self.update()

    def _advance(self, value):
        self._mark = value
        self.update()

    def _target(self):
        rect = self.tabRect(self.currentIndex())
        return QRectF(rect.left() + 8, rect.bottom() - 2, max(0, rect.width() - 16), 2)

    def _select(self, index):
        self._motion.stop()
        if index >= 0 and self.isVisible() and theme().motion and theme().intensity and not self._mark.isEmpty():
            self._motion.setStartValue(self._mark)
            self._motion.setEndValue(self._target())
            self._motion.start()
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.currentIndex() < 0:
            return
        if self._motion.state() != self._motion.State.Running:
            self._mark = self._target()
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(theme().colors["tint"]))
            painter.drawRoundedRect(self._mark, 1, 1)
