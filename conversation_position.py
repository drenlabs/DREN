# SPDX-License-Identifier: GPL-3.0-only
"""Logical desktop coordinates for independent Chat and Swarm surfaces."""
import os
from time import monotonic

from PySide6.QtCore import (QMargins, QObject, QPoint, QRect, QSortFilterProxyModel,
                            Qt, QTimer, QUrl, Signal)
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid

from live_position import layer_shell


def _kde_frames():
    """Track DREN's frame when Wayland omits the main window's global origin."""
    app = QGuiApplication.instance()
    if hasattr(app, "_dren_frames"):
        return app._dren_frames
    app._dren_frames = None
    if "KDE" not in os.environ.get("XDG_CURRENT_DESKTOP", "").upper().split(":"):
        return None
    try:
        from PySide6.QtQml import QQmlComponent, QQmlEngine
    except ImportError:
        return None
    engine = QQmlEngine(app)
    component = QQmlComponent(engine)
    component.setData(b"""
        import QtQuick
        import org.kde.taskmanager as TM
        TM.TasksModel { groupMode: TM.TasksModel.GroupDisabled }
    """, QUrl())
    model = component.create() if component.isReady() else None
    if model is not None:
        model.setParent(engine)
        roles = {bytes(name): role for role, name in model.roleNames().items()}
        if b"AppPid" in roles and b"Geometry" in roles:
            own = QSortFilterProxyModel(engine)
            own.setFilterRole(roles[b"AppPid"])
            own.setFilterRegularExpression(f"^{os.getpid()}$")
            own.setSourceModel(model)
            app._dren_frames = engine, own, roles
            return app._dren_frames
    engine.deleteLater()
    return None


def _owner_value(window, role):
    frames = _kde_frames()
    if not frames:
        return None
    _, model, roles = frames
    if role in roles:
        for row in range(model.rowCount()):
            index = model.index(row, 0)
            if index.data() == window.windowTitle():
                return index.data(roles[role])
    return None


def owner_minimized(owner):
    """Qt can forget the minimized state on Wayland after the next configure."""
    window = owner.window()
    return window.isMinimized() or (QGuiApplication.platformName().startswith("wayland")
                                    and bool(_owner_value(window, b"IsMinimized")))


def owner_rect(owner):
    """DREN's outer frame in logical desktop pixels for edge docking."""
    window = owner.window()
    frame = window.frameGeometry()
    if not QGuiApplication.platformName().startswith("wayland"):
        return frame
    rect = _owner_value(window, b"Geometry")
    if isinstance(rect, QRect) and rect.isValid():
        return rect
    screen = window.screen()
    if screen and (window.isMaximized() or window.isFullScreen()):
        return screen.geometry() if window.isFullScreen() else screen.availableGeometry()
    return frame


def _corner_area(output, anchor, first, last):
    """Convert two compositor-constrained popup frames to desktop coordinates."""
    if not first.isValid() or not last.isValid():
        return QRect()
    area = QRect(first.topLeft(), last.bottomRight()).translated(output.topLeft() - anchor)
    if (not output.contains(area) or area.width() <= output.width() // 2
            or area.height() <= output.height() // 2):
        return QRect()
    return area


def _transparent_window(screen, parent=None):
    kind = Qt.ToolTip if parent else Qt.Tool
    widget = QWidget(parent, kind | Qt.FramelessWindowHint | Qt.WindowTransparentForInput |
                     Qt.WindowDoesNotAcceptFocus | Qt.NoDropShadowWindowHint)
    widget.setAttribute(Qt.WA_ShowWithoutActivating)
    widget.setAttribute(Qt.WA_TransparentForMouseEvents)
    widget.setAttribute(Qt.WA_TranslucentBackground)
    widget.setAttribute(Qt.WA_QuitOnClose, False)
    widget.setScreen(screen)
    return widget


class _PanelArea(QObject):
    """One asynchronous measurement per output, shared across floating windows."""

    changed = Signal(object)

    def __init__(self, screen):
        super().__init__(screen)
        self.area = QRect()
        self.anchor = None
        self.corners = None
        self.next_request = 0.
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self._step)
        screen.destroyed.connect(self._clear)
        screen.geometryChanged.connect(self._clear)
        screen.availableGeometryChanged.connect(self._clear)

    def _discard_windows(self):
        self.timer.stop()
        # On application exit Qt may destroy the top-level layer before
        # announcing that its QScreen is going away.
        anchor = self.anchor
        self.anchor = self.corners = None
        if anchor is not None and isValid(anchor):
            anchor.hide()
            anchor.deleteLater()

    def _clear(self):
        self._discard_windows()
        self.area = QRect()
        self.next_request = 0.

    def request(self):
        # Layer reservations can change without a QScreen signal. Refresh on
        # interaction, coalescing repeated presses without an idle poller.
        screen = self.parent()
        if (self.timer.isActive() or screen.availableGeometry() != screen.geometry()
                or monotonic() < self.next_request):
            return
        self.next_request = monotonic() + 2
        self.timer.start(0)

    def _map_anchor(self, screen):
        # A layer at output origin gives us a known coordinate system.
        self.anchor = _transparent_window(screen)
        self.anchor.resize(8, 8)
        shell = layer_shell(self.anchor, screen)
        if shell is None:
            self._discard_windows()
            return
        shell.setProperty("scope", "dren-work-area")
        shell.setProperty("screen", screen)
        shell.setProperty("layer", 3)
        shell.setProperty("anchors", 1 | 4)
        shell.setProperty("exclusionZone", -1)
        shell.setProperty("activateOnShow", False)
        shell.setProperty("keyboardInteractivity", 0)
        self.anchor.show()
        self.deadline = monotonic() + .25
        self.timer.start(16)

    def _map_corners(self, screen):
        # KWin slides non-grabbing xdg popups back inside the usable area
        # and reports the corrected positions relative to the mapped layer.
        bounds = screen.geometry()
        self.corners = [_transparent_window(screen, self.anchor) for _ in range(2)]
        for popup, point in zip(self.corners, (QPoint(-4, -4), bounds.bottomRight() - bounds.topLeft())):
            popup.resize(16, 16)
            popup.move(self.anchor.pos() + point)
            popup.show()

    def _step(self):
        screen = self.parent()
        if screen not in QGuiApplication.screens():
            self._clear()
            return
        if self.anchor is None:
            self._map_anchor(screen)
            return
        area = QRect()
        # Mixed-DPI outputs may change the anchor's scale at first exposure.
        if self.corners is None:
            if self.anchor.windowHandle().isExposed():
                self._map_corners(screen)
        elif all(w.windowHandle() and w.windowHandle().isExposed() for w in self.corners):
            first, last = self.corners
            area = _corner_area(screen.geometry(), self.anchor.pos(), first.geometry(), last.geometry())
        if not area.isValid() and monotonic() < self.deadline:
            self.timer.start(16)
            return
        self._discard_windows()
        if area.isValid() and area != self.area:
            self.area = area
            self.changed.emit(screen)


def watch_panel_area(screen, callback):
    # Qt may recreate a secondary screen's Python wrapper between gestures.
    measurement = screen.findChild(_PanelArea) or _PanelArea(screen)
    measurement.changed.connect(callback)
    measurement.request()


def refresh_panel_areas():
    for screen in QGuiApplication.screens():
        measurement = screen.findChild(_PanelArea)
        if measurement is not None:
            measurement.request()


def work_area(screen, owner=None):
    """Prefer desktop-reported bounds, then KWin's constrained popup area."""
    bounds = screen.availableGeometry()
    if bounds != screen.geometry() or not QGuiApplication.platformName().startswith("wayland"):
        return bounds
    if (owner is not None and owner.screen() is screen and owner.isMaximized()
            and not owner.isFullScreen()):
        frame = _owner_value(owner, b"Geometry")
        if isinstance(frame, QRect) and frame.isValid() and bounds.contains(frame):
            return frame
    # Plasma can omit panel struts from QScreen. Its task model supplies
    # numerical maximized frame bounds even when DREN itself is minimized.
    # Avoid creating a maximized probe that would steal focus on KWin.
    frames = _kde_frames()
    if frames:
        _, own, roles = frames
        if b"IsMaximized" in roles and b"IsFullScreen" in roles:
            tasks = own.sourceModel()
            for row in range(tasks.rowCount()):
                item = tasks.index(row, 0)
                if not item.data(roles[b"IsMaximized"]) or item.data(roles[b"IsFullScreen"]):
                    continue
                frame = item.data(roles[b"Geometry"])
                if (isinstance(frame, QRect) and bounds.contains(frame)
                        and frame.width() > bounds.width() // 2 and frame.height() > bounds.height() // 2):
                    return frame
    measured = screen.findChild(_PanelArea)
    if isinstance(measured, _PanelArea) and measured.area.isValid() and bounds.contains(measured.area):
        return QRect(measured.area)
    return bounds


class DesktopPosition:
    """Set up once before show, keeping the same live widget across moves."""

    owner_rect = staticmethod(owner_rect)
    owner_minimized = staticmethod(owner_minimized)

    def __init__(self, window, *, preview=False):
        self.window = window
        self._origin = window.pos()
        self._screen = self._target = window.screen()
        self.shell = layer_shell(window, self._screen)
        if self.shell is not None:
            # A layer is tied to an output at map time. Absolute margins use
            # the *output* origin, even if panels reduce the available area.
            self.shell.setProperty("scope", "dren-snap-preview" if preview else "dren-conversation")
            self.shell.setProperty("screen", self._screen)
            self.shell.setProperty("layer", 2 if preview else 3)
            self.shell.setProperty("anchors", 1 | 4)  # top left
            self.shell.setProperty("exclusionZone", -1)
            self.shell.setProperty("activateOnShow", False)
            self.shell.setProperty("keyboardInteractivity", 0 if preview else 2)
            _kde_frames()  # compositor publishes the task model asynchronously

    def rect(self):
        if self.shell is None:
            return self.window.geometry()
        return QRect(self._origin, self.window.size())

    def pointer(self, event, watched=None):
        if self.shell is None:
            return event.globalPosition().toPoint()
        if watched is None:
            offset = event.scenePosition().toPoint()
        else:
            offset = watched.mapTo(self.window, event.position().toPoint())
        return self._origin + offset

    def set_rect(self, rect, screen, bounds=None):
        screens = QGuiApplication.screens()
        if screen not in screens:
            screen = QGuiApplication.screenAt(rect.center()) or QGuiApplication.primaryScreen()
            bounds = None
        if not screen:
            return
        if bounds is None:
            bounds = work_area(screen, self.window.controller.owner)
        size = rect.size().boundedTo(bounds.size())
        origin = QPoint(max(bounds.x(), min(rect.x(), bounds.right() - size.width() + 1)),
                        max(bounds.y(), min(rect.y(), bounds.bottom() - size.height() + 1)))
        if self.shell is None:
            self.window.setGeometry(QRect(origin, size))
            return
        self._origin = origin
        self._target = screen
        self.window.resize(size)
        # Unmapping while the button is down loses the implicit mouse grab.
        # Drag across the seam using margins until the pointer is released.
        # The release event clears mouseButtons() *before* the controller
        # commits. Remapping here would deliver Hide and abort that drag.
        if self._screen is not screen and (self._screen not in screens or not self.window.isVisible()
                                           or not self.window.controller._drag):
            self.finish_move()
        else:
            self._set_margins()

    def _set_margins(self):
        delta = self._origin - self._screen.geometry().topLeft()
        self.shell.setProperty("margins", QMargins(delta.x(), delta.y(), 0, 0))
        self.window.update()

    def finish_move(self):
        if self.shell is None or self._target is self._screen:
            return
        if self._target not in QGuiApplication.screens():
            return
        visible = self.window.isVisible()
        if visible:
            self.window.hide()
        self._screen = self._target
        self.window.setScreen(self._screen)
        self.shell.setProperty("screen", self._screen)
        self._set_margins()
        if visible:
            self.window.show()
