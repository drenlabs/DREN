# SPDX-License-Identifier: GPL-3.0-only
"""Place Live surfaces via KDE's optional Wayland layer shell."""
import os

from PySide6.QtCore import QEvent, QMargins, QObject, QPoint, QRectF, QUrl
from PySide6.QtGui import QGuiApplication, QPainterPath, QRegion


_TOP = 1
_LEFT = 4


def _blur_region(size):
    """Match the two painted surfaces, leaving the gutter and shadows clear."""
    def rounded(rect, radius):
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        return QRegion(path.toFillPolygon().toPolygon())

    width, height = size.width() - 10, size.height()
    if width <= 0 or height < 56:
        return QRegion()
    if height == 94 and width == 134:
        return rounded(QRectF(49, 5, 46, 46), 23).united(rounded(QRectF(5, 55, width, 34), 17))
    region = rounded(QRectF(5, 5, width, 46), 23)
    if height > 70:
        region = region.united(rounded(QRectF(5, 59, width, height - 64), 21))
    return region


def _native_blur(region_builder=_blur_region):
    # The KDE QML module does not expose KWindowEffects. Bind only the exact
    # KF6 overload already loaded by Qt, never load a second Qt/KDE runtime.
    try:
        import ctypes
        from shiboken6 import getCppPointer, isValid
        lib = ctypes.CDLL("libKF6WindowSystem.so.6", mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        enable = lib._ZN14KWindowEffects16enableBlurBehindEP7QWindowbRK7QRegion
        enable.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_void_p]
        enable.restype = None
    except (ImportError, OSError, AttributeError):
        return None

    def apply(dialog):
        window = dialog.windowHandle()
        region = region_builder(dialog.size())
        # Empty regions mean whole-window blur. KF6 retains the requested
        # region until Wayland announces support or the QWindow is destroyed.
        if window is not None and isValid(window) and not region.isEmpty():
            enable(getCppPointer(window)[0], True, getCppPointer(region)[0])

    return apply


class _PanelAnchor(QObject):
    def __init__(self, dialog, screen, shell):
        super().__init__(dialog)
        self.dialog = dialog
        self.screen = screen
        self.shell = shell
        self._offset = None
        self._blur = _native_blur()
        if self._blur:
            self._blur(dialog)
        self._align()
        dialog.installEventFilter(self)
        screen.availableGeometryChanged.connect(self._align)

    def logical_position(self):
        # Wayland leaves QWindow.pos() unrelated to the actual layer position.
        bounds = self.screen.availableGeometry()
        dx = max(0, bounds.width() - self.dialog.width())
        dy = max(0, bounds.height() - self.dialog.height())
        offset = self._offset if self._offset is not None else QPoint(dx // 2, 16)
        return bounds.topLeft() + QPoint(max(0, min(dx, offset.x())), max(0, min(dy, offset.y())))

    def move_to(self, top_left):
        self._offset = top_left - self.screen.availableGeometry().topLeft()
        self._align()

    def _align(self):
        offset = self.logical_position() - self.screen.availableGeometry().topLeft()
        # A single top anchor keeps the pill centered through size changes.
        # Once dragged, specify both axes using the top and left margins.
        centered = self._offset is None
        self.shell.setProperty("anchors", _TOP if centered else _TOP | _LEFT)
        self.shell.setProperty("margins", QMargins(0 if centered else offset.x(), offset.y(), 0, 0))
        self.dialog.update()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Resize:
            if self._blur:
                self._blur(watched)
            self._align()
        return False


def layer_shell(dialog, screen):
    """Get the optional per-window Wayland interface before show()."""
    desktops = os.environ.get("XDG_CURRENT_DESKTOP", "").upper().split(":")
    if (not QGuiApplication.platformName().startswith("wayland") or "KDE" not in desktops
            or dialog.isVisible() or screen is None):
        return None
    try:
        from PySide6.QtQml import QQmlComponent, QQmlEngine
    except ImportError:
        return None

    # The QML plugin exposes LayerShellQt's attached properties for a QWindow.
    # This leaves the process-wide Wayland shell unchanged.
    engine = QQmlEngine(dialog)
    component = QQmlComponent(engine)
    component.setData(b"""
        import QtQml
        import org.kde.layershell 1.0 as LS
        QtObject { property var shell: liveWindow.LS.Window }
    """, QUrl())
    if not component.isReady():
        engine.deleteLater()
        return None
    dialog.winId()
    engine.rootContext().setContextProperty("liveWindow", dialog.windowHandle())
    bridge = component.create()
    if bridge is None:
        engine.deleteLater()
        return None
    bridge.setParent(engine)
    shell = bridge.property("shell")
    if shell is None:
        engine.deleteLater()
    return shell


def attach_panel(dialog, screen):
    """Attach before show(). Other desktops retain normal Qt window placement."""
    shell = layer_shell(dialog, screen)
    if shell is None:
        return None
    shell.setProperty("scope", "dren-live")
    shell.setProperty("screen", screen)
    shell.setProperty("layer", 3)  # LayerOverlay, also above full-screen workspaces
    shell.setProperty("activateOnShow", False)
    shell.setProperty("keyboardInteractivity", 2)  # KeyboardInteractivityOnDemand
    shell.setProperty("exclusionZone", 0)
    return _PanelAnchor(dialog, screen, shell)
