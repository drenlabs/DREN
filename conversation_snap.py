# SPDX-License-Identifier: GPL-3.0-only
"""Visual snap targets and resize gestures for the live desktop conversations."""
from PySide6.QtCore import QEvent, QEasingCurve, QObject, QPoint, QRect, QRectF, QSize, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRegion
from PySide6.QtWidgets import QWidget

from conversation_position import DesktopPosition
from glass_theme import _alpha, _mix, theme
from live_position import _native_blur


SNAPS = ("snap-left", "snap-right")
DOCKS = ("left", "right")
DEFAULT_SIZE = QSize(420, 510)


def open_space(preferred, area, neighbors):
    """Choose the nearest free slot for a new icon or conversation."""
    rect = QRect(preferred)
    rect.moveLeft(max(area.left(), min(rect.left(), area.right() - rect.width() + 1)))
    rect.moveTop(max(area.top(), min(rect.top(), area.bottom() - rect.height() + 1)))
    nearby = [other for other in neighbors if area.intersects(other)]
    choices = [rect]
    for other in nearby:
        choices.extend((
            rect.translated(0, other.top() - 9 - rect.bottom()),
            rect.translated(other.left() - 9 - rect.right(), 0),
            rect.translated(other.right() + 9 - rect.left(), 0),
            rect.translated(0, other.bottom() + 9 - rect.top()),
        ))

    def cost(candidate):
        overlaps = [candidate.intersected(other) for other in nearby]
        return (sum(r.width()*r.height() for r in overlaps if r.isValid()),
                (candidate.topLeft() - rect.topLeft()).manhattanLength())

    return min((candidate for candidate in choices if area.contains(candidate)), key=cost, default=rect)


def screen_target(mode, area, width=0):
    """The odd pixel belongs to the right half, including on negative-origin outputs."""
    if mode == "full":
        return QRect(area)
    left = mode == "snap-left"
    half = area.width() // 2 if left else (area.width()+1) // 2
    size = max(1, min(area.width(), width or half))
    x = area.left() if left else area.right() - size + 1
    return QRect(x, area.y(), size, area.height())


def dock_target(mode, area, size):
    bounds = area.adjusted(8, 8, -8, -8)
    rect = QRect(QPoint(), size.boundedTo(bounds.size()))
    rect.moveBottom(bounds.bottom())
    if mode == "left":
        rect.moveLeft(bounds.left())
    else:
        rect.moveRight(bounds.right())
    return rect


def snap_mode(pos, bounds, frame, previous):
    """Prefer desktop edges over workspace edges, with hysteresis on the return trip."""
    def near(distance, target, threshold):
        return distance <= threshold + (10 if previous == target else 0)
    if near(pos.y() - bounds.top(), "full", 12):
        return "full"
    if near(pos.x() - bounds.left(), "snap-left", 12):
        return "snap-left"
    if near(bounds.right() - pos.x(), "snap-right", 12):
        return "snap-right"
    if frame and frame.top() <= pos.y() <= frame.bottom():
        for edge, x in (("left", frame.left()), ("right", frame.right())):
            if near(abs(pos.x()-x), edge, 30):
                return edge
    return ""


def resized(origin, delta, handle, bounds, minimum):
    """Keep the opposite edges fixed throughout a drag and across direction changes."""
    rect = QRect(origin)
    minimum = minimum.boundedTo(bounds.size())
    if "left" in handle:
        rect.setLeft(max(bounds.left(), min(rect.left()+delta.x(), rect.right()-minimum.width()+1)))
    elif "right" in handle:
        rect.setRight(min(bounds.right(), max(rect.right()+delta.x(), rect.left()+minimum.width()-1)))
    if "top" in handle:
        rect.setTop(max(bounds.top(), min(rect.top()+delta.y(), rect.bottom()-minimum.height()+1)))
    elif "bottom" in handle:
        rect.setBottom(min(bounds.bottom(), max(rect.bottom()+delta.y(), rect.top()+minimum.height()-1)))
    return rect


def _frost_region(size):
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size.width(), size.height()).adjusted(1, 1, -1, -1), 19, 19)
    return QRegion(path.toFillPolygon().toPolygon())


class SnapPreview(QWidget):
    """A non-interactive surface. Only the compositor can sample the desktop."""
    def __init__(self, controller, screen):
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                         Qt.NoDropShadowWindowHint | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.controller = controller
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.setScreen(screen)
        self.position = DesktopPosition(self, preview=True)
        self.blur = _native_blur(_frost_region) if self.position.shell else None
        self.reveal = QVariantAnimation(self)
        self.reveal.setStartValue(.35)
        self.reveal.setEndValue(1.)
        self.reveal.setDuration(145)
        self.reveal.setEasingCurve(QEasingCurve.OutCubic)
        self.reveal.valueChanged.connect(self._advance)
        self.progress = 1.
        controller.owner.destroyed.connect(self.deleteLater)

    def show_target(self, rect, screen):
        if self.isVisible() and self.position.rect() == rect:
            return
        self.reveal.stop()
        self.position.set_rect(rect, screen)
        self.position.finish_move()
        if self.blur:
            self.blur(self)
        self.progress = 1.
        if theme().motion and theme().intensity:
            self.progress = self.reveal.startValue()
            self.reveal.start()
        self.show()
        self.update()

    def _advance(self, progress):
        self.progress = progress
        self.update()

    def hideEvent(self, event):
        self.reveal.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        c = theme().colors
        accent = _mix(c["accent"], "#b894ff", .25)
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setOpacity(self.progress)
            rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            fill = QLinearGradient(rect.topLeft(), rect.bottomRight())
            fill.setColorAt(0, _alpha(_mix(accent, "white", .32), 106))
            fill.setColorAt(.48, _alpha(_mix(accent, c["field"], .3), 68))
            fill.setColorAt(1, _alpha(accent, 100))
            rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
            rim.setColorAt(0, QColor("#f7f2ff"))
            rim.setColorAt(.5, _alpha(accent, 208))
            rim.setColorAt(1, _alpha("#e4edff", 210))
            p.setPen(QPen(rim, 1.6))
            p.setBrush(fill)
            p.drawRoundedRect(rect, 19, 19)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(_alpha("white", 70), 1))
            p.drawRoundedRect(rect.adjusted(3, 3, -3, -3), 16, 16)


class EscapeGuard(QObject):
    """Catch Escape even if the composer or another DREN window owns keyboard focus."""
    def eventFilter(self, obj, event):
        if event.type() in (QEvent.ShortcutOverride, QEvent.KeyPress) and event.key() == Qt.Key_Escape:
            event.accept()
            if event.type() == QEvent.KeyPress:
                self.parent().abort_drag()
            return True
        return False


class ResizeHandle(QWidget):
    def __init__(self, parent, edge, controller):
        super().__init__(parent)
        self.edge = edge
        self.setAccessibleName("Resize " + edge)
        if edge in ("top-left", "bottom-right"):
            self.setCursor(Qt.SizeFDiagCursor)
        elif "-" in edge:
            self.setCursor(Qt.SizeBDiagCursor)
        else:
            self.setCursor(Qt.SizeHorCursor if edge in DOCKS else Qt.SizeVerCursor)
        self.installEventFilter(controller)

    def arrange(self, width, height, allowed):
        edge = self.edge
        corner = 14
        size = 6
        if "-" in edge:
            w = h = corner
        elif edge in DOCKS:
            w, h = size, height-2*corner
        else:
            w, h = width-2*corner, size
        x = 0 if "left" in edge else width-w if "right" in edge else corner
        y = 0 if "top" in edge else height-h if "bottom" in edge else corner
        self.setGeometry(x, y, w, h)
        self.setVisible(edge in allowed)
        self.raise_()

    def enterEvent(self, event):
        self.update()

    def leaveEvent(self, event):
        self.update()

    def paintEvent(self, event):
        if not self.underMouse():
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setBrush(_alpha(theme().colors["accent"], 160))
            p.setPen(Qt.NoPen)
            rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
            if self.width() > 60:
                rect.setWidth(56)
            if self.height() > 60:
                rect.setHeight(56)
            rect.moveCenter(QRectF(self.rect()).center())
            p.drawRoundedRect(rect, 5, 5)
