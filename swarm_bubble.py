# SPDX-License-Identifier: GPL-3.0-only
"""Movable restore button for a conversation beside the workspace."""
from time import monotonic

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QAbstractButton, QApplication

from glass_theme import PINK, _alpha, _mix, theme
from sidebar_widgets import _paint_symbol
from swarm_chat_widgets import _paint_swarm_mark


class SwarmBubble(QAbstractButton):
    SIDE = 46

    def __init__(self, parent, *, chat=False):
        super().__init__(parent)
        self.chat = chat
        self.placement = QPointF(0. if chat else 1., 1.)
        self._area = QRect()
        self._press = None
        self._dragging = False
        self._busy = False
        self._attention = False
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("Restore chat" if chat else "Restore Agent Swarm")
        self.set_activity("", False, False)
        theme().register(self)

    def set_activity(self, caption: str, running: bool, needs_attention: bool):
        self._attention = needs_attention
        busy = running and not needs_attention
        if busy != self._busy:
            self._busy = busy
            state = theme()
            if busy:
                state.animated.add(self)
            else:
                state.animated.discard(self)
            state.wake()
        status = caption.strip() or ("Needs attention" if needs_attention else "Running" if running else "")
        hint = "Click to open Chat." if self.chat else "Click to open Agent Swarm."
        hint += " Drag to an edge to snap. Right-click for options."
        self.setToolTip(f"{hint}\n{status}" if status else hint)
        controls = "Move with arrow keys. Enter opens the conversation. Shift+F10 opens window options."
        self.setAccessibleDescription(f"{controls} {status}".rstrip())
        self.update()

    def sizeHint(self):
        return QSize(self.SIDE, self.SIDE)

    def target_rect(self, area: QRect) -> QRect:
        side = max(0, min(self.SIDE, area.width(), area.height()))
        x = round((area.width() - side) * self.placement.x())
        y = round((area.height() - side) * self.placement.y())
        return QRect(area.x() + x, area.y() + y, side, side)

    def arrange(self, area: QRect):
        if self._area != area:
            self._cancel_press()
            self._area = QRect(area)
        if not self._dragging:
            self.setGeometry(self.target_rect(area))

    def _place(self, pos, *, commit=True, snap=False):
        offset = pos - self._area.topLeft()

        def bound(value, travel):
            margin = min(self.SIDE // 4, travel // 4) if snap else 0
            if value <= margin:
                return 0
            if value >= travel - margin:
                return travel
            return value

        dx = max(0, self._area.width() - self.width())
        dy = max(0, self._area.height() - self.height())
        x, y = bound(offset.x(), dx), bound(offset.y(), dy)
        self.move(self._area.topLeft() + QPoint(x, y))
        if commit:
            if dx:
                self.placement.setX(x / dx)
            if dy:
                self.placement.setY(y / dy)

    def _cancel_press(self):
        if self._press is not None:
            self._press = None
            self._dragging = False
            self.setDown(False)
            self.setCursor(Qt.PointingHandCursor)
            self.setGeometry(self.target_rect(self._area))

    def event(self, event):
        if event.type() in (QEvent.UngrabMouse, QEvent.WindowDeactivate, QEvent.Hide):
            self._cancel_press()
        elif event.type() in (QEvent.Enter, QEvent.Leave):
            self.update()
        return super().event(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._press = event.globalPosition().toPoint()
            self._origin = self.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press is None:
            return
        delta = event.globalPosition().toPoint() - self._press
        if not self._dragging and delta.manhattanLength() >= QApplication.startDragDistance():
            self._dragging = True
            self.setDown(False)
            self.setCursor(Qt.ClosedHandCursor)
        if self._dragging:
            self._place(self._origin + delta, commit=False)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._press is not None and event.button() == Qt.LeftButton:
            delta = event.globalPosition().toPoint() - self._press
            self._press = None
            if self._dragging or delta.manhattanLength() >= QApplication.startDragDistance():
                self._dragging = False
                self.setDown(False)
                self.setCursor(Qt.PointingHandCursor)
                self._place(self._origin + delta, snap=True)
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton:
            event.accept()

    def keyPressEvent(self, event):
        steps = {Qt.Key_Left: QPoint(-24, 0), Qt.Key_Right: QPoint(24, 0),
                 Qt.Key_Up: QPoint(0, -24), Qt.Key_Down: QPoint(0, 24)}
        if self._press is not None and event.key() == Qt.Key_Escape:
            self._cancel_press()
        elif event.key() in steps:
            self._cancel_press()
            self._place(self.pos() + steps[event.key()])
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if not event.isAutoRepeat():
                self.click()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        self.paint_icon(self)

    def paint_icon(self, canvas):
        """Draw the same live activity indicator on the button or its drag surface."""
        state = theme()
        strength = state.intensity
        with QPainter(canvas) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.scale(canvas.width() / self.SIDE, canvas.height() / self.SIDE)
            shadow = QRadialGradient(23, 23, 23)
            shadow.setColorAt(.84, QColor(9, 4, 18, 155))
            shadow.setColorAt(1, QColor(9, 4, 18, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(shadow)
            p.drawEllipse(QRectF(0, 0, 46, 46))

            face = QRectF(3, 2, 40, 40)
            if self.isDown():
                face.adjust(1, 1, -1, -1)
            lit = self.underMouse() or self._dragging or canvas is not self
            base = _mix(state.colors["field"], "#180f27", .65)
            glass = QLinearGradient(13, 5, 33, 39)
            glass.setColorAt(0, _alpha(_mix(base, "#ffdaef", (.37 if lit else .28) * strength), 248))
            glass.setColorAt(.39, _alpha(base, 255 - 16 * strength))
            glass.setColorAt(.76, _alpha(base, 255 - 8 * strength))
            glass.setColorAt(1, QColor(_mix(base, PINK, .26 * strength)))
            rim = QLinearGradient(9, 8, 37, 36)
            rim.setColorAt(0, QColor("#ffe6fc"))
            rim.setColorAt(.56, QColor("#d79adc" if lit else "#8a698f"))
            rim.setColorAt(1, QColor("#ffadf0"))
            p.setPen(QPen(rim, 1.25))
            p.setBrush(glass)
            p.drawEllipse(face)
            p.setBrush(Qt.NoBrush)
            if self.hasFocus():
                p.setPen(QPen(QColor("#ffebfc"), 1.6))
                p.drawEllipse(face.adjusted(2.4, 2.4, -2.4, -2.4))

            p.save()
            size = 25 if self.isDown() else 27
            if self.chat:
                _paint_symbol(p, "chat", QRectF(23 - size / 2, 22 - size / 2, size, size), QColor("#fff0fb"))
            else:
                p.translate(22 - size / 2, 22.5 - size / 2)
                _paint_swarm_mark(p, size, QColor(PINK))
            p.restore()
            if self._busy:
                angle = 90 - (monotonic() * 210 % 360 if state.motion and strength else 0)
                p.setPen(QPen(QColor(PINK), 3, Qt.SolidLine, Qt.RoundCap))
                p.drawArc(face, round(angle * 16), 108 * 16)
            elif self._attention:
                ink = QColor("#241527")
                p.setPen(QPen(ink, 1.4))
                p.setBrush(QColor("#ffd28a"))
                p.drawEllipse(QRectF(30, 29, 14, 14))
                p.setPen(QPen(ink, 2, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(QPointF(37, 33), QPointF(37, 36))
                p.drawPoint(QPointF(37, 39))
