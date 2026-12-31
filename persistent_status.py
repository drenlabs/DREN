# SPDX-License-Identifier: GPL-3.0-only
"""A small, turn-scoped elapsed timer and the shared Persistent ribbon."""
from math import sin, tau
from time import monotonic

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

from glass_theme import _alpha, scaled_px, theme


def _curve():
    # Equal arc lengths keep the light moving smoothly through the crossing.
    path = QPainterPath(QPointF(0, 0))
    path.cubicTo(5, -6.9, 10, -6.4, 10, 0)
    path.cubicTo(10, 6.4, 5, 6.9, 0, 0)
    path.cubicTo(-5, -6.9, -10, -6.4, -10, 0)
    path.cubicTo(-10, 6.4, -5, 6.9, 0, 0)
    length = path.length()
    return path, tuple(path.pointAtPercent(path.percentAtLength(length * n / 128)) for n in range(128))


_LOOP, _POINTS = _curve()


def draw_infinity(painter, center, width, phase, *, dark=True):
    """A continuous glass loop with two tapered highlights, including in the effort rail."""
    painter.save()
    painter.translate(center)
    painter.scale(width / 22, width / 22)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(Qt.NoBrush)
    gradient = QLinearGradient(-10, 0, 10, 0)
    gradient.setColorAt(0, QColor("#fa89ce" if dark else "#a41870"))
    gradient.setColorAt(.47, QColor("#be84ff" if dark else "#7340c8"))
    gradient.setColorAt(1, QColor("#8973ff" if dark else "#4820ae"))
    painter.setPen(QPen(_alpha("#c94cff", 36), 4.4))
    painter.drawPath(_LOOP)
    painter.setPen(QPen(gradient, 1.95, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.drawPath(_LOOP)
    for delta, color in ((0, "#ffe6fb"), (.55, "#ede6ff")):
        pos = (phase + delta) * 128
        head = int(pos)
        for i in range(5):
            stroke = QPainterPath(_POINTS[(head-25+i*5) % 128])
            for n in range(1, 6):
                stroke.lineTo(_POINTS[(head-25+i*5+n) % 128])
            painter.setPen(QPen(_alpha(color, (44 if dark else 23)*(i+1)), 1.85, Qt.SolidLine, Qt.RoundCap))
            painter.drawPath(stroke)
        point = _POINTS[head % 128] * (1 - pos % 1) + _POINTS[(head+1) % 128] * (pos % 1)
        glow = QRadialGradient(point, 3.8)
        glow.setColorAt(0, _alpha("white", 235))
        glow.setColorAt(.28, _alpha(color, 152))
        glow.setColorAt(1, _alpha("#ed76ff", 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(point, 3.8, 3.8)
        painter.setBrush(Qt.NoBrush)
    painter.restore()


def duration(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    return f"{minutes}m {seconds:02}s" if minutes else f"{seconds}s"


class PersistentStatus(QWidget):
    """The clock belongs to the request, not to the popup or its visibility."""
    def __init__(self):
        super().__init__()
        self.started = None
        self._time_text = ""
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        theme().changed.connect(self._appearance)
        theme().zoom_changed.connect(self._appearance)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hide()

    def set_turn(self, start, *, waiting=False):
        if start is None:
            self.started = None
            self.hide()
            self._timer.stop()
            return
        self.started = start
        self.setVisible(not waiting)
        if self.isVisible():
            self._tick()

    def showEvent(self, event):
        super().showEvent(event)
        self._appearance()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def _appearance(self):
        if self.isVisible() and self.started is not None:
            self._moving = bool(theme().motion and theme().intensity)
            self._timer.start(32 if self._moving else 1000)
            self._time_text = ""
            self._tick()

    def _tick(self):
        if self.started is None:
            return
        elapsed = max(0, monotonic() - self.started)
        text = duration(elapsed)
        if text != self._time_text:
            self._time_text = text
            self.setAccessibleName("Persistent, working for " + text)
            self._scale = scaled_px(100, theme().zoom_percent) / 100
            self._font = self.font()
            self._font.setPixelSize(round(14 * self._scale))
            metrics = QFontMetrics(self._font)
            self._label_width = metrics.horizontalAdvance("Working")
            self.setFixedSize(round(70*self._scale) + self._label_width + metrics.horizontalAdvance(text),
                              max(metrics.height()+8, round(36*self._scale)))
        self.update()

    def paintEvent(self, event):
        if self.started is None or not self._time_text:
            return
        age = max(0, monotonic() - self.started)
        phase = (age / 2.35) % 1 if self._moving else .18
        dark = QColor(theme().colors["ink"]).lightness() > 128
        scale = self._scale
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            t = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            if self._moving and age < .18:
                a = 1 - (1-age/.18)**3
                p.setOpacity(a)
                p.translate(t.center())
                p.scale(.93+.07*a, .93+.07*a)
                p.translate(-t.center())
            capsule = QPainterPath()
            capsule.addRoundedRect(t, t.height()/2, t.height()/2)
            bg = QLinearGradient(t.topLeft(), t.bottomLeft())
            bg.setColorAt(0, _alpha("#372037" if dark else "#fffaff", 248))
            bg.setColorAt(.53, _alpha("#1b1020" if dark else "#fff4fc", 246))
            bg.setColorAt(1, _alpha("#100d19" if dark else "#eee8ff", 250))
            p.fillPath(capsule, bg)
            # The ends of the glass catch the same two colors as the rail.
            # Light stays at the edges, leaving a quiet field under the clock.
            pulse = sin(phase*tau) * theme().intensity
            for x, y, color in ((t.left(), t.bottom()+pulse*6*scale, "#ff439e"),
                                (t.right(), t.top()+pulse*6*scale, "#8555ff")):
                glow = QRadialGradient(x, y, 62*scale)
                glow.setColorAt(0, _alpha(color, (110 if dark else 56)*theme().intensity))
                glow.setColorAt(1, _alpha(color, 0))
                p.fillPath(capsule, glow)
            edge = QLinearGradient(t.topLeft(), t.bottomRight())
            edge.setColorAt(0, _alpha("#ff84ce", 114))
            edge.setColorAt(.23+.09*pulse, _alpha("#ffd0ec", 205 if dark else 110))
            edge.setColorAt(.52, _alpha("#e5bdff", 30))
            edge.setColorAt(.82+.07*pulse, _alpha("#cfa4ff", 162))
            edge.setColorAt(1, _alpha("#936bff", 113))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(edge, 1))
            p.drawPath(capsule)
            draw_infinity(p, QPointF(23*scale, t.center().y()), 20*scale, phase, dark=dark)
            p.setFont(self._font)
            fm = p.fontMetrics()
            baseline = t.center().y() + (fm.ascent()-fm.descent())/2
            title = QLinearGradient(42*scale, baseline, 42*scale+self._label_width, baseline)
            title.setColorAt(0, QColor("#ffabd6" if dark else "#942059"))
            title.setColorAt(.5+.23*pulse, QColor("#ffeaff" if dark else "#702278"))
            title.setColorAt(1, QColor("#d8baff" if dark else "#502b9d"))
            p.setPen(QPen(title, 1))
            p.drawText(QPointF(42*scale, baseline), "Working")
            p.setPen(QColor("#d0a7cf" if dark else "#644174"))
            p.drawText(QPointF(51*scale+self._label_width, baseline), self._time_text)
