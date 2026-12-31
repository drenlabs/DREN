# SPDX-License-Identifier: GPL-3.0-only
"""Small, compositor-friendly glass surfaces and transient native text motion."""
from math import sin
from time import monotonic

from PySide6.QtCore import QEasingCurve, QPoint, QPointF, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient, QTextLayout, QTextOption
from PySide6.QtWidgets import QGraphicsEffect, QLabel, QLineEdit, QPushButton, QSizePolicy, QWidget

from glass_theme import _alpha, _mix, theme


class ChatModelLabel(QLabel):
    """A read-only reference to Chat's selection, even in a narrow Live bar."""
    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setFixedHeight(36)
        self.set_model("")

    def set_model(self, name):
        self.name = name or "Choose a model in Chat"
        self.setAccessibleName("Chat model · " + self.name)
        self.setToolTip(self.name + " — Change in Chat" if name else self.name)
        self._fit()

    def _fit(self):
        self.setText(self.fontMetrics().elidedText(self.name, Qt.ElideMiddle, self.contentsRect().width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


def live_wash(rect, alpha):
    """Use the same material for the Chat popover, capsule, panel and captions."""
    c = theme().colors
    wash = QLinearGradient(rect.topLeft(), rect.bottomRight())
    for stop, key, fallback in ((0., "glass_start", "raised"), (.52, "glass_middle", "surface"),
                                (1., "glass_end", "field")):
        wash.setColorAt(stop, _alpha(c.get(key, c[fallback]), alpha))
    return wash


def paint_live_sheet(painter, rect, radius, backdrop=None):
    state = theme()
    c, level = state.colors, state.intensity
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    painter.save()
    painter.setClipPath(path)
    sampled = backdrop is not None and not backdrop.isNull() and level
    if sampled:
        painter.drawPixmap(rect, backdrop, QRectF(backdrop.rect()))
    painter.fillPath(path, live_wash(rect, 255 - (48 if sampled else 16) * level))
    rim = c.get("glass_rim", c["tint"])
    if level:
        glow = QRadialGradient(rect.topLeft() + QPointF(rect.width()*.18, -40), rect.width()*.65)
        glow.setColorAt(0, _alpha(c["secondary"], 100*level))
        glow.setColorAt(.62, _alpha(c["secondary"], 18*level))
        glow.setColorAt(1, _alpha(c["secondary"], 0))
        painter.fillPath(path, glow)
    painter.restore()
    edge = QLinearGradient(rect.topLeft(), rect.bottomRight())
    for stop, alpha in ((0, 228), (.38, 110), (.75, 58), (1, 185)):
        edge.setColorAt(stop, _alpha(rim, 64 + (alpha - 64)*level))
    painter.setPen(QPen(edge, 1.2))
    painter.setBrush(Qt.NoBrush)
    painter.drawPath(path)


def live_action_fill():
    c = theme().colors
    start = _mix(c["ink"], c["secondary"], .35)
    end = _mix(c["secondary"], c["ink"], .15)
    return f"qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 {start},stop:1 {end})"


def moving():
    return theme().motion and theme().intensity > 0


class _Ink(QGraphicsEffect):
    """Reveal only the new run, without modifying text, layout, selection or undo."""
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.progress = 1.
        self.run = QVariantAnimation(self)
        self.run.setStartValue(0.)
        self.run.setEndValue(1.)
        self.run.setEasingCurve(QEasingCurve.OutCubic)
        self.run.valueChanged.connect(self._advance)
        theme().changed.connect(self._settle)
        owner.setGraphicsEffect(self)
        self.setEnabled(False)

    def _settle(self):
        self.run.stop()
        self._advance(1.)

    def reveal(self, start, end, ms):
        self.run.stop()
        if not moving() or end <= start:
            self._settle()
            return
        self.start, self.end = start, end
        self.run.setDuration(ms)
        self.setEnabled(True)
        self._advance(0.)
        self.run.start()

    def _advance(self, value):
        self.progress = value
        if value >= 1:
            self.setEnabled(False)
        self.update()

    def draw(self, painter):
        if self.progress >= 1.:
            self.drawSource(painter)
            return
        offset = QPoint()
        pixmap = self.sourcePixmap(Qt.LogicalCoordinates, offset)
        width, height = self.owner.width(), self.owner.height()
        def paint(x, right, alpha, dy):
            if right <= x:
                return
            painter.save()
            painter.setClipRect(QRectF(x, 0, right - x, height), Qt.IntersectClip)
            painter.setOpacity(painter.opacity() * alpha)
            painter.drawPixmap(QPointF(offset) + QPointF(0, dy), pixmap)
            painter.restore()
        paint(0, self.start, 1., 0.)
        # A short stagger lets speech fragments settle in reading order.
        parts = min(10, max(1, (self.end - self.start) // 48))
        for i in range(parts):
            x = self.start + round(i * (self.end - self.start) / parts)
            right = self.start + round((i + 1) * (self.end - self.start) / parts)
            t = min(1., max(0., self.progress * 1.35 - .35 * i / parts))
            paint(x, right, .3 + .7 * t, (1. - t) * 3.2)
        paint(self.end, width, 1., 0.)


class LivePrompt(QLineEdit):
    def __init__(self):
        super().__init__()
        self.setObjectName("LivePrompt")
        self.ink = _Ink(self)
        self.last_text = ""
        self.textChanged.connect(self._edit)

    def _edit(self, text):
        last, self.last_text = self.last_text, text
        if (not text or not text.startswith(last) or self.hasSelectedText()
                or self.layoutDirection() != Qt.LeftToRight or not self.isVisible()):
            self.ink._settle()
            return
        width = self.fontMetrics().horizontalAdvance(text[len(last):])
        end = self.cursorRect().center().x() + 1
        self.ink.reveal(max(0, end - width - 1), end, 135)

    def setPlaceholderText(self, text):
        previous = self.placeholderText()
        super().setPlaceholderText(text)
        if not self.text() and text != previous and self.isVisible():
            start = self.fontMetrics().horizontalAdvance(previous) if text.startswith(previous) else 0
            self.ink.reveal(start, self.fontMetrics().horizontalAdvance(text) + 6, 235)


class LiveCaption(QLabel):
    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.ink = _Ink(self)
        self.typing = QVariantAnimation(self)
        self.typing.setStartValue(0.)
        self.typing.setEndValue(1.)
        self.typing.valueChanged.connect(self.update_frame)
        self.typing.finished.connect(self.update)
        theme().changed.connect(self._stop_typing)

    def update_frame(self, value):
        self.update()

    def _stop_typing(self):
        self.typing.stop()
        self.update()

    def type_out(self):
        # Lay out the final caption once. Only the ink moves, preserving the
        # full accessible text, word wrapping and selection throughout.
        self.ink._settle()
        text = self.text()
        if not moving() or not text or len(text) > 280 or self.layoutDirection() != Qt.LeftToRight:
            return
        self.lines = QTextLayout(text.replace("\n", "\u2028"), self.font())
        option = QTextOption()
        option.setWrapMode(QTextOption.WordWrap)
        self.lines.setTextOption(option)
        self.lines.beginLayout()
        y = 0.
        while True:
            line = self.lines.createLine()
            if not line.isValid():
                break
            line.setLineWidth(max(1, self.contentsRect().width()))
            line.setPosition(QPointF(0, y))
            y += line.height()
        self.lines.endLayout()
        self.typing.setDuration(min(2100, 240 + len(text)*23))
        self.typing.start()

    def paintEvent(self, event):
        if self.typing.state() != QVariantAnimation.Running or self.hasSelectedText():
            return super().paintEvent(event)
        with QPainter(self) as p:
            p.setPen(QColor(theme().colors["ink"]))
            # Let the glass panel expand before the first words appear.
            progress = max(0., (self.typing.currentValue()-.12)/.88)
            end = int(progress * len(self.text().encode("utf-16-le")) / 2)
            for i in range(self.lines.lineCount()):
                line = self.lines.lineAt(i)
                if end < line.textStart() + line.textLength():
                    x = line.cursorToX(end)[0]
                    p.save()
                    p.setClipRect(QRectF(0, 0, x, self.height()))
                    line.draw(p, QPointF())
                    p.restore()
                    p.fillRect(QRectF(x+1, line.y()+2, 2, line.height()-4), QColor("#ff68af"))
                    break
                line.draw(p, QPointF())

    def setText(self, text):
        if text == self.text():
            return
        self.typing.stop()
        super().setText(text)
        if text:
            self.ink.reveal(0, self.fontMetrics().horizontalAdvance(text) + 8, 330)
        else:
            self.ink._settle()


class VoiceButton(QPushButton):
    """A mute control whose waveform comes from the current input only."""
    def __init__(self):
        super().__init__()
        self.levels = [0.] * 5
        self.connected = False

    def meter(self, level):
        self.levels = self.levels[1:] + [level]
        if self.connected and moving():
            self.update()

    def paintEvent(self, event):
        if not self.connected or self.text():
            super().paintEvent(event)
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            c = theme().colors
            p.setBrush(_alpha(c["tint"], 55 if self.underMouse() else 22))
            p.drawEllipse(QRectF(1, 1, 30, 30))
            p.setPen(QPen(QColor(c["ink"]), 2.1, Qt.SolidLine, Qt.RoundCap))
            for i, value in enumerate(self.levels):
                amplitude = (2, 4, 5.6, 3.5, 2)[i] + (value * 5 if moving() else 0)
                x = 8 + 4 * i
                p.drawLine(QPointF(x, 16-amplitude), QPointF(x, 16+amplitude))


class Capsule(QWidget):
    """A translucent pearl rim with a separate low-contrast inner reflection."""
    def __init__(self, parent):
        super().__init__(parent)
        self.listening = False
        self.working = False
        self.watching = False
        self.folded = False
        self.level = 0.
        self.tick = QTimer(self, interval=40)
        self.tick.timeout.connect(self.update)
        theme().changed.connect(self._sync)

    def activity(self, listening, working, watching=False):
        self.listening, self.working, self.watching = listening, working, watching
        self._sync()

    def _sync(self):
        if moving() and self.working and self.isVisible():
            self.tick.start()
        else:
            self.tick.stop()
        self.update()

    def hideEvent(self, event):
        self.tick.stop()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._sync()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            t = monotonic() if self.tick.isActive() else 0.
            strength = theme().intensity
            c = theme().colors
            light = c.get("glass_rim", c["tint"])
            compact = max(0., min(1., (self.height()-56)/38.))
            level = self.level if self.listening and moving() else 0.
            def surface(rect, orb=False):
                radius = rect.height() / 2.
                p.setBrush(Qt.NoBrush)
                for i in range(4, 0, -1):
                    glow = QColor(c["accent"] if self.listening else c["line"])
                    glow.setAlpha(round((6-i)*(6 + 8*level + (3*sin(t*4) if self.working else 0))*strength))
                    p.setPen(QPen(glow, i*2))
                    p.drawRoundedRect(rect, radius, radius)
                rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
                for pos, alpha in ((0, 232), (.24, 146), (.58, 78), (1, 222)):
                    rim.setColorAt(pos, _alpha(light, 64 + (alpha - 64)*strength))
                p.setPen(QPen(rim,1.2))
                p.setBrush(live_wash(rect, 255-36*strength))
                p.drawRoundedRect(rect,radius,radius)
                gloss = QRadialGradient(QPointF(rect.left()+rect.width()*.29, rect.top()-5), rect.height()*1.65)
                gloss.setColorAt(0, _alpha(light, strength*(110 if orb else 56)))
                gloss.setColorAt(.62, _alpha(light, strength*15))
                gloss.setColorAt(1,Qt.transparent)
                p.setPen(QPen(_alpha(light, 30*strength),2))
                p.setBrush(gloss)
                p.drawRoundedRect(rect.adjusted(1,1,-1,-1),radius-1,radius-1)
            surface(QRectF(5,5 + compact*50,self.width()-10,46-12*compact))
            if compact:
                p.setOpacity(compact)
                d = 46 + 2*level
                surface(QRectF(self.width()/2.-d/2., 28-d/2., d, d), True)
                p.setOpacity(1.)
            if self.watching:
                center = QPointF(41 + (self.width()/2.+17-41)*compact, 38+5*compact)
                p.setPen(QPen(QColor("#143736"),1.4))
                p.setBrush(QColor("#53f5b4"))
                p.drawEllipse(center,4,4)
