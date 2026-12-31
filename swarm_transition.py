# SPDX-License-Identifier: GPL-3.0-only
"""Transient, input-transparent passage from the chat button into the Swarm."""
from math import sin, pi
from pathlib import Path

from PIL import ImageFilter, ImageQt
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import (QColor, QImage, QImageReader, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient)
from PySide6.QtWidgets import QWidget

from window_input import WindowInput

from glass_theme import PINK, theme, _alpha
from swarm_chat_widgets import _paint_swarm_mark


def blurred_frame(pixmap):
    if pixmap.isNull():
        return QPixmap()
    small = pixmap.toImage().scaled(max(1, pixmap.width() // 5), max(1, pixmap.height() // 5),
                                    Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    image = ImageQt.fromqimage(small).filter(ImageFilter.GaussianBlur(3))
    return QPixmap.fromImage(ImageQt.ImageQt(image))


def _ease(t):
    t = max(0., min(1., t))
    return t * t * (3 - 2 * t)


# Play the 120 Blitz frames at twice the source speed. Use one clock, so a
# delayed paint cannot restart the GIF or reveal the workspace mid-cycle.
BLITZ = Path(__file__).with_name("assets") / "swarm-blitz.gif"
ARRIVE_MS, FRAME_MS, REVEAL_MS = 210, 20, 170


class SwarmEntrance(QWidget):
    """Cover the window until one pass of Blitz is complete, or input resumes."""
    def __init__(self, parent):
        super().__init__(parent)
        self.owner = parent
        self._input_watch = WindowInput(self)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.NoFocus)
        self.motion = QVariantAnimation(self)
        self.motion.setStartValue(0.)
        self.motion.setEndValue(1.)
        self.motion.valueChanged.connect(self.frame)
        self.motion.finished.connect(self.finish)
        self.original = self.blur = QPixmap()
        self.reader = None
        self.logo = QImage()
        self.amount = 0.
        self.hide()

    def start(self, image, point, window=None):
        self.finish()
        if image.isNull() or not self.owner.isVisible() or not theme().motion or not theme().intensity:
            return
        if window is not None:
            self.setParent(window)
        self.setGeometry(self.parentWidget().rect())
        self.original = image
        self.blur = blurred_frame(image)
        self.start_point = QPointF(point)
        self.reader = QImageReader(str(BLITZ))
        self.count = max(1, self.reader.imageCount())
        self.logo = self.reader.read()
        if self.logo.isNull():
            self.reader = None
            self.count = 1
        self.motion.setDuration(ARRIVE_MS + self.count * FRAME_MS + REVEAL_MS)
        self.amount = 0.
        self.show()
        self.raise_()
        self._input_watch.start(self.parentWidget())
        self.motion.start()

    def frame(self, t):
        last = self.amount * self.motion.duration()
        self.amount = t
        ms = round(t * self.motion.duration())
        index = max(0, min(self.count - 1, (ms - ARRIVE_MS) // FRAME_MS))
        # Only retain the current decoded frame. Qt's GIF plugin decodes
        # deltas sequentially and can be reset when scrubbing a replay.
        if self.reader:
            if index < self.reader.currentImageNumber():
                self.reader = QImageReader(str(BLITZ))
            while self.reader.currentImageNumber() < index:
                frame = self.reader.read()
                if frame.isNull():
                    self.reader = None
                    break
                self.logo = frame
        # The background is stationary during playback. Avoid repainting the
        # entire high-DPI chat window on each of the 120 logo frames.
        if ARRIVE_MS <= last <= ms < ARRIVE_MS + self.count * FRAME_MS:
            extent = int(self._diameter() / 2) + 3
            self.update(self.width() // 2 - extent, self.height() // 2 - extent, 2 * extent, 2 * extent)
        else:
            self.update()

    def _diameter(self):
        return max(116., min(194., min(self.width(), self.height()) * .204))

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QEvent.MouseButtonPress, QEvent.KeyPress, QEvent.Wheel, QEvent.TouchBegin,
                    QEvent.WindowDeactivate) or (obj is self.parentWidget() and kind == QEvent.Resize):
            self.finish()
            # A dismissal click should not activate an obscured control.
            return kind in (QEvent.MouseButtonPress, QEvent.TouchBegin, QEvent.Wheel)
        return False

    def finish(self):
        self.motion.stop()
        if not self.isHidden():
            self._input_watch.stop()
            self.hide()
        if self.parentWidget() is not self.owner:
            self.setParent(self.owner)
        self.original = self.blur = QPixmap()
        self.reader = None
        self.logo = QImage()

    def paintEvent(self, event):
        ms = self.amount * self.motion.duration()
        travel = _ease(ms / ARRIVE_MS)
        reveal = _ease((ms - ARRIVE_MS - self.count * FRAME_MS) / REVEAL_MS)
        center = self.start_point * (1 - travel) + QRectF(self.rect()).center() * travel
        center.setY(center.y() - 38 * sin(pi * travel))
        diameter = self._diameter()
        size = (34 + (diameter - 34) * (1 - (1 - travel)**2) + 7 * sin(pi * travel)) * (1 + .13 * reveal)
        soften = _ease(ms / 155.)
        with QPainter(self) as p:
            p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            if soften < 1:
                p.drawPixmap(self.rect(), self.original)
            p.setOpacity(soften * (1 - reveal))
            p.drawPixmap(self.rect(), self.blur)
            shade = QRadialGradient(QRectF(self.rect()).center(), max(self.width(), self.height()) * .62)
            shade.setColorAt(0, QColor(21, 10, 38, 36))
            shade.setColorAt(1, QColor(5, 4, 15, 113))
            p.fillRect(self.rect(), shade)
            p.translate(center)
            p.scale(size / 100, size / 100)
            p.setOpacity(1 - reveal)
            self._glass(p, max(0., (ms - ARRIVE_MS) / (self.count * FRAME_MS)))

    def _glass(self, p, phase):
        phase = min(1., phase)
        origin = QPointF()
        p.setPen(Qt.NoPen)
        for pos, radius, color in ((QPointF(0, 10), 76, QColor(0, 0, 0, 142)),
                                   (QPointF(-19, -17), 99, QColor(254, 35, 181, 68)),
                                   (QPointF(19, 21), 112, QColor(106, 46, 255, 87))):
            glow = QRadialGradient(pos, radius)
            glow.setColorAt(0, color)
            glow.setColorAt(1, _alpha(color, 0))
            p.setBrush(glow)
            p.drawEllipse(pos, radius, radius)
        edge = QLinearGradient(-33, -38, 32, 43)
        for at, col in ((0., '#fff1fa'), (.16, '#fa79d2'), (.39, '#694076'), (.65, '#483758'),
                        (.88, '#975cff'), (1., '#f2dbff')):
            edge.setColorAt(at, QColor(col))
        p.setPen(QPen(edge, .91))
        p.setBrush(QColor(5, 8, 14))
        p.drawEllipse(origin, 49.5, 49.5)
        # Preserve the supplied pixels including the trailing streaks.
        if self.logo.isNull():
            p.save()
            p.translate(-33, -34)
            _paint_swarm_mark(p, 66, QColor(PINK))
            p.restore()
        else:
            p.save()
            aperture = QPainterPath()
            aperture.addEllipse(origin, 49., 49.)
            p.setClipPath(aperture)
            p.drawImage(QRectF(-48, -48, 96, 96), self.logo)
            p.restore()
        frost = QRadialGradient(origin, 49.)
        frost.setColorAt(0., QColor(128, 90, 173, 0))
        frost.setColorAt(.72, QColor(128, 90, 173, 0))
        frost.setColorAt(.94, QColor(170, 135, 226, 26))
        frost.setColorAt(1., QColor(235, 215, 255, 71))
        p.setPen(Qt.NoPen)
        p.setBrush(frost)
        p.drawEllipse(origin, 49., 49.)
        glint = QRadialGradient(QPointF(-20 + 39 * _ease(phase), -53), 44)
        glint.setColorAt(0, QColor(255, 237, 250, 80))
        glint.setColorAt(1, QColor(255, 237, 250, 0))
        p.setBrush(glint)
        p.drawEllipse(origin, 48.4, 48.4)
