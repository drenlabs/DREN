# SPDX-License-Identifier: GPL-3.0-only
"""Click-through Live pointers, guides and replies. Never generates input."""
from math import ceil, hypot, sin, pi
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QEasingCurve, QObject, QPointF, QRect, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QGuiApplication, QIcon, QLinearGradient,
                           QPainter, QPainterPath, QPen, QRadialGradient, QTextLayout, QTextOption)
from PySide6.QtWidgets import QWidget

from glass_theme import scaled_px, theme
from live_glass import live_wash, moving, paint_live_sheet
from live_position import layer_shell


def _screen(geometry):
    screens = QGuiApplication.screens()
    if geometry is None:
        # Only infer a missing position on a single real display.
        if len(screens) == 1 and QGuiApplication.platformName() not in ("offscreen", "minimal"):
            return screens[0]
        return None
    if not isinstance(geometry, QRect) or not geometry.isValid():
        return None
    matches = [screen for screen in screens if screen.geometry() == geometry]
    return matches[0] if len(matches) == 1 else None


def _valid(action):
    if not isinstance(action, dict) or action.get("action") not in ("click", "point", "annotate"):
        return False
    if action.get("shape", "circle") not in ("circle", "box", "arrow", "note"):
        return False
    if not isinstance(action.get("message", ""), str):
        return False
    return all(type(action.get(k)) is int and lo <= action[k] <= 1000
               for k, lo in (("x", 0), ("y", 0), ("width", 1), ("height", 1))
               if k in ("x", "y") or k in action)


class DesktopOverlay(QObject):
    """Keep a single transparent surface. The caller owns the shared screen and task."""

    def __init__(self, parent):
        super().__init__(parent)
        self.window = None
        self._closed = False
        if parent is not None:
            parent.destroyed.connect(self.close)

    @property
    def visible(self):
        return self.window is not None and self.window.isVisible()

    def _surface(self, geometry):
        screen = _screen(geometry)
        if self._closed or not screen:
            self.clear()
            return False
        if self.window is not None and self.window.display is not screen:
            self._discard()
        if self.window is None:
            self.window = _Mark(screen)
            if not self.window.place():
                self._discard()
                return False
        if self.window.size() != screen.geometry().size():
            self._discard()
            return False
        return True

    def show_target(self, geometry, action, duration_ms=350):
        if not _valid(action) or not self._surface(geometry):
            self.clear()
            return False
        self.window.show_target(action, duration_ms)
        return True

    def show_reply(self, geometry, message, position, *, question=False):
        """Show the whole plain-text reply, or leave it to the panel to display."""
        if (position not in ("top_left", "top_right", "left", "right", "bottom_left", "bottom_right")
                or not isinstance(message, str) or not message.strip() or len(message) > 1200
                or not self._surface(geometry)):
            self.clear()
            return False
        reply = _Reply(self.window, message.strip(), question)
        if not reply.place(self.window.display, position, self.parent()):
            self.clear()
            return False
        self.window.show_reply(reply)
        return True

    def pulse(self):
        if self.visible and self.window.action:
            self.window.pulse()

    def clear(self):
        if self.window is not None:
            self.window.hide()

    def _discard(self):
        if self.window is not None:
            self.window.hide()
            self.window.deleteLater()
            self.window = None

    def close(self):
        self._closed = True
        self._discard()


class _Reply:
    """Lay out once, in display-local logical pixels. Never reflow during reveal."""

    def __init__(self, window, message, question):
        self.message = message
        self.question = question
        self.logo = QIcon(str(Path(__file__).resolve().parent / "assets/logo.png"))
        font = QFont(window.font())
        font.setPixelSize(scaled_px(16, theme().zoom_percent))
        font.setWeight(QFont.Medium)
        text = "\u2028".join(message.splitlines())
        self.length = len(text.encode("utf-16-le")) // 2  # Qt text positions
        self.layout = QTextLayout(text, font)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        option.setAlignment(Qt.AlignLeft | Qt.AlignAbsolute)
        self.layout.setTextOption(option)
        self.layout.setCacheEnabled(True)

    def place(self, screen, position, panel):
        area = screen.availableGeometry().translated(-screen.geometry().topLeft()).adjusted(24, 24, -24, -24)
        limit = min(404, area.width() - 68)
        if limit < 112:
            return False
        self.layout.beginLayout()
        width, height = 0, 0
        while True:
            line = self.layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(limit)
            line.setPosition(QPointF(0, height))
            width = max(width, line.naturalTextWidth())
            height += line.height() + 3
        self.layout.endLayout()
        if not width or width > limit + 1 or height > min(260, area.height() * .45):
            return False
        box = QRect(0, 0, ceil(width) + 66, round(height) + 24)
        if position.endswith("right"):
            box.moveRight(area.right())
        else:
            box.moveLeft(area.left())
        if position.startswith("top"):
            box.moveTop(area.top())
        elif position.startswith("bottom"):
            box.moveBottom(area.bottom())
        else:
            box.translate(0, area.center().y() - box.center().y())
        # Reserve the unfolding prompt, including a side-docked or moving panel.
        avoid = [QRect(area.center().x() - 284, area.top(), 568, 96)]
        if isinstance(panel, QWidget) and panel.isVisible() and panel.screen() is screen:
            anchor = getattr(panel, "_positioner", None)
            origin = anchor.logical_position() if anchor else panel.pos()
            size = panel.size().expandedTo(getattr(panel, "_destination_size", panel.size()))
            avoid.append(QRect(origin - screen.geometry().topLeft(), size))
        # Keep the requested side. A moved panel can leave a usable gap
        # between itself and the top entry, including above a bottom dock.
        tops = [box.top()]
        for rect in avoid:
            tops.extend((rect.top() - box.height() - 17, rect.bottom() + 18))
        for y in sorted(tops, key=lambda value: abs(value - box.top())):
            candidate = box.translated(0, y - box.top())
            if area.contains(candidate) and not any(
                    candidate.intersects(rect.adjusted(-14, -14, 14, 14)) for rect in avoid):
                self.box = candidate
                return True
        return False

    def paint(self, p, progress):
        rect = QRectF(self.box)
        opening = min(1., progress * 4)
        p.setOpacity(opening)
        p.translate(0., 6. * (1. - opening))
        p.setPen(Qt.NoPen)
        for spread in range(12, 0, -1):
            p.setBrush(QColor(5, 2, 17, 13 - spread))
            p.drawRoundedRect(rect.adjusted(-spread, 3-spread, spread, 3+spread), 21+spread, 21+spread)
        paint_live_sheet(p, rect, 21.)
        center = rect.topLeft() + QPointF(26, 14 + self.layout.lineAt(0).height()/2)
        if self.question:
            halo = QRadialGradient(center, 32.)
            halo.setColorAt(0, QColor(255, 87, 164, 100))
            halo.setColorAt(1, Qt.transparent)
            p.setBrush(halo)
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(rect, 21., 21.)
        self.logo.paint(p, QRect(round(center.x())-11, round(center.y())-11, 22, 22))
        p.setPen(QColor(theme().colors["ink"]))
        origin = rect.topLeft() + QPointF(47, 14)
        # Reveal shaped text in logical order, including mixed scripts and emoji.
        if progress < 1.:
            tail = QTextLayout.FormatRange()
            tail.start = int(max(0., (progress-.1)/.9) * self.length)
            if not self.layout.isValidCursorPosition(tail.start):
                tail.start = self.layout.previousCursorPosition(tail.start)
            tail.length = self.length - tail.start
            tail.format.setForeground(Qt.transparent)
            self.layout.draw(p, origin, [tail])
        else:
            self.layout.draw(p, origin)


class _Mark(QWidget):
    def __init__(self, screen):
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint |
                         Qt.WindowStaysOnTopHint | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        if QGuiApplication.platformName() == "cocoa":
            self.setAttribute(Qt.WA_MacAlwaysShowToolWindow)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.setFocusPolicy(Qt.NoFocus)
        self.display = screen
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        screen.geometryChanged.connect(self._invalidate)
        QGuiApplication.instance().screenRemoved.connect(self._screen_removed)
        self.motion = QVariantAnimation(self)
        self.motion.setStartValue(0.)
        self.motion.setEndValue(1.)
        self.motion.setEasingCurve(QEasingCurve.OutCubic)
        self.motion.valueChanged.connect(self._advance)
        self.motion.finished.connect(self._settle)
        theme().changed.connect(self._settle)
        self.point = self.destination = self.cursor = QPointF()
        self.action = {}
        self.reply = None
        self.ripple = False
        self.progress = 1.
        self.last_move = 0.
        self.bend = QPointF()

    def place(self):
        if not QGuiApplication.platformName().startswith("wayland"):
            return True
        shell = layer_shell(self, self.display)
        if shell is None:
            # Ordinary Wayland windows cannot be positioned over a specific monitor.
            return False
        # Cover the whole output, including dock space. Never request focus or blur.
        return all(shell.setProperty(key, value) for key, value in (
            ("scope", "dren-annotations"), ("screen", self.display), ("layer", 3),
            ("anchors", 1 | 4), ("exclusionZone", -1), ("activateOnShow", False),
            ("keyboardInteractivity", 0)))

    def _invalidate(self):
        self.hide()
        self.display = None

    def _screen_removed(self, screen):
        if screen is self.display:
            self._invalidate()

    def hideEvent(self, event):
        self.motion.stop()
        self.action = {}
        self.reply = None
        self.setAccessibleName("")
        self.ripple = False
        super().hideEvent(event)

    def show_reply(self, reply):
        self.motion.stop()
        self.action = {}
        self.ripple = False
        self.reply = reply
        self.setAccessibleName(reply.message)
        self.progress = 0. if moving() else 1.
        self.show()
        self.update()
        if moving():
            self.motion.setDuration(min(1700, 270 + len(reply.message)*16))
            self.motion.start()

    def show_target(self, action, ms):
        self.motion.stop()
        recent = (self.isVisible() and not self.reply) or monotonic() - self.last_move < 6
        self.reply = None
        self.setAccessibleName("")
        self.ripple = False
        self.action = dict(action)
        self.point = QPointF((self.width()-1) * action["x"] / 1000, (self.height()-1) * action["y"] / 1000)
        self.direction = QPointF(-1 if self.point.x() > self.width()-112 else 1,
                                 -1 if self.point.y() > self.height()-112 else 1)
        # Approach without occluding the region being rechecked. Once
        # dispatched, pulse() takes the tip all the way to the exact point.
        gap = max(18., self.width()/48 + 2) if action["action"] == "click" else 20.
        self.destination = self.point + self.direction * gap
        # Continue the preceding motion between steps without keeping a
        # cursor layer in the screen frames used for model inference.
        self.last_move = monotonic()
        if recent:
            self.start = self.cursor
        else:
            dx = -1 if self.point.x() > self.width() / 2 else 1
            dy = -1 if self.point.y() > self.height() / 2 else 1
            self.start = self.destination + QPointF(136*dx, 82*dy)
        travel = self.destination - self.start
        length = hypot(travel.x(), travel.y())
        self.bend = QPointF(-travel.y(), travel.x()) * min(.17, 68 / max(1., length))
        self.progress = 0.
        self.cursor = self.start
        self.show()
        self.update()
        if moving() and ms > 0:
            self.motion.setDuration(int(ms))
            self.motion.start()
        else:
            self._settle()

    def pulse(self):
        self.motion.stop()
        # Only cover the exact hotspot once the clean-frame check passed
        # and the desktop received its click. The rim closes at that tip.
        self.start = self.cursor
        self.destination = self.point
        self.last_move = monotonic()
        if moving():
            self.ripple = True
            self.progress = 0.
            self.motion.setDuration(325)
            self.motion.start()
            self.update()
        else:
            self.hide()

    def _advance(self, value):
        if self.reply:
            # Type at a steady rate, independent of the pointer's easing.
            self.progress = self.motion.currentTime() / max(1, self.motion.duration())
            self.update(self.reply.box.adjusted(-12, -12, 12, 21))
            return
        self.progress = value
        old = self.cursor
        if self.ripple:
            self.cursor = self.start + (self.point - self.start) * min(1., value * 2.25)
        else:
            self.cursor = self.start + (self.destination - self.start) * value + self.bend * sin(pi * value)
        # Limit damage even on a large shared display.
        bounds = QRectF(old, self.cursor).normalized()
        if self.ripple:
            bounds = bounds.united(QRectF(self.point, self.point).adjusted(-1, -1, 1, 1))
        self.update(bounds.adjusted(-48, -48, 48, 48).toAlignedRect())

    def _settle(self):
        self.motion.stop()
        self.progress = 1.
        self.cursor = self.destination
        if self.ripple:
            self.hide()
        else:
            self.update()

    def paintEvent(self, event):
        if not self.action and not self.reply:
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            if self.reply:
                self.reply.paint(p, self.progress)
                return
            if self.ripple:
                t = self.motion.currentTime() / max(1, self.motion.duration())
                p.setOpacity(1. - t)
                p.setPen(QPen(QColor("#ff3296"), 3.2 - t))
                radius = 5 + 25*t
                p.drawEllipse(self.point, radius, radius)
                p.setOpacity(min(1., (1.-t) * 3))
                self._pointer(p)
                return
            if self.progress >= 1.:
                if self.action["action"] == "click":
                    p.setPen(QPen(QColor("#ffffff"), 1.))
                    p.setBrush(QColor("#ff2181"))
                    p.drawEllipse(self.point, 2.3, 2.3)
                    p.setBrush(Qt.NoBrush)
                else:
                    self._guide(p)
            drawing = self.action["action"] == "annotate" or "shape" in self.action
            if not drawing or self.progress < 1.:
                self._pointer(p)

    def _pointer(self, p):
        p.translate(self.cursor)
        p.scale(self.direction.x(), self.direction.y())
        # Shrink around the hotspot on contact. Keep the rim legible on a
        # white page and the two soft pools of light visible on dark ones.
        if self.ripple:
            t = self.motion.currentTime() / max(1, self.motion.duration())
            press = 1. - .16*sin(pi*min(1., t*2))
            p.scale(press, press)
        else:
            lift = sin(pi*self.progress)
            p.rotate(-8*lift)
            p.scale(1. + .08*lift, 1. + .12*lift)
        p.setPen(Qt.NoPen)
        for radius, strength in ((25., 98), (15., 165)):
            center = QPointF(10, 11)
            halo = QRadialGradient(center, radius)
            halo.setColorAt(0, QColor(255, 40, 153, strength))
            halo.setColorAt(.55, QColor(255, 26, 146, round(strength*.57)))
            halo.setColorAt(1, QColor(255, 17, 141, 0))
            p.setBrush(halo)
            p.drawEllipse(center, radius, radius)
        arrow = QPainterPath(QPointF(0, 0))
        arrow.lineTo(6.5, 21.4)
        arrow.quadTo(7.6, 24.2, 9, 21.6)
        arrow.lineTo(12.4, 14)
        arrow.quadTo(12.8, 13., 13.9, 12.6)
        arrow.lineTo(21.2, 9.5)
        arrow.quadTo(24, 8.2, 21.2, 7.1)
        arrow.closeSubpath()
        ink = QLinearGradient(2, 0, 14, 21)
        ink.setColorAt(0, QColor("#ff92ce"))
        ink.setColorAt(.43, QColor("#ff2689"))
        ink.setColorAt(1, QColor("#ec0070"))
        p.setBrush(Qt.NoBrush)
        self._stroke(p, arrow, ink, 1.6)

    @staticmethod
    def _stroke(p, path, color, thickness):
        for width, paint in ((thickness+4, QColor(43, 4, 40, 131)), (thickness+2, QColor("#fff6fe")),
                             (thickness, color)):
            p.setPen(QPen(paint, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)
        if isinstance(color, QLinearGradient):
            p.fillPath(path, color)

    def _guide(self, p):
        shape = self.action.get("shape", "circle")
        path = QPainterPath()
        text = " ".join(self.action.get("message", "").split())
        font = QFont(self.font())
        font.setPixelSize(14)
        font.setWeight(QFont.DemiBold)
        p.setFont(font)
        label_width = min(186., QFontMetrics(font).horizontalAdvance(text) + 46.)
        w, h = {"box": (max(124., label_width), 48.), "circle": (max(54., label_width), 54.),
                "note": (12., 28.), "arrow": (74., 58.)}[shape]
        if "width" in self.action:
            w = self.width() * self.action["width"]/1000
        if "height" in self.action:
            h = self.height() * self.action["height"]/1000
        box = QRectF(self.point.x() - w/2, self.point.y() - h/2, w, h)
        if shape == "box":
            path.addRoundedRect(box, 10., 10.)
        elif shape == "arrow":
            side = self.direction.x()
            rise = self.direction.y()
            tail = QPointF(min(self.width()-10, max(10., self.point.x()+w*side)),
                           min(self.height()-10, max(10., self.point.y()+h*rise)))
            tip = self.point + QPointF(4*side, 14*rise)
            path.moveTo(tail)
            path.quadTo(tip + QPointF(19*side, 36*rise), tip)
            path.lineTo(tip + QPointF(13*side, 6*rise))
            path.moveTo(tip)
            path.lineTo(tip + QPointF(-2*side, 14*rise))
            box = QRectF(tail, tail)
        elif shape == "note":
            path.addEllipse(self.point + QPointF(0, -14 if self.point.y() > 62 else 14), 2.5, 2.5)
        else:
            path.addEllipse(box)
        self._stroke(p, path, QColor("#ff267f"), 3.)
        if text:
            self._caption(p, text, box, shape == "arrow" and self.direction.y() > 0)

    def _caption(self, p, text, box, below):
        fm = p.fontMetrics()
        text = fm.elidedText(text, Qt.ElideRight, min(380, self.width() - 56))
        width, height = fm.horizontalAdvance(text) + 30, fm.height() + 14
        x = min(self.width()-width-10, max(10., box.center().x()-width/2))
        y = box.top()-height-12
        if below or y < 8:
            y = min(self.height()-height-8, box.bottom()+12)
        rect = QRectF(x, y, width, height)
        c = theme().colors
        p.setPen(QPen(QColor(c.get("glass_rim", c["tint"])), 1.4))
        p.setBrush(live_wash(rect, 255 - 12*theme().intensity))
        p.drawRoundedRect(rect, height/2, height/2)
        p.setPen(QColor(c["ink"]))
        p.drawText(rect, Qt.AlignCenter | Qt.TextSingleLine, text)
