# SPDX-License-Identifier: GPL-3.0-only
"""Discrete sliders for model and composer preferences."""
from math import exp, sin
from time import monotonic

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QSlider

from glass_theme import _alpha, scaled_px, theme
from persistent_status import draw_infinity


# Positions in a repeating 210 px field. The central lane stays clear for ticks.
# The three rows move at different depths, with the brighter glints in front.
_STARS = (
    ((3, -4), (8, 6), (18, 3), (31, -5), (41, -8), (54, 8), (61, 3), (77, -7),
     (88, -4), (98, 4), (115, 8), (125, -8), (137, -5), (157, 6), (171, 8),
     (178, -4), (189, -8), (201, 7)),
    ((14, -7), (35, 7), (46, 4), (58, -5), (76, 4), (84, 8), (106, -6),
     (116, -3), (132, 6), (147, 3), (165, -8), (184, 6), (205, -4)),
    ((24, 5), (49, -5), (70, 7), (94, -5), (122, 4), (152, -5), (175, 4), (195, -6)),
)
_VELOCITY = {"priority": 112., "fast": 112., "performance": 112., "ultrafast": 218.}
_GLINT = QPainterPath(QPointF(0, -1))
for _tip in (QPointF(1, 0), QPointF(0, 1), QPointF(-1, 0), QPointF(0, -1)):
    _GLINT.quadTo(QPointF(), _tip)


class _StarField:
    """Motion for the visible rails, in logical pixels per second."""

    def _init_stars(self):
        self._stars = QTimer(self)
        self._stars.setTimerType(Qt.PreciseTimer)
        self._stars.timeout.connect(self._advance_stars)
        self._elapsed = self._travel = self._velocity = self._target = 0.

    def set_speed(self, tier):
        self._target = _VELOCITY.get(tier, 0.)
        self._sync_stars()

    def _sync_stars(self):
        if not (self.isVisible() and self._has_stars() and theme().motion and theme().intensity):
            self._stars.stop()
            return
        if not self._stars.isActive():
            self._last_frame = monotonic()
            self._velocity = self._target
            self._stars.start(16 if self._target else 40)
        elif self._target and self._stars.interval() != 16:
            self._stars.setInterval(16)

    def _advance_stars(self):
        now = monotonic()
        dt = min(.06, now - self._last_frame)
        self._last_frame = now
        self._elapsed += dt
        # Integrate distance so changing the speed never teleports a star.
        self._velocity += (self._target - self._velocity)*(1 - exp(-dt/.09))
        if self._target == 0 and self._velocity < .5:
            self._velocity = 0.
            if self._stars.interval() != 40:
                self._stars.setInterval(40)
        # A gentle drift remains at normal speed. Fast modes add streaks.
        self._travel += (18. + self._velocity)*dt
        self.update(self._track().toAlignedRect())

    def _paint_stars(self, p, shape, track, *, stop=None, offset=0):
        scale = track.height()/24
        width = track.width()/scale
        intensity = theme().intensity
        if width < 2 or not intensity:
            return
        p.save()
        p.setClipPath(shape)
        p.translate(track.left(), track.center().y())
        p.scale(scale, scale)
        velocity = self._velocity if self._stars.isActive() else 0.
        for layer, points in enumerate(_STARS):
            depth = (.53, .8, 1.)[layer]
            # Keep nearby tracks out of phase without using random frame state.
            distance = (self._travel + offset)*depth
            tail = velocity*depth*.07
            for seed, row in points:
                x = (seed - distance) % 210
                y = row + .85*sin(self._elapsed*1.3 + seed)
                while x < width:
                    pulse = .5 + .5*sin(seed + self._elapsed*(1.7 + (seed % 7)*.38))
                    gain = min(1., x/5, (width-x)/4)
                    if stop is not None and x*scale > stop - track.left():
                        gain *= .48
                    strength = gain*(.54 + .46*pulse)*(.42 + .58*intensity)
                    if tail > 1:
                        streak = QLinearGradient(x, y, x+tail, y)
                        streak.setColorAt(0, _alpha("#fffaff", 196*strength))
                        streak.setColorAt(1, _alpha("#eedfff", 0))
                        p.setPen(QPen(streak, .65 + .24*layer, Qt.SolidLine, Qt.RoundCap))
                        p.drawLine(QPointF(x, y), QPointF(x+tail, y))
                        p.setPen(Qt.NoPen)
                    if layer == 2:
                        p.save()
                        p.translate(x, y)
                        size = 3.1 + 2.2*pulse
                        halo = QRadialGradient(0, 0, 1.7*size)
                        halo.setColorAt(0, _alpha("#fff4ff", 122*strength))
                        halo.setColorAt(1, _alpha("#ead7ff", 0))
                        p.setBrush(halo)
                        p.drawEllipse(QPointF(), 1.7*size, 1.7*size)
                        p.scale(size*.83, size*1.1)
                        p.fillPath(_GLINT, _alpha("white", 350*strength))
                        p.restore()
                    else:
                        radius = .72 + .38*layer + .18*pulse
                        p.setBrush(_alpha("#ffddff" if not layer else "#fcfaff", (208 + 45*layer)*strength))
                        p.drawEllipse(QPointF(x, y), radius, radius)
                    x += 210
        p.restore()


class EffortSlider(QSlider, _StarField):
    """Show a live preview while dragging. Commit only a released step or key press."""
    preview = Signal(str)

    def __init__(self, levels, labels, active, *, secondary=False):
        super().__init__(Qt.Horizontal)
        self.secondary = secondary
        self.levels = levels
        self.labels = labels
        self.setAccessibleName("Reasoning effort")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        # An unspecified provider default is not the lowest supported effort.
        initial = levels.index(active) if active in levels else -1
        self._outside_level = "Persistent" if active == "persistent" else "Default"
        self.setRange(min(0, initial), len(levels) - 1)
        self.setValue(initial)
        self.setTracking(False)
        self.setPageStep(1)
        self._position = float(initial)
        self._start = self._position
        self._shine = QVariantAnimation(self)
        self._shine.setDuration(470)
        self._shine.setStartValue(0.)
        self._shine.setEndValue(1.)
        self._shine.valueChanged.connect(self._frame)
        self._init_stars()
        self._keyboard = False
        self._dragged = False
        self.valueChanged.connect(self._settle)
        self._describe()
        theme().changed.connect(self._appearance)
        theme().zoom_changed.connect(self._appearance)

    def _px(self, n):
        return scaled_px(n, min(120, theme().zoom_percent))

    def sizeHint(self):
        return QSize(self._px(210), self._px(40))

    def minimumSizeHint(self):
        return QSize(self._px(100), self._px(40))

    def _track(self):
        inset = self._px(5)
        height = self._px(18 if self.secondary else 28 if self._persistent() else 22)
        return QRectF(inset, (self.height()-height)/2, self.width() - 2*inset, height)

    def _x(self, step):
        track = self._track()
        radius = track.height()/2
        return track.left() + radius + step/max(1, self.maximum()) * (track.width() - 2*radius)

    def _fraction(self, event):
        value = (event.position().x() - self._x(0)) / (self._x(1) - self._x(0))
        return max(0., min(float(self.maximum()), value))

    def set_active(self, level):
        """Sync a reset or separate Persistent choice without committing a rail stop."""
        index = self.levels.index(level) if level in self.levels else -1
        self._outside_level = "Persistent" if level == "persistent" else "Default"
        if index != self.value():
            with QSignalBlocker(self):
                self.setMinimum(min(0, index))
                self.setValue(index)
            self.cancel_drag()
        elif index < 0 and not self.isSliderDown():
            self._describe()

    def _describe(self):
        current = self.sliderPosition()
        self.setAccessibleDescription(self.labels[current] if current >= 0 else self._outside_level)
        self.preview.emit(self.accessibleDescription())
        self._sync_stars()
        self.update()

    def _appearance(self):
        if not theme().motion or not theme().intensity:
            self._shine.stop()
            self._position = float(self.sliderPosition())
        self._sync_stars()
        self.updateGeometry()
        self.update()

    def _frame(self, t):
        progress = 1 - (1 - min(1., t*3.5))**3
        self._position = self._start + (self.value() - self._start)*progress
        self._sync_stars()
        self.update()

    def _has_stars(self):
        # The two settings have a dim field even at their first stop.
        # A disabled or unset reasoning control should stay still.
        return self.secondary or self._position > 0 or self._persistent()

    def _persistent(self):
        return self.sliderPosition() < 0 and self._outside_level == "Persistent" and not self.isSliderDown()

    def _settle(self):
        self._shine.stop()
        self._start = self._position if self._position >= 0 else float(self.value())
        if self.isVisible() and theme().motion and theme().intensity:
            self._shine.start()
        else:
            self._position = float(self.value())
        self._describe()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self._shine.stop()
        self._keyboard = self._dragged = False
        self._press = event.position()
        self.setFocus(Qt.MouseFocusReason)
        self.setSliderDown(True)
        self.setSliderPosition(round(self._fraction(event)))
        self._describe()

    def mouseMoveEvent(self, event):
        if not self.isSliderDown():
            return
        if not self._dragged and (event.position()-self._press).manhattanLength() < 2:
            return
        self._dragged = True
        self._position = self._fraction(event)
        self.setSliderPosition(round(self._position))
        self._describe()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.isSliderDown():
            previous = self.value()
            self.setSliderPosition(round(self._fraction(event)))
            self.setSliderDown(False)  # Qt commits the preview with tracking off.
            if self.value() == previous:
                self._settle()

    def cancel_drag(self):
        if self.isSliderDown():
            self.setSliderPosition(self.value())
            self.setSliderDown(False)
        self._shine.stop()
        self._position = float(self.value())
        self._describe()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_stars()

    def hideEvent(self, event):
        self._stars.stop()
        self.cancel_drag()
        super().hideEvent(event)

    def wheelEvent(self, event):
        # Scrolling a long menu must not change the model.
        event.ignore()

    def step_key(self, key):
        if key in (Qt.Key_Left, Qt.Key_Down, Qt.Key_PageDown):
            target = self.value()-1
        elif key in (Qt.Key_Right, Qt.Key_Up, Qt.Key_PageUp):
            target = self.value()+1
        elif key in (Qt.Key_Home, Qt.Key_End):
            target = 0 if key == Qt.Key_Home else self.maximum()
        else:
            return False
        if not self.isSliderDown():
            self._keyboard = True
            self.setValue(max(0, target))
            self.update()
        return True

    def keyPressEvent(self, event):
        if not self.step_key(event.key()):
            event.ignore()  # Let the containing menu handle dismissal and traversal.

    @staticmethod
    def _ribbon(p, track, side, phase, strength):
        """Two illuminated folds curling in from the ends, clear of the symbol."""
        p.save()
        p.translate(track.center())
        # Reflect one end, with a different phase and tint on the far side.
        p.scale(side * track.width()/2, side * track.height()/2)
        rose = side < 0
        color = "#ff329b" if rose else "#8e51ff"
        light = "#ffc6f5" if rose else "#e3d2ff"
        bend = sin(phase*2.6 + side*1.7)
        lift = sin(phase*3.7 - side*.9)
        for layer in range(2):
            y = .46*bend + .84*layer - .56
            curve = QPainterPath(QPointF(.07, .42 + .2*lift))
            curve.cubicTo(.31, .95 - .27*bend, .44, y - 1.46, .73, y)
            curve.cubicTo(.88, y + .76, .95, .56*lift, 1.05, -.52 + .48*layer)
            edge = QLinearGradient(.07, 0, 1, 0)
            edge.setColorAt(0, _alpha(color, 0))
            edge.setColorAt(.32, _alpha(color, 44 * strength))
            edge.setColorAt(.72 + .11*lift, _alpha(light, (188 - 55*layer) * strength))
            edge.setColorAt(1, _alpha(color, 30 * strength))
            fill = QPainterPath(curve)
            fill.lineTo(1.05, 1.1)
            fill.lineTo(.07, 1.1)
            fill.closeSubpath()
            veil = QLinearGradient(.07, 0, 1, 0)
            veil.setColorAt(0, _alpha(color, 0))
            veil.setColorAt(.58, _alpha(color, (152 - 43*layer)*strength))
            veil.setColorAt(1, _alpha(color, 18*strength))
            p.fillPath(fill, veil)
            # The wider glint on the steep portion gives each fold depth.
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(edge, .067))
            p.drawPath(curve)
        p.restore()

    def _paint_persistent(self, p, bed, t):
        # Persistent is outside the finite stops. Clicking or dragging
        # the rail still selects a real supported level.
        p.save()
        p.setClipPath(bed)
        phase = self._elapsed / 2.6 if self._stars.isActive() else .16
        strength = theme().intensity
        fill = QLinearGradient(t.topLeft(), t.topRight())
        for at, color in ((0, "#fe4b97"), (.16, "#d52097"), (.34, "#9026b9"),
                          (.5, "#42096e"), (.67, "#7226cc"), (.88, "#7344fe"), (1, "#bc72ff")):
            fill.setColorAt(at, QColor(color))
        p.fillRect(t, fill)
        if strength:
            for side in (-1, 1):
                self._ribbon(p, t, side, phase, strength)
        self._paint_stars(p, bed, t)
        center = t.center()
        shadow = QRadialGradient(center, self._px(39))
        shadow.setColorAt(0, _alpha("#200433", 206))
        shadow.setColorAt(.45, _alpha("#280542", 135))
        shadow.setColorAt(1, _alpha("#460361", 0))
        p.fillRect(t, shadow)
        glaze = QLinearGradient(t.topLeft(), t.bottomLeft())
        for at, alpha in ((0, 175), (.13, 54), (.39, 0), (.77, 0), (1, 78)):
            glaze.setColorAt(at, _alpha("#ffe8ff", alpha))
        p.fillRect(t, glaze)
        draw_infinity(p, center, self._px(21), phase)
        rim = QLinearGradient(t.topLeft(), t.topRight())
        for at, alpha in ((0, 115), (.19, 230), (.5, 68), (.78, 208), (1, 128)):
            rim.setColorAt(at, _alpha("#fff1ff", alpha))
        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(rim, 1))
        p.drawPath(bed)
        p.restore()

    def paintEvent(self, event):
        c = theme().colors
        dark = QColor(c["ink"]).lightness() > 128
        accent = QColor("#d4b5ff" if dark else "#6323bb")
        t = self._track()
        r = t.height()/2
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            bed = QPainterPath()
            bed.addRoundedRect(t, r, r)
            track = QLinearGradient(t.topLeft(), t.topRight())
            for pos, color in ((0, "#6856da"), (.5, "#a556ff"), (1, "#fc5dbb")):
                track.setColorAt(pos, _alpha(color, 78 if dark else 43))
            p.fillPath(bed, track)
            rim = QLinearGradient(t.topLeft(), t.bottomLeft())
            rim.setColorAt(0, _alpha("#e8ccff", 106))
            rim.setColorAt(.4, _alpha("#ccb3ff", 30))
            rim.setColorAt(1, _alpha("#fcabed", 59))
            p.setPen(QPen(rim, 1))
            p.setBrush(Qt.NoBrush)
            p.drawPath(bed)
            p.setPen(Qt.NoPen)
            if self._keyboard and self.hasFocus():
                p.setPen(QPen(accent, 1.5))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(t.adjusted(-4, -4, 4, 4), r+4, r+4)
                p.setPen(Qt.NoPen)

            if self._persistent():
                self._paint_persistent(p, bed, t)
                return
            x, y = self._x(max(0., self._position)), t.center().y()
            if self._position >= 0:
                # Keep the moving light inside the colored area, never across the menu.
                shape = QPainterPath()
                shape.addRoundedRect(QRectF(t.left(), t.top(), x-t.left()+r, t.height()), r, r)
                fill = QLinearGradient(t.topLeft(), QPointF(x+r, t.bottom()))
                for pos, color in ((0, "#6045f9"), (.28, "#8935ff"), (.56, "#be35f7"),
                                   (.8, "#ed40ce"), (1, "#ff61a5")):
                    fill.setColorAt(pos, QColor(color))
                p.fillPath(shape, fill)
                glaze = QLinearGradient(t.topLeft(), t.bottomLeft())
                glaze.setColorAt(0, _alpha("white", 133))
                glaze.setColorAt(.3, _alpha("#ffdfff", 22))
                glaze.setColorAt(.57, _alpha("white", 0))
                glaze.setColorAt(.9, _alpha("#381072", 65))
                glaze.setColorAt(1, _alpha("#ffc7ff", 72))
                p.fillPath(shape, glaze)
                phase = self._shine.currentValue() if self._shine.state() == QVariantAnimation.Running else 0
                pulse = 4*phase*(1-phase)
                light = QRadialGradient(QPointF(x-r*(2+pulse), y-r), (3+pulse)*r)
                light.setColorAt(0, _alpha("#f7dfff", 100 + 110*pulse))
                light.setColorAt(1, _alpha("#e7c8ff", 0))
                p.fillPath(shape, light)
                if self.secondary:
                    self._paint_stars(p, bed, t, stop=x, offset=len(self.levels)*67)
                elif self._position > 0:
                    self._paint_stars(p, shape, QRectF(t.left(), t.top(), x-r-t.left(), t.height()))
                else:
                    # A quiet, static field marks the lowest reasoning stop.
                    self._paint_stars(p, bed, t, stop=x)
            dot = self._px(2)
            for i in range(len(self.levels)):
                passed = self._position > i
                p.setPen(QPen(_alpha("#351345", 168), 1))
                p.setBrush(_alpha("white", 238) if passed else _alpha(c["ink"], 186))
                p.drawEllipse(QPointF(self._x(i), y), dot, dot)
            if self._position >= 0:
                extra = (4 if self.isSliderDown() else 2) + int(self.secondary)
                radius = r + self._px(extra)
                p.setPen(Qt.NoPen)
                p.setBrush(_alpha("#18082d", 46))
                p.drawEllipse(QPointF(x, y+1.3), radius+1, radius+1)
                cap = QLinearGradient(x, y-radius, x, y+radius)
                cap.setColorAt(0, QColor("#ffffff"))
                cap.setColorAt(.64, QColor("#fff8ff"))
                cap.setColorAt(1, QColor("#dfccff"))
                p.setBrush(cap)
                p.setPen(QPen(_alpha("#492683", 50), 1))
                p.drawEllipse(QPointF(x, y), radius, radius)
