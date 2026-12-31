# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Live appearance tokens and inexpensive, painter-backed liquid materials."""
from __future__ import annotations
import math
import random
import re
import time
import weakref
from pathlib import Path
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath,
                           QPalette, QPen, QPixmap, QRadialGradient)
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QMenu, QProxyStyle, QWidget

PINK = "#ff5fc8"
PURPLE = "#b477ff"
INK = "#f5f6fa"
MUTED = "#a4abbc"
# These palettes keep their own reading surfaces, even with glass turned off.
# Intensity adjusts translucency, reflections and depth without inverting text.
GLASS_PALETTES = {
    "obsidian": {
        "base": "#08080b", "surface": "#131219", "raised": "#25242f", "field": "#0f0e14",
        "line": "#403c4e", "selection": "#393056", "ink": "#f4f2fa", "muted": "#bebacb",
        "quiet": "#a4a0b3", "accent": "#bca8ff", "secondary": "#a994ef",
        "warning": "#ffca93", "success": "#8cdcb9", "shine": "#f7f8ff",
    },
    "graphite": {
        "base": "#161719", "surface": "#242527", "raised": "#323336", "field": "#1c1d20",
        "line": "#494b50", "selection": "#41444a", "ink": "#f6f6f7", "muted": "#c7c9cc",
        "quiet": "#b2b5bc", "accent": "#c5c9cf", "secondary": "#afb3ba",
        "warning": "#fbd297", "success": "#a0d9be", "shine": "#f7f8ff",
    },
    "crimson": {
        "base": "#0e080b", "surface": "#221519", "raised": "#3d2029", "field": "#170d12",
        "line": "#60303f", "selection": "#57162c", "ink": "#fff4f6", "muted": "#e0c1c8",
        "quiet": "#ba94a2", "accent": "#ff667b", "secondary": "#ff8c9e",
        "warning": "#ffd391", "success": "#94e9c4", "shine": "#fff4e8",
    },
    "frost": {
        "base": "#e4eaf3", "surface": "#f8fafd", "raised": "#ffffff", "field": "#ffffff",
        "line": "#bec9d9", "selection": "#cfdef9", "ink": "#142039", "muted": "#3e4c65",
        "quiet": "#536079", "accent": "#3658a8", "secondary": "#5546a3",
        "warning": "#914300", "success": "#126343", "shine": "#ffffff",
    },
    "pink": {
        "base": "#08080b", "surface": "#1c121c", "raised": "#362131", "field": "#140e15",
        "line": "#583449", "selection": "#622548", "ink": "#fff2fa", "muted": "#d8b9cd",
        "quiet": "#ba98ac", "accent": "#ff8cc9", "secondary": "#ff69bc",
        "warning": "#ffca93", "success": "#8cdcb9", "shine": "#fff5fc",
    },
}
PALETTES = {
    "pink-purple": {"accent": PINK, "secondary": PURPLE},
    "red": {"accent": "#fff0d9", "secondary": "#ffe5e2"},
    **GLASS_PALETTES,
}
PALETTE_NAMES = {"pink-purple": "Signature", "red": "Red",
                 **{key: key.title() for key in GLASS_PALETTES}}
DEFAULT_PALETTE = "obsidian"
BALANCED_INTENSITY = .5
SETUP_PENDING = "appearance/setupPending"
RETIRED_PALETTES = ("lagrange", "chaos")


def _number(value, fallback, lower, upper):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return fallback
    return max(lower, min(upper, number)) if math.isfinite(number) else fallback


def _boolean(value, fallback=True):
    if isinstance(value, str):
        if value.lower() in {"false", "0", "off", "no"}:
            return False
        if value.lower() in {"true", "1", "on", "yes"}:
            return True
        return fallback
    return bool(value) if value is not None else fallback


def _mix(first, second, amount):
    a, b = QColor(first), QColor(second)
    return QColor.fromRgbF(a.redF() + (b.redF()-a.redF())*amount,
                          a.greenF() + (b.greenF()-a.greenF())*amount,
                          a.blueF() + (b.blueF()-a.blueF())*amount).name()


def _alpha(color, opacity):
    result = QColor(color)
    result.setAlpha(max(0, min(255, round(opacity))))
    return result


def _rgba(color, opacity):
    value = QColor(color)
    return f"rgba({value.red()}, {value.green()}, {value.blue()}, {round(opacity)})"


def _tokens(palette, intensity):
    colors = dict(PALETTES[palette])
    if palette in GLASS_PALETTES:
        colors["tint"] = _mix(colors["ink"], colors["accent"], .38)
        colors["heading"] = colors["ink"]
        colors["selection"] = _mix(colors["raised"], colors["selection"], .6 + .4*intensity)
        return colors
    colors.update(ink=INK, muted=MUTED, base="#0b0d12", surface="#171b24",
                  line="#303744", field="#11151c", raised="#222834", quiet="#727c90")
    colors["selection"] = _mix("#252d3a", colors["secondary"], .14 + .12*intensity)
    colors["tint"] = _mix(colors["ink"], colors["accent"], .38)
    colors["heading"] = colors["ink"]
    if palette == "pink-purple":
        richness = intensity ** .65
        for name, color in {"base": "#000000", "surface": "#16071f", "field": "#050207",
                            "raised": "#33103f", "line": "#673168", "quiet": "#9276a0",
                            "muted": "#c6a7d4", "ink": "#fff0fc"}.items():
            colors[name] = _mix(colors[name], color, richness)
        for name, color in {"glass_start": "#7004d5", "glass_middle": "#2808c0",
                            "glass_end": "#090426", "glass_rim": "#e1baff"}.items():
            colors[name] = _mix("#171b24" if name != "glass_rim" else "#69758b", color, richness)
        colors["surface"] = _mix("#171b24", "#180745", richness)
        colors["field"] = _mix("#11151c", "#0c0433", richness)
        colors["raised"] = _mix("#222834", "#4213a1", richness)
        colors["line"] = _mix("#303744", "#9364cd", richness)
        colors["muted"] = _mix(MUTED, "#ded2f4", richness)
        colors["selection"] = _mix("#252d3a", "#6626c7", richness)
        colors["heading"] = _mix(colors["ink"], "#f599df", richness)
        colors["tint"] = _mix(colors["ink"], "#ffb6e8", richness)
    elif palette == "red":
        richness = intensity ** .72
        for name, color in {"base": "#100e10", "surface": "#551124", "field": "#370a17",
                            "raised": "#78172c", "line": "#b96d71", "quiet": "#e7bfbe",
                            "muted": "#ffe4dd", "ink": "#fff9f5"}.items():
            colors[name] = _mix(colors[name], color, richness)
        colors["selection"] = _mix("#252d3a", "#921d37", richness)
        colors["backdrop"] = _mix("#0b0d12", "#963847", richness)
        colors["heading"] = _mix(colors["ink"], "#ffede2", richness)
        colors["tint"] = _mix(colors["ink"], "#ffe6d6", richness)
    return colors


class GlassWidgetStyle(QProxyStyle):
    def polish(self, target):
        # Native text context menus and tooltips also need transparent corners.
        if isinstance(target, QMenu) or (isinstance(target, QLabel) and target.windowType() == Qt.ToolTip):
            target.setAttribute(Qt.WA_TranslucentBackground)
        return super().polish(target)


ZOOM_MIN, ZOOM_MAX = 80, 150
ZOOM_KEY = "appearance/zoomPercent"


def scaled_px(pixels, percent):
    return (pixels * percent + 50) // 100


class GlassTheme(QObject):
    changed = Signal()
    material_applied = Signal()
    zoom_changed = Signal()

    def __init__(self, parent, *, settings=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else QSettings("DREN", "ModelInsightsPublic")
        # A previous installation can have a window layout but no explicit theme.
        # Inspect it before creating the main window, which writes its own settings.
        self.needs_setup = not self.settings.allKeys() or (
            self.settings.value(SETUP_PENDING, False, type=bool)
            and not self.settings.contains("appearance/palette"))
        self.zoom_percent = round(_number(self.settings.value(ZOOM_KEY, 100), 100, ZOOM_MIN, ZOOM_MAX))
        self.palette_name = self.settings.value("appearance/palette", DEFAULT_PALETTE if self.needs_setup else "pink-purple")
        if self.palette_name in RETIRED_PALETTES:
            self.palette_name = DEFAULT_PALETTE
        if not isinstance(self.palette_name, str) or self.palette_name not in PALETTES:
            self.palette_name = "pink-purple"
        intensity_key = "appearance/intensity" if self.settings.contains("appearance/intensity") else "appearance/glass"
        default_level = BALANCED_INTENSITY if self.needs_setup else .55
        self.intensity = _number(self.settings.value(intensity_key, default_level), default_level, 0., 1.)
        self.motion = _boolean(self.settings.value("appearance/motion", True))
        self.speed = _number(self.settings.value("appearance/speed", .045), .045, .025, .5)
        self.colors = _tokens(self.palette_name, self.intensity)
        self.phase = 0.0
        self.ambient_phase = 24 / 224
        self._last_ambient = 0.
        self.last = time.monotonic()
        self.widgets = weakref.WeakSet()
        self.animated = weakref.WeakSet()
        self.observed_windows = weakref.WeakSet()
        self.timer = QTimer(self)
        self.timer.setInterval(40)  # At most 25 Hz; no stylesheet work in a tick.
        self.timer.timeout.connect(self.tick)
        self._wake_timer = QTimer(self)
        self._wake_timer.setSingleShot(True)
        self._wake_timer.timeout.connect(self.wake)
        self._style_timer = QTimer(self)
        self._style_timer.setSingleShot(True)
        self._style_timer.setInterval(80)
        self._style_timer.timeout.connect(self.apply)
        parent.applicationStateChanged.connect(self.wake)

    @property
    def glass(self):
        return self.intensity

    @glass.setter
    def glass(self, value):
        self.configure(intensity=value)

    def register(self, widget, animated=False):
        self.widgets.add(widget)
        widget.installEventFilter(self)
        self._watch_window(widget)
        if animated:
            self.animated.add(widget)
        self.wake()

    def _watch_window(self, widget):
        window = widget.window()
        if window not in self.observed_windows:
            window.installEventFilter(self)
            self.observed_windows.add(window)

    def eventFilter(self, watched, event):
        # A surface acquires its final window when attached to its layout.
        if event.type() in (QEvent.Show, QEvent.ParentChange) and isinstance(watched, QWidget):
            self._watch_window(watched)
        if event.type() in (QEvent.Show, QEvent.Hide, QEvent.WindowStateChange):
            if not self._wake_timer.isActive():
                self._wake_timer.start(0)
        return False

    def _visible_animated(self):
        visible = []
        for widget in list(self.animated):
            try:
                # Red panes only change with geometry or intensity.
                if self.palette_name == "red" and isinstance(widget, (GlassBackdrop, GlassFrame)):
                    continue
                if not widget.isVisible() or widget.window().isMinimized():
                    continue
                if isinstance(widget, GradientTitle) and not widget.uses_gradient(self):
                    continue
                visible.append(widget)
            except RuntimeError:
                self.animated.discard(widget)
        return visible

    def wake(self, *_):
        if self.motion and self.intensity > 0 and self._visible_animated():
            if not self.timer.isActive():
                self.last = time.monotonic()
                self.timer.start()
        else:
            self.timer.stop()

    def tick(self):
        visible = self._visible_animated()
        if not self.motion or self.intensity <= 0 or not visible:
            self.timer.stop()
            return
        now = time.monotonic()
        elapsed = min(max(0., now-self.last), .1)
        self.phase = (self.phase + elapsed*self.speed) % 1
        # At the default speed the Labs lights drift for 112 seconds each way.
        self.ambient_phase = (self.ambient_phase + elapsed*self.speed/(224*.045)) % 1
        self.last = now
        # Updating the backdrop also invalidates all translucent descendants.
        # Throttle only that subtle lighting. Active indicators, previews and
        # the independent glass-tab and swarm animations keep their own pace.
        ambient_due = now - self._last_ambient >= .25
        if ambient_due:
            self._last_ambient = now
        for widget in visible:
            if not ambient_due and (isinstance(widget, GlassBackdrop)
                                    or isinstance(widget, GlassFrame) and not widget.animated_surface
                                    or widget.objectName() == "Sidebar"):
                continue
            widget.update()

    def configure(self, *, palette=None, intensity=None, motion=None, speed=None, glass=None, persist=True,
                  transition=True):
        previous = (self.palette_name, self.intensity, self.motion, self.speed)
        from theme_transition import capture_windows, reveal_windows, cancel_reveals
        requested_intensity = intensity if intensity is not None else glass
        next_intensity = self.intensity if requested_intensity is None else _number(requested_intensity, self.intensity, 0., 1.)
        next_motion = self.motion if motion is None else _boolean(motion, self.motion)
        changed_palette = isinstance(palette, str) and palette in PALETTES and palette != self.palette_name
        snapshots = capture_windows(QApplication.instance()) if transition and changed_palette and next_motion and next_intensity > 0 else []
        if not transition or not next_motion or next_intensity <= 0:
            cancel_reveals(QApplication.instance())
        if isinstance(palette, str) and palette in PALETTES:
            self.palette_name = palette
        if intensity is None:
            intensity = glass
        if intensity is not None:
            self.intensity = _number(intensity, self.intensity, 0., 1.)
        if motion is not None:
            self.motion = _boolean(motion, self.motion)
        if speed is not None:
            self.speed = _number(speed, self.speed, .025, .5)
        if persist:
            self.needs_setup = False
            self.settings.remove(SETUP_PENDING)
            for key, value in (("palette", self.palette_name), ("intensity", self.intensity),
                               ("motion", self.motion), ("speed", self.speed), ("glass", self.intensity)):
                self.settings.setValue("appearance/"+key, value)
        current = (self.palette_name, self.intensity, self.motion, self.speed)
        if current != previous:
            self.colors = _tokens(self.palette_name, self.intensity)
            if current[0] != previous[0]:
                self.apply()
            elif current[1] != previous[1]:
                # Repaint immediately and coalesce native styling during rapid choices.
                self._style_timer.start()
            for widget in list(self.widgets):
                try:
                    widget.update()
                except RuntimeError:
                    self.widgets.discard(widget)
            self.changed.emit()
        self.wake()
        if snapshots:
            reveal_windows(snapshots, self.colors["accent"], self.colors["secondary"])

    def set_zoom(self, percent, *, persist=True):
        percent = max(ZOOM_MIN, min(ZOOM_MAX, percent))
        if percent == self.zoom_percent:
            return
        self.zoom_percent = percent
        if persist:
            self.settings.setValue(ZOOM_KEY, percent)
        self.zoom_changed.emit()

    def apply(self):
        self._style_timer.stop()
        app = QApplication.instance()
        if app is None:
            return
        # Once a stylesheet is installed, Qt exposes a proxy style whose
        # objectName is empty. Testing that name on every apply would reset
        # Fusion and repolish the entire widget tree even for an unchanged theme.
        if not getattr(app, "_dren_fusion_initialized", False):
            app.setStyle(GlassWidgetStyle("Fusion"))
            app._dren_fusion_initialized = True
        c = self.colors
        palette = QPalette()
        window_color = QColor(c["base"])
        if app.platformName().startswith("wayland"):
            # Qt's Wayland decoration reads Window for the native title and borders.
            # The content backdrop paints its own base independently.
            tint = .10 + .23 * self.intensity
            chrome_accent = "#fa3a35" if self.palette_name == "red" else c["secondary"]
            window_color = _alpha(_mix(c["surface"], chrome_accent, tint), 255 - 50 * self.intensity)
        for role, color in ((QPalette.Window, window_color), (QPalette.WindowText, c["ink"]),
                            (QPalette.Base, c["field"]), (QPalette.AlternateBase, c["surface"]),
                            (QPalette.Text, c["ink"]), (QPalette.Button, c["raised"]),
                            (QPalette.ButtonText, c["ink"]), (QPalette.Highlight, c["selection"]),
                            (QPalette.HighlightedText, c["ink"]), (QPalette.Link, c["accent"]),
                            (QPalette.PlaceholderText, c["quiet"]), (QPalette.ToolTipBase, c["raised"]),
                            (QPalette.ToolTipText, c["ink"])):
            palette.setColor(role, QColor(color))
        for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
            palette.setColor(QPalette.Disabled, role, QColor(c["quiet"]))
        if self.palette_name in GLASS_PALETTES:
            palette.setColor(QPalette.Mid, QColor(c["line"]))
            palette.setColor(QPalette.LinkVisited, QColor(c["secondary"]))
        if app.palette() != palette:
            app.setPalette(palette)
        stylesheet = build_stylesheet(self.palette_name, self.intensity)
        if app.styleSheet() != stylesheet:
            app.setStyleSheet(stylesheet)
            self.material_applied.emit()


def theme():
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("Create a QApplication before using the DREN theme")
    if not hasattr(app, "dren_glass_theme"):
        app.dren_glass_theme = GlassTheme(app)
    return app.dren_glass_theme


_VIVID_SURFACE_COLORS = {
    "ink": "#faf3ff", "muted": "#e7d8fa", "quiet": "#b5a4ca",
    "base": "#090426", "surface": "#160747", "field": "#0c0433",
    "raised": "#3c1490", "line": "#9770cd", "selection": "#6128b2",
    "accent": "#f0a6eb", "secondary": "#c9b8ff", "tint": "#eed6ff",
    "heading": "#faf3ff", "warning": "#f2c48f", "success": "#9bd9b9",
}


def surface_colors(widget):
    """Resolve foregrounds from the actual material beneath a widget."""
    state = theme()
    if state.palette_name == "pink-purple" and state.intensity > 0:
        ancestor = widget
        while ancestor is not None:
            if isinstance(ancestor, GlassFrame):
                return _VIVID_SURFACE_COLORS
            ancestor = ancestor.parentWidget() if isinstance(ancestor, QWidget) else None
    return state.colors


class GlassBackdrop(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._grain = None
        theme().register(self, True)

    def _paint_labs(self, painter, state):
        # Match the two elliptical gradients on drenlabs.github.io, including
        # their 6% overscan. Keep the grain stationary as the lights move.
        width, height = self.width()*1.12, self.height()*1.12
        drift = .5 - .5 * math.cos(state.ambient_phase * math.tau)
        dx = -.06*self.width() + width*(-.024 + .06*drift)
        dy = -.06*self.height() + height*(.016 - .043*drift)
        amount = state.intensity / BALANCED_INTENSITY
        if state.palette_name == "pink":
            amount *= 2
        for x, y, rx, ry, inner, outer, mid, end in (
                (.94, .94, .55, .62, ("#6226e2", .105), ("#5523c4", .052), .44, .88),
                (.08, .07, .50, .60, ("#fa2b9c", .066), ("#e42492", .032), .41, .87)):
            gradient = QRadialGradient(QPointF(0, 0), 1.)
            gradient.setColorAt(0, _alpha(inner[0], 255*inner[1]*amount))
            gradient.setColorAt(mid, _alpha(outer[0], 255*outer[1]*amount))
            gradient.setColorAt(end, _alpha(outer[0], 0))
            painter.save()
            painter.translate(dx + x*width, dy + y*height)
            painter.scale(rx*width, ry*height)
            painter.fillRect(QRectF(-1, -1, 2, 2), gradient)
            painter.restore()
        if self._grain is None:
            noise = random.Random(47).randbytes(192*192)
            self._grain = QPixmap.fromImage(QImage(noise, 192, 192, 192, QImage.Format_Grayscale8))
        painter.setOpacity(.019)
        painter.drawTiledPixmap(self.rect(), self._grain)

    def paintEvent(self, event):
        state = theme()
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(state.colors.get("backdrop", state.colors["base"])))
        strength = state.intensity ** 1.6
        if strength <= 0:
            return
        if state.palette_name in ("obsidian", "pink"):
            self._paint_labs(painter, state)
            return
        if state.palette_name in GLASS_PALETTES:
            # The window supplies the color behind all of the translucent panes.
            # A broad, slowly moving falloff keeps large reading areas quiet.
            c = state.colors
            light = .10 * math.sin(state.phase * math.tau)
            ground = QLinearGradient(0, 0, self.width(), self.height())
            ground.setColorAt(0, _mix(c["base"], c["accent"], strength * (.16 + light)))
            ground.setColorAt(.53 + light, c["base"])
            ground.setColorAt(1, _mix(c["base"], c["secondary"], strength * (.12 - light)))
            painter.fillRect(self.rect(), ground)
            return
        if state.palette_name == "pink-purple":
            ground = QLinearGradient(0, 0, self.width(), self.height())
            for stop, color in ((0, "#30058e"), (.42, "#16066b"), (.78, "#07042b"), (1, "#02010b")):
                ground.setColorAt(stop, _alpha(color, 255*strength))
            painter.fillRect(self.rect(), ground)
            drift = .025*math.sin(state.phase*math.tau)
            for x, y, radius, color in ((.13+drift, .12, .48, "#7d10dc"),
                                        (.51-drift, .30, .50, "#3522e8")):
                field = QRadialGradient(QPointF(self.width()*x, self.height()*y), self.width()*radius)
                field.setColorAt(0, _alpha(color, 65*state.intensity))
                field.setColorAt(1, _alpha(color, 0))
                painter.fillRect(self.rect(), field)
            return


def paint_red_underlay(widget, painter, outline):
    """Isolate the first glass surface from the brighter exposed window."""
    ancestor = widget.parentWidget()
    while ancestor is not None:
        if isinstance(ancestor, GlassBackdrop):
            painter.fillPath(outline, QColor(theme().colors["base"]))
            return
        if ancestor.property("contentSurface") or ancestor.objectName() in {"Sidebar", "ConversationHeader"}:
            return
        ancestor = ancestor.parentWidget()


def _paint_scarlet_glass(widget, painter, rect, level):
    """Keep the scarlet tint and edge lighting within the bounds of each control."""
    floating = widget.objectName() in {"ComposerGroup", "ConversationHeader"}
    radius = min(rect.height() / 2, 11 + (16 if floating else 10) * level)
    outline = QPainterPath()
    outline.addRoundedRect(rect, radius, radius)
    paint_red_underlay(widget, painter, outline)
    painter.save()
    painter.setClipPath(outline, Qt.IntersectClip)

    glaze = QLinearGradient(rect.topLeft(), rect.bottomRight())
    pigments = ("#df293a", "#b11832", "#78112b") if floating else ("#42151f", "#2d121b", "#201116")
    opacity = 247 - 42 * level
    for stop, color in zip((0, .55, 1), pigments):
        glaze.setColorAt(stop, _alpha(_mix("#171b24", color, level), opacity))
    painter.fillPath(outline, glaze)

    if floating:
        return_light = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        return_light.setColorAt(0, _alpha("#ffe3cf", 55 * level))
        return_light.setColorAt(.17, _alpha("#ffbeab", 14 * level))
        return_light.setColorAt(.65, Qt.transparent)
        return_light.setColorAt(1, _alpha("#ffad95", 25 * level))
        painter.fillPath(outline, return_light)
    painter.restore()

    rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
    for stop, color, alpha in ((0, "#fff5e7", 200), (.22, "#ffd3bf", 99),
                                (.54, "#ff9d92", 51), (.82, "#ff9b85", 77), (1, "#ffdebf", 155)):
        rim.setColorAt(stop, _alpha(color, 25 + (alpha - 25) * level * (1 if floating else .70)))
    painter.setPen(QPen(rim, 1.1))
    painter.setBrush(Qt.NoBrush)
    painter.drawPath(outline)
    if floating:
        inset = 2 + 1.5 * level
        edge = rect.adjusted(inset, inset, -inset, -inset)
        painter.setPen(QPen(_alpha("#ffceac", 43 * level), 1))
        painter.drawRoundedRect(edge, max(0, radius - inset), max(0, radius - inset))


class GlassHeader(QFrame):
    """A thin translucent control surface over the conversation backdrop."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ConversationHeader")
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(7, 3, 7, 3)
        self.row.setSpacing(6)
        theme().register(self)

    def paintEvent(self, event):
        state = theme()
        c, level = state.colors, state.intensity
        rect = QRectF(self.rect()).adjusted(.75, .75, -.75, -.75)
        radius = min(rect.height() / 2, 10 + 9 * level)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        if state.palette_name == "red" and level > 0:
            _paint_scarlet_glass(self, painter, rect, level)
            return
        body = QLinearGradient(rect.topLeft(), rect.bottomRight())
        tint_strength = level if state.palette_name == "pink-purple" else .65 * level
        if state.palette_name in GLASS_PALETTES:
            tint_strength = .24 * level
        for stop, token, tint in ((0, "accent", .56), (.48, "secondary", .37), (1, "secondary", .19)):
            body.setColorAt(stop, _alpha(_mix(c["surface"], c[token], tint * tint_strength), 239 - 110 * level))
        painter.setBrush(body)
        rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
        rim.setColorAt(0, _alpha(c["tint"], 55 + 95 * level))
        rim.setColorAt(.55, _alpha(c["secondary"], 36 + 22 * level))
        rim.setColorAt(1, _alpha(c["tint"], 43 + 40 * level))
        painter.setPen(QPen(rim, 1))
        painter.drawRoundedRect(rect, radius, radius)
        sheen = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        sheen.setColorAt(0, _alpha("#ffffff", 37 * level))
        sheen.setColorAt(.45, _alpha(c["tint"], 5 * level))
        sheen.setColorAt(1, _alpha(c["secondary"], 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(sheen)
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), radius - 1, radius - 1)


class GlassFrame(QFrame):
    def __init__(self, parent=None, *, animated=False, radius=12):
        super().__init__(parent)
        self.setProperty("contentSurface", True)
        self.animated_surface = animated
        self.radius = radius
        # Roles are assigned after construction, so register the surface now.
        theme().register(self, True)

    def paintEvent(self, event):
        state = theme()
        # Let the Labs background run through the conversation. The composer
        # and inspector provide their own glass, including during tab drags.
        if self.objectName() == "ConversationPanel" and state.palette_name in ("obsidian", "pink"):
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(.75, .75, -.75, -.75)
        if state.intensity > 0:
            self.paint_content_material(painter, rect, state)
            return
        # Matte mode omits reflections and ambient effects, preserving the
        # original dark metric gradient on the two vivid themes.
        role = self.objectName()
        radius = 8 if role == "Sidebar" else min(12, self.radius)
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        painter.setClipPath(path)
        if role == "MetricCard" and state.palette_name not in GLASS_PALETTES:
            body = QLinearGradient(rect.topLeft(), rect.bottomRight())
            body.setColorAt(0, QColor("#252d3b"))
            body.setColorAt(1, QColor("#171d28"))
            painter.fillPath(path, body)
        else:
            painter.fillPath(path, QColor(state.colors["surface"]))
        painter.setClipping(False)
        painter.setBrush(Qt.NoBrush)
        rim = state.colors["ink"] if state.palette_name in GLASS_PALETTES else "#bdc9e2"
        painter.setPen(QPen(_alpha(rim, 26), 1))
        painter.drawPath(path)

    def paint_content_material(self, painter, rect, state):
        """Shared light through glass, with a distinct control layer."""
        if state.palette_name == "pink-purple":
            radius = (12 + 10*state.intensity) if self.objectName() == "ComposerGroup" else (10 + 8*state.intensity)
            self.paint_vivid_material(painter, rect, state, radius)
            return
        if state.palette_name == "red":
            _paint_scarlet_glass(self, painter, rect, state.intensity)
            return
        level, c = state.intensity, state.colors
        floating = self.objectName() == "ComposerGroup"
        radius = (12 + 10*level) if floating else (10 + 8*level)
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        painter.setClipPath(path)
        # Each translucent pane reveals the backdrop instead of restarting a
        # full-strength color ramp. Reading surfaces stay visually quiet.
        neutral = c["raised"] if floating else c["surface"]
        bottom = _mix(neutral, c["base"], .54 * level)
        opacity = 249 - (59 if floating else 90)*level
        body = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        body.setColorAt(0, _alpha(neutral, opacity))
        body.setColorAt(1, _alpha(bottom, opacity + 6))
        painter.fillPath(path, body)
        window = self.window()
        origin = self.mapTo(window, self.rect().topLeft())
        window_width, window_height = max(1, window.width()), max(1, window.height())
        drift = .025*math.sin(state.phase*math.tau)
        for x, y, token, alpha in ((.16+drift, .05, "accent", 12), (.76-drift, .28, "secondary", 9)):
            glow = QRadialGradient(QPointF(window_width*x-origin.x(), window_height*y-origin.y()), window_width*.7)
            glow.setColorAt(0, _alpha(c[token], alpha*level))
            glow.setColorAt(1, _alpha(c[token], 0))
            painter.fillPath(path, glow)
        # Upper reflection and a thin return edge give depth without a bright
        # outline competing with the content of every panel.
        reflection_depth = 120.
        reflection = QLinearGradient(rect.topLeft(), QPointF(rect.left(), rect.top()+min(reflection_depth, rect.height())))
        shine = c["shine"]
        reflection.setColorAt(0, _alpha(shine, (17 if floating else 9)*level))
        reflection.setColorAt(.28, _alpha(c["tint"], 3*level))
        reflection.setColorAt(1, _alpha(c["tint"], 0))
        painter.fillPath(path, reflection)
        painter.setClipping(False)
        painter.setBrush(Qt.NoBrush)
        rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
        for stop, color, alpha in ((0, shine, 65 if floating else 42),
                                    (.22, c["tint"], 30), (.55, c["tint"], 12),
                                    (.86, c["secondary"], 22), (1, shine, 38)):
            rim.setColorAt(stop, _alpha(color, 20+(alpha-20)*level))
        painter.setPen(QPen(rim, 1))
        painter.drawPath(path)
        inner = rect.adjusted(1.5, 1.5, -1.5, -1.5)
        painter.setPen(QPen(_alpha(shine, (12 if floating else 5)*level), 1))
        painter.drawRoundedRect(inner, max(1., radius-1.5), max(1., radius-1.5))


    @staticmethod
    def paint_vivid_material(painter, rect, state, radius):
        """The 2.8 glass lighting, colored to the supplied violet/blue reference."""
        level, c = state.intensity, state.colors
        rich = level ** .65
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        painter.setClipPath(path)
        body = QLinearGradient(rect.topLeft(), rect.bottomRight())
        body.setColorAt(0, _alpha(c["glass_start"], 250-14*level))
        body.setColorAt(.46, _alpha(c["glass_middle"], 250-18*level))
        body.setColorAt(1, _alpha(c["glass_end"], 250-12*level))
        painter.fillPath(path, body)
        sheen = QLinearGradient(rect.topLeft(), QPointF(rect.left(), rect.top()+min(140., rect.height()*.65)))
        for stop, color, alpha in ((0, "#f7ddff", 48), (.10, "#d389ff", 18),
                                   (.42, "#8f68ff", 3), (1, "#8f68ff", 0)):
            sheen.setColorAt(stop, _alpha(color, alpha*rich))
        painter.fillPath(path, sheen)
        # A broad, fading reflection retains the current quiet ambient motion.
        progress = state.phase
        fade = math.sin(math.pi*progress) ** 2
        center = QPointF(rect.left()+rect.width()*(.1+.8*progress), rect.top()+rect.height()*.35)
        glow = QRadialGradient(center, max(220., rect.width()*.88, rect.height()*.95))
        glow.setColorAt(0, _alpha("#e37df4", 24*rich*fade))
        glow.setColorAt(.55, _alpha("#9372ff", 14*rich*fade))
        glow.setColorAt(1, _alpha("#9372ff", 0))
        painter.fillPath(path, glow)
        painter.setClipping(False)
        painter.setBrush(Qt.NoBrush)
        rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
        for stop, color, alpha in ((0, "#f3d6ff", 185), (.22, "#dca1ff", 135),
                                   (.68, "#aa8aff", 125), (1, "#e8c8ff", 155)):
            rim.setColorAt(stop, _alpha(color, 30+(alpha-30)*rich))
        painter.setPen(QPen(rim, 1.1))
        painter.drawPath(path)
        painter.setPen(QPen(_alpha("#ecd9ff", 30*rich), 1))
        painter.drawRoundedRect(rect.adjusted(2.4, 2.4, -2.4, -2.4), radius-2.4, radius-2.4)



class GradientTitle(QLabel):
    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        theme().register(self, True)

    def sizeHint(self):
        self.ensurePolished()
        metrics = QFontMetricsF(self.font())
        return QSize(math.ceil(metrics.horizontalAdvance(self.text()))+8, math.ceil(metrics.height())+8)

    def minimumSizeHint(self):
        hint = self.sizeHint()
        return hint if self.objectName() == "Brand" else QSize(min(100, hint.width()), hint.height())

    def uses_gradient(self, state):
        return (state.intensity >= .15 and self.objectName() != "SectionTitle"
                and (state.palette_name == "pink-purple" or self.objectName() != "ModelTitle"))

    def paintEvent(self, event):
        state = theme()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        metrics = QFontMetricsF(self.font())
        text = metrics.elidedText(self.text(), Qt.ElideRight, max(1, self.width()-4))
        baseline = (self.height()+metrics.ascent()-metrics.descent())/2
        path = QPainterPath()
        path.addText(QPointF(1, baseline), self.font(), text)
        if not self.uses_gradient(state):
            painter.fillPath(path, QColor(surface_colors(self)["ink"]))
            return
        span = max(220, self.width()*1.2)
        shift = state.phase*span
        gradient = QLinearGradient(shift, 0, shift+span, 0)
        gradient.setSpread(QLinearGradient.RepeatSpread)
        if state.palette_name == "pink-purple":
            for stop, color in ((0, "#ff79d1"), (.26, "#e38cfa"), (.44, "#ffb6e8"),
                                (.51, "#fff0fc"), (.57, "#ffb6e8"), (.78, "#be8aff"), (1, "#ff79d1")):
                gradient.setColorAt(stop, QColor(_mix(state.colors["ink"], color, .25*state.intensity)))
            painter.setPen(QPen(_alpha("#f6bcf5", 115*state.intensity), .45))
            painter.setBrush(gradient)
            painter.drawPath(path)
            return
        for stop, color in ((0, state.colors["ink"]), (.28, _mix(state.colors["ink"], state.colors["accent"], .55*state.intensity)),
                            (.54, state.colors["ink"] if state.palette_name == "frost" else "#ffffff"),
                            (.72, _mix(state.colors["ink"], state.colors["secondary"], .57*state.intensity)),
                            (1, state.colors["ink"])):
            gradient.setColorAt(stop, QColor(color))
        painter.fillPath(path, gradient)


class SamplePlot(QWidget):
    """A histogram or step/loss plot containing only supplied measurements."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = []
        self.mode = "bars"
        self.setMinimumHeight(135)
        theme().register(self)

    def set_values(self, values, mode="bars"):
        self.values, self.mode = list(values), mode
        self.update()

    def paintEvent(self, event):
        c = surface_colors(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        box = QRectF(self.rect()).adjusted(15, 15, -15, -22)
        if not self.values:
            painter.setPen(QColor(c["muted"]))
            painter.drawText(box, Qt.AlignCenter, "Measured data will appear here")
            return
        maximum = max(self.values) or 1
        gradient = QLinearGradient(box.bottomLeft(), box.topRight())
        gradient.setColorAt(0, QColor(_mix(c["secondary"], c["base"], .3)))
        gradient.setColorAt(.6, QColor(c["accent"]))
        gradient.setColorAt(1, QColor(c["tint"]))
        painter.setPen(QColor(c["line"]))
        painter.drawLine(box.bottomLeft(), box.bottomRight())
        if self.mode == "bars":
            width = box.width()/len(self.values)
            painter.setPen(Qt.NoPen)
            painter.setBrush(gradient)
            for index, value in enumerate(self.values):
                height = value/maximum*box.height()
                painter.drawRoundedRect(QRectF(box.left()+index*width, box.bottom()-height, max(1, width-3), height), 3, 3)
        else:
            path = QPainterPath()
            for index, value in enumerate(self.values):
                point = QPointF(box.left()+index/max(1, len(self.values)-1)*box.width(), box.bottom()-value/maximum*box.height())
                path.moveTo(point) if index == 0 else path.lineTo(point)
            painter.setPen(QPen(gradient, 2))
            painter.drawPath(path)
            painter.setBrush(QColor(c["accent"]))
            painter.drawEllipse(path.currentPosition(), 3, 3)
        painter.setPen(QColor(c["muted"]))
        painter.drawText(15, self.height()-4, "Sample distribution" if self.mode == "bars" else "Training steps → loss")



# Pink/purple/black glass materials; layout and sizing stay in the shared QSS.
_PINK_SURFACES = """
QPushButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #7025b9,stop:.45 #3915a3,stop:1 #11052d); border: 1px solid rgba(219,190,227,45); border-top-color: rgba(255,236,255,70); }
QPushButton:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #8f35d8,stop:.5 #5426c4,stop:1 #200840); border-color: rgba(244,190,232,105); }
QPushButton:pressed { background: rgba(96,46,92,200); }
QPushButton:disabled { color: #74617e; background: rgba(20,10,29,170); border-color: #422548; }
QPushButton#Primary { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #9f32d5,stop:.47 #5c27c2,stop:1 #15053f); border-color: #ed91dc; border-top-color: #ffe0f8; color: #fff6fd; }
QPushButton#Primary:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #ed50ac,stop:.47 #9452d4,stop:1 #20102a); }
QPushButton#Primary:disabled { background: #44203f; color: #92768e; border-color: #633a62; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: rgba(8,3,16,205); border: 1px solid rgba(194,120,220,95); border-top-color: rgba(227,169,244,125); selection-background-color: #a63d91; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #ff86d5; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: #80668d; background: rgba(10,5,17,150); border-color: #352039; }
QCheckBox:disabled { color: #80668d; }
QComboBox QAbstractItemView { background: #190b25; selection-background-color: #773394; }
QPlainTextEdit, QTextBrowser#Transcript { background: rgba(7,3,14,160); border: 1px solid rgba(171,105,197,65); selection-background-color: #823c88; }
QListWidget#ModelList::item { border: 1px solid transparent; }
QListWidget#ModelList::item:hover { background: rgba(111,36,120,75); }
QTabBar::tab { background: rgba(29,12,40,150); color: #cbb0d4; }
QTabBar::tab:selected { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #7f2057,stop:.48 #542380,stop:1 #0a040f); color: #ffe1f7; }
QTabBar::tab:hover { color: #fff0fc; background: rgba(112,44,132,145); }
QScrollBar::handle:vertical { background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #be5b9e,stop:1 #7c4ca8); }
QTableView, QTableWidget, QTreeWidget { background: rgba(8,7,14,40); alternate-background-color: rgba(255,230,255,5); border: none; gridline-color: #302632; selection-background-color: #5421a4; selection-color: #fff0fb; }
QHeaderView::section { background: #1a0b48; color: #baacbf; border: none; border-bottom: 1px solid rgba(255,230,255,18); }
QProgressBar { background: #291332; border: 1px solid #6b396d; }
QProgressBar::chunk { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #ff67c6,stop:1 #9e6aff); }
QCheckBox { background: transparent; }
QCheckBox::indicator { border: 1px solid #ab65b6; background: #160a20; }
QCheckBox::indicator:checked { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #ff69c9,stop:1 #a36bff); border-color: #ffd2f4; }
QSlider::groove:horizontal { background: #392044; }
QSlider::sub-page:horizontal { background: #ba5bc8; }
QSlider::handle:horizontal { background: #f4c4fa; border: 1px solid #b67ad9; }
QPushButton#Navigation, QComboBox#ThemeSelector { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #7416ca,stop:.45 #3414b4,stop:1 #0a0427); border: 1px solid rgba(222,127,233,110); border-top-color: rgba(255,211,251,150); }
QPushButton#Navigation:checked { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #9f32d5,stop:.47 #5c27c2,stop:1 #15053f); border-color: #ed91dc; border-top-color: #ffe0f8; color: #fff6fd; }
QPushButton#Navigation:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #9430da,stop:.45 #5128c3,stop:1 #1c0844); border-color: #ed8ae9; }
QLabel#ModelTitle, QLabel#SectionTitle { color: #f599df; }
QLabel#MetricValue { color: #ffe1f7; }
QFrame#ComposerGroup { background: transparent; border: none; }
QPlainTextEdit#Composer, QTextBrowser#Transcript { background: transparent; border: none; }
QPushButton#Quiet { background: transparent; border-color: transparent; color: #c6a7d4; }
QPushButton#Quiet:hover, QPushButton#InspectorToggle:checked { background: #43185e; border-color: #ba63bd; color: #ffb6e8; }
"""


_RED_SURFACES = """
QPushButton { background: rgba(61,36,42,180); border: 1px solid rgba(237,182,178,45); border-top-color: rgba(255,229,217,70); }
QPushButton:hover { background: rgba(105,40,51,205); border-color: rgba(255,163,151,110); }
QPushButton:pressed { background: rgba(132,35,53,200); }
QPushButton:disabled { color: #a57a80; background: #32131c; border-color: #66333f; }
QPushButton#Primary { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #c62c3c,stop:.5 #96203c,stop:1 #390813); border-color: #ff8c78; border-top-color: #ffe0c7; color: #fff6f0; }
QPushButton#Primary:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #d33643,stop:.5 #b12b49,stop:1 #4d0d1c); color: #fff6f0; }
QPushButton#Primary:disabled { background: #4c1a27; color: #b18b91; border-color: #783847; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: rgba(21,3,9,215); border: 1px solid #a14654; border-top-color: #ce796f; selection-background-color: #a52d43; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #ff9a85; }
QComboBox QAbstractItemView { background: #300b17; selection-background-color: #9c2d45; }
QPlainTextEdit, QTextBrowser { background: rgba(16,3,8,195); border: 1px solid #833644; selection-background-color: #992d44; }
QListWidget#ModelList::item:hover { background: rgba(174,36,63,80); }
QTabBar::tab { background: #330c1b; color: #ebbfbd; }
QTabBar::tab:selected { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #a22438,stop:.5 #71182e,stop:1 #240610); border-color: #d45e68; color: #fff1e8; }
QTabBar::tab:hover { background: #792238; color: #fff4ed; }
QTableView, QTableWidget, QTreeWidget { background: rgba(14,7,10,40); alternate-background-color: rgba(255,230,225,5); border: none; gridline-color: #35262b; selection-background-color: #6d2738; selection-color: #fff3ec; }
QHeaderView::section { background: rgba(255,230,225,8); color: #c8b1ae; border: none; border-bottom: 1px solid rgba(255,230,225,18); }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal { background: #a84c60; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: #e88283; }
QFrame#ComposerGroup { background: transparent; border: none; }
QPlainTextEdit#Composer, QTextBrowser#Transcript { background: transparent; border: none; }
QComboBox#ThemeSelector { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #a62537,stop:.5 #71162e,stop:1 #1b040c); border-color: #cf6970; }
QPushButton#Quiet { background: transparent; border-color: transparent; color: #ffe4dd; }
QPushButton#Quiet:hover, QPushButton#InspectorToggle:checked { background: #68172e; border-color: #d56b72; color: #ffe1c7; }
QLabel#ModelTitle, QLabel#SectionTitle { color: #ffe9dc; }
QPlainTextEdit#Composer, QLineEdit { placeholder-text-color: #ffede4; }
"""


def _control_material_style(intensity, colors, surfaces):
    rich = intensity ** .65
    def recolor(declaration, selector):
        if ':' not in declaration:
            return declaration
        key, value = declaration.split(':', 1)
        foreground = colors["quiet"] if ":disabled" in selector else colors["ink"]
        if key.strip() == "placeholder-text-color":
            base = colors["quiet"]
        else:
            base = foreground if key.strip() in {"color", "selection-color"} else colors["line"] if 'border' in key else colors["raised"]
        def blend(match):
            color = match.group()
            if color.startswith('rgba'):
                values = [int(x) for x in re.findall(r'\d+', color)]
                target = QColor(*values[:3]).name()
                opacity = values[3] if values[3] <= 80 else 255+(values[3]-255)*rich
                return _rgba(_mix(base, target, rich), opacity)
            return _mix(base, color, rich)
        return key+':'+re.sub(r'#[0-9a-fA-F]{6}|rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)', blend, value)
    result = []
    for line in surfaces.strip().splitlines():
        selector, body = line.split('{', 1)
        result.append(selector+'{'+ ';'.join(recolor(d, selector) for d in body.rsplit('}', 1)[0].split(';'))+'}')
    return '\n'.join(result)


_VIVID_CONTENT_STYLE = """
QWidget { color: #faf3ff; }
QLabel#Muted, QLabel#SmallMuted, QLabel#Eyebrow { color: #e7d8fa; }
QLabel#SectionTitle, QLabel#MetricValue { color: #faf3ff; }
QLabel#Banner { background: #4f3d42; border-color: #8a686f; color: #f4d6d1; }
QLabel#Badge { background: rgba(196,161,220,18); border-color: rgba(208,183,228,48); color: #e0cfee; }
QPushButton, QToolButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #7025b9,stop:.45 #3915a3,stop:1 #11052d); color: #eee8f3; border: 1px solid rgba(211,174,246,115); border-top-color: rgba(242,211,255,165); }
QPushButton:hover, QToolButton:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #8f35d8,stop:.5 #5426c4,stop:1 #200840); color: #ffffff; border-color: #a69ab7; }
QPushButton:pressed, QToolButton:pressed, QPushButton:checked { background: rgba(157,128,187,70); color: #ffffff; }
QPushButton:focus, QToolButton:focus { border-color: #d5b5ee; }
QPushButton:disabled, QToolButton:disabled { color: #b5a4ca; background: rgba(99,91,112,35); border-color: rgba(184,171,201,25); }
QPushButton#Primary { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #aa38d3,stop:.48 #6530cb,stop:1 #220756); color: #ffffff; border-color: #bb8cac; border-top-color: #d5adc9; }
QPushButton#Primary:hover { background: #8b3fd4; color: #ffffff; border-color: #e0bad6; }
QPushButton#Primary:disabled { background: #504351; color: #b0a1b4; border-color: #6f5e71; }
QPushButton#Quiet, QPushButton#InspectorToggle { background: transparent; border-color: transparent; color: #e7d8fa; }
QPushButton#Quiet:hover, QPushButton#InspectorToggle:hover, QPushButton#InspectorToggle:checked { background: rgba(173,149,195,45); color: #f4e9ff; border-color: rgba(206,180,225,65); }
QPushButton#Quiet:disabled, QPushButton#InspectorToggle:disabled { color: #b5a4ca; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextBrowser { color: #faf3ff; background: rgba(8,3,38,215); border-color: rgba(196,157,236,100); selection-background-color: #705d83; selection-color: #ffffff; placeholder-text-color: #b9afc3; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus { border-color: #c7addf; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: #b5a4ca; background: rgba(58,51,68,95); border-color: rgba(187,169,206,35); }
QPlainTextEdit#Composer, QTextBrowser#Transcript { color: #faf3ff; background: transparent; border: none; selection-background-color: #705d83; selection-color: #ffffff; placeholder-text-color: #b9afc3; }
QComboBox QAbstractItemView { background: #17083e; color: #faf3ff; selection-background-color: #705d83; selection-color: #ffffff; }
QTableView, QTableWidget, QTreeWidget, QListWidget#DocumentLibrary, QListWidget#DocumentSources { color: #faf3ff; background: transparent; alternate-background-color: rgba(231,224,240,5); gridline-color: #9770cd; border-color: rgba(196,157,236,100); selection-background-color: #6128b2; selection-color: #ffffff; }
QHeaderView { background: transparent; }
QHeaderView::section { background: #29106c; color: #e0d8e9; border-bottom: 1px solid rgba(218,204,232,30); }
QTableCornerButton::section { background: #29106c; }
QCheckBox { color: #eee8f3; }
QCheckBox:disabled { color: #b5a4ca; }
QCheckBox::indicator { background: #21094c; border-color: #aa97ba; }
QCheckBox::indicator:checked { background: #b087c6; border-color: #dcc1ee; }
QSlider::groove:horizontal { background: #512281; }
QSlider::sub-page:horizontal { background: #bea1d4; }
QSlider::handle:horizontal { background: #e9e0f0; border-color: #b39cc4; }
QProgressBar { background: #30213e; color: #eee8f3; border-color: #685074; }
QProgressBar::chunk { background: #bea1d4; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal { background: #a97dd3; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: #bdacce; }
"""


def _vivid_content_style():
    scoped = []
    for line in _VIVID_CONTENT_STYLE.strip().splitlines():
        selectors, body = line.split("{", 1)
        scoped.append(", ".join('QFrame[contentSurface="true"] '+s.strip()
                                for s in selectors.split(","))+" {"+body)
    return "\n".join(scoped)


_GLASS_CONTROLS = """
QPushButton, QToolButton { background: @button_fill@; border-top-color: @button_edge@; }
QPushButton:hover, QToolButton:hover, QPushButton#Navigation:hover, QListWidget#ModelList::item:hover { background: @hover@; border-color: @focus@; }
QPushButton:pressed, QToolButton:pressed { background: @selection@; }
QPushButton#Primary { color: @on_accent@; }
QPushButton#Primary:hover { color: @on_accent@; }
QPushButton:disabled, QToolButton:disabled, QPushButton#Primary:disabled,
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled,
QCheckBox::indicator:disabled { background: @surface@; border-color: @line@; color: @quiet@; }
QComboBox QAbstractItemView { background: @raised@; }
QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox { placeholder-text-color: @quiet@; }
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover { border-color: @focus@; }
QTabBar::tab { background: @field@; }
QTabBar::tab:hover { background: @hover@; }
QTabBar::tab:selected { background: @selection@; border-color: @line@; }
QTableView, QTableWidget, QTreeWidget { alternate-background-color: @surface@; }
QHeaderView::section, QTableCornerButton::section { background: @surface@; }
QProgressBar, QSlider::groove:horizontal { background: @line@; }
QProgressBar[textVisible="true"] { background: @field@; color: @ink@; min-height: 20px; }
QProgressBar[textVisible="true"]::chunk { background: @progress@; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal { background: @scroll@; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: @quiet@; }
QStatusBar { border-top-color: @line@; }
QLabel#Banner { background: @banner@; color: @warning@; border-color: @warning@; }
"""


def build_stylesheet(palette="pink-purple", intensity=.55):
    """Static QSS per configuration; motion only repaints existing surfaces."""
    c = _tokens(palette, intensity)
    accent = c["accent"] if palette in GLASS_PALETTES else _mix("#c7cfdd", c["accent"], .40 + .60*intensity)
    tokens = {**c, "radius": round(7+5*intensity), "pill": round(8+8*intensity),
              "accent": accent, "primary_end": _mix(accent, c["secondary"], .55*intensity),
              "hover": _mix(c["raised"], c["secondary"], .11),
              "focus": _mix("#929caf", c["accent"], .60),
              "accent_wash": _rgba(c["accent"], 16+intensity*12),
              "accent_line": _rgba(c["accent"], 55+intensity*25),
              "tip_top": _rgba(_mix(c["raised"], c.get("glass_start", c["secondary"]), .24*intensity), 255-18*intensity),
              "tip_base": _rgba(c["surface"], 255-20*intensity),
              "tip_edge": _rgba(c.get("glass_rim", c["tint"]), 128),
              "arrow": "-dark" if palette == "frost" else "",
              "ASSETS": (Path(__file__).resolve().parent / "assets").as_posix()}
    style = """
QWidget { color: @ink@; font-family: 'Inter', 'Noto Sans'; font-size: 14px; }
QMainWindow { background: @base@; }
QWidget#Root, QFrame#Header, QFrame#Sidebar, QFrame#Panel, QFrame#MetricCard, QFrame#ConversationPanel { background: transparent; border: none; }
QLabel { background: transparent; border: none; }
QLabel#Brand { font-size: 22px; font-weight: 700; letter-spacing: 2px; }
QLabel#ModelTitle { font-size: 25px; font-weight: 600; }
QLabel#SectionTitle { font-size: 16px; font-weight: 600; color: @ink@; }
QLabel#MetricValue { font-size: 27px; font-weight: 550; color: @ink@; }
QLabel#ModelListTitle { font-size: 13px; font-weight: 600; }
QLabel#Muted { color: @muted@; }
QLabel#SmallMuted { color: @muted@; font-size: 11px; }
QLabel#Badge { background: @accent_wash@; color: @tint@; border: 1px solid @accent_line@; border-radius: 5px; padding: 3px 7px; font-size: 10px; }
QLabel#Banner { background: #30232c; border: 1px solid #674553; border-radius: 8px; padding: 10px; color: #ebc0d1; }
QPushButton, QToolButton { background: @raised@; color: @ink@; border: 1px solid @line@; border-radius: @radius@px; padding: 8px 13px; min-height: 18px; }
QPushButton:hover, QToolButton:hover { background: @hover@; border-color: #576175; color: @ink@; }
QPushButton:pressed, QToolButton:pressed { background: @selection@; }
QPushButton:focus, QToolButton:focus { border-color: @focus@; }
QPushButton:disabled, QToolButton:disabled { color: @quiet@; background: #171c25; border-color: #29303c; }
QPushButton#Primary { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 @accent@,stop:1 @primary_end@); border-color: @accent@; color: #18121d; font-weight: 650; }
QPushButton#Primary:hover { background: @tint@; border-color: @ink@; color: #18121d; }
QPushButton#Primary:disabled { background: #30303d; color: #858798; border-color: #3e4050; }

QPushButton#Navigation:hover { background: #222734; color: @ink@; }

QPushButton#Navigation:focus { border-top-color: @focus@; border-right-color: @focus@; border-bottom-color: @focus@; }
QPushButton#Navigation:disabled { color: @quiet@; background: transparent; border-color: transparent; }
QPushButton#Quiet { background: transparent; border-color: transparent; padding: 5px 9px; color: @muted@; }
QPushButton#Quiet:hover { background: @raised@; color: @ink@; }
QPushButton#Quiet:focus { border-color: @focus@; }
QPushButton#Quiet:disabled { color: @quiet@; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: @field@; border: 1px solid @line@; border-radius: @radius@px; padding: 7px 10px; min-height: 20px; selection-background-color: @selection@; }
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover { border-color: #525e72; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: @focus@; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: @quiet@; background: #141820; border-color: #29303c; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin: border; width: 15px; margin: 2px; border: none; border-radius: 5px; background: transparent; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-position: top right; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-position: bottom right; }
QSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover { background: @accent_line@; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("@ASSETS@/chevron-up@arrow@.svg"); width: 9px; height: 6px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("@ASSETS@/chevron-down@arrow@.svg"); width: 9px; height: 6px; }
QComboBox QAbstractItemView { background: #222734; selection-background-color: @selection@; selection-color: @ink@; padding: 4px; }
QPlainTextEdit, QTextBrowser { background: @field@; border: 1px solid @line@; border-radius: 8px; padding: 10px; selection-background-color: @selection@; }
QPlainTextEdit { font-family: 'Noto Sans Mono'; font-size: 12px; }
QPlainTextEdit#SwarmOutput { font-family: Inter, Noto Sans; font-size: 14px; }
QTextBrowser#Transcript { background: transparent; border: none; padding: 8px; }


QListWidget#ModelList { background: transparent; border: none; outline: none; }
QListWidget#ModelList::item { border: 1px solid transparent; border-radius: 8px; margin: 2px 0px; }
QListWidget#ModelList::item:hover { background: #222734; }
QListWidget#ModelList::item:selected, QListWidget#ModelList::item:selected:hover { background: transparent; border: 1px solid transparent; }
QTabWidget::pane { border: none; background: transparent; }



QTabBar QToolButton { background: @raised@; border: 1px solid @line@; border-radius: 5px; padding: 0; width: 18px; min-width: 18px; min-height: 0; }
QScrollArea, QScrollArea > QWidget > QWidget { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 7px; margin: 2px 0; }
QScrollBar::handle:vertical { background: #465167; min-height: 28px; border-radius: 3px; }
QScrollBar::handle:vertical:hover { background: #768098; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QScrollBar:horizontal { background: transparent; height: 7px; margin: 0 2px; }
QScrollBar::handle:horizontal { background: #465167; min-width: 28px; border-radius: 3px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; }
QTableView, QTableWidget, QTreeWidget { background: @field@; alternate-background-color: #1a202b; border: none; border-radius: @radius@px; gridline-color: @line@; selection-background-color: @selection@; selection-color: @ink@; outline: none; }
QHeaderView::section { background: @raised@; color: @muted@; border: none; border-bottom: 1px solid @line@; padding: 8px; font-size: 11px; font-weight: 500; }
QTableWidget#FactsTable::item { padding-left: 7px; padding-right: 7px; }
QTableCornerButton::section { background: @raised@; border: none; }
QSplitter::handle { background: transparent; width: 6px; }
QSplitter::handle:hover { background: @selection@; }
QProgressBar { background: #282f3e; border: none; border-radius: 4px; text-align: center; min-height: 8px; }
QProgressBar::chunk { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 @accent@,stop:1 @primary_end@); border-radius: 4px; }
QToolTip { color: @ink@; font-size: 13px; padding: 0px 6px; border-radius: 14px;
    background: qlineargradient(x1:0,y1:0,x2:.8,y2:1,stop:0 @tip_top@,stop:1 @tip_base@);
    border: 1px solid @tip_edge@; }
QStatusBar { color: @muted@; background: @base@; border-top: 1px solid #222a38; font-size: 11px; }
QCheckBox { spacing: 7px; background: transparent; }
QCheckBox:disabled { color: @quiet@; }
QCheckBox::indicator { width: 17px; height: 17px; border: 1px solid #677389; border-radius: 4px; background: @field@; }
QCheckBox::indicator:checked { background: @accent@; border-color: @tint@; }
QCheckBox::indicator:disabled { border-color: #384254; background: #212735; }
QSlider::groove:horizontal { height: 4px; background: #323c4f; border-radius: 2px; }
QSlider::sub-page:horizontal { background: @accent@; }
QSlider::handle:horizontal { width: 18px; height: 18px; margin: -8px 0; background: @ink@; border: 1px solid @muted@; border-radius: 9px; }
QMenu { background: qlineargradient(x1:0,y1:0,x2:.85,y2:1,stop:0 @tip_top@,stop:1 @tip_base@);
    border: 1px solid @tip_edge@; border-radius: 17px; padding: 7px; }
QMenu::item { padding: 7px 24px; border-radius: 10px; }
QMenu::item:selected { background: @selection@; }
QMenu::item:disabled { color: @quiet@; }
QMenu::separator { height: 1px; background: @line@; margin: 5px; }

QListWidget#DocumentLibrary, QListWidget#DocumentSources { background: @field@; border: 1px solid @line@; border-radius: @radius@px; padding: 3px; outline: none; }
QListWidget#DocumentLibrary::item, QListWidget#DocumentSources::item { padding: 5px 3px; border-radius: 5px; }
QListWidget#DocumentLibrary::item:selected, QListWidget#DocumentSources::item:selected { background: @selection@; }
QListWidget#DocumentLibrary::indicator { width: 15px; height: 15px; margin-right: 5px; border: 1px solid @muted@; border-radius: 4px; background: @field@; }
QListWidget#DocumentLibrary::indicator:checked { background: @accent@; border-color: @tint@; }
QDialog#AppearancePopup, QDialog#ConnectionPopup { background: transparent; border: none; }
QLabel#Eyebrow { color: @quiet@; font-size: 10px; font-weight: 650; letter-spacing: 1px; }
QPushButton#Navigation { background: transparent; text-align: left; color: @muted@; border: 1px solid transparent; border-radius: @pill@px; padding: 9px 13px; }
QPushButton#Navigation:checked { font-weight: 600; background: @selection@; border-color: @accent_line@; color: @ink@; }
QPushButton#InspectorToggle { background: transparent; border: 1px solid transparent; border-radius: @pill@px; padding: 6px 9px; color: @muted@; }
QPushButton#InspectorToggle:hover { background: @raised@; color: @ink@; }
QPushButton#InspectorToggle:checked { background: @selection@; border-color: @accent_line@; color: @tint@; }
QPushButton#InspectorToggle:focus { border-color: @focus@; }
QPushButton#ThemeChoice { background: @field@; border-radius: @pill@px; padding: 9px 14px; }
QPushButton#ThemeChoice:checked { background: @selection@; border-color: @accent@; color: @ink@; }
QSpinBox, QDoubleSpinBox { padding-right: 23px; }
QComboBox { padding-right: 27px; }
QComboBox#ThemeSelector { font-size: 12px; border-radius: @pill@px; padding: 7px 9px; padding-right: 24px; background: @raised@; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: top right; width: 24px; border: none; }
QComboBox::down-arrow { image: url("@ASSETS@/chevron-down@arrow@.svg"); width: 9px; height: 6px; }
QFrame#ComposerGroup { background: transparent; border: none; }
QPlainTextEdit#Composer { background: transparent; border: none; padding: 6px; font-family: 'Inter', 'Noto Sans'; font-size: 14px; }
QPlainTextEdit#Composer:focus { border: none; }
QTabBar::tab { background: #171c26; color: @muted@; border: 1px solid transparent; border-radius: @pill@px; padding: 8px 13px; margin: 3px 3px 7px 0; }
QTabBar::tab:selected { background: #303748; color: @ink@; border: 1px solid #4b556c; }
QTabBar::tab:hover { color: @ink@; background: #252d3c; }
"""
    if palette == "pink-purple" and intensity > 0:
        style += _control_material_style(intensity, c, _PINK_SURFACES)
        style += _vivid_content_style()
    elif palette == "red" and intensity > 0:
        style += _control_material_style(intensity, c, _RED_SURFACES)
    elif palette in GLASS_PALETTES:
        tokens.update(on_accent="#ffffff" if palette == "frost" else c["base"],
                      focus=_mix(c["line"], accent, .80),
                      button_fill=_rgba(c["raised"], 255 - 65*intensity),
                      button_edge=_mix(c["line"], c["shine"], .14*intensity),
                      scroll=_mix(c["line"], c["quiet"], .37),
                      progress=_mix(c["selection"], c["accent"], .24),
                      banner=_mix(c["surface"], c["warning"], .085))
        style += _GLASS_CONTROLS
    for key, value in tokens.items():
        style = style.replace(f"@{key}@", str(value))
    return style


GLASS_STYLE = build_stylesheet()
