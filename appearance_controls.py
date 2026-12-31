# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Shared first-launch and sidebar appearance controls."""
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QCheckBox, QSizePolicy, QTabBar

from glass_theme import BALANCED_INTENSITY, PALETTE_NAMES, _tokens, theme
from motion_widgets import GlassTabBar
from popup_widgets import GlassDialog


class AppearanceDialog(GlassDialog):
    def __init__(self, parent):
        super().__init__(parent, Qt.Popup)
        self.setObjectName("AppearancePopup")
        self.setWindowTitle("Appearance")
        self.setStyleSheet("""
            QLabel#AppearanceHeading { font-size: 15px; font-weight: 600; }
            QFrame#AppearanceDivider { background: palette(mid); border: none; }
        """)


class PaletteTabs(QTabBar):
    """Miniature windows, with native tab selection and keyboard navigation."""
    def __init__(self, *, large=False):
        super().__init__()
        self.large = large
        self.setAccessibleName("Color theme")
        self.setExpanding(True)
        self.setDrawBase(False)
        self.setUsesScrollButtons(False)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAttribute(Qt.WA_Hover)
        help_text = {
            "pink-purple": "Signature glass with vivid pink highlights and violet panels.",
            "red": "Bright red glass over a dark background.",
            "obsidian": "DREN Labs matte black with soft pink and violet lighting.",
            "graphite": "Neutral charcoal glass with silver accents.",
            "crimson": "Deep burgundy glass with crimson accents.",
            "frost": "Light glass with dark text and blue accents.",
            "pink": "Rose-tinted glass and pink accents on matte black.",
        }
        for key, name in PALETTE_NAMES.items():
            index = self.addTab(name)
            self.setTabData(index, key)
            self.setTabToolTip(index, help_text[key])

    def currentData(self):
        return self.tabData(self.currentIndex())

    def findData(self, value):
        return next((i for i in range(self.count()) if self.tabData(i) == value), -1)

    def tabSizeHint(self, index):
        return QSize(max(82 if self.large else 68, self.fontMetrics().horizontalAdvance(self.tabText(index)) + 12),
                     (67 if self.large else 48) + self.fontMetrics().height())

    def minimumTabSizeHint(self, index):
        # A popup can be measured before its final font is polished. Let the
        # shortest labels absorb a few pixels without clipping the last card.
        size = self.tabSizeHint(index)
        size.setWidth(max(56, self.fontMetrics().horizontalAdvance(self.tabText(index)) + 10))
        return size

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        colors = theme().colors
        hover = self.tabAt(self.mapFromGlobal(self.cursor().pos())) if self.underMouse() else -1
        for index in range(self.count()):
            tab = QRectF(self.tabRect(index))
            card = QRectF(tab.left()+5, tab.top()+4, tab.width()-10, 51 if self.large else 34)
            self._paint_preview(painter, card, self.tabData(index))
            selected = index == self.currentIndex()
            ring = colors["accent"] if selected else colors["quiet"] if index == hover else colors["line"]
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(ring), 2 if selected else 1))
            edge = card.adjusted(-2, -2, 2, 2) if selected else card
            painter.drawRoundedRect(edge, 9 if selected else 7, 9 if selected else 7)
            if selected:
                x, y = card.right()-10, card.bottom()-10
                painter.setBrush(QColor(colors["accent"]))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(QPointF(x, y), 7, 7)
                painter.setPen(QPen(QColor(colors["base"]), 1.6, Qt.SolidLine, Qt.RoundCap))
                painter.drawPolyline([QPointF(x-3, y), QPointF(x-1, y+2), QPointF(x+3, y-2)])
            if selected and self.hasFocus() and self.window().testAttribute(Qt.WA_KeyboardFocusChange):
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(colors["accent"]), 1))
                painter.drawRoundedRect(card.adjusted(-4, -4, 4, 4), 11, 11)
            painter.setPen(QColor(colors["ink" if selected else "muted"]))
            label_box = QRectF(tab.left(), card.bottom()+7, tab.width(), self.fontMetrics().height())
            painter.drawText(label_box, Qt.AlignCenter, self.tabText(index))

    @staticmethod
    def _paint_preview(painter, card, palette):
        clip = QPainterPath()
        clip.addRoundedRect(card, 7, 7)
        painter.save()
        painter.setClipPath(clip)
        c = _tokens(palette, 1)
        stops = {"pink-purple": ("#ae3ee4", "#551ee8", "#170844"),
                 "red": ("#e62c41", "#ac1c37", "#741329")}.get(
                     palette, (c["selection"], c["raised"], c["base"]))
        gradient = QLinearGradient(card.topLeft(), card.bottomRight())
        gradient.setColorAt(0, QColor(stops[0]))
        gradient.setColorAt(.5, QColor(stops[1]))
        gradient.setColorAt(1, QColor(stops[2]))
        painter.fillRect(card, gradient)
        painter.setPen(Qt.NoPen)
        inset = card.adjusted(4, 5, -4, -4)
        painter.setBrush(QColor(c["surface"]))
        painter.drawRoundedRect(inset, 4, 4)
        rail = inset.width()*.32
        painter.setBrush(QColor(c["raised"]))
        painter.drawRoundedRect(QRectF(inset.left(), inset.top(), rail, inset.height()), 3, 3)
        for i, token in enumerate(("accent", "muted", "line")):
            y = inset.top()+inset.height()*(.19+i*.24)
            painter.setBrush(QColor(c[token]))
            painter.drawRoundedRect(QRectF(inset.left()+4, y, rail-8, 2.5), 1, 1)
            painter.drawRoundedRect(QRectF(inset.left()+rail+4, y, (inset.width()-rail)*(.6 if i==0 else .4), 2), 1, 1)
        painter.restore()


class GlassIntensityPicker(GlassTabBar):
    """A single movable selection. Preserve a legacy level until a deliberate choice."""
    valueChanged = Signal(float)
    choices = (("Minimal", 0, "Matte surfaces without motion"),
               ("Balanced", BALANCED_INTENSITY * 100, "Subtle glass and reflections"),
               ("Immersive", 100, "Full glass and lighting"))

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Glass intensity")
        self.setExpanding(True)
        self.setUsesScrollButtons(False)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._syncing = False
        for name, amount, hint in self.choices:
            index = self.addTab(name)
            self.setTabData(index, amount)
            self.setTabToolTip(index, hint)
        self._value = 0.
        self.setValue(theme().intensity * 100)
        self.currentChanged.connect(self._choose)
        # Clicking the nearest preset can also replace a custom legacy value.
        self.tabBarClicked.connect(self._choose)

    def tabSizeHint(self, index):
        width = max(self.fontMetrics().horizontalAdvance(name) for name, _, _ in self.choices)
        return QSize(width + 34, max(40, self.fontMetrics().height()+18))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Home, Qt.Key_End):
            self._keyboard_focus = True
            self.setCurrentIndex(0 if event.key() == Qt.Key_Home else self.count()-1)
            event.accept()
            return
        super().keyPressEvent(event)

    def _choose(self, index):
        if not self._syncing and index >= 0:
            self.setValue(self.tabData(index))

    def value(self):
        return self._value

    def setValue(self, amount):
        if self._value == amount:
            return
        self._value = amount
        nearest = min(range(self.count()), key=lambda i: abs(self.tabData(i)-amount))
        self._syncing = True
        try:
            self.setCurrentIndex(nearest)
            if self.signalsBlocked():
                self._select()
        finally:
            self._syncing = False
        self.valueChanged.emit(amount)


class MotionSwitch(QCheckBox):
    def __init__(self, title="Motion"):
        super().__init__(title)
        self.setAccessibleName(title)
        self.setToolTip("Animate theme changes and ambient lighting")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(max(27, self.fontMetrics().height()+6))

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self.text()) + 48, self.height())

    def hitButton(self, point):
        return self.rect().contains(point)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(.5)
        painter.setPen(QColor(theme().colors["ink"]))
        painter.drawText(self.rect(), Qt.AlignVCenter | Qt.AlignLeft, self.text())
        track = QRectF(self.width()-35, self.height()/2-9, 33, 18)
        checked = self.isChecked()
        accent = theme().colors["accent"]
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(accent if checked else "#6a6774"))
        painter.drawRoundedRect(track, 9, 9)
        painter.setBrush(QColor(theme().colors["base"] if checked else "#faf8fc"))
        x = track.right()-9 if checked else track.left()+9
        painter.drawEllipse(QPointF(x, track.center().y()), 6.5, 6.5)
        if self.hasFocus() and self.window().testAttribute(Qt.WA_KeyboardFocusChange):
            painter.setPen(QPen(QColor(accent), 1))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(track.adjusted(-2, -2, 2, 2), 11, 11)
