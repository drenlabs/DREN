# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Choose DREN's desktop appearance before initializing a new workspace."""
from __future__ import annotations

import math

from PySide6.QtCore import QEasingCurve, QPointF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

from appearance_controls import GlassIntensityPicker, MotionSwitch, PaletteTabs
from glass_theme import (RETIRED_PALETTES, SETUP_PENDING,
                         GlassFrame, _alpha, _mix, theme)
from popup_widgets import GlassDialog
from sidebar_widgets import SidebarButton, SidebarGlassFrame


class LayerPreview(GlassFrame):
    """An illustrative network on the same material as a Model Insights panel."""

    def __init__(self):
        super().__init__(animated=True)
        self.setObjectName("Panel")
        self.setAccessibleName("Network diagram")
        self.setMinimumHeight(152)

    def paintEvent(self, event):
        super().paintEvent(event)
        state = theme()
        c = state.colors
        level = state.intensity
        phase = state.phase * math.tau if state.motion else 0
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            layers = []
            previous = ()
            # The curves change with the same light source as the surrounding pane.
            for i, count in enumerate((3, 5, 6, 5, 3)):
                x = 32 + (self.width()-64)*i/4
                color = _mix(c["accent"], c["secondary"], i/4)
                points = [QPointF(x, self.height()/2 + (j-(count-1)/2)*(self.height()-46)/5)
                          for j in range(count)]
                for j, point in enumerate(points):
                    for k, prior in enumerate(previous):
                        path = QPainterPath(prior)
                        dx = (x-prior.x())*.50
                        path.cubicTo(prior+QPointF(dx, 0), point-QPointF(dx, 0), point)
                        light = (1+math.sin(phase+i*.8+j-k))*.5
                        p.setPen(QPen(_alpha(color, 57+level*light*90), 1))
                        p.drawPath(path)
                layers.append((color, points))
                previous = points
            p.setPen(Qt.NoPen)
            for color, points in layers:
                for point in points:
                    p.setBrush(_alpha(color, 44*level))
                    p.drawEllipse(point, 8, 8)
                    p.setBrush(QColor(color))
                    p.drawEllipse(point, 4.5, 4.5)


class PreviewFade(QWidget):
    """Dissolve only the miniature preview. Rapid choices start at the current frame."""

    def __init__(self, preview):
        super().__init__(preview)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hide()
        self.image = QPixmap()
        self.fade = QVariantAnimation(self)
        self.fade.setDuration(220)
        self.fade.setEasingCurve(QEasingCurve.OutCubic)
        self.fade.setStartValue(1.)
        self.fade.setEndValue(0.)
        self.fade.valueChanged.connect(lambda _: self.update())
        self.fade.finished.connect(self.stop)

    def start(self):
        self.fade.stop()
        preview = self.parentWidget()
        self.image = preview.grab()
        self.setGeometry(preview.rect())
        self.raise_()
        self.show()
        self.fade.start()

    def stop(self):
        self.fade.stop()
        self.hide()
        self.image = QPixmap()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setOpacity(self.fade.currentValue())
            painter.drawPixmap(0, 0, self.image)


class AppearanceSetup(GlassDialog):
    """Changes are live. Only the affirmative action writes the preference."""

    def __init__(self, parent=None, *, first_run=False, persist=True):
        super().__init__(parent)
        state = theme()
        self.original = (state.palette_name, state.intensity, state.motion)
        self.persist = persist
        self.first_run = first_run
        self.setWindowTitle("DREN · Appearance")
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        body = self.backdrop_layout()
        body.setContentsMargins(30, 24, 30, 24)
        body.setSpacing(19)
        heading = QHBoxLayout()
        heading.addStretch()
        if not self.windowIcon().isNull():
            logo = QLabel()
            logo.setPixmap(self.windowIcon().pixmap(40, 40))
            heading.addWidget(logo)
            heading.addSpacing(4)
        title = QLabel("Choose your appearance" if first_run else "Appearance")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 26px; font-weight: 650;")
        heading.addWidget(title)
        heading.addStretch()
        body.addLayout(heading)

        # Real DREN widgets, without connecting a model, loading private chat or polling hardware.
        self.preview = QWidget()
        self.preview.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.preview.setAccessibleName("DREN workspace preview")
        example = QHBoxLayout(self.preview)
        example.setContentsMargins(0, 0, 0, 0)
        example.setSpacing(10)
        rail = SidebarGlassFrame()
        entries = QVBoxLayout(rail)
        entries.setContentsMargins(9, 9, 9, 9)
        entries.setSpacing(3)
        for name, symbol in (("Chat", "chat"), ("Model insights", "insights"), ("Experiments", "experiments")):
            item = SidebarButton(name, symbol)
            item.setCheckable(True)
            item.setChecked(symbol == "insights")
            item.setFocusPolicy(Qt.NoFocus)
            entries.addWidget(item)
        example.addWidget(rail)
        example.addWidget(LayerPreview(), 1)
        self.dissolve = PreviewFade(self.preview)
        body.addWidget(self.preview)

        self.tabs = PaletteTabs(large=True)
        self.tabs.setCurrentIndex(self.tabs.findData(state.palette_name))
        body.addWidget(self.tabs)
        self.intensity = GlassIntensityPicker()
        intensity = QHBoxLayout()
        intensity.addWidget(QLabel("Glass intensity"))
        intensity.addSpacing(20)
        intensity.addWidget(self.intensity, 1)
        body.addLayout(intensity)

        footer = QHBoxLayout()
        self.motion = MotionSwitch()
        self.motion.setFixedWidth(108)
        self.motion.setChecked(state.motion)
        footer.addWidget(self.motion)
        footer.addStretch()
        if not first_run:
            cancel = QPushButton("Cancel")
            cancel.setAutoDefault(False)
            cancel.clicked.connect(self.reject)
            footer.addWidget(cancel)
        self.apply_button = QPushButton("Continue" if first_run else "Done")
        self.apply_button.setObjectName("Primary")
        self.apply_button.setDefault(True)
        self.apply_button.setMinimumWidth(120)
        self.apply_button.clicked.connect(self.accept)
        footer.addWidget(self.apply_button)
        body.addLayout(footer)
        self.tabs.currentChanged.connect(self._preview)
        self.intensity.valueChanged.connect(self._preview)
        self.motion.toggled.connect(self._preview)
        self.tabs.setFocus()
        self.resize(640, self.sizeHint().height())

    def _preview(self):
        level = self.intensity.value()
        if not self.motion.isChecked() or not level:
            self.dissolve.stop()
        elif theme().palette_name != self.tabs.currentData() and self.isVisible():
            self.dissolve.start()
        theme().configure(palette=self.tabs.currentData(), intensity=level/100,
                          motion=self.motion.isChecked(), persist=False, transition=False)

    def done(self, result):
        self.dissolve.stop()
        if result == QDialog.DialogCode.Accepted:
            theme().configure(persist=self.persist)
        else:
            palette, level, motion = self.original
            theme().configure(palette=palette, intensity=level, motion=motion, transition=False,
                              persist=self.first_run and self.persist)
        if self.persist and (result == QDialog.DialogCode.Accepted or self.first_run):
            theme().settings.sync()
        theme().apply()
        super().done(result)


def choose_on_first_launch(*, live=False, automated=False):
    state = theme()
    if automated:
        return
    if state.settings.value("appearance/palette") in RETIRED_PALETTES:
        state.settings.setValue("appearance/palette", state.palette_name)
    if not state.needs_setup:
        return
    if live:
        # Live has no desktop workspace. Its hidden window still saves geometry.
        state.settings.setValue(SETUP_PENDING, True)
        return
    dialog = AppearanceSetup(first_run=True)
    dialog.exec()
    dialog.deleteLater()
