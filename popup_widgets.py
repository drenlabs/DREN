# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Native menus with a short, interruptible glass reveal."""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRect, QRectF, QSize, QVariantAnimation, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QComboBox, QDialog, QFrame, QGraphicsOpacityEffect, QMenu, QStyle, QStyledItemDelegate, QVBoxLayout

from glass_theme import GlassBackdrop, _alpha, _mix, _rgba, theme


def _sample_backdrop(popup, owner):
    """Take one soft sample of the owning app window. Never sample the desktop."""
    if not theme().intensity or owner is None:
        return QPixmap()
    window = owner.window()
    while isinstance(window, QMenu) and window.parentWidget() is not None:
        window = window.parentWidget().window()
    area = QRect(window.mapFromGlobal(popup.mapToGlobal(QPoint())), popup.size())
    if window is popup or not window.isVisible() or not window.rect().contains(area):
        return QPixmap()
    return window.grab(area).scaled(max(2, area.width() // 16), max(2, area.height() // 16),
                                    Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


def _paint_popup(widget, backdrop):
    """Shared rounded glass for action menus, model lists and option pickers."""
    state = theme()
    c, strength = state.colors, state.intensity
    bounds = QRectF(widget.rect()).adjusted(.75, .75, -.75, -.75)
    radius = 10 + strength * 10
    path = QPainterPath()
    path.addRoundedRect(bounds, radius, radius)
    highlight = c.get("glass_rim", c["tint"])
    shine = c.get("shine", c["ink"])
    top = _mix(c["raised"], c.get("glass_start", c["secondary"]), (.12 if "shine" in c else .38) * strength)
    middle = _mix(c["surface"], c.get("glass_middle", c["surface"]), .38 * strength)
    with QPainter(widget) as painter:
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        painter.setClipPath(path)
        if strength and not backdrop.isNull():
            painter.drawPixmap(bounds, backdrop, QRectF(backdrop.rect()))
        wash = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
        for stop, color, transmission in ((0, top, 37), (.48, middle, 57), (1, c["field"], 20)):
            wash.setColorAt(stop, _alpha(color, 255 - (6 if backdrop.isNull() else transmission) * strength))
        painter.fillPath(path, wash)
        sheen = QLinearGradient(0, 0, 0, min(45., bounds.height() * .36))
        sheen.setColorAt(0, _alpha(shine, 40 * strength))
        sheen.setColorAt(1, _alpha(shine, 0))
        painter.fillPath(path, sheen)
        painter.setClipping(False)
        rim = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
        for stop, alpha in ((0., 208), (.38, 119), (.74, 53), (1., 138)):
            rim.setColorAt(stop, _alpha(highlight, 63 + (alpha - 63) * strength))
        painter.setPen(QPen(rim, 1.2))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)


class GlassDialog(QDialog):
    """Native dialog placement/focus with a short, interruptible surface reveal."""
    def __init__(self, parent=None, flags=Qt.Dialog):
        super().__init__(parent, flags)
        if self.windowType() == Qt.Popup:
            self.setAttribute(Qt.WA_TranslucentBackground)
            self._backdrop = QPixmap()
        self._surface_reveal = QVariantAnimation(self)
        self._surface_reveal.setDuration(140)
        self._surface_reveal.setEasingCurve(QEasingCurve.OutCubic)
        self._surface_reveal.valueChanged.connect(self.setWindowOpacity)
        self._surface_reveal.finished.connect(lambda: self.setWindowOpacity(1.))
        theme().changed.connect(self._motion_preference)

    def backdrop_layout(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        backdrop = GlassBackdrop(self)
        outer.addWidget(backdrop)
        body = QVBoxLayout(backdrop)
        body.setContentsMargins(0, 0, 0, 0)
        return body

    def _motion_preference(self):
        if self.windowType() == Qt.Popup:
            self.update()
        if not theme().motion or theme().intensity <= 0:
            self._surface_reveal.stop()
            self.setWindowOpacity(1.)

    def paintEvent(self, event):
        if self.windowType() == Qt.Popup:
            _paint_popup(self, self._backdrop)
        else:
            super().paintEvent(event)

    def showEvent(self, event):
        self._surface_reveal.stop()
        animated = theme().motion and theme().intensity > 0
        self.setWindowOpacity(.2 if animated else 1.)
        super().showEvent(event)
        if self.windowType() == Qt.Popup:
            self._backdrop = _sample_backdrop(self, self.parentWidget())
        if animated:
            self._surface_reveal.setStartValue(.2)
            self._surface_reveal.setEndValue(1.)
            self._surface_reveal.start()

    def hideEvent(self, event):
        self._surface_reveal.stop()
        if self.windowType() == Qt.Popup:
            self._backdrop = QPixmap()
        self.setWindowOpacity(1.)
        super().hideEvent(event)


class GlassReveal(QGraphicsOpacityEffect):
    """Shared anchored reveal for menus, pickers and in-window tabs."""
    origin = None
    slide_from_right = 0.

    def draw(self, painter):
        painter.save()
        origin = self.origin
        if self.slide_from_right:
            rect = self.sourceBoundingRect()
            origin = QPointF(rect.right(), rect.center().y())
            painter.setClipRect(rect, Qt.IntersectClip)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.translate(self.slide_from_right * (1. - self.opacity()), 0.)
        if origin is None:
            painter.translate(0, 5 * (1 - self.opacity()))
        else:
            scale = .93 + .07 * self.opacity()
            painter.translate(origin)
            painter.scale(scale, scale)
            painter.translate(-origin)
        super().draw(painter)
        painter.restore()


class GlassMenu(QMenu):
    """QMenu keeps its native actions, hit testing, placement and dismissal."""

    def __init__(self, parent=None, *, lift=False, anchored=False):
        super().__init__(parent)
        self.setObjectName("GlassMenu")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self._backdrop = QPixmap()
        self._anchored = anchored
        self._generated_menus = []
        self._opacity = GlassReveal(self) if lift or anchored else QGraphicsOpacityEffect(self)
        self._opacity.setOpacity(1.0)
        self._opacity.setEnabled(False)
        self.setGraphicsEffect(self._opacity)
        self._reveal = QVariantAnimation(self)
        self._reveal.setDuration(175 if lift or anchored else 150)
        self._reveal.setEasingCurve(QEasingCurve.OutCubic)
        self._reveal.valueChanged.connect(self._opacity.setOpacity)
        self._reveal.finished.connect(self._finish_reveal)
        theme().changed.connect(self._theme_changed)
        self._theme_changed()

    def addMenu(self, *args):
        # Qt's title-only overload otherwise creates an unstyled, square QMenu.
        if len(args) == 1 and isinstance(args[0], str):
            child = GlassMenu(self, lift=True)
            child.setTitle(args[0])
            super().addMenu(child)
            self._generated_menus.append(child)
            return child
        return super().addMenu(*args)

    def clear(self):
        # The Show tabs menu is rebuilt on every open. Qt clears its actions
        # but leaves child menus alive, including their theme connections.
        super().clear()
        for child in self._generated_menus:
            child.deleteLater()
        self._generated_menus.clear()

    def paintEvent(self, event):
        _paint_popup(self, self._backdrop)
        super().paintEvent(event)

    def _theme_changed(self):
        state = theme()
        c, strength = state.colors, state.intensity
        rim = c.get("glass_rim", c["tint"])
        selection = _rgba(c["selection"], 245 - 25*strength) if "shine" in c else _rgba(rim, 32 + 22*strength)
        selection_rim = _rgba(c["ink"], 45 + 27*strength)
        self.setStyleSheet(f"""
QMenu#GlassMenu {{ background: transparent; color: {c['ink']}; border: 1px solid transparent; padding: 7px; }}
QMenu#GlassMenu::item {{ background: transparent; color: {c['ink']}; border: 1px solid transparent;
    border-radius: 11px; padding: 8px 25px 8px 12px; margin: 1px 0; }}
QMenu#GlassMenu::item:selected {{ background: {selection}; border-color: {selection_rim}; }}
QMenu#GlassMenu::item:disabled {{ color: {_mix(c['quiet'], c['ink'], .28)}; background: transparent; border-color: transparent; }}
QMenu#GlassMenu::separator {{ height: 1px; background: {_rgba(c['tint'], 45)}; margin: 5px 9px; }}
QMenu#GlassMenu::scroller {{ background: transparent; height: 16px; }}
""" + self._extra_style(c))
        if not state.motion or strength <= 0:
            self._finish_reveal()

    def _extra_style(self, colors):
        return ""

    def _finish_reveal(self):
        self._reveal.stop()
        self._opacity.setOpacity(1.0)
        self._opacity.setEnabled(False)

    def showEvent(self, event):
        self._reveal.stop()
        state = theme()
        animated = state.motion and state.intensity > 0
        self._opacity.setEnabled(animated)
        self._opacity.setOpacity(.12 if animated else 1.0)
        super().showEvent(event)
        self._backdrop = _sample_backdrop(self, self.parentWidget())
        if animated:
            if self._anchored and self.parentWidget() is not None:
                button = self.parentWidget()
                anchor = self.mapFromGlobal(button.mapToGlobal(button.rect().center()))
                self._opacity.origin = QPointF(max(0, min(anchor.x(), self.width())),
                                               max(0, min(anchor.y(), self.height())))
            self._reveal.setStartValue(.12)
            self._reveal.setEndValue(1.0)
            self._reveal.start()

    def hideEvent(self, event):
        self._finish_reveal()
        self._backdrop = QPixmap()
        super().hideEvent(event)


class _GlassChoiceDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        return QSize(size.width() + 34, max(33, option.fontMetrics.height() + 12))

    def paint(self, painter, option, index):
        picker = self.parent()
        colors = theme().colors
        selected = index.row() == picker.currentIndex()
        active = bool(option.state & QStyle.State_Selected)
        enabled = bool(option.state & QStyle.State_Enabled)
        rect = QRectF(option.rect).adjusted(1, 1, -1, -1)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        if selected or active:
            if "shine" in colors:
                tint = _alpha(colors["selection"], 225 if active else 125)
            else:
                tint = _alpha(colors["tint"], 52 if active else 24)
            line = QColor(colors["ink"])
            line.setAlpha(65 if active else 28)
            painter.setPen(QPen(line, 0.8))
            painter.setBrush(tint)
            painter.drawRoundedRect(rect, 9, 9)
        ink = QColor(colors["ink"] if enabled else colors["quiet"])
        painter.setPen(ink)
        rtl = option.direction == Qt.RightToLeft
        text = rect.adjusted(29 if rtl else 11, 0, -11 if rtl else -29, 0)
        title = option.fontMetrics.elidedText(str(index.data() or ""), Qt.ElideRight, round(text.width()))
        painter.setFont(option.font)
        painter.drawText(text, Qt.AlignVCenter | (Qt.AlignRight if rtl else Qt.AlignLeft), title)
        if selected:
            x, y = (rect.left() + 15 if rtl else rect.right() - 15), rect.center().y()
            painter.setPen(QPen(ink, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPolyline([QPointF(x-4, y), QPointF(x-1, y+3), QPointF(x+5, y-4)])
        painter.restore()


class GlassChoiceBox(QComboBox):
    """Glass material on the real combo popup, retaining Qt's list input and accessibility."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("GlassChoice")
        view = self.view()
        self._sheet = view.window()
        self._backdrop = QPixmap()
        self._sheet.setAttribute(Qt.WA_TranslucentBackground)
        self._sheet.setObjectName("GlassChoiceSheet")
        # Qt includes the frame width when sizing the popup for all rows.
        self._sheet.setStyleSheet("QFrame#GlassChoiceSheet { border: 6px solid transparent; }")
        self._sheet.installEventFilter(self)
        view.setItemDelegate(_GlassChoiceDelegate(self))
        view.setFrameShape(QFrame.NoFrame)
        view.viewport().setAutoFillBackground(False)
        self._opacity = GlassReveal(self._sheet)
        self._opacity.setEnabled(False)
        self._sheet.setGraphicsEffect(self._opacity)
        self._reveal = QVariantAnimation(self)
        self._reveal.setDuration(180)
        self._reveal.setEasingCurve(QEasingCurve.OutCubic)
        self._reveal.setStartValue(.12)
        self._reveal.setEndValue(1.)
        self._reveal.valueChanged.connect(self._opacity.setOpacity)
        self._reveal.finished.connect(self._finish_reveal)
        theme().changed.connect(self._theme_changed)
        self._theme_changed()

    def _theme_changed(self):
        state = theme()
        c, strength = state.colors, state.intensity
        high = _mix(c["surface"], c.get("shine", c["tint"]), .17 * strength)
        self.setStyleSheet(f"""
QComboBox#GlassChoice {{ combobox-popup: 0; padding: 6px 28px 6px 13px;
    border-radius: 13px; border: 1px solid {_rgba(c['tint'], 85)};
    border-top-color: {_rgba(c.get('shine', c['ink']), 140)}; color: {c['ink']};
    background: qlineargradient(x1:0,y1:0,x2:.8,y2:1,stop:0 {high},stop:1 {c['field']}); }}
QComboBox#GlassChoice:hover, QComboBox#GlassChoice:focus {{ border-color: {c['tint']}; }}
QComboBox#GlassChoice:disabled {{ color: {c['quiet']}; border-color: {_rgba(c['quiet'], 65)}; }}
QComboBox#GlassChoice QAbstractItemView {{ background: transparent; padding: 0; border: none; outline: none; }}
""")
        self.view().viewport().setAutoFillBackground(False)
        if not state.motion or strength <= 0:
            self._finish_reveal()
        self._sheet.update()

    def _finish_reveal(self):
        self._reveal.stop()
        self._opacity.setOpacity(1.)
        self._opacity.setEnabled(False)

    def showPopup(self):
        if self._sheet.isVisible():
            return
        # Native placement includes screen edges and the current text size.
        width = max(self.width(), self.sizeHint().width())
        self.view().setMinimumWidth(max(1, width - 2 * self._sheet.frameWidth()))
        super().showPopup()
        if not self._sheet.isVisible():
            return
        self._backdrop = _sample_backdrop(self._sheet, self)
        if theme().motion and theme().intensity > 0:
            anchor = self._sheet.mapFromGlobal(self.mapToGlobal(self.rect().center()))
            self._opacity.origin = QPointF(max(0, min(anchor.x(), self._sheet.width())),
                                           max(0, min(anchor.y(), self._sheet.height())))
            self._opacity.setOpacity(.12)
            self._opacity.setEnabled(True)
            self._reveal.start()
        self._sheet.update()

    def eventFilter(self, obj, event):
        if obj is getattr(self, "_sheet", None):
            if event.type() == QEvent.Paint:
                _paint_popup(self._sheet, self._backdrop)
                return True
            if event.type() == QEvent.Hide:
                self._finish_reveal()
                self._backdrop = QPixmap()
        return super().eventFilter(obj, event)

