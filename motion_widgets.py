# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Native tab semantics with a sliding glass selection and bounded page reveal."""
from PySide6.QtCore import QEvent, QEasingCurve, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QTabBar, QTabWidget, QToolButton, QToolTip, QWidget

from glass_theme import _mix, paint_red_underlay, theme


def tint(value, alpha):
    color = QColor(value)
    color.setAlpha(round(alpha))
    return color


def selection_motion(parent):
    animation = QVariantAnimation(parent)
    animation.setDuration(190)
    animation.setEasingCurve(QEasingCurve.OutCubic)
    return animation


def selection_gradient(rect, colors, intensity, lift=0.):
    """Keep the selection under the text readable at every level of glass."""
    fill = QLinearGradient(rect.topLeft(), rect.bottomRight())
    if 'shine' in colors:
        # Anchor the whole lens to the theme's selection surface. Direct accent
        # overlays on light surfaces can darken the text background during a drag.
        surface = colors['selection']
        fill.setColorAt(0, tint(_mix(surface, colors['accent'], (.16 + .08*lift)*intensity), 247))
        fill.setColorAt(.48, tint(surface, 255 - 20*intensity))
        fill.setColorAt(1, tint(_mix(surface, colors['raised'], .36*intensity), 255 - 45*intensity))
    else:
        fill.setColorAt(0, tint(colors['accent'], 65 + 35*intensity + 30*intensity*lift))
        fill.setColorAt(.48, tint(colors['raised'], 220))
        fill.setColorAt(1, tint(colors['secondary'], 25 + 35*intensity))
    return fill


def draw_glass_selection(painter, rect, radius, colors, intensity, *, lift=0., keyboard_focus=False):
    """Paint one translucent selection, including its keyboard highlight when needed."""
    if rect.isEmpty():
        return
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(selection_gradient(rect, colors, intensity, lift) if intensity else QColor(colors['selection']))
    rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
    if keyboard_focus:
        rim.setColorAt(0, tint(colors['ink'], 235))
        rim.setColorAt(1, tint(colors['tint'], 205))
    else:
        rim.setColorAt(0, tint(colors.get('shine', colors['ink']), 90 + 55*intensity + 35*intensity*lift))
        rim.setColorAt(.46, tint(colors['tint'], 55 + 30*intensity))
        rim.setColorAt(1, tint(colors['secondary'], 80 + 40*intensity))
    painter.setPen(QPen(rim, 1.8 if keyboard_focus else 1.))
    painter.drawRoundedRect(rect, radius, radius)
    painter.restore()


class GlassTabBar(QTabBar):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setExpanding(False)
        self.setDrawBase(False)
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.ElideRight)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleDescription('Click a tab, or hold and drag across the tabs. Release to select; Escape cancels. Arrow keys also change tabs.')
        self._gesture = None
        self._dragging = False
        self._candidate = -1
        self._watched_window = None
        self._keyboard_focus = False
        self._lift = 0.
        self._lift_motion = QVariantAnimation(self)
        self._lift_motion.setDuration(150)
        self._lift_motion.setEasingCurve(QEasingCurve.OutCubic)
        self._lift_motion.valueChanged.connect(self._set_lift)
        self._pill = QRectF()
        self._slide = selection_motion(self)
        self._slide.setStartValue(0.)
        self._slide.setEndValue(1.)
        self._slide.valueChanged.connect(self._slide_frame)
        self.currentChanged.connect(self._select)
        theme().changed.connect(self._theme_changed)

    def tabSizeHint(self, index):
        size = super().tabSizeHint(index)
        text = self.tabText(index).replace('&&', '\0').replace('&', '').replace('\0', '&')
        # Elision uses fractional glyph widths internally; leave two pixels
        # beyond rounded advance so a fitting caption never becomes “To…”.
        width = self.fontMetrics().horizontalAdvance(text) + 26
        if not self.tabIcon(index).isNull():
            width += 21
        return QSize(max(58, min(260, width)), max(36, size.height()))

    def minimumTabSizeHint(self, index):
        return self.tabSizeHint(index)

    def _move_pill(self, value):
        self._pill = value
        self.update()

    def _slide_frame(self, progress):
        start, end = self._slide_from, self._slide_to
        edges = [a + (b-a)*progress for a, b in zip(start.getCoords(), end.getCoords())]
        # The leading rim travels ahead of the trailing rim, then relaxes
        # into the destination. Interrupting starts at the rendered geometry.
        distance = end.center().x() - start.center().x()
        stretch = min(9., abs(distance)*.07) * (4*progress*(1-progress)) * theme().intensity
        if distance > 0:
            edges[2] += stretch
        else:
            edges[0] -= stretch
        pill = QRectF()
        pill.setCoords(*edges)
        self._move_pill(pill)

    def _target(self):
        return QRectF(self.tabRect(self.currentIndex())).adjusted(3, 3, -3, -3)

    def _select(self, *_):
        if self._gesture is not None:
            self._end_preview(False)
        target = self._target()
        self._slide.stop()
        if (self.isVisible() and theme().motion and theme().intensity > 0 and
                not self._pill.isEmpty() and not target.isEmpty() and self._pill != target):
            self._slide_from, self._slide_to = QRectF(self._pill), target
            self._slide.start()
        else:
            self._move_pill(target)

    def _hit_tab(self, point):
        if not self.rect().contains(point) or isinstance(self.childAt(point), QToolButton):
            return -1
        index = self.tabAt(point)
        return index if index >= 0 and self.isTabEnabled(index) and self.isTabVisible(index) else -1

    def _set_lift(self, value):
        self._lift = float(value)
        self.update()

    def _lower_lens(self, animate):
        self._lift_motion.stop()
        if animate and self.isVisible() and theme().motion and theme().intensity > 0 and self._lift > 0:
            self._lift_motion.setStartValue(self._lift)
            self._lift_motion.setEndValue(0.)
            self._lift_motion.start()
        else:
            self._set_lift(0.)

    def _end_preview(self, animate=True):
        self._gesture = None
        self._dragging = False
        self._candidate = -1
        self.setCursor(Qt.PointingHandCursor)
        self._lower_lens(animate)

    def cancel_drag(self, animate=True):
        if self._gesture is None:
            return
        self._end_preview(animate)
        if animate:
            self._select()
        else:
            self._slide.stop()
            self._move_pill(self._target())

    def mousePressEvent(self, event):
        index = self._hit_tab(event.position().toPoint())
        if event.button() != Qt.LeftButton or not self.isEnabled() or index < 0:
            event.ignore()
            return
        self.cancel_drag(False)
        self._slide.stop()
        self._lift_motion.stop()
        QToolTip.hideText()
        self._keyboard_focus = False
        self.setFocus(Qt.MouseFocusReason)
        origin = QRectF(self._pill if index == self.currentIndex() else self.tabRect(index).adjusted(3, 3, -3, -3))
        self._gesture = {'press': QPointF(event.globalPosition()), 'origin': origin, 'index': index}
        self._candidate = index
        self.update()
        event.accept()

    def mouseMoveEvent(self, event):
        if self._gesture is None:
            super().mouseMoveEvent(event)
            return
        if not event.buttons() & Qt.LeftButton:
            self.cancel_drag()
            event.accept()
            return
        delta = event.globalPosition().x() - self._gesture['press'].x()
        if not self._dragging and abs(delta) < QApplication.startDragDistance():
            event.accept()
            return
        self._dragging = True
        self._set_lift(1. if theme().motion and theme().intensity > 0 else 0.)
        self.setCursor(Qt.ClosedHandCursor)
        self._candidate = self._hit_tab(event.position().toPoint())
        rects = sorted((QRectF(self.tabRect(i)).adjusted(3, 3, -3, -3)
                        for i in range(self.count()) if self.isTabVisible(i) and self.isTabEnabled(i)
                        and self.tabRect(i).intersects(self.rect())), key=lambda rect: rect.center().x())
        if rects:
            center = max(rects[0].center().x(), min(rects[-1].center().x(), self._gesture['origin'].center().x() + delta))
            pill = rects[-1]
            if center <= rects[0].center().x():
                pill = rects[0]
            else:
                for left, right in zip(rects, rects[1:]):
                    if left.center().x() <= center <= right.center().x():
                        fraction = (center-left.center().x()) / max(1., right.center().x()-left.center().x())
                        pill = QRectF(left.x()+(right.x()-left.x())*fraction, left.y(),
                                      left.width()+(right.width()-left.width())*fraction, left.height())
                        break
            self._move_pill(pill)
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or self._gesture is None:
            event.ignore()
            return
        index = self._hit_tab(event.position().toPoint())
        self._end_preview()
        if index < 0 or index == self.currentIndex():
            self._select()
        else:
            self.setCurrentIndex(index)  # currentChanged starts the transition.
        if index >= 0:
            self.tabBarClicked.emit(index)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.mousePressEvent(event)
        index = self._hit_tab(event.position().toPoint())
        if event.button() == Qt.LeftButton and index >= 0:
            self.tabBarDoubleClicked.emit(index)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down, Qt.Key_Home, Qt.Key_End):
            self._keyboard_focus = True
            self.update()
        if event.key() == Qt.Key_Escape and self._gesture is not None:
            self.cancel_drag()
            event.accept()
            return
        self.cancel_drag(False)
        super().keyPressEvent(event)

    def focusInEvent(self, event):
        self._keyboard_focus = event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        self._keyboard_focus = False
        super().focusOutEvent(event)
        self.update()

    def event(self, event):
        if hasattr(self, '_gesture') and event.type() in (QEvent.UngrabMouse, QEvent.WindowDeactivate):
            self.cancel_drag(False)
        if hasattr(self, '_gesture') and event.type() == QEvent.EnabledChange and not self.isEnabled():
            self.cancel_drag(False)
        return super().event(event)

    def eventFilter(self, watched, event):
        if watched is self._watched_window and event.type() in (QEvent.WindowDeactivate, QEvent.Hide, QEvent.Close):
            self.cancel_drag(False)
            self._slide.stop()
            self._lower_lens(False)
            self._move_pill(self._target())
        return super().eventFilter(watched, event)

    def _theme_changed(self):
        if not theme().motion or theme().intensity <= 0:
            self._slide.stop()
            self._lower_lens(False)
            self._pill = self._target()
        self.update()

    def resizeEvent(self, event):
        self.cancel_drag(False)
        self._lower_lens(False)
        super().resizeEvent(event)
        self._slide.stop()
        self._pill = self._target()

    def tabLayoutChange(self):
        super().tabLayoutChange()
        if getattr(self, '_gesture', None) is not None:
            self.cancel_drag(False)
        if hasattr(self, '_slide') and self._slide.state() != QVariantAnimation.Running:
            self._pill = self._target()

    def hideEvent(self, event):
        self.cancel_drag(False)
        self._lower_lens(False)
        self._slide.stop()
        self._pill = self._target()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._pill = self._target()
        window = self.window()
        if window is not self._watched_window:
            if self._watched_window is not None:
                self._watched_window.removeEventFilter(self)
            self._watched_window = window
            window.installEventFilter(self)

    def paintEvent(self, event):
        state = theme()
        c, level = state.colors, state.intensity
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        track = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        radius = 7 + 11 * level
        if state.palette_name == "red" and level > 0:
            path = QPainterPath()
            path.addRoundedRect(track, radius, radius)
            paint_red_underlay(self, painter, path)
        painter.setBrush(tint(c['field'], 160))
        painter.setPen(QPen(tint(c['line'], 150), 1))
        painter.drawRoundedRect(track, radius, radius)
        if self._gesture is not None and not self._dragging:
            pressed = QRectF(self.tabRect(self._gesture['index'])).adjusted(3, 3, -3, -3)
            painter.setPen(Qt.NoPen)
            painter.setBrush(tint(c['tint'], 20))
            painter.drawRoundedRect(pressed, max(5, radius-3), max(5, radius-3))
        if self._pill.isEmpty():
            self._pill = self._target()
        if self.currentIndex() >= 0:
            lift = 1.5 * level * self._lift
            lens = self._pill.adjusted(-lift, -lift, lift, lift).intersected(track.adjusted(1, 1, -1, -1))
            draw_glass_selection(painter, lens, max(5, radius-3), c, level,
                                 lift=self._lift, keyboard_focus=self.hasFocus() and self._keyboard_focus)
        lens_path = QPainterPath()
        if self.currentIndex() >= 0 and self._lift > 0 and level > 0:
            lens_path.addRoundedRect(lens, max(5, radius-3), max(5, radius-3))
        for index in range(self.count()):
            rect = self.tabRect(index)
            if not rect.intersects(self.rect()):
                continue
            painter.save()
            painter.setClipRect(rect)
            if not lens_path.isEmpty():
                outside = QPainterPath()
                outside.addRect(QRectF(rect))
                painter.setClipPath(outside.subtracted(lens_path))
            highlighted = self._candidate if self._dragging else self.currentIndex()
            color = c['ink'] if index == highlighted else c['muted']
            painter.setPen(QColor(color if self.isTabEnabled(index) else c['quiet']))
            inset = getattr(self, "text_inset", 12)
            text_rect = rect.adjusted(inset, 0, -inset, 0)
            icon = self.tabIcon(index)
            if not icon.isNull():
                icon.paint(painter, text_rect.x(), (self.height()-16)//2, 16, 16)
                text_rect.adjust(21, 0, 0, 0)
            text = self.tabText(index).replace('&&', '\0').replace('&', '').replace('\0', '&')
            text = painter.fontMetrics().elidedText(text, Qt.ElideRight, text_rect.width())
            painter.drawText(text_rect, Qt.AlignCenter | Qt.TextSingleLine, text)
            if not lens_path.isEmpty():
                painter.restore()
                painter.save()
                painter.setClipPath(lens_path)
                center = QRectF(rect).center()
                painter.translate(center)
                scale = 1. + .08 * level * self._lift
                painter.scale(scale, scale)
                painter.translate(-center)
                painter.setPen(QColor(c['ink'] if self.isTabEnabled(index) else c['quiet']))
                if not icon.isNull():
                    icon.paint(painter, rect.x()+12, (self.height()-16)//2, 16, 16)
                painter.drawText(text_rect, Qt.AlignCenter | Qt.TextSingleLine, text)
            painter.restore()


class PageReveal(QWidget):
    """Old pixels fade over the live new page; controls keep their focus/state."""
    def __init__(self, parent, snapshot):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.NoFocus)
        self.snapshot = snapshot
        self.alpha = 1.
        self.motion = QVariantAnimation(self)
        self.motion.setDuration(160)
        self.motion.setStartValue(1.)
        self.motion.setEndValue(0.)
        self.motion.setEasingCurve(QEasingCurve.OutCubic)
        self.motion.valueChanged.connect(self._frame)
        self.motion.finished.connect(self.finish)
        self.setGeometry(parent.rect())
        self.show()
        self.raise_()
        self.motion.start()

    def _frame(self, value):
        self.alpha = value
        self.update()

    def finish(self):
        self.motion.stop()
        self.snapshot = QPixmap()
        self.hide()
        self.deleteLater()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setOpacity(self.alpha)
        painter.drawPixmap(0, 0, self.snapshot)


class GlassTabWidget(QTabWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTabBar(GlassTabBar(self))
        self._previous = None
        self._snapshot = None
        self._reveal = None
        self.currentChanged.connect(self._changed_page)
        theme().changed.connect(self._appearance_changed)

    def tabInserted(self, index):
        super().tabInserted(index)
        self.widget(index).installEventFilter(self)

    def _cancel_reveal(self):
        if self._reveal is not None:
            try:
                self._reveal.finish()
            except RuntimeError:
                pass
            self._reveal = None

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Hide and watched is self._previous:
            previous = self._reveal
            overlay = previous.snapshot if previous is not None else None
            opacity = previous.alpha if previous is not None else 0.
            self._cancel_reveal()
            if self.isVisible() and not self.window().isMinimized() and theme().motion and theme().intensity > 0:
                self._snapshot = watched.grab()
                if overlay is not None and not overlay.isNull() and opacity > 0 and not self._snapshot.isNull():
                    # Qt hides the page's children before its Hide event. Restore
                    # the outgoing overlay's last frame when a switch interrupted it.
                    painter = QPainter(self._snapshot)
                    painter.setOpacity(opacity)
                    painter.drawPixmap(0, 0, overlay)
                    painter.end()
        return super().eventFilter(watched, event)

    def _changed_page(self, index):
        self._cancel_reveal()
        page = self.widget(index)
        old, self._snapshot = self._snapshot, None
        self._previous = page
        if page is not None and old is not None and not old.isNull() and self.isVisible() and theme().motion and theme().intensity > 0:
            self._reveal = PageReveal(page, old)

    def _appearance_changed(self):
        if not theme().motion or theme().intensity <= 0:
            self._cancel_reveal()
            self._snapshot = None

    def resizeEvent(self, event):
        self._cancel_reveal()
        self._snapshot = None
        super().resizeEvent(event)

    def hideEvent(self, event):
        self._cancel_reveal()
        self._snapshot = None
        super().hideEvent(event)
