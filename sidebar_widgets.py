# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Painter-backed sidebar glass and accessible, compact workspace buttons."""
from __future__ import annotations

import math
import weakref

from PySide6.QtCore import QEvent, QEasingCurve, QObject, QPoint, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QApplication, QFrame, QListWidget, QListWidgetItem, QPushButton, QSizePolicy, QSplitter, QSplitterHandle, QToolTip, QWidget

from glass_theme import _mix, paint_red_underlay, scaled_px, theme
from motion_widgets import draw_glass_selection, selection_gradient, selection_motion


def _alpha(color, opacity):
    result = QColor(color)
    result.setAlpha(max(0, min(255, round(opacity))))
    return result


def _rounded(rect, radius):
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    return path


def _scarlet_selection(rect, colors, strength):
    # One material for the resting tab and the selection following the pointer.
    body = QLinearGradient(rect.topLeft(), rect.bottomRight())
    body.setColorAt(0, _alpha("#ffc4aa", 58 * strength))
    body.setColorAt(.33, _alpha("#ff6770", 32 * strength))
    body.setColorAt(.76, _alpha(colors["selection"], 150 - 90 * strength))
    body.setColorAt(1, _alpha("#ff563a", 35 * strength))
    return body


def _line(painter, x1, y1, x2, y2):
    painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))


def _polyline(painter, points):
    path = QPainterPath(QPointF(*points[0]))
    for point in points[1:]:
        path.lineTo(*point)
    painter.drawPath(path)


class GlassSelectionList(QListWidget):
    """Move a single glass highlight behind the row widgets."""
    actions_requested = Signal(str, QPoint)
    row_chosen = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ModelList")
        self._press = None
        self._dragging = False
        self._preview = QRectF()
        self._origin = QRectF()
        self._progress = 1.
        self._slide = selection_motion(self)
        self._slide.setStartValue(0.)
        self._slide.setEndValue(1.)
        self._slide.valueChanged.connect(self._advance)
        self.currentItemChanged.connect(self._select_row)
        self.model().modelAboutToBeReset.connect(self._settle)
        self.model().modelAboutToBeReset.connect(self.cancel_gesture)
        theme().changed.connect(self._appearance_changed)

    def _advance(self, progress):
        self._progress = progress
        self.viewport().update()

    def _row_rect(self, item):
        if item is None or item.isHidden():
            return QRectF()
        return QRectF(self.visualItemRect(item)).adjusted(1, 2, -1, -2)

    def _lens(self, target):
        if target.isEmpty() or self._progress >= 1. or self._origin.isEmpty():
            return target
        # Keep the origin in content coordinates while scrolling or resizing.
        start = self._origin.translated(0, -self.verticalOffset())
        start.setWidth(target.width())
        return QRectF(start.topLeft() + (target.topLeft() - start.topLeft()) * self._progress,
                      start.size() + (target.size() - start.size()) * self._progress)

    def _settle(self):
        self._slide.stop()
        self._origin = QRectF()
        self._advance(1.)

    def _select_row(self, current, previous):
        self.cancel_gesture()
        state = theme()
        origin = self._lens(self._row_rect(previous))
        self._settle()
        if (not self.isVisible() or not state.motion or state.intensity <= 0 or
                origin.isEmpty() or self._row_rect(current).isEmpty()):
            return
        self._origin = origin.translated(0, self.verticalOffset())
        self._advance(0.)
        self._slide.start()

    def _appearance_changed(self):
        if not theme().motion or theme().intensity <= 0:
            self._settle()
        self.viewport().update()

    def cancel_gesture(self):
        self._press = None
        self._dragging = False
        self._preview = QRectF()
        self.viewport().update()

    def mousePressEvent(self, event):
        point = event.position().toPoint()
        if event.button() == Qt.LeftButton and self.itemAt(point):
            self.cancel_gesture()
            self._press = point
            self.setFocus(Qt.MouseFocusReason)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press is None:
            return super().mouseMoveEvent(event)
        point = event.position().toPoint()
        if not event.buttons() & Qt.LeftButton:
            self.cancel_gesture()
            return
        if (point - self._press).manhattanLength() >= QApplication.startDragDistance():
            self._dragging = True
        if self._dragging:
            self._preview = self._row_rect(self.itemAt(point))
            if not self._preview.isEmpty():
                rows = self._row_rect(self.itemAt(self._press))
                offset = self._press.y() - rows.center().y() if not rows.isEmpty() else 0
                self._preview.moveCenter(QPointF(self._preview.center().x(), point.y() - offset))
            self.viewport().update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or self._press is None:
            return super().mouseReleaseEvent(event)
        point = event.position().toPoint()
        item = self.itemAt(point)
        drag = self._dragging or (point - self._press).manhattanLength() >= QApplication.startDragDistance()
        origin = self._preview
        self.cancel_gesture()
        if item and self.viewport().rect().contains(point):
            name = item.data(Qt.UserRole)
            self.setCurrentItem(item)
            if drag and not origin.isEmpty() and theme().motion and theme().intensity:
                self._origin = origin.translated(0, self.verticalOffset())
                self._advance(0.)
                self._slide.start()
            self.row_chosen.emit(name)
            if not drag:
                self.actions_requested.emit(name, self.viewport().mapToGlobal(point))
        event.accept()

    def keyPressEvent(self, event):
        if self._press is not None and event.key() == Qt.Key_Escape:
            self.cancel_gesture()
            event.accept()
            return
        if self.currentItem() and not self.currentItem().isHidden() and (event.key() == Qt.Key_Menu or
                (event.key() == Qt.Key_F10 and event.modifiers() == Qt.ShiftModifier)):
            item = self.currentItem()
            self.actions_requested.emit(item.data(Qt.UserRole), self.viewport().mapToGlobal(self.visualItemRect(item).center()))
            event.accept()
            return
        super().keyPressEvent(event)

    def viewportEvent(self, event):
        if event.type() == QEvent.UngrabMouse and getattr(self, "_press", None) is not None:
            self.cancel_gesture()
        return super().viewportEvent(event)

    def event(self, event):
        if getattr(self, "_press", None) is not None and event.type() in (
                QEvent.WindowDeactivate, QEvent.EnabledChange, QEvent.Resize):
            self.cancel_gesture()
        return super().event(event)

    def hideEvent(self, event):
        self.cancel_gesture()
        self._settle()
        super().hideEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        item = self.currentItem()
        if item is None or not item.isSelected():
            return
        lens = self._preview if self._dragging and not self._preview.isEmpty() else self._lens(self._row_rect(item))
        if lens.isEmpty():
            return
        state = theme()
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.Antialiasing)
        draw_glass_selection(painter, lens, 8 + 3 * state.intensity, state.colors, state.intensity,
                             keyboard_focus=self.hasFocus() and self.window().testAttribute(Qt.WA_KeyboardFocusChange))


class _SidebarTip(QTimer):
    """Only the most recent hover or keyboard focus should deliver help."""
    _owner = None

    def __init__(self, widget):
        super().__init__(widget)
        self.setSingleShot(True)
        self.setInterval(350)
        self.keyboard = False
        self.timeout.connect(self._deliver)

    def schedule(self, *, keyboard=False):
        self.keyboard = keyboard
        _SidebarTip._owner = weakref.ref(self)
        self.start()

    def _deliver(self):
        if not self._owner or self._owner() is not self:
            return
        widget = self.parent()
        if not widget.isVisible() or not widget.window().isActiveWindow():
            return
        if self.keyboard and not widget.hasFocus():
            return
        widget._show_tooltip()

    def cancel(self):
        self.stop()
        self.keyboard = False
        if self._owner and self._owner() is self:
            QToolTip.hideText()
            _SidebarTip._owner = None


class _SessionTitle(QWidget):
    """Paint plain prompt text above the sliding selection, even at zero glass."""

    def __init__(self, parent, key, request_delete):
        super().__init__(parent)
        self.key = key
        self.request_delete = request_delete
        self.delete_button = None
        self.active = self.removable = False
        self.mark = None
        if key == "swarm" or key.startswith("swarm-"):
            from swarm_chat_widgets import swarm_icon
            self.mark = swarm_icon()
            self.setAccessibleDescription("Agent Swarm")

    def update_action(self):
        visible = self.removable and (self.active or self.underMouse())
        if visible and self.delete_button is None:
            # Only build buttons for rows that have actually been visited.
            button = self.delete_button = SidebarButton("Delete session", "trash", self)
            button.set_compact(True)
            button.setFixedSize(30, 30)
            # The list exposes the same confirmation through Delete.
            button.setToolTip("Review this session before deleting it. (Delete)")
            button.setFocusPolicy(Qt.NoFocus)
            button.clicked.connect(lambda: self.request_delete(self.key))
            self._place_button()
        if self.delete_button is not None:
            self.delete_button.setVisible(visible)
            self.update()

    def _place_button(self):
        if self.delete_button is not None:
            self.delete_button.move(self.width() - 36, (self.height() - 30) // 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_button()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update_action()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update_action()

    def paintEvent(self, event):
        rect = self.rect().adjusted(10, 0, -8, 0)
        if self.delete_button is not None and not self.delete_button.isHidden():
            rect.setRight(self.delete_button.x() - 4)
        with QPainter(self) as painter:
            if self.mark is not None:
                self.mark.paint(painter, rect.x(), (rect.height() - 17) // 2, 17, 17)
                rect.adjust(24, 0, 0, 0)
            text = self.fontMetrics().elidedText(self.accessibleName(), Qt.ElideRight, max(0, rect.width()))
            painter.setPen(QColor(theme().colors["ink"]))
            painter.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, text)


class SessionList(GlassSelectionList):
    delete_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName("Chat sessions")
        self.setAccessibleDescription("Click or drag to a chat, or use the arrow keys and press Enter. "
                                      "Press Delete to confirm removal.")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.setCursor(Qt.PointingHandCursor)
        self._query = ""
        self._items = {}
        self._active_key = None
        self._tooltip_timer = _SidebarTip(self)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason):
            self._tooltip_timer.schedule(keyboard=True)

    def _show_tooltip(self):
        if self._press is not None or not any(not row.isHidden() for row in self._items.values()):
            return
        item = self.currentItem()
        text = "Choose a session with the arrow keys. Press Enter to open it."
        if item and self.itemWidget(item).removable:
            text += "\nPress Delete to review removal of the selected session."
        QToolTip.showText(self.mapToGlobal(QPoint(self.width() + 8, 0)), text, self, self.rect(), 6000)

    def resizeEvent(self, event):
        # Keep the current row on screen when workspace buttons take more room.
        # A user who scrolled away from it should keep their reading position.
        current = self.currentItem()
        shorter = 0 < event.size().height() < event.oldSize().height()
        reveal = False
        if shorter and current is not None and not current.isHidden():
            row = self.visualItemRect(current)
            reveal = (0 <= row.center().y() < event.oldSize().height()
                      and row.bottom() >= event.size().height())
        super().resizeEvent(event)
        if reveal:
            self.scrollToItem(current)

    def _restore_selection(self, *, reveal=False):
        active = self._items.get(self._active_key)
        if active is None or active.isHidden():
            self.selectionModel().clear()
            return
        if self.currentItem() is not active or not active.isSelected():
            self.setCurrentItem(active)
        if reveal:
            self.scrollToItem(active)

    def sync(self, rows, active, *, blank=None):
        # Keep stable items and scroll position while the active draft changes.
        self._active_key = active
        ids = [key for key, _, _ in rows]
        if ids != list(self._items):
            self.clear()
            self._items.clear()
            for key in ids:
                item = QListWidgetItem(self)
                item.setData(Qt.UserRole, key)
                item.setSizeHint(QSize(0, max(39, self.fontMetrics().height() + 21)))
                self.setItemWidget(item, _SessionTitle(self.viewport(), key, self.delete_requested.emit))
                self._items[key] = item
        counts = {}
        for _, title, _ in rows:
            counts[title] = counts.get(title, 0) + 1
        for key, title, _ in rows:
            item = self._items[key]
            # Native tooltips auto-detect HTML. Keep prompt markup literal and
            # never include the model identity, which may contain a server URL.
            hint = title.replace("<", "‹").replace(">", "›").replace("&lt;", "‹")
            if counts[title] > 1:
                hint += f" (#{key})"
            caption = self.itemWidget(item)
            if hint != item.toolTip():
                item.setToolTip(hint)
                caption.setToolTip(hint + "\nClick to open, or drag and release to switch sessions.")
            if (caption.active, caption.removable) != (key == active, key != blank):
                caption.active, caption.removable = key == active, key != blank
                caption.update_action()
            if title != item.data(Qt.AccessibleTextRole):
                item.setData(Qt.AccessibleTextRole, title)
                caption.setAccessibleName(title)
                caption.update()
                hidden = not self._matches(key, title)
                if hidden != item.isHidden():
                    self.cancel_gesture()
                    item.setHidden(hidden)
        self._restore_selection()

    def _matches(self, key, title):
        return self._query in title.casefold() or ((key == "swarm" or key.startswith("swarm-"))
                                                  and self._query in "agent swarm")

    def filter_titles(self, query):
        self.cancel_gesture()
        self._query = query.strip().casefold()
        for key, item in self._items.items():
            item.setHidden(not self._matches(key, item.data(Qt.AccessibleTextRole)))
        self._restore_selection(reveal=not self._query)

    def open_first_result(self):
        for key, item in self._items.items():
            if not item.isHidden():
                self.row_chosen.emit(key)
                return

    def mousePressEvent(self, event):
        self._tooltip_timer.cancel()
        if event.button() == Qt.RightButton:
            self.cancel_gesture()
            item = self.itemAt(event.position().toPoint())
            if item and self.itemWidget(item).removable:
                self.delete_requested.emit(item.data(Qt.UserRole))
            event.accept()
            return
        super().mousePressEvent(event)

    def focusOutEvent(self, event):
        self._tooltip_timer.cancel()
        super().focusOutEvent(event)
        # A click or Enter can focus the composer before it finishes switching.
        # Resolve any abandoned keyboard preview after that signal is handled.
        if self.currentItem() is not self._items.get(self._active_key):
            QTimer.singleShot(0, self, self._restore_selection)

    def keyPressEvent(self, event):
        self._tooltip_timer.cancel()
        if event.key() == Qt.Key_Delete:
            item = self.currentItem()
            if (not event.isAutoRepeat() and item and not item.isHidden()
                    and self._press is None and self.itemWidget(item).removable):
                self.delete_requested.emit(item.data(Qt.UserRole))
            event.accept()
            return
        if event.key() == Qt.Key_Escape and self._press is None:
            self._restore_selection(reveal=True)
            event.accept()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            if self.currentItem() and not self.currentItem().isHidden():
                self.row_chosen.emit(self.currentItem().data(Qt.UserRole))
            event.accept()
            return
        super().keyPressEvent(event)
        if event.key() in (Qt.Key_Up, Qt.Key_Down, Qt.Key_Home, Qt.Key_End):
            item = self.currentItem()
            if item and not item.isHidden() and not item.isSelected():
                item.setSelected(True)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._query and not any(not item.isHidden() for item in self._items.values()):
            with QPainter(self.viewport()) as painter:
                painter.setPen(QColor(theme().colors["muted"]))
                painter.drawText(self.viewport().rect().adjusted(10, 8, 0, 0),
                                 Qt.AlignLeft | Qt.AlignTop, "No matching sessions")


class SidebarSplitter(QSplitter):
    """Sidebar divider; its owner decides the width bounds and snap behavior."""

    resizeStarted = Signal()
    resizeDragged = Signal(int)
    resizeFinished = Signal()
    resizeCancelled = Signal()
    toggleRequested = Signal()

    def __init__(self, orientation=Qt.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self._snap_preview = False
        self._sidebar_collapsed = False
        self.setChildrenCollapsible(False)
        self.setHandleWidth(14)

    def createHandle(self):
        return SidebarResizeHandle(self.orientation(), self)

    def set_snap_preview(self, enabled):
        self._snap_preview = bool(enabled)
        for index in range(1, self.count()):
            self.handle(index).update()

    def set_collapsed(self, collapsed):
        self._sidebar_collapsed = bool(collapsed)
        for index in range(1, self.count()):
            handle = self.handle(index)
            action = "expand" if collapsed else "collapse"
            handle.setToolTip("Drag to resize\nDouble-click to " + action + " (Ctrl+B)")
            handle.setAccessibleDescription(
                "Drag left or right to resize the sidebar. Left and right arrow keys resize; "
                "Shift changes the step. Space or Enter toggles the sidebar. Escape cancels a drag."
            )
            handle.update()


class SidebarResizeHandle(QSplitterHandle):
    """An interruptible pointer/keyboard grip with a restrained glass highlight."""

    def __init__(self, orientation, splitter):
        super().__init__(orientation, splitter)
        self.setObjectName("SidebarResizeHandle")
        self.setCursor(Qt.SplitHCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Resize sidebar")
        self.setToolTip("Drag to resize\nDouble-click to collapse (Ctrl+B)")
        self.setMouseTracking(True)
        self._dragging = False
        self._start_position = 0
        self._start_width = 0
        self._hover = 0.0
        self._inside = False
        self._watched_window = None
        self._highlight = QVariantAnimation(self)
        self._highlight.setDuration(130)
        self._highlight.setEasingCurve(QEasingCurve.OutCubic)
        self._highlight.valueChanged.connect(self._set_highlight)
        theme().register(self)
        theme().changed.connect(self._theme_changed)

    def _set_highlight(self, value):
        self._hover = float(value)
        self.update()

    def _retarget_highlight(self):
        self._highlight.stop()
        target = 1.0 if self._inside or self._dragging or self.hasFocus() else 0.0
        state = theme()
        if not state.motion or state.intensity <= 0 or not self.isVisible():
            self._set_highlight(target)
            return
        self._highlight.setStartValue(self._hover)
        self._highlight.setEndValue(target)
        self._highlight.start()

    def _theme_changed(self):
        self._retarget_highlight()
        self.update()

    def showEvent(self, event):
        window = self.window()
        if window is not self._watched_window:
            if self._watched_window is not None:
                self._watched_window.removeEventFilter(self)
            self._watched_window = window
            window.installEventFilter(self)
        super().showEvent(event)

    def hideEvent(self, event):
        self.cancel_drag()
        self._highlight.stop()
        super().hideEvent(event)

    def eventFilter(self, watched, event):
        if watched is self._watched_window and event.type() in (
                QEvent.WindowDeactivate, QEvent.Hide, QEvent.Close):
            self.cancel_drag()
            self._highlight.stop()
        return super().eventFilter(watched, event)

    def event(self, event):
        if event.type() == QEvent.UngrabMouse and self._dragging:
            self.cancel_drag()
        return super().event(event)

    def cancel_drag(self):
        if not self._dragging:
            return
        self._dragging = False
        if QWidget.mouseGrabber() is self:
            self.releaseMouse()
        self.splitter().resizeCancelled.emit()
        self._retarget_highlight()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            event.ignore()
            return
        self.setFocus(Qt.MouseFocusReason)
        self._dragging = True
        self.splitter().resizeStarted.emit()
        # The owner may stop an in-flight width animation in resizeStarted.
        self._start_width = self.splitter().sizes()[0]
        self._start_position = event.globalPosition().x()
        self._retarget_highlight()
        event.accept()

    def mouseMoveEvent(self, event):
        if self._dragging:
            if not event.buttons() & Qt.LeftButton:
                self.cancel_drag()
            else:
                delta = event.globalPosition().x() - self._start_position
                self.splitter().resizeDragged.emit(round(self._start_width + delta))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            if QWidget.mouseGrabber() is self:
                self.releaseMouse()
            self.splitter().resizeFinished.emit()
            self._retarget_highlight()
            event.accept()
            return
        event.ignore()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.cancel_drag()
            self.splitter().toggleRequested.emit()
            event.accept()
            return
        event.ignore()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self._dragging:
            self.cancel_drag()
            event.accept()
        elif event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.cancel_drag()
            self.splitter().toggleRequested.emit()
            event.accept()
        elif event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.cancel_drag()
            self.splitter().resizeStarted.emit()
            step = 32 if event.modifiers() & Qt.ShiftModifier else 16
            direction = -1 if event.key() == Qt.Key_Left else 1
            self.splitter().resizeDragged.emit(self.splitter().sizes()[0] + step * direction)
            self.splitter().resizeFinished.emit()
            event.accept()
        else:
            super().keyPressEvent(event)

    def enterEvent(self, event):
        self._inside = True
        self._retarget_highlight()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._inside = False
        self._retarget_highlight()
        super().leaveEvent(event)

    def focusInEvent(self, event):
        self._retarget_highlight()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._retarget_highlight()
        super().focusOutEvent(event)

    def paintEvent(self, event):
        state = theme()
        colors = state.colors
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        active = max(self._hover, 1.0 if self._dragging else 0.0)
        snap = self.splitter()._snap_preview
        center = QPointF(self.width() / 2, min(96., self.height() / 2))
        length = 38 + 30 * active + (12 if snap else 0)
        width = 2 + 1.5 * active
        rect = QRectF(center.x() - width / 2, center.y() - length / 2, width, length)
        if state.intensity > 0 and active:
            glow = QRadialGradient(center, 12 + 4 * active)
            glow.setColorAt(0, _alpha(colors["accent"], 46 * active * state.intensity))
            glow.setColorAt(1, _alpha(colors["accent"], 0))
            painter.fillRect(self.rect(), glow)
        tint = colors["accent"] if snap else colors["ink"]
        fill = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        fill.setColorAt(0, _alpha(tint, 74 + 105 * active))
        fill.setColorAt(.45, _alpha(tint, 112 + 125 * active))
        fill.setColorAt(1, _alpha(tint, 60 + 95 * active))
        painter.setPen(Qt.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, width / 2, width / 2)
        if self.hasFocus() and self.window().testAttribute(Qt.WA_KeyboardFocusChange) and not self._dragging:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(_alpha(colors["ink"], 145), 1))
            painter.drawRoundedRect(rect.adjusted(-3, -5, 3, 5), 4, 4)


def _paint_symbol(painter, symbol, rect, color):
    """Draw original line icons on a shared 24-unit grid."""
    painter.save()
    painter.translate(rect.x(), rect.y())
    painter.scale(rect.width() / 24, rect.height() / 24)
    painter.setPen(QPen(color, 1.65, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.setBrush(Qt.NoBrush)
    if symbol == "chat":
        path = QPainterPath()
        path.moveTo(7, 4)
        path.lineTo(18, 4)
        path.quadTo(21, 4, 21, 7)
        path.lineTo(21, 14)
        path.quadTo(21, 17, 18, 17)
        path.lineTo(10, 17)
        path.lineTo(5, 21)
        path.lineTo(5, 17)
        path.quadTo(3, 17, 3, 14)
        path.lineTo(3, 8)
        path.quadTo(3, 4, 7, 4)
        painter.drawPath(path)
        _line(painter, 7, 9, 17, 9)
        _line(painter, 7, 12.5, 14, 12.5)
    elif symbol == "live":
        for x, half in ((3, 2), (7.5, 6), (12, 9), (16.5, 4.5), (21, 2)):
            _line(painter, x, 12 - half, x, 12 + half)
    elif symbol == "tools":
        path = QPainterPath()
        path.moveTo(14, 4)
        path.cubicTo(16, 2, 19, 3, 20, 4)
        path.lineTo(16, 7)
        path.lineTo(17, 10)
        path.lineTo(20, 11)
        path.lineTo(22, 8)
        path.cubicTo(23, 13, 19, 16, 15, 14)
        path.lineTo(8, 21)
        path.quadTo(6, 23, 4, 21)
        path.quadTo(2, 19, 4, 17)
        path.lineTo(11, 10)
        path.cubicTo(10, 8, 11, 5, 14, 4)
        painter.drawPath(path)
        painter.drawEllipse(QPointF(6, 19), .65, .65)
    elif symbol == "hardware":
        painter.drawRoundedRect(QRectF(5.5, 5.5, 13, 13), 2, 2)
        painter.drawRoundedRect(QRectF(9, 9, 6, 6), 1, 1)
        for offset in (8, 12, 16):
            _line(painter, offset, 2.5, offset, 5.5)
            _line(painter, offset, 18.5, offset, 21.5)
            _line(painter, 2.5, offset, 5.5, offset)
            _line(painter, 18.5, offset, 21.5, offset)
    elif symbol == "shield":
        path = QPainterPath(QPointF(12, 2.5))
        path.quadTo(8, 5.5, 4, 6)
        path.lineTo(4, 11)
        path.quadTo(4, 17.5, 12, 21.5)
        path.quadTo(20, 17.5, 20, 11)
        path.lineTo(20, 6)
        path.quadTo(16, 5.5, 12, 2.5)
        painter.drawPath(path)
        _polyline(painter, [(8.5, 11.5), (11, 14), (15.5, 9.5)])
    elif symbol == "insights":
        _line(painter, 4, 4, 4, 20)
        _line(painter, 4, 20, 21, 20)
        _line(painter, 8, 16, 8, 12)
        _line(painter, 13, 16, 13, 8)
        _line(painter, 18, 16, 18, 4)
    elif symbol == "tune":
        for y, x in ((6, 9), (12, 16), (18, 7)):
            _line(painter, 3, y, x - 3, y)
            _line(painter, x + 3, y, 21, y)
            painter.drawEllipse(QPointF(x, y), 2.4, 2.4)
    elif symbol == "experiments":
        _line(painter, 9, 3, 15, 3)
        path = QPainterPath()
        path.moveTo(10, 3)
        path.lineTo(10, 9)
        path.lineTo(4.5, 18)
        path.quadTo(3, 21, 6, 21)
        path.lineTo(18, 21)
        path.quadTo(21, 21, 19.5, 18)
        path.lineTo(14, 9)
        path.lineTo(14, 3)
        painter.drawPath(path)
        _line(painter, 7.5, 15, 16.5, 15)
        painter.drawEllipse(QPointF(10, 18), .6, .6)
        painter.drawEllipse(QPointF(14, 17), .6, .6)
    elif symbol == "workshop":
        for x, y in ((3, 3), (14, 3), (3, 14), (14, 14)):
            painter.drawRoundedRect(QRectF(x, y, 7, 7), 1.7, 1.7)
    elif symbol in ("collapse", "expand"):
        painter.drawRoundedRect(QRectF(3, 4, 18, 16), 2.5, 2.5)
        _line(painter, 9, 4, 9, 20)
        if symbol == "collapse":
            _polyline(painter, [(16.5, 8.5), (13, 12), (16.5, 15.5)])
        else:
            _polyline(painter, [(13, 8.5), (16.5, 12), (13, 15.5)])
    elif symbol == "sessions":
        painter.drawArc(QRectF(3.5, 3.5, 17, 17), 175 * 16, -310 * 16)
        _polyline(painter, [(2.5, 6), (3.5, 12), (8.5, 10)])
        _polyline(painter, [(12, 7), (12, 12), (15.5, 14)])
    elif symbol == "compose":
        path = QPainterPath(QPointF(12, 4.5))
        path.lineTo(6, 4.5)
        path.quadTo(3.5, 4.5, 3.5, 7)
        path.lineTo(3.5, 18)
        path.quadTo(3.5, 20.5, 6, 20.5)
        path.lineTo(17, 20.5)
        path.quadTo(19.5, 20.5, 19.5, 18)
        path.lineTo(19.5, 12)
        painter.drawPath(path)
        _polyline(painter, [(9, 15), (10, 11.5), (18.5, 3), (21, 5.5), (12.5, 14), (9, 15)])
    elif symbol == "settings":
        gear = QPainterPath()
        for tooth in range(8):
            for step, radius in ((-0.5, 7.8), (-.27, 8.05), (-.17, 10), (.17, 10), (.27, 8.05)):
                angle = (tooth + step) * math.pi / 4
                point = QPointF(12 + math.cos(angle) * radius, 12 + math.sin(angle) * radius)
                if gear.elementCount() == 0:
                    gear.moveTo(point)
                else:
                    gear.lineTo(point)
        gear.closeSubpath()
        painter.drawPath(gear)
        painter.drawEllipse(QPointF(12, 12), 3.4, 3.4)
    elif symbol == "trash":
        _line(painter, 4, 6.5, 20, 6.5)
        _polyline(painter, [(9, 6), (9.5, 3.5), (14.5, 3.5), (15, 6)])
        _polyline(painter, [(6, 7), (7, 20), (17, 20), (18, 7)])
        for x in (10, 14):
            _line(painter, x, 10, x, 16.5)
    elif symbol == "more":
        painter.setBrush(color)
        for x in (5, 12, 19):
            painter.drawEllipse(QPointF(x, 12), 1.25, 1.25)
    elif symbol == "search":
        painter.drawEllipse(QRectF(4, 3, 12, 12))
        _line(painter, 14, 14, 21, 21)
    elif symbol == "refresh":
        path = QPainterPath()
        path.moveTo(19, 8)
        path.cubicTo(16, 2, 7, 3, 4.5, 9)
        path.cubicTo(1.5, 17, 11, 23, 17.5, 18)
        path.quadTo(20, 16, 20, 13)
        painter.drawPath(path)
        _polyline(painter, [(19, 3), (19, 8), (14, 8)])
    else:
        painter.drawEllipse(QRectF(5, 5, 14, 14))
    painter.restore()


class SidebarNavigation(QObject):
    """Preview a workspace by dragging; invoke its existing button on release."""

    def __init__(self, frame, buttons):
        super().__init__(frame)
        self.frame = frame
        self.buttons = tuple(buttons)
        self._gesture = None
        self._candidate = None
        self._dragging = False
        self._settling = False
        self._committing = False
        self._pill = QRectF()
        self._settle_progress = 0.
        self._settle_from = QRectF()
        self._settle_to = QRectF()
        self._watched_window = None
        self._slide = QVariantAnimation(self)
        self._slide.setDuration(150)
        self._slide.setEasingCurve(QEasingCurve.OutCubic)
        self._slide.valueChanged.connect(self._settle_frame)
        self._slide.finished.connect(self._finish_settle)
        frame.installEventFilter(self)
        for button in self.buttons:
            button._navigation = self
            button.installEventFilter(self)
            button.toggled.connect(self._selection_changed)
            button._update_accessible_description()
        theme().changed.connect(self._theme_changed)
        self._watch_window()

    @property
    def active(self):
        return self._gesture is not None or self._settling

    def _rect(self, button):
        return QRectF(button.mapTo(self.frame, QPoint()), button.size()).adjusted(1.5, 1.5, -1.5, -1.5)

    def _selected(self):
        return next((button for button in self.buttons if button.isChecked()), None)

    def _hit(self, position):
        return next((button for button in self.buttons
                     if button.isEnabled() and button.isVisible()
                     and button.rect().contains(button.mapFromGlobal(position.toPoint()))), None)

    def _watch_window(self):
        window = self.frame.window()
        if window is not self._watched_window:
            if self._watched_window is not None:
                self._watched_window.removeEventFilter(self)
            self._watched_window = window
            window.installEventFilter(self)

    def _update(self):
        self.frame.update()
        for button in self.buttons:
            button.update()

    def _move_pill(self, value):
        self._pill = value
        self._update()

    def _settle_frame(self, value):
        self._settle_progress = float(value)
        start, end, progress = self._settle_from, self._settle_to, self._settle_progress
        self._move_pill(QRectF(start.x()+(end.x()-start.x())*progress,
                              start.y()+(end.y()-start.y())*progress,
                              start.width()+(end.width()-start.width())*progress,
                              start.height()+(end.height()-start.height())*progress))

    def _finish_settle(self):
        self._settling = False
        self._update()

    def _settle(self, animate):
        self._slide.stop()
        selected = self._selected()
        if selected is not None and animate and self.frame.isVisible() and theme().motion and theme().intensity > 0:
            self._settling = True
            self._settle_from = QRectF(self._pill)
            self._settle_to = self._rect(selected)
            self._settle_progress = 0.
            self._slide.setStartValue(0.)
            self._slide.setEndValue(1.)
            self._slide.start()
        else:
            self._finish_settle()

    def _end_gesture(self):
        if self._gesture is not None:
            source = self._gesture['source']
            source.setDown(False)
            source.setCursor(Qt.PointingHandCursor)
        self._gesture = None
        self._candidate = None
        self._dragging = False

    def cancel(self, animate=True):
        if self._gesture is not None:
            self._end_gesture()
            self._settle(animate)
        elif not animate:
            self._slide.stop()
            self._finish_settle()

    def _selection_changed(self, *_):
        if not self._committing:
            self.cancel(False)

    def _theme_changed(self):
        if not theme().motion or theme().intensity <= 0:
            self._slide.stop()
            self._finish_settle()
        self._update()

    def _press(self, button, event):
        interrupted = self._settling
        self.cancel(False)
        selected = self._selected()
        if not interrupted or self._pill.isEmpty():
            self._pill = self._rect(selected or button)
        origin = self._pill if button is selected else self._rect(button)
        self._gesture = {'source': button, 'press': QPointF(event.globalPosition()), 'origin': QRectF(origin)}
        self._candidate = button
        for item in self.buttons:
            item._clear_feedback()
        QToolTip.hideText()
        button.setFocus(Qt.MouseFocusReason)
        button.setDown(True)
        self._update()

    def _move(self, event):
        if not event.buttons() & Qt.LeftButton:
            self.cancel()
            return
        delta = event.globalPosition().y() - self._gesture['press'].y()
        if not self._dragging and abs(delta) < QApplication.startDragDistance():
            return
        self._dragging = True
        self._gesture['source'].setDown(False)
        self._gesture['source'].setCursor(Qt.ClosedHandCursor)
        self._candidate = self._hit(event.globalPosition())
        rects = sorted((self._rect(button) for button in self.buttons
                        if button.isEnabled() and button.isVisible()), key=lambda rect: rect.center().y())
        if rects:
            center = max(rects[0].center().y(), min(rects[-1].center().y(),
                         self._gesture['origin'].center().y()+delta))
            pill = rects[0] if center <= rects[0].center().y() else rects[-1]
            for top, bottom in zip(rects, rects[1:]):
                if top.center().y() <= center <= bottom.center().y():
                    fraction = (center-top.center().y()) / max(1., bottom.center().y()-top.center().y())
                    pill = QRectF(top.x()+(bottom.x()-top.x())*fraction,
                                  top.y()+(bottom.y()-top.y())*fraction,
                                  top.width()+(bottom.width()-top.width())*fraction,
                                  top.height()+(bottom.height()-top.height())*fraction)
                    break
            self._move_pill(pill)

    def _release(self, event):
        destination = self._hit(event.globalPosition())
        self._end_gesture()
        self._committing = True
        try:
            if destination is not None:
                destination.click()
        finally:
            self._committing = False
        self._settle(True)

    def eventFilter(self, watched, event):
        kind = event.type()
        if watched is self.frame and kind == QEvent.Show:
            self._watch_window()
        if watched is self._watched_window and kind in (QEvent.WindowDeactivate, QEvent.Hide, QEvent.Close):
            self.cancel(False)
        if watched is self.frame and kind in (QEvent.Resize, QEvent.Hide):
            self.cancel(False)
        if watched not in self.buttons:
            return False
        if kind in (QEvent.Hide, QEvent.Resize, QEvent.Move, QEvent.UngrabMouse):
            self.cancel(False)
        if kind == QEvent.EnabledChange and self._gesture is not None and watched is self._gesture['source'] and not watched.isEnabled():
            self.cancel(False)
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick) and event.button() == Qt.LeftButton and watched.isEnabled():
            self._press(watched, event)
            return True
        if self._gesture is not None and watched is self._gesture['source']:
            if kind == QEvent.MouseMove:
                self._move(event)
                return True
            if kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                self._release(event)
                return True
        if kind == QEvent.KeyPress and self._gesture is not None:
            self.cancel()
            if event.key() == Qt.Key_Escape:
                return True
        return False

    def paint(self, painter):
        if not self.active or self._pill.isEmpty():
            return
        state = theme()
        colors, strength = state.colors, state.intensity
        lift = 1.2*strength if self._dragging and state.motion else 0.
        rect = self._pill.adjusted(-lift, -lift, lift, lift)
        radius = 8+6*strength
        path = _rounded(rect, radius)
        painter.save()
        if self._settling:
            painter.setOpacity(1.-self._settle_progress)
        if strength <= 0:
            painter.fillPath(path, QColor(colors['selection']))
        else:
            body = QLinearGradient(rect.topLeft(), rect.bottomRight())
            if state.palette_name == 'pink-purple':
                body.setColorAt(0, _alpha(QColor(colors['glass_start']).lighter(140), 232))
                body.setColorAt(.48, _alpha(QColor(colors['glass_middle']).lighter(130), 235))
                body.setColorAt(1, _alpha(colors['glass_end'], 245))
            elif state.palette_name == 'red':
                body = _scarlet_selection(rect, colors, strength)
            else:
                body = selection_gradient(rect, colors, strength, lift)
            painter.fillPath(path, body)
        rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
        if state.palette_name == 'pink-purple' and strength > 0:
            rim.setColorAt(0, _alpha(colors['glass_rim'], 115 + 115*strength))
            rim.setColorAt(.5, _alpha(colors['glass_rim'], 35 + 70*strength))
            rim.setColorAt(1, _alpha(colors['glass_rim'], 85 + 95*strength))
        else:
            rim.setColorAt(0, _alpha(colors['tint'], 115))
            rim.setColorAt(.5, _alpha(colors['tint'], 35))
            rim.setColorAt(1, _alpha(colors['tint'], 85))
        painter.setPen(QPen(rim, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)
        painter.restore()


class SidebarGlassFrame(QFrame):
    """A translucent inset rail whose light follows DREN's existing theme clock."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.navigation = None
        theme().register(self, True)

    def set_navigation_buttons(self, buttons):
        """Limit workspace scrubbing to the explicitly registered actions."""
        if self.navigation is not None:
            raise RuntimeError('Sidebar navigation is already registered')
        self.navigation = SidebarNavigation(self, buttons)

    def paintEvent(self, event):
        state = theme()
        colors, strength = state.colors, state.intensity
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        radius = 10 + 14 * strength
        path = _rounded(rect, radius)
        if strength <= 0:
            painter.fillPath(path, QColor(colors["surface"]))
            painter.setPen(QPen(QColor(colors["line"]), 1))
            painter.drawPath(path)
            if self.navigation is not None:
                self.navigation.paint(painter)
            return
        painter.setClipPath(path)
        pink = state.palette_name == "pink-purple"
        red = state.palette_name == "red"
        body = QLinearGradient(rect.topLeft(), rect.bottomRight())
        if pink:
            body.setColorAt(0, _alpha(colors["glass_start"], 240 - 12 * strength))
            body.setColorAt(.44, _alpha(colors["glass_middle"], 242 - 16 * strength))
            body.setColorAt(1, _alpha(colors["glass_end"], 245 - 10 * strength))
        elif red:
            paint_red_underlay(self, painter, path)
            for stop, tone, translucency in ((0, "#d6253a", 55), (.46, "#ad1633", 72), (1, "#75132d", 80)):
                ink = _mix(colors["surface"], tone, strength)
                body.setColorAt(stop, _alpha(ink, 255 - translucency * strength))
        else:
            body.setColorAt(0, _alpha(colors["surface"], 235 - 56 * strength))
            body.setColorAt(.5, _alpha(colors["surface"], 239 - 47 * strength))
            body.setColorAt(1, _alpha(colors["base"], 242 - 30 * strength))
        painter.fillPath(path, body)
        drift = math.sin(state.phase * math.tau)
        light = QRadialGradient(QPointF(rect.width() * (.1 + .08 * drift),
                                       rect.height() * (.10 + .02 * drift)),
                                max(150., rect.width() * 2.1))
        light.setColorAt(0, _alpha(colors["accent"], 25 * strength))
        light.setColorAt(.55, _alpha(colors["secondary"], 18 * strength))
        light.setColorAt(1, _alpha(colors["secondary"], 0))
        painter.fillPath(path, light)
        shine = colors.get("shine", "#ffffff")
        sheen = QLinearGradient(rect.topLeft(), QPointF(rect.left(), rect.top() + 150))
        sheen.setColorAt(0, _alpha(shine, 28 * strength))
        sheen.setColorAt(.15, _alpha(shine, 6 * strength))
        sheen.setColorAt(1, _alpha(shine, 0))
        painter.fillPath(path, sheen)
        reflection = QLinearGradient(rect.width() * (-.8 + .08 * drift), 0,
                                     rect.width() * 1.35, rect.height() * .55)
        for stop, opacity in ((0, 0), (.38, 0), (.46, 7), (.49, 15), (.53, 2), (1, 0)):
            reflection.setColorAt(stop, _alpha(colors.get("shine", "#f6edff"), opacity * strength))
        painter.fillPath(path, reflection)
        painter.setClipping(False)
        painter.setBrush(Qt.NoBrush)
        rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
        if pink:
            rim.setColorAt(0, _alpha(colors["glass_rim"], 200 * strength))
            rim.setColorAt(.2, _alpha(colors["glass_rim"], 140 * strength))
            rim.setColorAt(.65, _alpha(colors["glass_rim"], 110 * strength))
            rim.setColorAt(1, _alpha(colors["glass_rim"], 165 * strength))
        elif red:
            rim.setColorAt(0, _alpha("#ffe2d2", 170 * strength))
            rim.setColorAt(.30, _alpha("#ffc5b0", 43 * strength))
            rim.setColorAt(.70, _alpha("#ff8b75", 36 * strength))
            rim.setColorAt(1, _alpha("#ffcfb5", 124 * strength))
        else:
            rim.setColorAt(0, _alpha(shine, 115 * strength))
            rim.setColorAt(.2, _alpha(colors["tint"], 48 * strength))
            rim.setColorAt(.65, _alpha(colors["secondary"], 48 * strength))
            rim.setColorAt(1, _alpha(shine, 83 * strength))
        painter.setPen(QPen(rim, 1))
        painter.drawPath(path)
        painter.setPen(QPen(_alpha(shine, 15 * strength), 1))
        painter.drawPath(_rounded(rect.adjusted(2, 2, -2, -2), max(0, radius - 2)))
        top = QLinearGradient(rect.topLeft(), rect.topRight())
        for stop, opacity in ((0, 0), (.25, 80), (.52, 125), (.8, 35), (1, 0)):
            top.setColorAt(stop, _alpha(shine, opacity * strength))
        painter.setPen(QPen(top, 1))
        _line(painter, radius, 2, max(radius, self.width() - radius), 2)
        if self.navigation is not None:
            self.navigation.paint(painter)


class SidebarButton(QPushButton):
    """A normal push button with a stable label and an icon-only compact view."""

    activity_changed = Signal()

    def __init__(self, text, symbol, parent=None):
        super().__init__(text, parent)
        self._symbol = symbol
        self._activity_state = 'idle'
        self._activity_progress = None
        self._activity_detail = ''
        self._compact = False
        self._reveal = 1.0
        self._fluid = False
        self._hover = 0.0
        self._inside = False
        self._disabled_under_pointer = False
        self._navigation = None
        self._watched_window = None
        self._highlight = QVariantAnimation(self)
        self._highlight.setDuration(130)
        self._highlight.setEasingCurve(QEasingCurve.OutCubic)
        self._highlight.valueChanged.connect(self._set_highlight)
        self._tooltip_timer = _SidebarTip(self)
        self.setObjectName("SidebarButton")
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self._apply_zoom()
        theme().zoom_changed.connect(self._apply_zoom)
        self.pressed.connect(self._hide_tooltip)
        self.set_compact(False)
        theme().register(self)
        theme().changed.connect(self._theme_changed)

    @property
    def compact(self):
        return self._compact

    def _apply_zoom(self):
        size = scaled_px(14, min(theme().zoom_percent, 120))
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0; "
                           f"min-width: 0; min-height: 0; font-size: {size}px; }}")

    def set_activity(self, state='idle', progress=None, detail=''):
        """Activity shares the theme clock; an idle badge does no background work."""
        changed = self._activity_state != state
        self._activity_state = state
        if changed:
            self.activity_changed.emit()
        self._activity_progress = None if progress is None else max(0., min(1., float(progress)))
        self._activity_detail = detail or {'busy': 'Working', 'complete': 'Complete',
                                         'error': 'Needs attention', 'paused': 'Paused'}.get(state, '')
        clock = theme()
        if state == 'busy' and progress is None:
            clock.animated.add(self)
        else:
            clock.animated.discard(self)
        clock.wake()
        self._update_accessible_description()
        self.update()

    def set_symbol(self, symbol):
        self._symbol = symbol
        self.update()

    def setToolTip(self, text):
        super().setToolTip(text)
        self._update_accessible_description()

    def _update_accessible_description(self):
        description = self.toolTip() + ('\n' + self._activity_detail if self._activity_detail else '')
        if self._navigation is not None:
            description += '\nClick, or hold and drag along the workspaces. Release to select. Escape cancels.'
        self.setAccessibleDescription(description)

    def _set_highlight(self, value):
        self._hover = float(value)
        self.update()

    def _retarget_highlight(self):
        self._highlight.stop()
        target = 1.0 if self._inside and self.isEnabled() and not self.isDown() else 0.0
        state = theme()
        if not state.motion or state.intensity <= 0 or not self.isVisible() or abs(target - self._hover) < .001:
            self._set_highlight(target)
            return
        self._highlight.setStartValue(self._hover)
        self._highlight.setEndValue(target)
        self._highlight.start()

    def _theme_changed(self):
        self._retarget_highlight()
        self.update()

    def _show_tooltip(self):
        # Enter and leave events may lag a moving window or clipped sidebar.
        if not self._tooltip_timer.keyboard and (
                not self.underMouse() or not self.rect().contains(self.mapFromGlobal(QCursor.pos()))):
            self._clear_feedback()
            return
        if self.isDown() or (self._navigation is not None and self._navigation.active):
            return
        title, help_text = self.text(), self.toolTip().strip()
        lines = [title]
        if help_text:
            if help_text == title or help_text.startswith((title + " (", title + "\n")):
                lines = [help_text]
            else:
                lines.append(help_text)
        if self._activity_detail:
            lines.append(self._activity_detail)
        text = "\n".join(lines).replace("<", "‹").replace(">", "›")
        QToolTip.showText(self.mapToGlobal(QPoint(self.width() + 8, self.height() // 2)),
                          text, self, self.rect(), 6000)

    def _hide_tooltip(self):
        self._tooltip_timer.cancel()

    def focusNextPrevChild(self, forward):
        # Qt treats exclusive buttons as one tab stop. Let keyboard users
        # read each visible workspace's help before choosing one with Space.
        if self._navigation is not None:
            buttons = self._navigation.buttons
            index = buttons.index(self)
            candidates = buttons[index + 1:] if forward else reversed(buttons[:index])
            for button in candidates:
                if button.isVisible() and button.isEnabled() and button.focusPolicy() != Qt.NoFocus:
                    button.setFocus(Qt.TabFocusReason if forward else Qt.BacktabFocusReason)
                    return True
        return super().focusNextPrevChild(forward)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason):
            self._tooltip_timer.schedule(keyboard=True)

    def focusOutEvent(self, event):
        if self._tooltip_timer.keyboard:
            self._hide_tooltip()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        self._hide_tooltip()
        super().keyPressEvent(event)

    def _clear_feedback(self):
        self._inside = False
        self._hide_tooltip()
        self._highlight.stop()
        self._set_highlight(0.0)

    def showEvent(self, event):
        window = self.window()
        if window is not self._watched_window:
            if self._watched_window is not None:
                self._watched_window.removeEventFilter(self)
            self._watched_window = window
            window.installEventFilter(self)
        super().showEvent(event)

    def hideEvent(self, event):
        self._clear_feedback()
        super().hideEvent(event)

    def resizeEvent(self, event):
        # A tooltip must not remain parked at a previous sidebar boundary.
        self._hide_tooltip()
        if self._inside and self.isVisible() and self.isEnabled():
            self._tooltip_timer.schedule()
        super().resizeEvent(event)

    def eventFilter(self, watched, event):
        if watched is self._watched_window and event.type() in (
                QEvent.WindowDeactivate, QEvent.Hide, QEvent.Close):
            self._clear_feedback()
        return super().eventFilter(watched, event)

    def event(self, event):
        if event.type() == QEvent.ToolTip:
            # Only the delayed tip should show. Native hover would replace
            # the action name and current activity with just the description.
            event.accept()
            return True
        return super().event(event)

    def changeEvent(self, event):
        if event.type() == QEvent.EnabledChange:
            # Qt may send a second Enter when a visible tip disappears.
            self._disabled_under_pointer = not self.isEnabled() and self.underMouse()
            if not self.isEnabled():
                self._clear_feedback()
        super().changeEvent(event)

    def mousePressEvent(self, event):
        self._hide_tooltip()
        super().mousePressEvent(event)
        self._retarget_highlight()

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self._retarget_highlight()

    def set_compact(self, compact):
        self._compact = bool(compact)
        self._reveal = 0.0 if self._compact else 1.0
        self._fluid = False
        if self._compact:
            self.setFixedSize(44, 44)
            self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        else:
            self.setMinimumWidth(0)
            self.setMaximumWidth(16777215)
            self.setFixedHeight(42)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.updateGeometry()
        self.update()

    def set_reveal(self, progress):
        """Reveal a caption as its owner grows, without moving the icon or row."""
        self._reveal = max(0.0, min(1.0, float(progress)))
        self._compact = self._reveal <= 0
        if not self._fluid:
            self._fluid = True
            self.setMinimumWidth(44)
            self.setMaximumWidth(16777215)
            self.setFixedHeight(44)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.updateGeometry()
        self.update()

    def sizeHint(self):
        if self._fluid:
            return QSize(44, 44)
        return QSize(44, 44) if self._compact else QSize(self.fontMetrics().horizontalAdvance(self.text()) + 56, 42)

    def minimumSizeHint(self):
        return QSize(44, 44) if self._compact else QSize(44, 42)

    def enterEvent(self, event):
        self._inside = self.isEnabled()
        self._retarget_highlight()
        # A fresh hover can explain why a workspace is unavailable without
        # giving a disabled button a hover highlight.
        if self.isEnabled() or (not self._disabled_under_pointer and self.toolTip() != self.text()):
            self._tooltip_timer.schedule()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._inside = False
        self._disabled_under_pointer = False
        self._hide_tooltip()
        self._retarget_highlight()
        super().leaveEvent(event)

    def _shine_color(self, colors):
        accent, surface, ink = (QColor(colors[key]) for key in ("accent", "surface", "ink"))
        if surface.lightnessF() > ink.lightnessF():
            # A pale hover glyph disappears against frosted white glass.
            return QColor(_mix(accent, ink, .32))
        # Similar surface/accent hues need a pale highlight to read as light,
        # rather than disappearing into the fill (notably the red palette).
        hue_gap = abs(accent.hsvHue() - surface.hsvHue())
        hue_gap = min(hue_gap, 360 - hue_gap) if surface.hsvHue() >= 0 else 180
        amount = .78 if hue_gap < 30 else .18
        result = QColor.fromRgbF(
            accent.redF() + (ink.redF() - accent.redF()) * amount,
            accent.greenF() + (ink.greenF() - accent.greenF()) * amount,
            accent.blueF() + (ink.blueF() - accent.blueF()) * amount,
        )
        if result.lightnessF() < .64:
            result = result.lighter(135)
        return result

    def paintEvent(self, event):
        state = theme()
        colors, strength = state.colors, state.intensity
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        preview = self._navigation is not None and self._navigation.active
        settling = preview and self._navigation._settling
        checked, hovered, pressed = (self.isChecked() and (not preview or settling),
                                     self._hover > .001 and not preview, self.isDown() and not preview)
        active = self.isEnabled()
        if not active:
            painter.setOpacity(.42)
        radius = 8 + 6 * strength
        path = _rounded(rect, radius)
        pink = state.palette_name == "pink-purple" and strength > 0
        if pink and self._symbol != "trash":
            painter.save()
            if preview and not self._navigation._pill.isEmpty():
                # Preserve the resting capsules around the moving parent pill.
                # Its rim and drag lift extend beyond the selection's bounds.
                lift = 1.2 * strength if self._navigation._dragging and state.motion else 0.
                pill = self._navigation._pill.translated(QPointF(self.mapFrom(self._navigation.frame, QPoint())))
                cutout = _rounded(pill.adjusted(-lift - 1, -lift - 1, lift + 1, lift + 1), radius + 1)
                visible = QPainterPath()
                visible.addRect(QRectF(self.rect()))
                painter.setClipPath(visible.subtracted(cutout), Qt.IntersectClip)
            body = QLinearGradient(rect.topLeft(), rect.bottomRight())
            body.setColorAt(0, _alpha(colors["glass_start"], 170 + 28 * strength))
            body.setColorAt(.48, _alpha(colors["glass_middle"], 185 + 27 * strength))
            body.setColorAt(1, _alpha(colors["glass_end"], 230 + 16 * strength))
            painter.fillPath(path, body)
            sheen = QLinearGradient(rect.topLeft(), QPointF(rect.left(), rect.top() + rect.height() * .7))
            sheen.setColorAt(0, _alpha(colors["glass_rim"], 32 * strength))
            sheen.setColorAt(.3, _alpha(colors["glass_rim"], 7 * strength))
            sheen.setColorAt(1, _alpha(colors["glass_rim"], 0))
            painter.fillPath(path, sheen)
            rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
            rim.setColorAt(0, _alpha(colors["glass_rim"], 130 * strength))
            rim.setColorAt(.5, _alpha(colors["glass_rim"], 52 * strength))
            rim.setColorAt(1, _alpha(colors["glass_rim"], 96 * strength))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(rim, 1))
            painter.drawPath(path)
            painter.restore()
        if checked or hovered or pressed:
            painter.save()
            if checked and settling:
                painter.setOpacity(painter.opacity()*self._navigation._settle_progress)
            if not checked and not pressed:
                painter.setOpacity(painter.opacity() * self._hover)
            if strength <= 0:
                painter.fillPath(path, QColor(colors["selection"] if checked else colors["raised"]))
            else:
                body = QLinearGradient(rect.topLeft(), rect.bottomRight())
                if pink and checked:
                    body.setColorAt(0, _alpha(QColor(colors["glass_start"]).lighter(140), 232))
                    body.setColorAt(.48, _alpha(QColor(colors["glass_middle"]).lighter(130), 235))
                    body.setColorAt(1, _alpha(colors["glass_end"], 245))
                elif state.palette_name == "red" and checked:
                    body = _scarlet_selection(rect, colors, strength)
                elif checked:
                    body = selection_gradient(rect, colors, strength)
                else:
                    tint = colors["tint"] if "shine" in colors else "#ffffff"
                    body.setColorAt(0, _alpha(tint, 17 * strength))
                    body.setColorAt(.48, _alpha(tint, 8 * strength))
                    body.setColorAt(1, _alpha(colors["base"], 22))
                painter.fillPath(path, body)
                shine = colors.get("shine", "#ffffff")
                sheen = QLinearGradient(rect.topLeft(), QPointF(0, rect.top() + rect.height() * .65))
                sheen.setColorAt(0, _alpha(shine, (30 if checked else 18) * strength))
                sheen.setColorAt(.45, _alpha(shine, 5 * strength))
                sheen.setColorAt(1, _alpha(shine, 0))
                painter.fillPath(path, sheen)
            border = colors["tint"] if checked else colors["ink"]
            rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
            if pink:
                rim.setColorAt(0, _alpha(colors["glass_rim"], (115 + 115 * strength) if checked else 105 * strength))
                rim.setColorAt(.5, _alpha(colors["glass_rim"], (35 + 70 * strength) if checked else 38 * strength))
                rim.setColorAt(1, _alpha(colors["glass_rim"], (85 + 95 * strength) if checked else 85 * strength))
            else:
                rim.setColorAt(0, _alpha(border, 88 if checked else 28))
                rim.setColorAt(.5, _alpha(border, 23 if checked else 10))
                rim.setColorAt(1, _alpha(border, 60 if checked else 18))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(rim, 1))
            painter.drawPath(path)
            if checked:
                painter.setPen(Qt.NoPen)
                painter.setBrush(_alpha(colors["accent"], 190))
                painter.drawRoundedRect(QRectF(2.7, self.height() / 2 - 5, 2, 10), 1, 1)
            painter.restore()
        if pressed:
            painter.fillPath(path, _alpha("#000000", 30))
        if self.hasFocus() and self.window().testAttribute(Qt.WA_KeyboardFocusChange) and active and not preview:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(_alpha(colors["ink"], 195), 1.5))
            painter.drawPath(path)
        highlighted = checked or hovered or (preview and (self._navigation._candidate is self
                                                          or self._navigation._settling and self.isChecked()))
        ink = QColor(colors["ink"] if highlighted else colors["muted"])
        symbol_rect = QRectF((self.width() - 22) / 2 if self._compact and not self._fluid else 12,
                            (self.height() - 22) / 2, 22, 22)
        if pressed:
            symbol_rect.translate(0, .8)
        shine = self._hover if active else 0.0
        if shine:
            color = self._shine_color(colors)
            if strength > 0:
                halo = QRadialGradient(symbol_rect.center(), 20)
                halo.setColorAt(0, _alpha(color, 52 * shine * strength))
                halo.setColorAt(.45, _alpha(color, 28 * shine * strength))
                halo.setColorAt(1, _alpha(color, 0))
                painter.save()
                painter.setClipPath(path)
                painter.fillRect(symbol_rect.adjusted(-10, -10, 10, 10), halo)
                painter.restore()
                _paint_symbol(painter, self._symbol, symbol_rect.adjusted(-.5, -.5, .5, .5),
                              _alpha(color, 60 * shine * strength))
            ink = QColor.fromRgbF(ink.redF() + (color.redF() - ink.redF()) * shine,
                                 ink.greenF() + (color.greenF() - ink.greenF()) * shine,
                                 ink.blueF() + (color.blueF() - ink.blueF()) * shine)
        _paint_symbol(painter, self._symbol, symbol_rect, ink)
        if self._activity_state != 'idle':
            badge = QRectF(symbol_rect.right()-4, symbol_rect.top()-3, 9, 9)
            painter.setPen(QPen(QColor(colors['surface']), 2))
            painter.setBrush(QColor(colors['surface']))
            painter.drawEllipse(badge.adjusted(-1, -1, 1, 1))
            error = '#b82844' if state.palette_name == 'frost' else '#ff775b'
            tint = colors['accent'] if self._activity_state != 'error' else error
            painter.setPen(QPen(QColor(tint), 1.8, Qt.SolidLine, Qt.RoundCap))
            painter.setBrush(Qt.NoBrush)
            if self._activity_state == 'busy':
                start = -90 if self._activity_progress is not None else -90 + state.phase * 360
                span = max(10, 360*self._activity_progress) if self._activity_progress is not None else 245
                painter.drawArc(badge, round(-start*16), round(-span*16))
            elif self._activity_state == 'complete':
                _polyline(painter, [(badge.left()+1, badge.center().y()), (badge.left()+3.5, badge.bottom()-1), (badge.right(), badge.top()+1)])
            elif self._activity_state == 'paused':
                _line(painter, badge.left()+2, badge.top()+1, badge.left()+2, badge.bottom()-1)
                _line(painter, badge.right()-2, badge.top()+1, badge.right()-2, badge.bottom()-1)
            else:
                painter.setBrush(QColor(tint))
                painter.drawEllipse(badge.adjusted(1, 1, -1, -1))
        if not self._compact:
            painter.save()
            painter.setOpacity(painter.opacity() * self._reveal)
            painter.setPen(ink)
            font = self.font()
            font.setWeight(QFont.DemiBold if checked else QFont.Medium)
            painter.setFont(font)
            text_rect = QRectF(44, 0, max(0, self.width() - 55), self.height())
            painter.setClipRect(text_rect)
            # Clip a fixed caption; changing ellipsis during resizing makes
            # the label appear to rewrite itself despite a stable icon.
            caption_rect = QRectF(44, 0, max(text_rect.width(), painter.fontMetrics().horizontalAdvance(self.text()) + 1), self.height())
            painter.drawText(caption_rect, Qt.AlignVCenter | Qt.AlignLeft | Qt.TextSingleLine, self.text())
            painter.restore()
