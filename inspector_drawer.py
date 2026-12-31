# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Resizable inspection drawer with a persistent, keyboard-accessible edge."""
from PySide6.QtCore import QObject, QEasingCurve, QEvent, QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QApplication, QSizePolicy, QWidget

from glass_theme import theme
from sidebar_widgets import SidebarSplitter, SidebarResizeHandle


class InspectorHandle(SidebarResizeHandle):
    def __init__(self, orientation, splitter):
        super().__init__(orientation, splitter)
        self.setAccessibleName("Resize inspection drawer")
        self.setToolTip("Pull left past the stop to expand. Drag right to close.")
        self.setAccessibleDescription("Arrow keys resize. Home expands. Space toggles. Escape cancels a drag.")

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._dragging:
            # Fast releases may arrive before the last move event.
            delta = event.globalPosition().x() - self._start_position
            self.splitter().resizeDragged.emit(round(self._start_width + delta))
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Home:
            self.cancel_drag()
            self.splitter().expandRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.splitter()._sidebar_collapsed:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor(theme().colors['ink']), 1.5))
            x, y = self.width() / 2, min(96., self.height()/2)
            painter.drawLine(round(x+2), round(y-4), round(x-2), round(y))
            painter.drawLine(round(x-2), round(y), round(x+2), round(y+4))


class InspectorSplitter(SidebarSplitter):
    expandRequested = Signal()

    def createHandle(self):
        return InspectorHandle(self.orientation(), self)

    def set_collapsed(self, collapsed):
        self._sidebar_collapsed = bool(collapsed)
        for index in range(1, self.count()):
            self.handle(index).update()


class _Viewport(QWidget):
    def __init__(self):
        super().__init__()
        self.content = None
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)

    def resizeEvent(self, event):
        if self.content is not None:
            self.content.setGeometry(0, 0, max(320, self.width()), self.height())
        super().resizeEvent(event)


class InspectorDrawer(QObject):
    def __init__(self, page, splitter, conversation, inspection, button):
        super().__init__(page)
        self.page, self.splitter = page, splitter
        self.conversation, self.inspection, self.button = conversation, inspection, button
        self.viewport = _Viewport()
        splitter.replaceWidget(1, self.viewport)
        inspection.setParent(self.viewport)
        self.viewport.content = inspection
        splitter.setCollapsible(1, True)
        self.preferred_width = 360
        owner = page.window()
        if getattr(owner, 'persist', False):
            try:
                self.preferred_width = max(320, min(720, int(owner.settings.value('chat/inspector_width', 360))))
            except (TypeError, ValueError, OverflowError):
                pass
        self._visible = None
        self._compact = None
        self.expanded = False
        self._expand_pending = False
        self._drag = None
        self._moved = False
        self._candidate = 360
        self.motion = QVariantAnimation(self)
        self.motion.setDuration(180)
        self.motion.setEasingCurve(QEasingCurve.OutCubic)
        self.motion.valueChanged.connect(self._apply)
        self.motion.finished.connect(self._settled)
        splitter.resizeStarted.connect(self.begin_drag)
        splitter.resizeDragged.connect(self.drag_left_width)
        splitter.resizeFinished.connect(self.end_drag)
        splitter.resizeCancelled.connect(self.cancel_drag)
        splitter.expandRequested.connect(lambda: page.set_inspector_expanded(True))
        splitter.toggleRequested.connect(lambda: page.set_inspector_visible(not bool(self._visible)))
        theme().changed.connect(self._appearance_changed)
        page.installEventFilter(self)

    def _available(self):
        return max(0, self.splitter.width() - self.splitter.handleWidth())

    def can_split(self):
        # Keep enough space for the model, access mode and response controls.
        return self.page.width() >= 500 + self.splitter.handleWidth() + 320

    def _limit(self):
        return max(320, min(720, self._available()-500))

    def _width(self):
        sizes = self.splitter.sizes()
        return sizes[1] if len(sizes)>1 else 0

    def _apply(self, width):
        width = max(0, min(self._limit(), round(float(width))))
        self.inspection.setVisible(width > 0)
        self.splitter.setSizes([max(1, self._available()-width), width])
        self.inspection.setGeometry(0, 0, max(320, self.viewport.width()), self.viewport.height())

    def _settled(self):
        if not self._visible and not self._compact:
            self.inspection.hide()

    @property
    def covers_chat(self):
        return bool(self._visible and self._compact)

    def update_layout(self):
        compact = not self.can_split() or self.expanded
        visible = not compact if self.page._inspector_preference is None else self.page._inspector_preference
        changed = self._visible is not None and (visible != self._visible or compact != self._compact)
        same_mode = compact == self._compact
        self.motion.stop()
        self._visible, self._compact = visible, compact
        self.page._compact_inspector = compact
        focused = QApplication.focusWidget()
        self.button.blockSignals(True)
        self.button.setChecked(visible)
        self.button.setVisible(not self.covers_chat)
        self.button.setText('Inspect')
        self.button.setAccessibleName('Toggle inspection drawer')
        self.button.blockSignals(False)
        if not visible and focused and self.inspection.isAncestorOf(focused):
            self.button.setFocus(Qt.OtherFocusReason)
        self.conversation.setVisible(not self.covers_chat)
        self.page.sync_chat_bubble()
        if self.covers_chat and focused and (self.conversation.isAncestorOf(focused) or focused is self.button):
            self.page.chat_bubble.setFocus(Qt.OtherFocusReason)
        if compact:
            self.viewport.setVisible(visible)
            self.inspection.setVisible(visible)
            if visible:
                self.splitter.setSizes([0, max(320, self.splitter.width())])
                self.inspection.setGeometry(self.viewport.rect())
            return
        self.viewport.show()  # Its divider remains reachable even at zero width.
        self.splitter.set_collapsed(not visible)
        target = min(self.preferred_width, self._limit()) if visible else 0
        if changed and same_mode and self.page.isVisible() and theme().motion and theme().intensity > 0:
            self.motion.setStartValue(self._width())
            self.motion.setEndValue(target)
            self.motion.start()
        else:
            self._apply(target)

    def begin_drag(self):
        self.motion.stop()
        self._drag = (self._width(), self.page._inspector_preference, self.preferred_width)
        self._candidate = self._width()
        self._moved = False
        self._expand_pending = False

    def drag_left_width(self, left):
        if self._drag is None or self._compact:
            return
        requested = self._available() - left
        limit = self._limit()
        self._candidate = max(0, min(limit, requested))
        self._moved = self._moved or abs(requested - self._drag[0]) > 2
        # Require a deliberate pull beyond the readable split. Back off to cancel.
        self._expand_pending = requested - limit >= (40 if self._expand_pending else 76)
        self.splitter.set_snap_preview(self._expand_pending or self._candidate < 160)
        self._apply(self._candidate)

    def end_drag(self):
        if self._drag is None:
            return
        original = self._drag
        self._drag = None
        self.splitter.set_snap_preview(False)
        if self._expand_pending:
            self._expand_pending = False
            self.page.set_inspector_expanded(True)
            return
        if not self._moved:
            self.update_layout()
            return
        opened = self._candidate >= (200 if original[0] == 0 else 140)
        if opened:
            self.preferred_width = max(320, self._candidate)
            owner = self.page.window()
            if getattr(owner, 'persist', False):
                owner.settings.setValue('chat/inspector_width', self.preferred_width)
        start = self._width()
        self.page.set_inspector_visible(opened)
        # Settle even when the semantic open state did not change.
        if theme().motion and theme().intensity > 0 and self.page.isVisible():
            self.motion.stop()
            self._apply(start)
            self.motion.setStartValue(start)
            self.motion.setEndValue(min(self.preferred_width, self._limit()) if opened else 0)
            self.motion.start()

    def cancel_drag(self):
        if self._drag is None:
            return
        width, preference, self.preferred_width = self._drag
        self._drag = None
        self._expand_pending = False
        self.splitter.set_snap_preview(False)
        self.page._inspector_preference = preference
        self.update_layout()
        self.motion.stop()
        if not self._compact:
            self._apply(min(self.preferred_width, self._limit()) if self._visible else 0)

    def _appearance_changed(self):
        if not theme().motion or theme().intensity <= 0:
            self.update_layout()

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Hide, QEvent.Close):
            self.motion.stop()
            self.cancel_drag()
        return super().eventFilter(watched, event)
