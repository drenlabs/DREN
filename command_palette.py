# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""A searchable native action sheet; commands retain the app's own guards."""
from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout

from popup_widgets import GlassDialog
from glass_theme import _rgba, theme


class CommandPalette(GlassDialog):
    def __init__(self, owner):
        super().__init__(owner, Qt.Popup | Qt.FramelessWindowHint)
        self.setObjectName('CommandPalette')
        self.setAccessibleName('Search DREN commands')
        self.commands = []
        self.previous_focus = None
        self._invoking = False
        self._focus_generation = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(10)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Search actions and models')
        self.search.setAccessibleName('Search actions and models')
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumHeight(42)
        layout.addWidget(self.search)
        self.results = QListWidget()
        self.results.setAccessibleName('Matching commands')
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout.addWidget(self.results, 1)
        self.hint = QLabel('↑ ↓ Navigate    ↵ Open    Esc Dismiss')
        self.hint.setObjectName('SmallMuted')
        layout.addWidget(self.hint)
        self.search.textChanged.connect(self.filter_commands)
        self.search.installEventFilter(self)
        self.results.installEventFilter(self)
        self.results.itemClicked.connect(self.activate_item)
        theme().changed.connect(self._appearance)
        self._appearance()

    def _appearance(self):
        c = theme().colors
        self.setStyleSheet(f'''QListWidget {{ background:transparent; border:none; }}
        QListWidget::item {{ padding:8px 12px; border-radius:9px; }}
        QListWidget::item:selected {{ background:{_rgba(c.get('glass_rim', c['tint']), 50)}; color:{c['ink']}; }}''')

    def open_commands(self, commands):
        self.commands = list(commands)
        self._focus_generation += 1
        focused = QApplication.focusWidget()
        if focused is not None and focused is not self and not self.isAncestorOf(focused):
            self.previous_focus = focused
        self.search.clear()
        self.filter_commands()
        owner = self.parentWidget()
        bounds = owner.screen().availableGeometry()
        self.resize(min(580, max(320, owner.width()-64)), min(470, max(280, bounds.height()-80)))
        point = owner.mapToGlobal(QPoint((owner.width()-self.width())//2, 76))
        point.setX(max(bounds.left()+8, min(point.x(), bounds.right()-self.width()-8)))
        point.setY(max(bounds.top()+8, min(point.y(), bounds.bottom()-self.height()-8)))
        self.move(point)
        self.show()
        self.raise_()
        self.search.setFocus(Qt.ShortcutFocusReason)

    def filter_commands(self, *_):
        tokens = self.search.text().casefold().split()
        self.results.clear()
        for command in self.commands:
            terms = ' '.join(str(command.get(key, '')) for key in ('title', 'detail', 'keywords')).casefold()
            if not all(token in terms for token in tokens):
                continue
            detail = command.get('detail', '') if command.get('enabled', True) else command.get('reason', 'Unavailable now')
            item = QListWidgetItem(command['title'] + ('\n' + detail if detail else ''))
            item.setData(Qt.UserRole, command)
            item.setToolTip(detail)
            item.setSizeHint(QSize(0, 57 if detail else 42))
            if not command.get('enabled', True):
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
            self.results.addItem(item)
        for index in range(self.results.count()):
            if self.results.item(index).flags() & Qt.ItemIsEnabled:
                self.results.setCurrentRow(index)
                break
        self.hint.setText('↑ ↓ Navigate    ↵ Open    Esc Dismiss' if self.results.count() else 'No matching actions or models')

    def activate_current(self):
        self.activate_item(self.results.currentItem())

    def activate_item(self, item):
        if item is None or not item.flags() & Qt.ItemIsEnabled:
            return
        command = item.data(Qt.UserRole)
        self._invoking = True
        self.hide()
        try:
            command['callback']()
        finally:
            self._invoking = False

    def eventFilter(self, watched, event):
        if event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.activate_current()
                return True
            if event.key() == Qt.Key_Escape or (event.key() == Qt.Key_K and event.modifiers() & Qt.ControlModifier):
                self.hide()
                return True
            if watched is self.search and event.key() in (Qt.Key_Up, Qt.Key_Down):
                direction = 1 if event.key() == Qt.Key_Down else -1
                index = self.results.currentRow() + direction
                while 0 <= index < self.results.count():
                    if self.results.item(index).flags() & Qt.ItemIsEnabled:
                        self.results.setCurrentRow(index)
                        break
                    index += direction
                return True
        return super().eventFilter(watched, event)

    def hideEvent(self, event):
        super().hideEvent(event)
        self._focus_generation += 1
        generation = self._focus_generation
        invoking = self._invoking
        def restore_focus():
            try:
                if (not invoking and generation == self._focus_generation and not self.isVisible()
                        and self.previous_focus is not None and self.previous_focus.isVisible() and self.previous_focus.isEnabled()):
                    self.previous_focus.setFocus(Qt.OtherFocusReason)
            except RuntimeError:
                pass
        restore_focus()
        QTimer.singleShot(0, self, restore_focus)

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.WindowActivate and not self.isVisible() and hasattr(self, '_focus_generation'):
            # A queued popup activation can arrive after a rapid Escape/Ctrl+K.
            # Return focus only if this closed popup still owns it, never over
            # a newer popup, command dialog or an external application.
            generation = self._focus_generation
            def release_stale_activation():
                if (self.isVisible() or generation != self._focus_generation or self._invoking
                        or QApplication.activeWindow() is not self):
                    return
                owner = self.parentWidget()
                owner.activateWindow()
                if self.previous_focus is not None:
                    try:
                        if self.previous_focus.isVisible() and self.previous_focus.isEnabled():
                            self.previous_focus.setFocus(Qt.OtherFocusReason)
                    except RuntimeError:
                        pass
            QTimer.singleShot(0, self, release_stale_activation)
        return result
