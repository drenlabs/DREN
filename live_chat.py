# SPDX-License-Identifier: GPL-3.0-only
"""Chat controls for a desktop session using the current Chat model."""
from pathlib import Path

from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRectF, QSignalBlocker, QSize, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from access_confirm import _PermissionSwitch
from glass_theme import _mix, _rgba, theme
from live_assist import _STOP_COMMANDS
import live_desktop
from live_glass import ChatModelLabel, live_action_fill, paint_live_sheet
from window_input import WindowInput
from motion_widgets import GlassTabBar
from popup_widgets import GlassMenu
from swarm_chat_widgets import SwarmIconButton


def _stop_command(text):
    command = text.strip().casefold().rstrip(" .!?")
    return command if command in _STOP_COMMANDS else ""


class LiveButton(QToolButton):
    def __init__(self):
        super().__init__()
        self.setFixedSize(36, 36)
        self.setIcon(QIcon(str(Path(__file__).resolve().parent / "assets/logo.png")))
        self.setIconSize(QSize(26, 26))
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("DREN Live")
        self.setCheckable(True)
        self.setAutoRaise(True)
        theme().changed.connect(self._theme_changed)
        self._theme_changed()
        self.set_active(False)

    def _theme_changed(self):
        c = theme().colors
        rim = c.get("glass_rim", c["tint"])
        self.setStyleSheet(f"""
            QToolButton {{ border: 1px solid transparent; border-radius: 15px; padding: 0; background: transparent; }}
            QToolButton:hover, QToolButton:checked {{ background: {_rgba(rim, 37)}; border-color: {rim}; }}
            QToolButton:focus {{ border-color: {c["ink"]}; }}
        """)

    def set_active(self, active):
        self.active = active
        start = ("Get view-only guidance with DREN Live (/live)" if live_desktop.mac_guide() else
                 "Control your computer with DREN Live (/live)")
        self.setToolTip("Manage or stop DREN Live" if active else start)
        self.setAccessibleDescription(self.toolTip())
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.active:
            with QPainter(self) as painter:
                painter.setRenderHint(QPainter.Antialiasing)
                painter.setPen(QPen(QColor(theme().colors["field"]), 1.5))
                painter.setBrush(QColor(theme().colors["accent"]))
                painter.drawEllipse(QPointF(29, 27), 4.5, 4.5)


def _sheet_style(c):
    rim = c.get("glass_rim", c["tint"])
    return f"""
QLabel {{ background: transparent; color: {c["ink"]}; border: none; padding: 0; }}
QLabel#LiveChatTitle {{ font-size: 19px; font-weight: 650; }}
QLabel#LiveChatState {{ font-size: 13px; color: {c["muted"]}; }}
QLineEdit {{ padding: 6px 10px; color: {c["ink"]}; placeholder-text-color: {c["muted"]};
    background: {_rgba(c["field"], 150)}; border: 1px solid {_rgba(rim, 95)}; border-radius: 13px;
    selection-background-color: {c["selection"]}; selection-color: {c["ink"]}; }}
QLineEdit:focus {{ border-color: {rim}; }}
QPushButton, QToolButton {{ padding: 4px 14px; color: {c["ink"]}; background: {_rgba(rim, 23)};
    border: 1px solid {_rgba(rim, 77)}; border-radius: 15px; }}
QToolButton {{ border-radius: 14px; padding: 0; }}
QPushButton:hover, QToolButton:hover, QPushButton:focus, QToolButton:focus {{
    background: {_rgba(rim, 52)}; border-color: {rim}; }}
QPushButton#LiveChatAction {{ border-radius: 13px; padding: 0 14px; color: {c["field"]}; font-weight: 650; background: {live_action_fill()}; }}
QPushButton#LiveChatAction:hover {{ background: {c["ink"]}; }}
QPushButton#LiveChatAction:focus {{ border: 2px solid {c["ink"]}; }}
QPushButton#LiveChatAction:disabled {{ color: {c["muted"]}; background: {_rgba(c["field"], 90)}; }}
"""


class LiveChatSheet(QWidget):
    """An anchored child surface, including on Wayland where top-level positioning is limited."""
    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self._input_watch = WindowInput(self)
        self.anchor = page.live_button
        self.anchor.clicked.connect(self.toggle)
        self.setObjectName("LiveChat")
        self.setAccessibleName("DREN Live controls")
        self.guide_only = live_desktop.mac_guide()
        self._session = ("", self.guide_only, not self.guide_only)
        self._binding = None
        self._ready = False
        self._closed_draft = False
        self._status = ""
        self.active = False
        self._backdrop = QPixmap()
        self._opacity = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._opacity)
        self._opacity.setEnabled(False)
        self._reveal = QVariantAnimation(self)
        self._reveal.setDuration(175)
        self._reveal.setEasingCurve(QEasingCurve.OutCubic)
        self._reveal.setStartValue(0.)
        self._reveal.setEndValue(1.)
        self._reveal.valueChanged.connect(self._advance)
        self._reveal.finished.connect(self._settle)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(17, 11, 17, 16)
        layout.setSpacing(10)
        head = QHBoxLayout()
        title = QLabel("DREN Live")
        title.setObjectName("LiveChatTitle")
        head.addWidget(title, 1)
        self.microphone = _PermissionSwitch("Microphone", not self.guide_only)
        self.microphone.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.microphone.setToolTip("Listen for spoken instructions while Live is active")
        self.microphone.clicked.connect(self._mic_changed)
        head.addWidget(self.microphone)
        close = SwarmIconButton("remove", "Close Live controls")
        close.clicked.connect(self.hide)
        head.addWidget(close)
        layout.addLayout(head)

        settings = QHBoxLayout()
        settings.setSpacing(8)
        self.model_label = ChatModelLabel()
        settings.addWidget(self.model_label, 1)
        self.operation = GlassTabBar()
        self.operation.setAccessibleName("Computer access")
        self.operation.addTab("Control")
        self.operation.addTab("Guide")
        self.operation.setUsesScrollButtons(False)
        self.operation.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        settings.addWidget(self.operation)
        if self.guide_only:
            self.operation.setCurrentIndex(1)
            self.operation.hide()
            # On macOS the mic must be enabled explicitly from the floating panel.
            self.microphone.hide()
            self.anchor.set_active(False)
        layout.addLayout(settings)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)

        entry = QHBoxLayout()
        self.command = QLineEdit()
        self.command.setAccessibleName("Guide question" if self.guide_only else "Computer command")
        self.command.setFixedHeight(38)
        self.command.setClearButtonEnabled(True)
        self.command.returnPressed.connect(self.submit)
        entry.addWidget(self.command, 1)
        self.suggestions = QToolButton()
        self.suggestions.setFixedSize(40, 38)
        self.suggestions.setText("⌄")
        self.suggestions.setAccessibleName("Choose a Guide question" if self.guide_only else "Choose a computer command")
        self.suggestions.setToolTip(self.suggestions.accessibleName())
        self.suggestions.setCursor(Qt.PointingHandCursor)
        self.suggestions.setStyleSheet("QToolButton { font-size: 20px; } QToolButton::menu-indicator { image: none; }")
        self.suggestions.setPopupMode(QToolButton.InstantPopup)
        self.menu = GlassMenu(self.suggestions, anchored=True)
        self.menu.aboutToShow.connect(self._commands)
        self.suggestions.setMenu(self.menu)
        entry.addWidget(self.suggestions)
        layout.addLayout(entry)

        actions = QHBoxLayout()
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setObjectName("LiveChatState")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        actions.addWidget(self.status, 1)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self._stop)
        self.action = QPushButton()
        self.action.setObjectName("LiveChatAction")
        self.action.clicked.connect(self.submit)
        for button in (self.stop, self.action):
            button.setFixedHeight(36)
            button.setCursor(Qt.PointingHandCursor)
            actions.addWidget(button)
        layout.addLayout(actions)
        self.operation.currentChanged.connect(self._refresh)
        self.command.textChanged.connect(self._refresh)
        self._palette_name = None
        theme().changed.connect(self._theme_changed)
        self._theme_changed()
        self._refresh()
        self.hide()

    def _theme_changed(self):
        state = theme()
        c = state.colors
        if self._palette_name != state.palette_name:
            # A sampled blur belongs to the palette it was captured in.
            self._backdrop = QPixmap()
            self._palette_name = state.palette_name
        self.setStyleSheet(_sheet_style(c))
        self.microphone.label_ink = c["ink"]
        self.microphone.track = (_mix(c["field"], c["ink"], .23), _mix(c["field"], c["ink"], .12),
                                 c["secondary"], _mix(c["secondary"], c["raised"], .47))
        self.update()

    def _commands(self):
        self.menu.clear()
        commands = (("Describe this screen", "Where is the search field?", "Where is Save?",
                     "Circle Save", "Point to Settings", "Clear annotations") if self.guide
                    else ("Open my browser", "Open files", "Open Calculator", "Scroll down", "Scroll up", "Press Tab",
                          "Circle Save", "Click it", "Clear annotations"))
        for command in commands:
            self.menu.addAction(command, lambda checked=False, text=command: self._suggest(text))

    def _suggest(self, text):
        self.command.setText(text)
        self.command.setFocus()

    @property
    def guide(self):
        return self.operation.currentIndex() == 1

    def values(self):
        return self._session[0], self.guide, self.microphone.isChecked()

    def set_state(self, selected, active, guide, microphone, status, *, ready=True, binding=None, title=None):
        if self.guide_only:
            guide, microphone = True, bool(active and microphone)
        key = binding if binding is not None else selected
        rebound = self._binding is not None and key != self._binding
        if rebound:
            # Drafts and pending access edits belong to the previous account.
            self.command.clear()
            self._closed_draft = False
        self._binding = key
        self._ready = bool(selected and ready)
        mode = self.guide
        draft = self._closed_draft or (self.isVisible() and bool(self.command.text().strip()))
        editing = not rebound and self.isVisible() and active == self.active
        keep_mode = (draft and mode) or (editing and mode != self._session[1])
        self._session = (selected or "", bool(guide), bool(microphone))
        self.model_label.set_model(title or selected)
        with QSignalBlocker(self.operation):
            self.operation.setCurrentIndex(int(mode if keep_mode else guide))
        if active or (not editing and not draft):
            self.microphone.setChecked(bool(microphone))
        self.active = bool(active)
        self._status = status or ""
        self.anchor.set_active(self.active)
        self._refresh()

    def _mic_changed(self, checked):
        if self.active:
            self.page.live_start_requested.emit(*self._session[:2], checked, "")

    def _refresh(self):
        if self.guide_only:
            self.notice.setText("Guide explains your shared screen. Desktop control is unavailable on macOS.")
        else:
            self.notice.setText("The model can explain your screen and point out controls." if self.guide else
                                "The model can click, type and open apps automatically.")
        self.command.setPlaceholderText("Ask about your screen" if self.guide else "Give a computer command")
        command = self.command.text().strip()
        cancel_start = not self.active and bool(_stop_command(command))
        changed = self.values()[:2] != self._session[:2]
        self.stop.setVisible(self.active)
        self.action.setVisible(not self.active or bool(command) or changed)
        if cancel_start:
            self.action.setText("Cancel")
        elif self.active:
            self.action.setText("Send" if command else "Apply")
        else:
            self.action.setText("Start and send" if command else "Start Live")
        self.action.setEnabled(self._ready or cancel_start)
        status = self._status
        if not self._ready and status:
            self.notice.setText(status)
            status = ""
        self.status.setToolTip(status)
        self.status.setText(self.status.fontMetrics().elidedText(status, Qt.ElideRight, self.status.width()))

    def _stop(self):
        self.hide()
        self.page.live_stop_requested.emit()

    def from_chat(self, command):
        stop = _stop_command(command)
        if stop and (not self.active or stop in {"stop", "stop sharing", "end live"}):
            self._stop()
        elif self.active and command:
            self.page.live_start_requested.emit(*self._session, command)
        else:
            self.present(command)

    def submit(self):
        text = self.command.text().strip()
        if not self.action.isEnabled() or (not text and self.action.isHidden()):
            return
        stop = _stop_command(text)
        self.command.clear()
        if stop and (not self.active or stop in {"stop sharing", "end live"}):
            self._stop()
            return
        # A task interruption must not apply pending changes to desktop access.
        settings = self._session if stop else self.values()
        self.hide()
        self.page.live_start_requested.emit(*settings, text)

    def toggle(self):
        if self.isVisible():
            self.hide()
        else:
            self.present()

    def present(self, command=""):
        self.page.live_setup_requested.emit()
        # Setup can rebind to a new Chat model and clear the previous draft.
        # Only the command just typed in Chat belongs to the new selection.
        if command:
            self.command.setText(command)
        self._closed_draft = False
        self.anchor.setChecked(True)
        self.microphone.ensurePolished()
        self._size_microphone()
        self.setFixedWidth(min(445, self.page.width() - 20))
        self.adjustSize()
        self.layout().activate()
        self._refresh()
        anchor = self.anchor.mapTo(self.page, QPoint())
        x = max(8, min(anchor.x() + self.anchor.width() - self.width(), self.page.width() - self.width() - 8))
        top = self.page.composer_group.mapTo(self.page, QPoint()).y()
        self._target = QPoint(x, max(6, top - self.height() - 6))
        self.move(self._target)
        if not self.isVisible() and self.geometry().bottom() < top:
            # Only sample the Chat region behind this surface for the blur.
            # If a small window would include the draft, use the gradient alone.
            self._backdrop = self.page.grab(self.geometry()).scaled(
                max(4, self.width() // 18), max(4, self.height() // 18), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self.show()
        self.raise_()
        self.command.setFocus(Qt.OtherFocusReason)
        self._refresh()
        self._input_watch.start(self.page, self.page.prompt.viewport(), self.anchor, self.microphone, self.command)
        if theme().motion and theme().intensity:
            self._opacity.setEnabled(True)
            self._reveal.start()

    def _size_microphone(self):
        self.microphone.setFixedWidth(self.microphone.fontMetrics().horizontalAdvance(self.microphone.text()) + 71)

    def _advance(self, progress):
        self.move(self._target + QPoint(0, round((1-progress)*9)))
        self._opacity.setOpacity(.12 + .88*progress)

    def _settle(self):
        self._opacity.setEnabled(False)
        self.move(self._target)

    def hideEvent(self, event):
        self._closed_draft = bool(self.command.text().strip())
        self.anchor.setChecked(False)
        self._reveal.stop()
        self._opacity.setEnabled(False)
        self._backdrop = QPixmap()
        self._input_watch.stop()
        super().hideEvent(event)

    def eventFilter(self, watched, event):
        kind = event.type()
        # The inherited font can be applied after the first layout pass.
        if kind == QEvent.FontChange and watched is self.microphone:
            self._size_microphone()
        # Reapplying a palette can resize the button while the composer stays put.
        if (kind == QEvent.Hide and watched in (self.page, self.anchor)) or (
                kind == QEvent.Resize and watched is self.page):
            self.hide()
        elif kind == QEvent.KeyPress and event.key() == Qt.Key_Escape and not QApplication.activePopupWidget():
            self.hide()
            self.anchor.setFocus()
            # The desktop session owns Escape as its emergency stop.
            return not self.active
        elif kind == QEvent.MouseButtonPress and not QApplication.activePopupWidget():
            at = event.globalPosition().toPoint()
            if not any(w.rect().contains(w.mapFromGlobal(at)) for w in (self.anchor, self)):
                self.hide()
        return super().eventFilter(watched, event)

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            paint_live_sheet(painter, rect, 23, self._backdrop)
