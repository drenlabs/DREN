# SPDX-License-Identifier: GPL-3.0-only
"""A floating assistant bound to Chat's selected model. Screen control is a separate, revocable portal session."""
from collections import deque
from pathlib import Path
from time import monotonic

from PySide6.QtCore import (
    QEasingCurve, QEvent, QPoint, QPointF, QProcess, QRectF, QSignalBlocker, QSize, Qt, QTimer, QUrl,
    QVariantAnimation, Signal,
)
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QRegion
from PySide6.QtWidgets import (
    QApplication, QDialog, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
    QVBoxLayout, QWidget,
)

from backend import OllamaClient
from chat_controls import chat_model_title
from glass_theme import _rgba, theme
from live_assist import (
    _STOP_COMMANDS, _STOP_TASK,
    action_label, action_schema, command_text, live_messages, needs_review, parse_action, same_target, wants_guidance,
)
from live_desktop import DesktopSurface, application_for, has_app_search, mentioned_applications, search_application
from live_chat_model import LiveChatModel, chat_route
from live_glass import Capsule, ChatModelLabel, LiveCaption, LivePrompt, VoiceButton, live_action_fill, moving, paint_live_sheet
from live_overlay import DesktopOverlay
from live_labels import LabelLocator
from live_voice import VoiceInput
from local_assist_model import VerifiedLocalModel, _direct, transport_endpoint
from popup_widgets import GlassChoiceBox, GlassDialog
from window_input import WindowInput


_DISMISS_QUESTION = {"never mind", "nevermind", "no, never mind", "no never mind", "cancel that"}


def _panel_style(c):
    rim = c.get("glass_rim", c["tint"])
    return f"""
QLabel {{ color: {c["ink"]}; background: transparent; padding: 0; border: none; }}
QLabel#LiveNote {{ font-size: 15px; font-weight: 500; }}
QLabel#LiveHeard {{ font-size: 15px; color: {c["muted"]}; }}
QLineEdit#LivePrompt {{ background: transparent; border: none; padding: 0; color: {c["ink"]};
    selection-background-color: {c["selection"]}; selection-color: {c["ink"]};
    placeholder-text-color: {c["muted"]}; font-size: 16px; font-weight: 550; }}
QLineEdit#LivePreferences {{ color: {c["ink"]}; background: {_rgba(c["field"], 150)};
    border: 1px solid {_rgba(rim, 88)}; border-radius: 13px; padding: 5px 10px;
    placeholder-text-color: {c["muted"]}; selection-background-color: {c["selection"]}; }}
QPushButton {{ color: {c["ink"]}; background: {_rgba(rim, 20)}; border-radius: 15px;
    padding: 0; border: 1px solid transparent; }}
QPushButton:hover, QPushButton:focus {{ background: {_rgba(rim, 48)}; border-color: {rim}; }}
QPushButton:checked {{ background: {c["selection"]}; border-color: {rim}; }}
QPushButton#LiveMic, QPushButton#LiveSettings, QPushButton#LiveDismiss, QPushButton#LiveEnd {{
    background: transparent; border: 1px solid transparent; border-radius: 15px; }}
QPushButton#LiveMic:hover, QPushButton#LiveSettings:hover, QPushButton#LiveDismiss:hover, QPushButton#LiveEnd:hover,
QPushButton#LiveMic:focus, QPushButton#LiveSettings:focus, QPushButton#LiveDismiss:focus {{
    background: {_rgba(rim, 65)}; border-color: {_rgba(rim, 100)}; }}
QPushButton#LiveMic:checked {{ background: transparent; }}
QPushButton#LiveSettings:checked {{ background: {_rgba(c["secondary"], 65)}; }}
QPushButton#LiveSend, QPushButton#LiveApply {{
    background: {live_action_fill()}; color: {c["field"]}; font-weight: 650; }}
QPushButton#LiveApply, QPushButton#LiveStop {{
    min-height: 30px; max-height: 30px; border-radius: 14px; padding: 0 13px; }}
QPushButton#LiveSend:hover, QPushButton#LiveApply:hover {{ background: {c["ink"]}; }}
QPushButton#LiveStop {{ color: {c["ink"]}; background: {c["selection"]}; border: 1px solid {rim}; }}
QPushButton#LiveStop:hover {{ background: {c["raised"]}; }}
"""


def _icon(glyph):
    if glyph == "live":
        return QIcon(str(Path(__file__).resolve().parent / "assets" / "logo.png"))
    image = QPixmap(48, 48)
    image.fill(Qt.transparent)
    with QPainter(image) as p:
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(2, 2)
        p.setPen(QPen(QColor(theme().colors["field" if glyph == "send" else "ink"]), 2,
                      Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if glyph == "send":
            p.drawLine(12, 5, 12, 19)
            p.drawLine(5, 12, 12, 5)
            p.drawLine(12, 5, 19, 12)
        elif glyph in ("microphone", "muted", "waiting"):
            p.drawRoundedRect(QRectF(9, 2, 6, 13), 3, 3)
            p.drawArc(QRectF(5, 6, 14, 13), 180 * 16, 180 * 16)
            p.drawLine(12, 19, 12, 22)
            if glyph == "muted":
                p.setPen(QPen(QColor(theme().colors["tint"]), 2.6, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(3, 3, 21, 21)
            elif glyph == "waiting":
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#ffbd5b"))
                p.drawEllipse(QPointF(19, 5), 3.4, 3.4)
        elif glyph == "close":
            p.drawLine(6, 6, 18, 18)
            p.drawLine(18, 6, 6, 18)
        elif glyph == "stop":
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme().colors["ink"]))
            p.drawEllipse(QRectF(0, 0, 24, 24))
            p.setBrush(QColor(theme().colors["field"]))
            p.drawRoundedRect(QRectF(7, 7, 10, 10), 2, 2)
    image.setDevicePixelRatio(2)
    return QIcon(image)


def _button(glyph, name, callback):
    button = VoiceButton() if glyph == "microphone" else QPushButton()
    button.setFixedSize(32, 32)
    button.setIcon(_icon(glyph))
    button.setIconSize(QSize(20, 20))
    button.setToolTip(name)
    button.setAccessibleName(name)
    button.setCursor(Qt.PointingHandCursor)
    button.setAutoDefault(False)
    button.clicked.connect(callback)
    return button


class _LiveChoice(GlassChoiceBox):
    def _theme_changed(self):
        super()._theme_changed()
        self.setStyleSheet(self.styleSheet() + """
            QComboBox#GlassChoice { padding: 6px 3px 6px 10px; font-size: 13px; }
        """)


class LivePanel(GlassDialog):
    state_changed = Signal()

    def __init__(self, owner=None, *, endpoint="", preferred_model=""):
        # Keep the computer-control surface visible when the workbench minimizes.
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.owner = owner
        self._input_watch = WindowInput(self)
        self.setWindowTitle("DREN Live")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setStyleSheet(_panel_style(theme().colors))
        self.maximum = min(568, max(350, (owner or self).screen().availableGeometry().width() - 24))
        self.compact = min(self.maximum, 320)
        self._positioner = None
        self._morph = QVariantAnimation(self)
        self._morph.setDuration(245)
        self._morph.setEasingCurve(QEasingCurve.OutCubic)
        self._morph.valueChanged.connect(self._size_frame)
        self._morph.finished.connect(self._settled)
        self._destination_size = QSize()
        self._expanded = False
        self._dragging = False
        self._hover_open = False
        self._dock = "center"
        self._settings = owner.settings if owner and owner.persist else None
        if self._settings:
            self._dock = self._settings.value("live/anchor", "center")
        self.hover_timer = QTimer(self, singleShot=True, interval=240)
        self.hover_timer.timeout.connect(self._show_entry)
        self.fold_timer = QTimer(self, singleShot=True, interval=500)
        self.fold_timer.timeout.connect(self._hide_entry)
        self.fade_note = QTimer(self, singleShot=True)
        self.fade_note.timeout.connect(self._clear_note)
        self._drag = None
        self._escape = 0
        self._closed = False
        self._session = False
        self._folded = False
        self._transcribing = False
        self._discard_speech = False
        self.waiting_for = ""
        self._launch_background = QImage()
        self._desktop_reply = ""
        self._search_app = ""
        self._search_point = None
        self._search_count = 0
        self._search_timer = QTimer(self, singleShot=True)
        self._search_timer.timeout.connect(self._read_search)
        self._standalone_name = preferred_model if owner is None else ""
        self._pending_start = self._share_request = None
        self._consent = self._waiting_launcher = False
        self._launch_timeout = QTimer(self, singleShot=True, interval=15000)
        self._launch_timeout.timeout.connect(self._wait_for_chat)
        self.binding = self.vision = None
        self.backend = self.model_name = self.blocked = ""
        self._mic_error = ""
        self._session_steps = 0
        self.auto_step = QTimer(self, singleShot=True, interval=350)
        self.auto_step.timeout.connect(self._auto_approve)
        self._named_apps = ()
        self._launch_only = False
        self._launch_armed = False
        self._sharing = False
        self.frame = QImage()
        self._last_frame_at = 0.
        self.observed = QImage()
        self.instruction = ""
        self.previous = deque(maxlen=6)
        self._clarifications = []
        self.proposal = None
        self.application = None
        self.next_step = QTimer(self, singleShot=True)
        self.next_step.timeout.connect(self._observe_next)
        self._typing = None
        self._key_timer = QTimer(self, singleShot=True, interval=25)
        self._key_timer.timeout.connect(self._type_next)
        self.countdown = QTimer(self, interval=1000)
        self.countdown.timeout.connect(self._countdown)
        self.model = self._ollama = VerifiedLocalModel(self)
        self._chat_model = LiveChatModel(owner.chat_page, self) if owner else None
        self.model_delay = QTimer(self, singleShot=True, interval=6000)
        self.model_delay.timeout.connect(self._model_wait)
        for model in (self._ollama, self._chat_model):
            if model is not None:
                model.busy_changed.connect(self._model_busy)
                model.completed.connect(self._response)
                model.failed.connect(self._error)
                model.unavailable.connect(self._model_unavailable)
        self.locator = LabelLocator(self)
        self.locator.found.connect(self._located)
        self.app_finder = LabelLocator(self)
        self.app_finder.found.connect(self._app_found)
        self.reader = LabelLocator(self)
        self.reader.found.connect(self._screen_text)
        self._lookup = None
        self._read_pending = False
        self._awaiting_catalog = False
        self._tool_failures = 0
        self._verifying = False
        self._input_frame_key = None
        self._performed = []
        self._before_labels = None
        self.overlay = DesktopOverlay(self)
        self._marked = False
        self.uncover = QTimer(self, singleShot=True, interval=90)
        self.uncover.timeout.connect(self._after_uncover)
        self._continuation = None
        self.desktop = DesktopSurface(self)
        if self.desktop.guide_only:
            self.setAttribute(Qt.WA_MacAlwaysShowToolWindow)
        self.desktop.frame.connect(self._frame)
        self.desktop.failed.connect(self._desktop_error)
        self.desktop.closed.connect(self._desktop_closed)
        self.desktop.takeover.connect(self._takeover)
        self.voice = VoiceInput(self)
        self.voice.partial.connect(self._partial_voice)
        self.voice.final.connect(self._voice_instruction)
        self.voice.failed.connect(self._voice_error)
        self.voice.stopped.connect(self._muted)
        self.voice.status_changed.connect(self._voice_status)
        self.endpoint = owner.endpoint if owner else endpoint
        self.catalog = None
        self._listed = None
        self._checking = False
        self._layout()
        if owner:
            owner.chat_page.live_model_changed.connect(self.bind_chat_model)
        self.bind_chat_model()
        self.voice.level.connect(self._meter)
        theme().changed.connect(self._live_theme_changed)

    def _live_theme_changed(self):
        self.setStyleSheet(_panel_style(theme().colors))
        for button, glyph in ((self.mic, self._mic_icon), (self.send, "send"),
                              (self.dismiss, "close"), (self.end, "stop")):
            button.setIcon(_icon(glyph))
        self.update()

    def _set_mic_icon(self, name):
        self._mic_icon = name
        self.mic.setIcon(_icon(name))

    def _layout(self):
        self.bar = Capsule(self)
        compose = self.compose = QHBoxLayout(self.bar)
        compose.setSizeConstraint(QHBoxLayout.SetNoConstraint)
        compose.setContentsMargins(12, 6, 12, 6)
        compose.setSpacing(3)
        self.grip = _button("live", "Model and controls\nDrag to move", self._controls)
        self.grip.setIconSize(QSize(28, 28))
        self.grip.setObjectName("LiveSettings")
        self.grip.setCheckable(True)
        compose.addWidget(self.grip)
        self.prompt = LivePrompt()
        self.prompt.setAccessibleName("Live instruction")
        self.prompt.setPlaceholderText("Control computer")
        self.prompt.setFixedHeight(38)
        self.prompt.returnPressed.connect(self.submit)
        self.prompt.textEdited.connect(self._steer)
        self.prompt.textChanged.connect(self._compose)
        compose.addWidget(self.prompt, 1)
        self._mic_key = "⌘D" if self.desktop.guide_only else "Ctrl+D"
        self.mic = _button("microphone", f"Speak locally ({self._mic_key})", self._toggle_voice)
        self.mic.setObjectName("LiveMic")
        self.mic.setCheckable(True)
        self._set_mic_icon("muted")
        compose.addWidget(self.mic)
        self.send = _button("send", "Send instruction (Enter)", self.submit)
        self.send.setObjectName("LiveSend")
        self.send.hide()
        compose.addWidget(self.send)
        self.end = _button("stop", "End Live", self._stop_or_end)
        self.end.setObjectName("LiveEnd")
        self.end.hide()
        compose.addWidget(self.end)
        self.dismiss = _button("close", "Close DREN Live (Esc twice)", self.close)
        self.dismiss.setObjectName("LiveDismiss")
        self.dismiss.hide()
        compose.addWidget(self.dismiss)

        self.body = QWidget(self)
        self.body.setFixedWidth(self.maximum - 10)
        self.outer = QVBoxLayout(self.body)
        self.outer.setContentsMargins(15, 13, 15, 14)
        self.outer.setSpacing(10)
        self.controls = QWidget()
        self.control_fade = QGraphicsOpacityEffect(self.controls)
        self.controls.setGraphicsEffect(self.control_fade)
        preferences = QVBoxLayout(self.controls)
        preferences.setContentsMargins(0, 0, 0, 0)
        preferences.setSpacing(8)
        row = QHBoxLayout()
        preferences.addLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(7)
        self.model_label = ChatModelLabel()
        row.addWidget(self.model_label, 1)
        self.operation = _LiveChoice()
        self.operation.setAccessibleName("Live interaction")
        self.operation.addItem("Guide")
        if not self.desktop.guide_only:
            self.operation.addItem("Control")
            self.operation.setToolTip("Guide only points. Control clicks, types and opens apps during this session.")
            self.operation.setCurrentIndex(1)
        self.operation.setFixedWidth(110)
        self.operation.currentIndexChanged.connect(self._change_scope)
        row.addWidget(self.operation)
        self.speed = _LiveChoice()
        self.speed.setAccessibleName("Action speed")
        self.speed.setToolTip("Adjust how long you have to interrupt a click")
        self.speed.addItems(["Deliberate", "Balanced", "Fast"])
        self.speed.setCurrentText(self._settings.value("live/speed", "Balanced") if self._settings else "Balanced")
        self.speed.currentTextChanged.connect(lambda value: self._save("speed", value))
        self.speed.setFixedWidth(130)
        row.addWidget(self.speed)
        if self.desktop.guide_only:
            self.operation.hide()
            self.speed.hide()
            self.prompt.setPlaceholderText("Ask about screen")
            self.mic.setEnabled(False)
            self.mic.setToolTip("Share a display before enabling voice input")
        options = QHBoxLayout()
        preferences.addLayout(options)
        self.preferences = LivePrompt()
        self.preferences.setObjectName("LivePreferences")
        self.preferences.setPlaceholderText("Live instructions")
        self.preferences.setAccessibleName("Live custom instructions")
        if self._settings:
            self.preferences.setText(self._settings.value("live/instructions", ""))
        self.preferences.editingFinished.connect(lambda: self._save("instructions", self.preferences.text()))
        options.addWidget(self.preferences, 1)
        self.forget = QPushButton("Reset memory")
        self.forget.setAutoDefault(False)
        self.forget.setFixedSize(132, 32)
        self.forget.clicked.connect(self._forget)
        options.addWidget(self.forget)
        self.controls.hide()
        self.outer.addWidget(self.controls)
        # Scroll the content only. Approval, stop and device status must stay
        # reachable even with a preview and a long multiline response.
        self.details = QScrollArea()
        self.details.setFrameShape(QScrollArea.NoFrame)
        self.details.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.details.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.details.viewport().setAutoFillBackground(False)
        self.details.setAccessibleName("Live guidance")
        content = QWidget()
        self.detail_layout = QVBoxLayout(content)
        self.detail_layout.setContentsMargins(0, 0, 0, 0)
        self.detail_layout.setSpacing(10)
        self.details.setWidget(content)
        content.setAutoFillBackground(False)
        self.outer.addWidget(self.details)
        self.details.hide()
        self.heard = LiveCaption()
        self.heard.setObjectName("LiveHeard")
        self.heard.setWordWrap(True)
        self.heard.hide()
        self.detail_layout.addWidget(self.heard)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setAccessibleName("Selected display with the proposed target")
        self.preview.hide()
        self.detail_layout.addWidget(self.preview)
        self.note = LiveCaption()
        self.note.setObjectName("LiveNote")
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.note.hide()
        self.detail_layout.addWidget(self.note)
        self.foot = QWidget()
        foot = QHBoxLayout(self.foot)
        foot.setContentsMargins(0, 0, 0, 0)
        self.indicator = QLabel()
        self.indicator.hide()
        foot.addWidget(self.indicator)
        foot.addStretch()
        self.apply = QPushButton("Apply once")
        self.apply.setObjectName("LiveApply")
        self.apply.setAutoDefault(False)
        self.apply.setFixedHeight(32)
        self.apply.clicked.connect(self._approve)
        self.apply.hide()
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("LiveStop")
        self.stop_button.setToolTip("Stop this task and release the screen and microphone")
        self.stop_button.setAutoDefault(False)
        self.stop_button.setFixedHeight(32)
        self.stop_button.clicked.connect(self._stop_or_end)
        self.stop_button.hide()
        foot.addWidget(self.apply)
        foot.addWidget(self.stop_button)
        self.foot.hide()
        self.outer.addWidget(self.foot)
        self.body.hide()
        self._reflow()

    def _save(self, key, value):
        if self._settings:
            self._settings.setValue("live/" + key, value)

    def _meter(self, level):
        self.mic.meter(level)
        self.bar.level = level
        if self.bar.listening and moving():
            self.bar.update()

    def _forget(self):
        self._discard_utterance()
        self._cancel_step()
        self.previous.clear()
        self._status("Live history cleared.")

    def _discard_task(self):
        self._discard_utterance()
        # Dismissing a question must also retire its pending goal. Keep earlier
        # completed actions so an unrelated follow-up can still refer to them.
        while self.previous and ("question" in self.previous[-1] or "pending_review" in self.previous[-1]
                                 or "remaining" in self.previous[-1]
                                 or self.previous[-1].get("status") == "superseded"):
            self.previous.pop()
        self._cancel_step()
        self._status("")

    def _stop_or_end(self):
        if self.waiting_for or (self._session and self.watching and (self.instruction or self.proposal)):
            self._discard_task()
        else:
            self.close()

    def _takeover(self):
        if not self.instruction or not self.apply.isHidden() or self.countdown.isActive():
            return
        if self._typing is not None:
            self._error("Typing interrupted. Check the text before continuing.")
            return
        self.previous.append({"request": self.instruction, "status": "paused by user takeover"})
        self._cancel_step()
        self._status("Paused while you take over. Say “resume” to check the screen again.")

    def _show_entry(self):
        # Only expand over the logo. The lower row disappears when the
        # bar opens, so using it for hover would fold and unfold in a loop.
        if self.watching and not self._dragging and self._drag is None and self.grip.underMouse():
            self._hover_open = True
            self._reflow()

    def _hide_entry(self):
        if not self.underMouse() and not self.prompt.hasFocus() and not self.grip.isChecked() and not self.prompt.text():
            self._hover_open = False
            self._reflow()

    def _controls(self, expanded):
        self._hover_open = False
        self.hover_timer.stop()
        if self.watching and not self.waiting_for and not self.proposal and not self.prompt.text():
            self._folded = not expanded
        self.controls.setVisible(expanded)
        self.dismiss.setVisible(expanded or self.underMouse())
        if not expanded and not (self._sharing or self.instruction or self.mic.isChecked()):
            self._clear_note()
        self._reflow()
        if expanded:
            self._enable_typing()
            self.prompt.setFocus()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.fold_timer.stop()
        if self._folded:
            self.hover_timer.start()
        else:
            self.dismiss.show()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.hover_timer.stop()
        self.fold_timer.start()
        if not self.grip.isChecked():
            self.dismiss.hide()

    def _compose(self, text):
        if text:
            self._hover_open = True
        self.send.setVisible(bool(text.strip()))
        self._reflow()

    def _fit_details(self):
        shown = any(not w.isHidden() for w in (self.heard, self.preview, self.note))
        self.details.setVisible(shown)
        if not shown:
            return
        margins = self.outer.contentsMargins()
        width = self.body.width() - margins.left() - margins.right()
        free = self.screen().availableGeometry().height() - 64 - 32 - margins.top() - margins.bottom()
        for widget in (self.controls, self.foot):
            if not widget.isHidden():
                free -= widget.sizeHint().height() + self.outer.spacing()
        limit = min(360, max(40, free))
        self.detail_layout.invalidate()
        height = self.detail_layout.heightForWidth(width)
        if height > limit:
            width -= self.details.verticalScrollBar().sizeHint().width()
            height = self.detail_layout.heightForWidth(width)
        self.details.widget().setFixedSize(width, height)
        self.details.setFixedHeight(min(limit, height))

    def _reflow(self):
        folded = not self.waiting_for and self._folded and self.watching and not self._hover_open and not self.prompt.text()
        self.bar.folded = folded
        self.compose.setEnabled(not folded)
        speaking = (not self.waiting_for and self._transcribing and self.watching and not self.grip.isChecked()
                    and not self.prompt.text() and not self.proposal)
        entry = ((not self.waiting_for or self._desktop_reply) and self.watching and not self.grip.isChecked() and self.preview.isHidden()
                 and self.apply.isHidden() and not self.countdown.isActive()
                 and (not self.note.text() or self.instruction or self._folded or bool(self._desktop_reply)))
        busy = bool(self._session and self.watching and (self.instruction or self.proposal))
        stop_label = "Stop task and stay connected" if busy else "End Live"
        spoken = "Stop working" if busy else "Stop sharing"
        self.end.setToolTip(f'{stop_label} or say “{spoken}”' if self.bar.listening else stop_label)
        if self.waiting_for == "model":
            stop_label = "Dismiss question"
            self.end.setToolTip(stop_label)
        self.end.setAccessibleName(stop_label)
        self.stop_button.setText("Stop task" if busy else "End Live")
        self.stop_button.setToolTip(self.end.toolTip())
        if self.waiting_for:
            self.stop_button.setText("Cancel")
            self.stop_button.setToolTip("Dismiss this question and stay in Live")
        self.mic.setFixedSize(92 if folded else 32, 32)
        self.grip.setFixedSize(44 if folded else 32, 44 if folded else 32)
        self.grip.setIconSize(QSize(34, 34) if folded else QSize(28, 28))
        self.mic.setText(self._badge_text() if folded else "")
        self.mic.setIconSize(QSize(0,0) if folded else QSize(20,20))
        self.prompt.setVisible(not folded)
        self.end.setVisible(bool(folded or speaking or entry))
        self.send.setVisible(not folded and bool(self.prompt.text().strip()))
        self.dismiss.setVisible(not folded and (self.underMouse() or self.grip.isChecked()))
        self.grip.setToolTip("Open Live controls while watching" if folded else "Model and controls\nDrag to move")
        self._expanded = not (folded or speaking or entry) and any(not widget.isHidden() for widget in
                             (self.controls, self.heard, self.note, self.foot, self.preview))
        if self._expanded:
            width = self.maximum
            self.body.show()
            self._fit_details()
            self.outer.invalidate()
            self.outer.activate()
            height = max(self.outer.heightForWidth(self.body.width()), self.outer.minimumSize().height())
            self.body.setFixedHeight(height)
            total = 64 + height
        elif folded:
            width = 144
            total = 94
        else:
            width = min(self.maximum, max(self.compact, 180 + self.prompt.fontMetrics().horizontalAdvance(
                self.prompt.text() or self.prompt.placeholderText())))
            # A stationary Wayland pointer can retain the previous surface-local
            # coordinates when a centered layer shrinks. Keep the field in
            # place until the pointer leaves so a second click cannot hit Mic.
            if self._positioner and self.underMouse() and not self.watching:
                width = max(width, min(self.width(), self.maximum))
            total = 56
        target = QSize(width, total)
        self._arrange()
        if target == self._destination_size:
            return
        self._destination_size = target
        self._morph.stop()
        # A quick local answer may arrive before the first collapse frame.
        # In that case QVariantAnimation emits no size change. Lay the bar
        # out explicitly to avoid leaving the folded orb over the response.
        if self.isVisible() and moving() and not self._closed and self.size() != target:
            self._morph.setStartValue(self.size())
            self._morph.setEndValue(target)
            self._morph.start()
        else:
            self._size_frame(target)
            self._settled()

    def _badge_text(self):
        if self.proposal:
            return {"click":"Clicking", "scroll":"Scrolling", "type":"Typing"}.get(self.proposal["action"], "Working")
        if self.instruction:
            if self.model.busy and not self.model_delay.isActive():
                return "Waiting"
            return "Checking" if self._verifying else "Looking"
        if self._marked:
            return "Showing"
        if not self.mic.isChecked():
            return "Muted"
        return {"waiting": "No mic", "listening": "Listening"}.get(self.voice.status, "Connecting")

    def _arrange(self):
        if not self.bar.folded:
            self.compose.invalidate()
            self.compose.activate()
            return
        self.grip.move((self.width()-44)//2, 6)
        self.mic.move((self.width()-144)//2 + 9, 56)
        self.end.move((self.width()-144)//2 + 101, 56)

    def _size_frame(self, size):
        self.resize(size)
        self.bar.setGeometry(0, 0, size.width(), 94 if self.bar.folded else 56)
        self._arrange()
        self.body.move((size.width() - self.body.width()) // 2, 59)
        # Clip to the inside of the moving rim. Keep the native controls laid
        # out at their final width so text never wraps during the reveal.
        remaining = self.maximum - size.width()
        if size.height() < 84 or remaining >= 42:
            self.body.setMask(QRegion(-2, -2, 1, 1))
        elif size == self._destination_size:
            self.body.clearMask()
        else:
            self.body.setMask(QRegion(remaining // 2 + 11, 8, size.width() - 32, size.height() - 80))
        self.control_fade.setOpacity(max(0., min(1., 1. - remaining / 42., (size.height() - 84) / 34.)))
        if self.isVisible() and not self._dragging:
            self._place()
        self.update()

    def _place(self):
        bounds = self.screen().availableGeometry()
        left = {"left": bounds.left()+14, "right": bounds.right()-self.width()-13}.get(
            "left" if self._search_app else self._dock, bounds.center().x()-self.width()//2)
        self._move_to(QPoint(left, bounds.top()+16))

    def _move_to(self, pos):
        bounds = self.screen().availableGeometry()
        top = QPoint(max(bounds.left(), min(pos.x(), bounds.right() - self.width() + 1)),
                     max(bounds.top(), min(pos.y(), bounds.bottom() - self.height() + 1)))
        if self._positioner:
            self._positioner.move_to(top)
        else:
            self.move(top)

    def _settled(self):
        if not self._expanded:
            self.body.hide()
        elif self._launch_armed:
            self._point_to_launch()

    def paintEvent(self, event):
        if self.height() <= 70 or self.bar.folded or not self._expanded:
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            rect = QRectF(self.rect()).adjusted(5, 59, -5, -5)
            p.setOpacity(min(1., (rect.height() - 6) / 26.))
            paint_live_sheet(p, rect, 21)

    @property
    def watching(self):
        return self._sharing and not self.frame.isNull()

    @property
    def active(self):
        return self._session or self._sharing or self.mic.isChecked()

    def showEvent(self, event):
        # Wayland animates the capsule itself and rejects whole-window opacity.
        if QApplication.platformName().startswith("wayland"):
            QDialog.showEvent(self, event)
        else:
            super().showEvent(event)

    def _enable_typing(self):
        if self._positioner:
            self._positioner.shell.setProperty("keyboardInteractivity", 2)  # On demand
            # Layer-shell changes take effect on the next surface commit.
            # A second click on the same text field may not repaint it.
            self.update()

    def _passive(self):
        if self._positioner:
            # A delayed screen grant can resize the window long after it
            # opens. Keep keyboard focus in the target until a real click.
            self._positioner.shell.setProperty("keyboardInteractivity", 0)
            self.update()

    def open_panel(self, *, focus=True):
        if self.isVisible():
            if focus:
                self._enable_typing()
                self._folded = False
                self._reflow()
                self.raise_()
                self.activateWindow()
                self.prompt.setFocus()
            return
        screen = (self.owner or self).screen()
        if QApplication.platformName().startswith("wayland"):
            from live_position import attach_panel
            self._positioner = attach_panel(self, screen)
        if not focus:
            self._passive()
        self._place()
        self.show()
        if focus:
            self.raise_()
            self.activateWindow()
            self.prompt.setFocus()
        self._input_watch.start(self.grip, self.bar, self.prompt, self.preferences, self.operation, self.speed)
        if not self.catalog:
            self.probe_models()

    def _selection(self):
        """Read the accepted Chat route, never a highlighted sidebar row."""
        if self.owner is None:
            return (self._standalone_name, "ollama", self.endpoint, None, "")
        page = self.owner.chat_page
        tag = page.tag
        name, backend = tag.get("name", ""), tag.get("backend") or "ollama"
        identity = page.model_identity()
        if self.owner.live_only and not self.owner.isVisible():
            # At startup the local/API catalog may arrive before Ollama. An
            # interim first row must not get the saved model's display.
            resume = self.owner._restart
            saved = resume.start.get("model") if resume else ""
            preferred = self.owner.preferred_name
            if (saved and saved != identity) or (not saved and preferred and preferred != name):
                return ("", "pending", saved or preferred, None, "Waiting for the Chat model…")
        reason, extra = "", None
        if not name:
            reason = "Select a model in Chat to use Live."
        elif backend in ("local", "api"):
            try:
                extra = (chat_route(page), page._destination_epoch())
            except (ValueError, KeyError, OSError, TypeError, RuntimeError):
                reason = ("Select a saved checkpoint in Chat. Live cannot use unsaved weight edits."
                          if backend == "local" else "Reconnect this model in Chat to use Live.")
        elif (backend != "ollama" or not transport_endpoint(self.endpoint)
              or page.ollama_client.endpoint.rstrip("/") != self.endpoint.rstrip("/")
              or name.lower().endswith((":cloud", "-cloud"))
              or any(record.get("remote_host") or record.get("remote_model")
                     for record in (tag, page._model_details))):
            reason = "Live needs a local Ollama model or a supported Chat connection."
        return (name, backend, (identity, tag.get("digest")), extra, reason)

    @property
    def ready(self):
        return bool(self.model_name and not self.blocked and self.vision is not None)

    def bind_chat_model(self, *, refresh=False):
        if self._closed:
            return
        selection = self._selection()
        if self.binding == selection:
            if refresh and not self.active:
                self.probe_models()
            return
        old = self.binding
        # A new tag, credential or adapter is a new recipient, even when
        # the labels are identical. Never transfer a pending command.
        interrupted = self.active or self.instruction or self.waiting_for or self._pending_start
        launch = self._waiting_launcher
        if old is not None:
            self.stop()
            # A draft entered while the saved selection loads has no previous
            # recipient. Keep it visible for an explicit send after discovery.
            if not (launch and not old[0]):
                self.prompt.clear()
            if self.catalog:
                self.catalog.close()
                self.catalog.deleteLater()
                self.catalog = None
        self.binding = selection
        self.model_name, self.backend, _, _, self.blocked = selection
        title = chat_model_title(self.owner.chat_page.tag) if self.owner and self.model_name else self.model_name
        self.model_label.set_model(title)
        self.model = self._chat_model if self.backend in ("local", "api") else self._ollama
        self.vision = False if self.model is self._chat_model and not self.blocked else None
        self._listed = None
        self._checking = False
        if self.owner and self.backend == "ollama" and self.model_name and not self.blocked:
            self.probe_models()
        self._status(("Chat model changed. Start Live again." if interrupted else "")
                     if self.isVisible() else "")
        if launch and self.model_name and self.isVisible():
            self.start_session()

    def probe_models(self):
        # Verify just the selected tag. Another model finishing first is irrelevant.
        if self.backend != "ollama" or not self.model_name or self.binding[-1]:
            return
        address = transport_endpoint(self.endpoint)
        if address and not self.catalog:
            self.catalog = OllamaClient(address, self)
            _direct(self.catalog)
            self.catalog.finished.connect(self._catalog_result)
        if self.catalog and not self.catalog.pending:
            self._checking = True
            if self.vision is None:
                self.blocked = "Checking the Chat model…"
            self.catalog.request("tags", "/api/tags")

    def _wait_for_chat(self):
        if not self._closed and self._waiting_launcher:
            self._waiting_launcher = False
            self._status("The saved Chat model is unavailable. Select a model in Chat and restart Live.")

    def start_session(self, model="", guide=False, microphone=True, command=""):
        """The model argument checks the caller's selection. It cannot set it."""
        if self._closed:
            return
        changed = self.binding != self._selection()
        if changed:
            self.bind_chat_model()
        self.open_panel(focus=False)
        if changed or (model and model != self.model_name):
            self._error("Chat model changed. Start Live again.")
            return
        if self.desktop.guide_only:
            guide, microphone = True, self.mic.isChecked()
        if not self.active:
            with QSignalBlocker(self.operation):
                self.operation.setCurrentIndex(0 if guide else 1)
            self._hint()
        if not self.ready:
            if self.owner and self.owner.live_only and not self.model_name and not command:
                self._waiting_launcher = True
                self._launch_timeout.start()
            elif self._checking:
                self._pending_start = (self.model_name, guide, microphone, command)
            self._status(self.blocked or "Select a model in Chat to use Live.")
            return
        if self.active and guide != (self.operation.currentIndex() == 0):
            self.stop()
        if self.backend == "api" and not self._consent:
            self._request_sharing(guide, microphone, command)
            return
        self._session = True
        with QSignalBlocker(self.operation):
            self.operation.setCurrentIndex(0 if guide else 1)
        if microphone != self.mic.isChecked():
            self.mic.setChecked(microphone)
            self._toggle_voice(microphone)
        self._hint()
        if command.strip():
            self._submit(command.strip())
        elif not self._sharing:
            self._share()
        else:
            self._status(self.note.text())

    def _request_sharing(self, guide, microphone, command):
        self._cancel_step()
        profile = self.owner.chat_page.tag["api_profile"]
        target = QUrl(profile.get("base_url", "")).host() or profile["provider"]
        self._share_request = (self.model_name, guide, microphone, command)
        self.waiting_for = "share"
        self.apply.setText("Share & send" if command else "Share text")
        self.apply.show()
        self._folded = False
        mode = "Guide can point out controls." if guide else "Control can click, type and open apps."
        queued = ("Ready to send “" + self.fontMetrics().elidedText(command, Qt.ElideRight, 298) + "”\n"
                  if command else "")
        self._status(queued + f"Share text with {profile['model']} via {target} for this Live session? "
                     "This sends visible screen text, matching app names, instructions, speech transcripts "
                     f"and recent Live steps. Images and audio stay on this device. {mode}")

    def _share(self):
        if not self._current(self.endpoint, self.model_name):
            self._error(self.blocked or "Restart Live with the current Chat model.")
            return
        if self._sharing:
            self._status("Waiting for the selected display…")
            return
        self._sharing = True
        self._status("Choose what to share. Control can click and type until you stop."
                     if self.operation.currentIndex() else "Choose what to share for view-only guidance.")
        self.desktop.start(control=bool(self.operation.currentIndex()))

    def _catalog_result(self, key, payload, error):
        if (self._closed or self.backend != "ollama" or self.binding != self._selection()
                or (self.owner and self.owner.endpoint != self.endpoint)):
            return
        data = payload if not error and isinstance(payload, dict) else {}
        name = self.model_name
        if key == "tags":
            rows = data.get("models")
            matching = [row for row in rows if isinstance(row, dict) and row.get("name") == name] if isinstance(rows, list) else []
            digest = self.owner.chat_page.tag.get("digest") if self.owner else None
            if not matching or any(row.get("remote_host") or row.get("remote_model")
                                   or (digest and row.get("digest") != digest) for row in matching):
                self._model_unavailable(name)
                return
            self._listed = True
            self.catalog.request("show/" + name, "/api/show", {"model": name}, 12000)
        elif key == "show/" + name and self._listed is not False:
            caps = data.get("capabilities")
            if (not isinstance(caps, list) or "completion" not in caps or data.get("remote_host")
                    or data.get("remote_model") or name.casefold().endswith((":cloud", "-cloud"))):
                self._model_unavailable(name)
                return
            vision = "vision" in caps
            if self.vision is not None and self.vision != vision:
                self.stop()
                self._status("The Chat model changed. Reopen Live to reconnect.")
            self._checking = False
            self.vision = vision
            stale_status = self.blocked and self.note.text() == self.blocked
            self.blocked = ""
            if stale_status:
                self._status("")
            else:
                self.state_changed.emit()
            if self._pending_start:
                pending, self._pending_start = self._pending_start, None
                self.start_session(*pending)
            elif self._awaiting_catalog and self.instruction:
                self._awaiting_catalog = False
                self._begin()

    def _model_unavailable(self, name):
        if name != self.model_name:
            return
        self.stop()
        self._checking = self._listed = False
        self.vision = None
        self.blocked = ("The local Chat model is unavailable. Check the selection in Chat."
                        if self.backend == "ollama" else "Check the selected model in Chat and restart Live.")
        self._status(self.blocked)

    def _change_scope(self):
        active, microphone = self.active, self.mic.isChecked()
        name = self.model_name
        self.stop()
        self._hint()
        if active:
            self.start_session(name, not self.operation.currentIndex(), microphone)
        else:
            self._status("Control can click and type until you stop." if self.operation.currentIndex()
                         else "Guide uses view-only sharing.")

    def _clear_note(self):
        if not self.waiting_for and not self.instruction and not self.proposal and not self.grip.isChecked():
            if self.watching:
                self._folded = True
                self.preview.hide()
            self._status("")

    def _status(self, text):
        self.fade_note.stop()
        if self.desktop.guide_only:
            self.mic.setEnabled(self.watching)
        if text != self.note.text():
            self.details.verticalScrollBar().setValue(0)
        if self._desktop_reply and text != self._desktop_reply:
            self.overlay.clear()
            self._desktop_reply = ""
        self.note.setText(text)
        self.note.setVisible(bool(text) and not self._desktop_reply)
        devices = []
        if self._sharing:
            devices.append("Sharing screen" if not self.frame.isNull() else "Choosing screen")
        if self.mic.isChecked():
            devices.append({"waiting": "Waiting for mic", "listening": "Listening"}.get(
                self.voice.status, "Starting mic"))
        elif self._mic_error:
            devices.append("Mic unavailable")
        self.indicator.setText(", ".join(devices))
        self.indicator.setVisible(bool(devices))
        self.stop_button.setVisible(bool(self.waiting_for or self.instruction or self.active))
        self.foot.setVisible(bool(devices or self.waiting_for or self.instruction or self.proposal or self.active))
        self.bar.activity(self.voice.status == "listening", bool(self.instruction and not self.proposal),
                          self.watching)
        self._folded = bool(self.watching and not self._transcribing and not self.grip.isChecked() and not self.prompt.text()
                            and self.preview.isHidden() and self.apply.isHidden() and not self.countdown.isActive()
                            and (self.instruction or self._marked or self._desktop_reply or not text or text.startswith("Input sent.")))
        self.desktop.set_busy(bool(self.instruction and self.apply.isHidden() and not self.countdown.isActive()))
        self._reflow()
        self.state_changed.emit()
        if text and not self.waiting_for and not self.instruction and not self._closed and (not self._sharing or self.watching):
            self.fade_note.start(1500 if text == "Stopped." else max(6000, len(text) * 65))

    def _toggle_voice(self, checked):
        self._mic_error = ""
        if checked:
            if not self._current(self.endpoint, self.model_name):
                self._muted()
                self.start_session(self.model_name, not self.operation.currentIndex(), True)
                return
            if self.voice.start():
                self._status(self.note.text())
        else:
            self.voice.stop()
            self._muted()
            self._status(self.note.text())

    def _voice_status(self, state):
        if state == "off":
            return
        listening = state == "listening"
        if not listening:
            self._reset_utterance()
        self.mic.connected = listening
        self._set_mic_icon("microphone" if listening else "waiting")
        self.mic.setToolTip(f"Mute microphone ({self._mic_key}) or say “Stop listening”" if listening
                            else "Cancel microphone startup")
        self.mic.setAccessibleName(self.mic.toolTip())
        self._hint()
        self._status(self.note.text())

    def _reset_utterance(self):
        self._transcribing = False
        self._discard_speech = False
        self.heard.clear()
        self.heard.hide()
        self.mic.levels = [0.] * 5
        self.bar.level = 0.

    def _muted(self):
        self._reset_utterance()
        self.mic.connected = False
        self.mic.setChecked(False)
        self._set_mic_icon("muted")
        self.mic.setToolTip(self._mic_error or f"Enable microphone ({self._mic_key})")
        self.mic.setAccessibleName(self.mic.toolTip())
        self._hint()

    def _hint(self):
        if self.waiting_for:
            self.prompt.setPlaceholderText("Reply…" if self.voice.status != "listening" else "Say or type your reply…")
            return
        hint = "Control computer" if self.operation.currentIndex() else "Ask about screen"
        self.prompt.setPlaceholderText("Talk or type" if self.voice.status == "listening" else hint)

    def _voice_error(self, text):
        self._mic_error = text
        self._muted()
        self._status(self.note.text() if self.instruction or self.waiting_for else text)

    def _discard_utterance(self):
        # A typed request or a dismissal supersedes an unfinished phrase.
        # Ignore its delayed transcript until the recognizer ends the phrase.
        if self._transcribing:
            self._discard_speech = True
            self._transcribing = False
            self.heard.hide()
            self._hint()

    def _partial_voice(self, text):
        if not self.mic.isChecked():
            return
        if self._discard_speech:
            # An empty partial is the recognizer's end-of-utterance without
            # a transcript. The next phrase belongs to a new request.
            if not text:
                self._discard_speech = False
            return
        self._transcribing = bool(text)
        if text:
            self._steer()
        if self.watching and not self.grip.isChecked() and not self.prompt.text():
            self._folded = not text
        if self.prompt.text():
            self.heard.setText(text)
            self.heard.setVisible(bool(text))
        else:
            self.prompt.setPlaceholderText(text or "Talk or type")
        self._reflow()

    def _voice_instruction(self, text):
        if not self.mic.isChecked() or not text.strip():
            return
        discarded, self._discard_speech = self._discard_speech, False
        self._transcribing = False
        self.heard.hide()
        self._hint()
        if text.strip().casefold().rstrip(" .!?") in _STOP_COMMANDS:
            self._submit(text.strip())
        elif discarded:
            return
        elif self.prompt.text().strip():
            self.prompt.insert(" " + text)
        else:
            self._submit(text.strip())

    def _steer(self):
        if self._pending_start and self._pending_start[-1]:
            # Preserve the requested session settings while withdrawing the
            # old instruction. An in-progress edit is never a submission.
            self._pending_start = (*self._pending_start[:3], "")
            self._status("Checking the Chat model…")
        elif self._share_request and self._share_request[-1]:
            _, guide, microphone, _ = self._share_request
            self._request_sharing(guide, microphone, "")
        elif self.instruction or self.proposal:
            self.previous.append({"request": self.instruction, "status": "superseded"})
            self._cancel_step()
            self._status("Paused. Send your new instruction to continue.")
        elif self.fade_note.isActive():
            self._clear_note()

    def _cancel_step(self, *, keep_dialog=False):
        self._share_request = self._pending_start = None
        self._launch_background = QImage()
        self._desktop_reply = ""
        self._end_search()
        if not keep_dialog:
            self._clarifications.clear()
        if self.waiting_for:
            self.waiting_for = ""
            self._hint()
        self.uncover.stop()
        self._continuation = None
        self.overlay.clear()
        self._marked = False
        self.auto_step.stop()
        self._launch_armed = False
        self._launch_only = False
        self._named_apps = ()
        self.apply.setText("Apply once")
        self.next_step.stop()
        self._key_timer.stop()
        self._typing = None
        self.countdown.stop()
        self.locator.cancel()
        self.reader.cancel()
        self.model_delay.stop()
        self._lookup = None
        self._read_pending = self._awaiting_catalog = self._verifying = False
        self._input_frame_key = None
        self._performed.clear()
        self._before_labels = None
        self.model.cancel()
        self.instruction = ""
        self.proposal = None
        self.apply.hide()
        self.preview.clear()
        self.preview.hide()
        self.observed = QImage()
        self.application = None

    def stop(self):
        self.hover_timer.stop()
        self.fold_timer.stop()
        self._hover_open = False
        self._session = False
        self._folded = False
        self._waiting_launcher = self._consent = False
        self._launch_timeout.stop()
        self._mic_error = ""
        self._cancel_step()
        self.previous.clear()
        self._sharing = False
        self.frame = QImage()
        self.desktop.stop()
        self.voice.stop()
        self._muted()
        self._status("Stopped.")

    def _desktop_closed(self):
        if self._sharing:
            self.stop()
            self._status("Screen sharing ended.")

    def _desktop_error(self, message):
        self.stop()
        self._status(message)

    def _error(self, message):
        self._cancel_step()
        self._status(message)

    def submit(self):
        request = self.prompt.text().strip()
        stopping = request.casefold().rstrip(" .!?") in _STOP_COMMANDS
        if self._waiting_launcher and not stopping:
            self._status("Waiting for Chat. Your text will stay here until you send it.")
            return
        if not self.ready and not self._checking and not stopping:
            self._status(self.blocked or "Select a model in Chat to use Live.")
            return
        if not request:
            self.prompt.setFocus()
            return
        self.prompt.clear()
        self._passive()
        self._submit(request)

    def _ask(self, kind, message):
        self.waiting_for = kind
        self._hint()
        self._folded = False
        if kind == "quit":
            self.apply.setText("Close DREN")
            self.apply.show()
        self._status(message)
        if not self._desktop_reply:
            self.note.type_out()

    def _close_dren(self):
        # Use the workbench's normal shutdown path, including any running-job
        # dialogs. Never kill a process or send a global shortcut.
        self._cancel_step()
        if self.owner is None or (self.owner.live_only and not self.owner.isVisible()):
            self.close()
        elif not self.owner.close() and not self._closed:
            self._status("DREN is still open.")

    def _submit(self, request):
        # Only immediate interruption and privacy controls bypass the model.
        # A desktop request (including a follow-up) never selects its own tool.
        self._discard_utterance()
        stop = request.strip().casefold().rstrip(" .!?")
        if stop == "stop listening" and self._session:
            if self.mic.isChecked():
                self.mic.click()
            return
        if ((stop in _STOP_TASK and (self._session or self.waiting_for))
                or (self.waiting_for == "model" and stop in _DISMISS_QUESTION)):
            self._discard_task()
            return
        if stop in _STOP_COMMANDS:
            self.close()
            return
        if self.binding != self._selection():
            self.bind_chat_model()
            self._status("Chat model changed. Start Live again.")
            return
        if self._pending_start:
            self._pending_start = (*self._pending_start[:3], request)
            self._status("Checking the Chat model. Your instruction is queued.")
            return
        if self._share_request:
            _, guide, mic, previous = self._share_request
            if previous and stop in {"yes", "ok", "okay", "allow", "share", "share text", "go ahead"}:
                self._request_sharing(guide, mic, previous)
                return
            self._request_sharing(guide, mic, request)
            return
        if self.backend == "api" and not self._consent:
            self.start_session(self.model_name, not self.operation.currentIndex(), False, request)
            return
        covered = self.overlay.visible
        replying = self.waiting_for == "model"
        followup_guide = replying and self.guide
        if self.instruction or self.proposal:
            # Some voice backends supply the final phrase without partials.
            self._steer()
        else:
            self._cancel_step(keep_dialog=replying)
        self._session_steps = self._tool_failures = 0
        self.instruction = request
        self.guide = self.operation.currentIndex() == 0 or wants_guidance(request) or followup_guide
        self._hover_open = False
        if covered:
            self._uncover(self._begin)
        else:
            # Idle polling can leave a newer frame (or a revocation) queued
            # when the user submits a follow-up from the bar.
            if self.watching:
                self.desktop.refresh()
            self._begin()

    def _uncover(self, continuation):
        self.overlay.clear()
        self._continuation = continuation
        self.uncover.start()

    def _after_uncover(self):
        self.desktop.refresh()
        callback, self._continuation = self._continuation, None
        if self.watching and self.instruction and callback:
            callback()

    def _begin(self):
        if not self.instruction:
            return
        if not self.ready:
            if self._checking:
                self._awaiting_catalog = True
                self._status("Checking the Chat model…")
            else:
                self._error(self.blocked or "Select a model in Chat to use Live.")
            return
        if self.frame.isNull():
            self._share()
        else:
            self._observe()

    def _current(self, endpoint, name):
        return bool(not self._closed and self.isVisible() and self.ready and endpoint == self.endpoint
                    and (not self.owner or self.owner.endpoint == endpoint)
                    and name == self.model_name and self.binding == self._selection()
                    and (self.backend != "api" or self._consent))

    def _frame(self, image):
        if not self._sharing or image.isNull():
            return
        first = self.frame.isNull()
        self.frame = image
        self._last_frame_at = monotonic()
        if first and self.desktop.guide_only:
            self._muted()
        if first and self.instruction and not self.proposal:
            self._begin()
        elif first:
            # A question may have arrived while the display picker was open.
            self._status(self.note.text() if self.waiting_for else "")

    def _observe(self):
        name = self.model_name
        if not self._current(self.endpoint, name):
            self._error("Restart Live with the selected Chat model.")
            return
        self.observed = self.frame
        self._status("Looking at your screen…")
        if self.vision:
            self._plan()
        else:
            self._read_pending = True
            self.reader.read(self.observed)

    def _model_busy(self, busy):
        if busy:
            self.model_delay.start()
        else:
            self.model_delay.stop()

    def _model_wait(self):
        if self.model.busy and self.instruction:
            self._status(f"Waiting for {self.model_name}…")

    def _screen_text(self, labels):
        if self._read_pending and self.instruction:
            self._read_pending = False
            if not self._current(self.endpoint, self.model_name):
                self.stop()
                self._status("The Chat model changed. Reopen Live to reconnect.")
                return
            self._plan(labels or [])

    def _plan(self, labels=None):
        # Both observation formats go through the selected model. The text
        # model can name controls but cannot speculate about pixel positions.
        text_only = labels is not None
        if not self._verifying:
            self._before_labels = labels
        # Ground spelling in local desktop entries. Only the model can choose
        # launch. No match information is sent for Guide or result checks.
        names = ()
        if not (self.guide or self._verifying or self._session_steps or self._search_app):
            names = mentioned_applications(self.instruction)
            if not names and self._clarifications:
                names = mentioned_applications(self._clarifications[0]["request"])
        self._named_apps = names
        def messages():
            return live_messages(self.instruction, self.guide, list(self.previous), frame=self.observed,
                                 preferences=self.preferences.text(), labels=labels,
                                 completed_steps=self._session_steps, verifying=self._verifying,
                                 performed=self._performed,
                                 before_labels=self._before_labels, clarifications=tuple(self._clarifications),
                                 applications=names, launch_only=self._launch_only,
                                 search_result=self._search_app, desktop_search=bool(names and has_app_search()))
        self.model.start(self.endpoint, self.model_name, messages, self._current,
                         max_new_tokens=384, context_size=4096, live_text_only=text_only,
                         live_schema=action_schema(guide=self.guide, text_only=text_only,
                                                   verifying=self._verifying, applications=names,
                                                   launch_only=self._launch_only, search_result=self._search_app))

    def _tool_failed(self, action, reason):
        self.previous.append({"request": self.instruction, "failed": action, "reason": reason})
        self._tool_failures += 1
        if self._tool_failures >= 2:
            self._error(reason)
        else:
            self._observe()

    def _located(self, position):
        action, self._lookup = self._lookup, None
        if not action or not self.instruction:
            return
        if not position:
            self._tool_failed(action, "No unique visible label matched. Ask which control to use.")
            return
        if action["action"] == "mark_label":
            self._review({"action":"point", "x":position[0], "y":position[1], "shape":action["shape"],
                          "message":action["message"] or action["label"], "label":action["label"]})
        else:
            self._review({"action":"click", "x":position[0], "y":position[1], "message":action["label"]})

    def _response(self, text):
        if not self.instruction:
            return
        if not self._current(self.endpoint, self.model_name):
            self.stop()
            self._status("The Chat model changed. Reopen Live to reconnect.")
            return
        try:
            action = parse_action(text, guide=self.guide, verifying=self._verifying,
                                  text_only=not self.vision)
        except ValueError as error:
            self._error(str(error))
            return
        kind = action["action"]
        if self._search_app and kind not in ("answer", "ask"):
            if (kind != "click_label" or action["label"] != self._search_app or not self._search_point):
                self._error("No matching desktop result was selected. Nothing was clicked.")
                return
            x, y = self._search_point
            self._review({"action":"click", "message":self._search_app, "x":x, "y":y})
            return
        if kind in ("answer", "ask"):
            text = action["message"]
            asking = kind == "ask" or text.endswith(("?", "？", "؟"))
            self.previous.append({"request": self.instruction, "question" if asking else "answer": text})
            self._cancel_step(keep_dialog=asking)
            position = action.get("position", "right" if self._dock != "right" else "left")
            if self.watching and self.overlay.show_reply(self.desktop.display_geometry, text, position, question=asking):
                self._desktop_reply = text
            if asking:
                # Retain the original goal and the two latest exchanges even
                # when observations have rotated out of the screen history.
                if len(self._clarifications) == 3:
                    del self._clarifications[1]
                self._clarifications.append(self.previous[-1])
                self._ask("model", text)
            else:
                self._status(text)
                if not self._desktop_reply:
                    self.note.type_out()
        elif kind == "continue_task":
            # Also enforce the boundary when a model ignores the schema.
            if self._launch_only:
                self._error("Launch requested. No further input was sent.")
                return
            self.previous.append({"request": self.instruction, "remaining": action["message"]})
            self._verifying = False
            self.desktop.refresh()
            if self.instruction and self.watching:
                self._observe()
        elif kind == "disconnect_display":
            self.close()
        elif kind == "close_dren":
            self.previous.append({"request": self.instruction, "pending_review": "close_dren"})
            self._cancel_step()
            self._ask("quit", "Close DREN? This also ends Live.")
        elif kind == "launch":
            if self._named_apps and action["name"] not in self._named_apps:
                self._tool_failed(action, "Choose the exact name from launch_options.")
                return
            app = application_for("Open " + action["name"])
            if not app:
                self._tool_failed(action, "Installed app not found. Ask for its exact name.")
                return
            self.application = app
            self.proposal = action
            # Automatic launches still require the user to have named the
            # same app. Other proposed launches need a visible review.
            explicit = application_for(command_text(self.instruction).rstrip("?"))
            # A request consisting only of "open <app>" ends at the
            # observation. Opening an app is not permission to use its UI.
            self._launch_only = bool(explicit and explicit.get_id() and explicit.get_id() == app.get_id())
            automatic = (self._session and not self._session_steps and self._launch_only
                         and not self._needs_review(action))
            if automatic and has_app_search():
                self.application = self.proposal = None
                self._launch_background = self.observed
                self._search_app = app.get_name()
                self._place()
                self._status(f"Finding {self._search_app} on the desktop…")
                if not search_application(self._search_app):
                    self._error("Desktop application search could not open. Nothing was clicked.")
                    return
                self._search_timer.start(650)
                return
            self.apply.setText("Open")
            self.apply.show()
            self._status(app.get_name() if automatic else f"Open {app.get_name()} on this computer?")
            if automatic:
                # Wait for the expanding panel before mapping its real button.
                self._launch_armed = True
                if self._morph.state() != QVariantAnimation.Running:
                    self._point_to_launch()
        elif kind in ("mark_label", "click_label"):
            self._lookup = action
            self.locator.start(self.observed, action["label"])
        else:
            self._review(action)

    def _end_search(self):
        self._search_timer.stop()
        self.app_finder.cancel()
        self._search_point = None
        self._search_count = 0
        if self._search_app:
            self._search_app = ""
            if self.isVisible() and not self._closed:
                self._place()

    def _read_search(self):
        self.desktop.refresh()
        if not self._search_app:
            return
        if self.guide or not self.watching or not self._current(self.endpoint, self.model_name):
            self._error("Desktop search stopped. Nothing was clicked.")
            return
        self.observed = self.frame
        self._search_count += 1
        self.app_finder.find_app(self.observed, self._search_app)

    def _app_found(self, position):
        if not self._search_app or not self.instruction:
            return
        if not position:
            if self._search_count < 3:
                self._search_timer.start(400)
                return
            self._error(f"Couldn’t verify a unique {self._search_app} result on this display. Nothing was clicked.")
            return
        self._search_point = position
        # Only the model may choose the visible result. The desktop input
        # path checks the current frame again before pressing the mouse.
        self._plan(None if self.vision else [self._search_app])

    def _point_to_launch(self):
        """Target Live's own Open button. Never inject a click into a different app."""
        self._launch_armed = False
        if self.application is None or not self.apply.isVisible():
            return
        delay = self._action_delay()
        bounds = self.screen().geometry()
        origin = self._positioner.logical_position() if self._positioner else self.pos()
        target = origin + self.apply.mapTo(self, self.apply.rect().center())
        if bounds.contains(target) and (self._positioner or not QApplication.platformName().startswith("wayland")):
            point = target - bounds.topLeft()
            self.overlay.show_target(bounds, {
                "action": "click", "x": round(1000*point.x()/max(1, bounds.width()-1)),
                "y": round(1000*point.y()/max(1, bounds.height()-1))}, delay)
        self.auto_step.start(delay)

    def _action_delay(self):
        return (820, 350, 125)[self.speed.currentIndex()]

    def _auto_approve(self):
        if self.application is not None:
            if self.apply.isVisible():
                self.apply.click()
        else:
            self._approve()

    def _show_pointer(self, action, duration):
        mark = dict(action)
        if action["action"] == "click":
            mark["message"] = ""
        return self.overlay.show_target(self.desktop.display_geometry, mark, duration)

    def _repeat_input(self, action):
        for prior in self._performed:
            if prior == action:
                return True
            # Buttons may change label and the OCR center may move slightly.
            if (action["action"] == prior["action"] == "click"
                    and abs(action["x"]-prior["x"]) <= 16 and abs(action["y"]-prior["y"]) <= 16):
                return True
        return False

    def _needs_review(self, action):
        # A short reply cannot drop the original request's review requirement.
        requests = [entry["request"] for entry in self._clarifications] + [self.instruction]
        last = self._performed[-1] if self._performed else {}
        after_click = last.get("message") if last.get("action") == "click" else None
        return any(needs_review(request, action, after_click=after_click) for request in requests)

    def _review(self, action):
        if not self._sharing or not same_target(self.observed, self.frame, action):
            self._error("The display changed. Ask again to inspect the new view.")
            return
        delay = self._action_delay()
        if (self._session and not self.guide and action["action"] != "point"
                and self._session_steps < 8 and not self._needs_review(action)
                and not self._repeat_input(action)):
            self.proposal = action
            if action["action"] == "click":
                self._show_pointer(action, delay)
            self.auto_step.start(delay)
            self._status(action_label(action))
            return
        self._marked = action["action"] == "point" and self._show_pointer(action, delay)
        if not self._marked and action["action"] in ("point", "click"):
            image = self.observed.scaled(self.maximum - 40, 248, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            marker = QPointF((image.width()-1) * action["x"]/1000, (image.height()-1) * action["y"]/1000)
            with QPainter(image) as painter:
                painter.setRenderHint(QPainter.Antialiasing)
                for radius, width, color in ((12, 5, "#fc1485"), (12, 2, "#ffffff"), (2, 3, "#fc1485")):
                    painter.setPen(QPen(QColor(color), width))
                    painter.drawEllipse(marker, radius, radius)
            self.preview.setPixmap(QPixmap.fromImage(image))
            self.preview.show()
        if action["action"] == "point":
            self.previous.append({"request": self.instruction, "guidance": action})
            self.instruction = ""
            self.observed = QImage()
            self._status(action["message"] or ("" if self._marked else "Look for the pink circle in the preview."))
        else:
            self.proposal = action
            self.apply.show()
            self._status(action_label(action))

    def _approve(self):
        if self.waiting_for == "share":
            request = self._share_request
            self._cancel_step()
            if not request or self.binding != self._selection() or not self.ready:
                self.bind_chat_model()
                self._status("Chat model changed. Restart Live.")
                return
            self._consent = True
            self.start_session(*request)
            return
        if self.waiting_for == "quit":
            self._close_dren()
            return
        if not self.proposal or self.guide:
            return
        if self.application is not None:
            self.auto_step.stop()
            self._launch_armed = False
            # A revoked portal can still have a frame queued when the
            # pointer reaches Open. Process the revocation before activation.
            self.desktop.refresh()
            if self.application is None or not self.proposal:
                return
            if not self.watching or not self._current(self.endpoint, self.model_name):
                self._error("The Chat model changed. Reopen Live to reconnect.")
                return
            app, self.application = self.application, None
            action, self.proposal = self.proposal, None
            self.apply.hide()
            self.apply.setText("Apply once")
            try:
                if not app.launch([], None):
                    raise RuntimeError
            except Exception:
                self.overlay.clear()
                self._tool_failed(action, f"Could not open {app.get_name()}. Check its installation.")
            else:
                if not self.instruction or not self.watching:
                    return
                self.overlay.pulse()
                self._record_input(action, delay=450)
            return
        if not self._sharing:
            return
        automatic = self.apply.isHidden()
        self.apply.hide()
        if self.proposal["action"] == "click" or (automatic and QApplication.activeWindow() is None):
            self._dispatch()
        else:
            self._seconds = 3
            self.countdown.start()
            self._status("Focus the target app. Applying in 3 seconds…")

    def _countdown(self):
        self._seconds -= 1
        if self._seconds > 0:
            self._status(f"Focus the target app. Applying in {self._seconds}…")
        else:
            self.countdown.stop()
            if QApplication.activeWindow() is not None:
                self._error("DREN still has focus. Select the target app before the countdown ends.")
                return
            self._dispatch()

    def _dispatch(self):
        if self.overlay.visible:
            # The screen stream can include DREN's own pointer. Reinspect
            # the underlying target after the compositor has removed it.
            self._uncover(self._dispatch)
            return
        self.desktop.refresh()
        action = self.proposal
        if not action or not self._sharing or self.guide:
            return
        if (not self._current(self.endpoint, self.model_name)
                or not same_target(self.observed, self.frame, action)):
            self._error("The target changed. Ask again before taking action.")
            return
        kind = action["action"]
        self.proposal = None
        try:
            if kind == "click":
                bounds = self.desktop.display_geometry
                if bounds:
                    origin = self._positioner.logical_position() if self._positioner else self.pos()
                    point = bounds.topLeft() + QPoint(round((bounds.width()-1)*action["x"]/1000),
                                                      round((bounds.height()-1)*action["y"]/1000))
                    if self.rect().contains(point - origin):
                        self._error("Move the Live bar away from that control and try again.")
                        return
                self.desktop.click(action["x"] / 1000, action["y"] / 1000)
                if self.instruction and self.watching and self._show_pointer(action, 0):
                    self.overlay.pulse()
            elif kind == "scroll":
                self.desktop.scroll(action["steps"])
            elif kind == "press":
                self.desktop.press(action["key"])
            elif kind == "type":
                self._typing = (action, 0, None, 0.)
                self._status("Typing…")
                self._type_next()
                return
        except (ValueError, RuntimeError) as exc:
            if self.instruction:
                self._error(str(exc))
            return
        if not self.instruction or not self.watching:
            return
        opening = bool(self._search_app)
        self._end_search()
        self._record_input(action, delay=1300 if opening else 60)

    def _type_next(self):
        # Give Qt a turn between small groups of balanced key pairs. A Stop,
        # takeover or closed portal must discard the unsent suffix. Never
        # automatically retry a partially typed line.
        pending = self._typing
        if pending is None:
            return
        action, offset, last_frame, deadline = pending
        if offset:
            self.desktop.refresh()
            if self._typing is not pending:
                return
        if (not self.watching or self.guide or not self._current(self.endpoint, self.model_name)
                or QApplication.activeWindow() is not None):
            self._error("Typing interrupted. Check the text and the focused window.")
            return
        if offset:
            # The field can lose focus without any mouse movement. Do not
            # send the next batch before we can check the updated display.
            if self.desktop.input_pending or self.frame.cacheKey() == last_frame:
                if monotonic() < deadline:
                    self._key_timer.start()
                else:
                    self._error("Typing interrupted. No updated view of the field arrived.")
                return
            if not same_target(self.observed, self.frame, action):
                self._error("Typing interrupted. The target changed. Check the field before continuing.")
                return
        last_frame = self.frame.cacheKey()
        text = action["text"]
        part = text[offset:offset+12]
        try:
            self.desktop.type_text(part)
        except (ValueError, RuntimeError) as exc:
            if self._typing is pending:
                self._error(str(exc))
            return
        if self._typing is not pending:
            return
        offset += len(part)
        if offset < len(text):
            self._typing = (action, offset, last_frame, monotonic() + 2.)
            self._key_timer.start()
        else:
            self._typing = None
            self._record_input(action)

    def _record_input(self, action, delay=60):
        # The target may have refreshed during review. Only a frame received
        # after dispatch can serve as evidence of this input's result.
        self._input_frame_key = self.frame.cacheKey()
        self._session_steps += 1
        self._performed.append(action)
        self.previous.append({"request": self.instruction, "performed": action})
        self.preview.clear()
        self.preview.hide()
        self._status("Checking the result…")
        self.sent_at = monotonic()
        self.next_step.start(max(delay, 295) if self.overlay.visible else delay)

    def _observe_next(self):
        if not self._sharing or not self.instruction or self._input_frame_key is None:
            return
        if self.overlay.visible:
            self.next_step.start(40)
            return
        self.desktop.refresh()
        if not self.instruction or not self.watching:
            return
        now = monotonic()
        elapsed = now - self.sent_at
        if self.desktop.input_pending or self.frame.cacheKey() in (self._input_frame_key, self.observed.cacheKey()):
            if elapsed > 3:
                if self.desktop.input_pending:
                    self._error("The desktop has not confirmed the input. Check the result before continuing.")
                elif self._performed and self._performed[-1]["action"] == "launch":
                    name = self._performed[-1]["name"]
                    self._error(f"Asked {name} to open. No new screen frame arrived to confirm it.")
                else:
                    self._error("No new screen frame arrived. Check the result before continuing.")
            else:
                self.next_step.start(55)
            return
        # A coalesced redraw can still contain just the first batch of keys.
        # Wait for a quiet frame, but don't block on a blinking caret or video.
        if (self._performed[-1]["action"] == "type" and elapsed < 1.2
                and (elapsed < .15 or now - self._last_frame_at < .08)):
            self.next_step.start(40)
            return
        if not self._launch_background.isNull():
            # KRunner closes as soon as a result is selected. The desktop
            # under it is not evidence that the requested window opened.
            if same_target(self._launch_background, self.frame, {"action":"launch"}):
                if monotonic() - self.sent_at < 4:
                    self.next_step.start(180)
                else:
                    self._error("Clicked the app in desktop search. No new window was visible to confirm it.")
                return
            self._launch_background = QImage()
        self.next_step.stop()
        self._input_frame_key = None
        self._verifying = True
        self._observe()

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.MouseButtonPress and obj in (self.prompt, self.preferences, self.operation, self.speed):
            self._enable_typing()
            if obj in (self.prompt, self.preferences) and self._positioner:
                self.windowHandle().requestActivate()
        if kind == QEvent.KeyPress and self.isVisible():
            if QApplication.activeModalWidget() or QApplication.activePopupWidget():
                return super().eventFilter(obj, event)
            if event.key() == Qt.Key_Escape and not event.isAutoRepeat():
                if self.waiting_for:
                    self._stop_or_end()
                    return True
                now = monotonic()
                if now - self._escape < 1:
                    self.close()
                else:
                    self.stop()
                    self._escape = now
                return True
            if event.key() == Qt.Key_D and event.modifiers() == Qt.ControlModifier and self.isActiveWindow():
                self.mic.click()
                return True
        if obj in (self.grip, self.bar):
            if obj is self.grip and kind == QEvent.Enter and self.bar.folded:
                self.hover_timer.start()
            if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                self._drag = (event.position() if self._positioner else event.globalPosition()).toPoint()
                self._origin = self._positioner.logical_position() if self._positioner else self.pos()
                self._dragging = False
            if kind == QEvent.MouseMove and self._drag is not None:
                delta = (event.position() if self._positioner else event.globalPosition()).toPoint() - self._drag
                if not self._dragging and delta.manhattanLength() >= QApplication.startDragDistance():
                    self._dragging = True
                    self.grip.setDown(False)
                    self._morph.stop()
                    self._size_frame(self._destination_size)
                if self._dragging:
                    origin = self._positioner.logical_position() if self._positioner else self._origin
                    self._move_to(origin + delta)
                    return True
            if kind == QEvent.MouseButtonRelease:
                self._drag = None
                if self._dragging:
                    self._dragging = False
                    bounds = self.screen().availableGeometry()
                    origin = self._positioner.logical_position() if self._positioner else self.pos()
                    x = (origin.x() + self.width()/2 - bounds.left()) / max(1, bounds.width())
                    self._dock = "left" if x < .32 else "right" if x > .68 else "center"
                    self._save("anchor", self._dock)
                    self._place()
                    return True
        return super().eventFilter(obj, event)

    def _shutdown(self):
        if self._closed:
            return
        self._closed = True
        self.fade_note.stop()
        self._input_watch.stop()
        self.stop()
        # stop() kills workers asynchronously. On close the panel and its
        # children can be deleted before Qt receives their exit notifications.
        deadline = monotonic() + .25
        for worker in (self.locator, self.reader, self.app_finder, self.voice):
            for process in worker.findChildren(QProcess):
                if process.state() != QProcess.NotRunning:
                    process.waitForFinished(max(0, int((deadline - monotonic()) * 1000)))
        self.overlay.close()
        if self._chat_model:
            self._chat_model.close()
        if self.catalog:
            self.catalog.close()
        if self.owner and self.owner.live_panel is self:
            self.owner.live_panel = None

    def hideEvent(self, event):
        self._shutdown()
        super().hideEvent(event)

    def closeEvent(self, event):
        self._shutdown()
        super().closeEvent(event)
