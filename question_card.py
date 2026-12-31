# SPDX-License-Identifier: GPL-3.0-only
"""Non-modal clarification shared by Chat and Swarm."""
from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractButton, QFrame, QGraphicsOpacityEffect, QLabel,
                              QHBoxLayout, QLayout, QLineEdit, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from glass_theme import GlassFrame, surface_colors, theme
from question_options import validate_options
from swarm_chat_widgets import SwarmIconButton


class _Choice(QAbstractButton):
    def __init__(self, text, number, parent):
        super().__init__(parent)
        self.number = number
        self.setText(text)
        self.setAccessibleName(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(max(33, self.fontMetrics().height() + 14))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Enter, Qt.Key_Return):
            if not event.isAutoRepeat():
                self.click()
            event.accept()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setToolTip(self.text() if self.fontMetrics().horizontalAdvance(self.text()) > self.width()-70 else "")

    def paintEvent(self, event):
        colors = surface_colors(self)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        active = self.underMouse() or self.hasFocus()
        if active:
            fill = QColor(colors["accent"])
            fill.setAlpha(80 if self.isDown() else 38)
            p.setPen(QPen(QColor(colors["accent"]), 1) if self.hasFocus() else Qt.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 11, 11)
        p.setPen(QColor(colors["muted"]))
        p.drawText(self.rect().adjusted(11, 0, 0, 0), Qt.AlignVCenter, str(self.number) if self.number else "✎")
        p.setPen(QColor(colors["ink" if self.number or active else "muted"]))
        p.drawText(self.rect().adjusted(36, 0, -31, 0), Qt.AlignVCenter,
                   self.fontMetrics().elidedText(self.text(), Qt.ElideRight, max(0, self.width()-70)))
        if active:
            p.drawText(self.rect().adjusted(0, 0, -12, 0), Qt.AlignVCenter | Qt.AlignRight, "↵")
        p.end()


class QuestionCard(GlassFrame):
    answered = Signal(str)
    custom_answer = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ComposerGroup")
        self.setAccessibleName("Question")
        self._identity = None
        self.choices = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 8, 9, 8)
        # Let Qt resize the whole card after wrapping the prompt. Resizing the
        # card inside resizeEvent can leave the answer below its visible edge.
        layout.setVerticalSizeConstraint(QLayout.SetFixedSize)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.content = QVBoxLayout(self.body)
        self.content.setContentsMargins(0, 0, 0, 0)
        self.content.setSpacing(1)
        self.content.setAlignment(Qt.AlignTop)
        self.prompt = QLabel()
        self.prompt.setTextFormat(Qt.PlainText)
        self.prompt.setWordWrap(True)
        self.prompt.setContentsMargins(11, 4, 9, 6)
        font = self.prompt.font()
        font.setBold(True)
        self.prompt.setFont(font)
        self.prompt.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.content.addWidget(self.prompt)
        self.scroll.setWidget(self.body)
        self.scroll.viewport().setAutoFillBackground(False)
        self.body.setAutoFillBackground(False)
        layout.setSpacing(4)
        layout.addWidget(self.scroll)
        # Keep the custom answer reachable even when the choices need to scroll.
        line = QHBoxLayout()
        line.setSpacing(5)
        self.editor = QLineEdit()
        self.editor.setPlaceholderText("Write your own answer…")
        self.editor.setAccessibleName("Write your own answer")
        self.editor.setMaxLength(64000)
        self.editor.setMinimumWidth(32)
        self.submit = SwarmIconButton("send", "Send answer", primary=True, parent=self)
        self.submit.setEnabled(False)
        self.editor.textChanged.connect(lambda text: self.submit.setEnabled(bool(text.strip())))
        self.editor.returnPressed.connect(self._send_custom)
        self.submit.clicked.connect(self._send_custom)
        line.addWidget(self.editor, 1)
        line.addWidget(self.submit)
        layout.addLayout(line)
        self.fade = QGraphicsOpacityEffect(self)
        self.fade.setOpacity(1)
        self.setGraphicsEffect(self.fade)
        self.animation = QPropertyAnimation(self.fade, b"opacity", self)
        self.animation.setDuration(170)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.hide()

    def clear(self):
        if self._identity is None:
            return
        self._identity = None
        self.animation.stop()
        self.hide()
        self.prompt.clear()
        self.editor.clear()
        for choice in self.choices:
            self.content.removeWidget(choice)
            choice.hide()
            choice.deleteLater()
        self.choices.clear()

    def set_question(self, question, options, *, key):
        labels = validate_options(options)
        identity = (key, question, tuple(labels))
        if self._identity == identity:
            return
        self.clear()
        self._identity = identity
        self.prompt.setText(question)
        for index, label in enumerate(labels):
            button = _Choice(label, index + 1, self.body)
            button.clicked.connect(lambda checked=False, b=button: self._choose(b))
            self.content.addWidget(button)
            self.choices.append(button)
        self._fit()
        self.scroll.verticalScrollBar().setValue(0)
        self.show()
        self.fade.setEnabled(bool(theme().motion and theme().intensity > 0))
        if self.fade.isEnabled():
            self.animation.start()

    def _choose(self, button):
        if button not in self.choices or not self.isVisible():
            return
        self.answered.emit(button.text())

    def _send_custom(self):
        answer = self.editor.text().strip()
        if self._identity is not None and self.isVisible() and answer:
            self.custom_answer.emit(answer)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._identity is not None:
            self._fit()

    def _fit(self):
        width = max(130, self.width()-38)
        metrics = self.prompt.fontMetrics()
        prompt = max(metrics.height(), metrics.boundingRect(
            0, 0, width-20, 10000, Qt.TextWordWrap | Qt.TextWrapAnywhere, self.prompt.text()).height()) + 10
        self.prompt.setMinimumHeight(prompt)
        height = prompt + sum(b.height()+1 for b in self.choices)
        self.body.setMinimumHeight(height)
        row = max(self.editor.sizeHint().height(), self.submit.height()) + self.layout().spacing()
        self.scroll.setFixedHeight(min(200 - row, height))
