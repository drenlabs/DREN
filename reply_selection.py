# SPDX-License-Identifier: GPL-3.0-only
"""Select text in a conversation and keep an explicit, removable quote beside the draft."""
from PySide6.QtCore import (QEasingCurve, QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer,
                            QVariantAnimation, Signal)
from PySide6.QtGui import QColor, QKeySequence, QLinearGradient, QPainter, QPainterPath, QPen, QShortcut, QTextCursor
from PySide6.QtWidgets import (QAbstractButton, QApplication, QFrame, QHBoxLayout, QPlainTextEdit,
                               QSizePolicy, QVBoxLayout, QWidget)

from glass_theme import _alpha, _mix, surface_colors, theme
from popup_widgets import GlassDialog
from swarm_chat_widgets import SwarmIconButton

from reply_context import MAX_SELECTION_BYTES

_ASK = "Ask about this"
_SHORTCUT = "Ctrl+Shift+Q"
_LIMIT = "Select less text (4 KiB max)"


class _QuoteButton(QAbstractButton):
    """The floating command and the attached text share one visual language."""
    def __init__(self, parent, *, floating=False):
        super().__init__(parent)
        self.floating = floating
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus if floating else Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.reveal = QVariantAnimation(self, duration=115)
        self.reveal.setEasingCurve(QEasingCurve.OutCubic)
        self.reveal.setStartValue(0.)
        self.reveal.setEndValue(1.)
        self.reveal.valueChanged.connect(lambda _: self.update())
        theme().changed.connect(self.update)

    def showEvent(self, event):
        super().showEvent(event)
        if self.floating and theme().motion and theme().intensity > 0:
            self.reveal.start()

    def hideEvent(self, event):
        self.reveal.stop()
        super().hideEvent(event)

    def sizeHint(self):
        fm = self.fontMetrics()
        return QSize(fm.horizontalAdvance(self.text()) + 46, max(34, fm.height() + 14))

    def paintEvent(self, event):
        c = surface_colors(self)
        highlight = self.isEnabled() and (self.underMouse() or self.hasFocus() or self.isDown())
        rect = QRectF(self.rect()).adjusted(.75, .75, -.75, -.75)
        radius = rect.height() / 2 if self.floating else 11
        top = _mix(c["raised"], c["accent"], .22 if highlight else .08)
        bottom = _mix(c["surface"], c["accent"], .14 if highlight else .04)
        wash = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        wash.setColorAt(0, _alpha(top, 254 if self.floating else 138))
        wash.setColorAt(1, _alpha(bottom, 254 if self.floating else 84))
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            if self.reveal.state() == QVariantAnimation.Running and theme().motion and theme().intensity > 0:
                progress = self.reveal.currentValue()
                p.setOpacity(.55 + .45 * progress)
                p.translate(rect.center())
                p.scale(.93 + .07 * progress, .93 + .07 * progress)
                p.translate(-rect.center())
            p.setBrush(wash)
            p.setPen(QPen(_alpha(c["accent"], 204 if highlight else 100 if self.floating else 44), 1))
            p.drawRoundedRect(rect, radius, radius)
            p.setPen(QPen(QColor(c["accent"]), 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(Qt.NoBrush)
            mid = rect.center().y()
            if self.floating:
                path = QPainterPath(QPointF(19, mid - 6))
                path.lineTo(14, mid - 1)
                path.lineTo(19, mid + 4)
                path.moveTo(14, mid - 1)
                path.cubicTo(21, mid - 1, 26, mid - 1, 26, mid + 6)
                p.drawPath(path)
            else:
                p.drawLine(QPointF(10, 9), QPointF(10, rect.bottom() - 9))
            box = self.rect().adjusted(34 if self.floating else 20, 0, -12, 0)
            p.setPen(QColor(c["ink"]))
            p.drawText(box, Qt.AlignVCenter | Qt.AlignLeft, self.fontMetrics().elidedText(
                self.text(), Qt.ElideRight, box.width()))


class ReplySelection(QWidget):
    changed = Signal()

    def __init__(self, transcript, editor, *, available):
        super().__init__()
        self.transcript, self.editor, self.available = transcript, editor, available
        self._text = ""
        self._popup = None
        self.hide()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.preview = _QuoteButton(self)
        self.preview.setToolTip("View selected text")
        self.preview.clicked.connect(self._show_full)
        layout.addWidget(self.preview, 1)
        self.remove = SwarmIconButton("remove", "Remove quote", parent=self)
        self.remove.clicked.connect(self._discard)
        layout.addWidget(self.remove)

        self.pill = _QuoteButton(transcript.viewport(), floating=True)
        self.pill.setToolTip(f"{_ASK} ({_SHORTCUT})")
        self.pill.clicked.connect(self.ask)
        self.pill.hide()
        self._reveal = QTimer(self, singleShot=True)
        self._reveal.timeout.connect(self.refresh)
        transcript.viewport().installEventFilter(self)
        transcript.installEventFilter(self)
        transcript.selectionChanged.connect(self._selection_changed)
        transcript.verticalScrollBar().valueChanged.connect(self._dismiss)
        transcript.horizontalScrollBar().valueChanged.connect(self._dismiss)
        self.shortcut = QShortcut(QKeySequence(_SHORTCUT), transcript)
        self.shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut.activated.connect(self.ask)

    def text(self):
        return self._text

    def set_text(self, text):
        if not isinstance(text, str) or len(text.encode("utf-8", "replace")) > MAX_SELECTION_BYTES:
            return False
        if not text.strip():
            text = ""
        self._dismiss()
        if text != self._text:
            if self._popup:
                self._popup.close()
                self._popup.deleteLater()
                self._popup = None
            self._text = text
            line = " ".join(text.split())
            self.preview.setText(line)
            self.preview.setAccessibleName("View quote " + line)
            self.setVisible(bool(text))
            self.changed.emit()
        return True

    def clear(self):
        self.set_text("")

    def _discard(self):
        self.clear()
        self.editor.setFocus(Qt.OtherFocusReason)

    def _selected(self):
        cursor = self.transcript.textCursor()
        if not cursor.hasSelection() or not self.available() or self.editor.isReadOnly():
            return ""
        # A UTF-16 position span is a cheap lower bound before reading a large selection.
        if cursor.selectionEnd() - cursor.selectionStart() > MAX_SELECTION_BYTES:
            return None
        text = cursor.selection().toPlainText()
        if len(text.encode("utf-8", "replace")) > MAX_SELECTION_BYTES:
            return None
        return text if text.strip() else ""

    def ask(self):
        text = self._selected()
        if not text:
            self.refresh()
            return False
        self.set_text(text)
        self.editor.setFocus(Qt.ShortcutFocusReason)
        return True

    def add_to_menu(self, menu):
        text = self._selected()
        if text is None:
            menu.addAction(_LIMIT).setEnabled(False)
        elif text:
            action = menu.addAction(_ASK, self.ask)
            action.setShortcutContext(Qt.WidgetShortcut)
            action.setShortcut(QKeySequence(_SHORTCUT))

    def _dismiss(self):
        self._reveal.stop()
        self.pill.hide()

    def _selection_changed(self):
        self._dismiss()
        if self.transcript.textCursor().hasSelection() and not QApplication.mouseButtons():
            self._reveal.start(90)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QEvent.Hide, QEvent.FocusOut, QEvent.MouseButtonPress, QEvent.Wheel, QEvent.Resize):
            self._dismiss()
        elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            self._reveal.start(0)
        elif kind in (QEvent.ShortcutOverride, QEvent.KeyPress) and event.key() == Qt.Key_Escape and self.pill.isVisible():
            if kind == QEvent.KeyPress:
                self._dismiss()
            event.accept()
            return True
        return False

    def refresh(self):
        view = self.transcript
        if not view.isVisible() or not view.hasFocus() or QApplication.mouseButtons():
            self._dismiss()
            return
        text = self._selected()
        if text == "":
            self._dismiss()
            return
        pill = self.pill
        pill.setText(_LIMIT if text is None else _ASK)
        pill.setEnabled(text is not None)
        pill.setAttribute(Qt.WA_TransparentForMouseEvents, text is None)
        bounds = view.viewport().rect().adjusted(3, 3, -3, -3)
        size = pill.sizeHint().boundedTo(bounds.size())
        cursor = view.textCursor()
        anchor = QTextCursor(cursor)
        anchor.setPosition(cursor.anchor())
        start, end = view.cursorRect(anchor), view.cursorRect(cursor)
        if text is not None and not (start.intersects(bounds) or end.intersects(bounds)):
            self._dismiss()
            return
        # Use nearby blank space first. Never cover another action or a link.
        left = (start.x() + end.x()) // 2 - size.width() // 2
        right = bounds.right() - size.width() + 1
        xs = dict.fromkeys((max(bounds.left(), min(left, right)), bounds.left(), right))
        above = min(start.top(), end.top()) - size.height() - 5
        below = max(start.bottom(), end.bottom()) + 6
        lines = max(start.height(), end.height())
        children = [child.geometry() for child in view.viewport().findChildren(QWidget, options=Qt.FindDirectChildrenOnly)
                    if child is not pill and child.isVisible()]
        fallback = None
        for y in (above, below, above - lines, below + lines, above - 2 * lines, below + 2 * lines):
            for x in xs:
                rect = QRect(QPoint(x, y), size)
                if not bounds.contains(rect) or any(rect.intersects(child) for child in children):
                    continue
                if not self._covers_text(rect):
                    self._place(rect)
                    return
                if fallback is None and not any(
                        view.anchorAt(QPoint(px, py)) for px in range(rect.left(), rect.right(), 6)
                        for py in range(rect.top() + 2, rect.bottom(), 6)):
                    fallback = rect
        if fallback:
            self._place(fallback)
        elif text is None:
            # Select All can cover the entire viewport. The size hint ignores clicks.
            self._place(QRect(QPoint(next(iter(xs)), bounds.top()), size))
        else:
            self._dismiss()

    def _covers_text(self, rect):
        view = self.transcript
        for y in range(rect.top(), rect.bottom(), 6):
            left = view.cursorForPosition(QPoint(rect.left(), y))
            right = view.cursorForPosition(QPoint(rect.right(), y))
            if left.position() != right.position() and view.cursorRect(left).united(view.cursorRect(right)).intersects(rect):
                return True
        return False

    def _place(self, rect):
        self.pill.setGeometry(rect)
        self.pill.show()
        self.pill.raise_()

    def _show_full(self):
        if not self._text:
            return
        if self._popup is None:
            popup = self._popup = GlassDialog(self, Qt.Popup)
            layout = QVBoxLayout(popup)
            layout.setContentsMargins(12, 12, 12, 12)
            full = QPlainTextEdit(popup)
            full.setAccessibleName("Quoted text")
            full.setReadOnly(True)
            full.setFrameShape(QFrame.NoFrame)
            full.setStyleSheet("QPlainTextEdit { background: transparent; padding: 4px; border: none; }")
            full.setPlainText(self._text)
            layout.addWidget(full)
        popup = self._popup
        screen = self.screen().availableGeometry()
        size = QSize(max(240, min(560, self.width())), 180).boundedTo(screen.size())
        position = self.mapToGlobal(QPoint(0, -size.height() - 5))
        if position.y() < screen.top():
            position.setY(self.mapToGlobal(QPoint(0, self.height() + 5)).y())
        popup.setGeometry(max(screen.left(), min(position.x(), screen.right() - size.width() + 1)),
                          min(position.y(), screen.bottom() - size.height() + 1), size.width(), size.height())
        popup.show()
