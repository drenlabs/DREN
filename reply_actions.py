# SPDX-License-Identifier: GPL-3.0-only
"""Inline model activity and reply actions for Chat and Swarm."""
from bisect import bisect_left, bisect_right
from time import monotonic

from PySide6.QtCore import QEvent, QObject, QPoint, QRectF, QTimer, Qt, QVariantAnimation, QEasingCurve
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen, QTextCursor
from PySide6.QtWidgets import QAbstractButton, QApplication, QTextEdit, QWidget

from glass_theme import _mix, surface_colors, theme
from popup_widgets import GlassMenu
from reply_speech import reply_speech


class ThinkingShine(QObject):
    """Color only live status glyphs, without editing or reflowing the transcript."""
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.labels = []
        self.timer = QTimer(self, interval=40)
        self.timer.timeout.connect(self.refresh)
        self.phase = 0.
        self.last = monotonic()
        theme().changed.connect(self.refresh)

    def set_labels(self, labels):
        if not self.labels and not labels:
            return
        self.labels = labels
        if labels:
            self.refresh()
        else:
            self.timer.stop()
            self.view.setExtraSelections([])

    def _stops(self, animate):
        pink, purple = "#ff80cd", "#c09eff"
        if not animate:
            return [(0., QColor(pink)), (1., QColor(purple))]
        # A soft highlight passes fully off both ends before the loop repeats.
        center = 1.7 * self.phase - .35
        stops = []
        for x in (0., center - .32, center, center + .32, 1.):
            if 0 <= x <= 1:
                intensity = max(0., 1. - abs(x - center) / .32)
                stops.append((x, QColor(_mix(_mix(pink, purple, x), "#fff8ff", intensity))))
        return stops

    def refresh(self):
        if not self.labels:
            return
        viewport = self.view.viewport()
        if not viewport.isVisible() or self.view.window().isMinimized():
            self.timer.stop()
            return
        style = theme()
        animate = style.motion and style.intensity > 0
        now = monotonic()
        if animate:
            speed = min(1., .55 * (style.speed / .045) ** .5)
            self.phase = (self.phase + min(.1, now - self.last) * speed) % 1
        self.last = now
        selections = []
        stops = self._stops(animate)
        for label in self.labels:
            cursor = QTextCursor(label)
            cursor.setPosition(label.selectionStart())
            start = self.view.cursorRect(cursor)
            if not viewport.rect().intersects(start):
                continue
            end = self.view.cursorRect(label)
            width = max(1, end.x() - start.x())
            x = start.x() + self.view.horizontalScrollBar().value()
            gradient = QLinearGradient(x, 0, x + width, 0)
            gradient.setStops(stops)
            selection = QTextEdit.ExtraSelection()
            selection.cursor = label
            selection.format.setForeground(QBrush(gradient))
            selections.append(selection)
        self.view.setExtraSelections(selections)
        if animate and selections:
            if not self.timer.isActive():
                self.timer.start()
        else:
            self.timer.stop()


class _Button(QAbstractButton):
    def __init__(self, row, column, label):
        super().__init__(row)
        self.setGeometry(column * 34, 0, 32, 32)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.label(label)

    def label(self, text):
        self.setText(text)
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.update()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & ~Qt.KeypadModifier):
            if not event.isAutoRepeat():
                self.click()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        colors = surface_colors(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        row = self.parentWidget()
        reveal = min(1., max(0., row.reveal * 1.4 - self.x() / 170.))
        painter.setOpacity(reveal * (1 if self.isEnabled() else .35))
        painter.translate(16, 16 + 6 * (1 - reveal))
        painter.scale(.83 + .17 * reveal, .83 + .17 * reveal)
        hover = self.isEnabled() and (self.underMouse() or self.hasFocus() or self.isDown())
        action = self.text()
        active = action in ("Copied", "Stop reading")
        ink = QColor(colors["accent" if active else "ink" if hover else "muted"])
        if not active and not hover and row.reveal < 1:
            glow = QColor("#ff66c4") if self.x() == 0 else QColor("#bf96ff")
            ink = QColor.fromRgbF(*(a + (b-a) * reveal for a, b in zip(glow.getRgbF(), ink.getRgbF())))
        if hover:
            fill = QColor(colors["accent"])
            fill.setAlpha(70 if self.isDown() else 35)
            rim = QColor(ink)
            rim.setAlpha(160 if self.hasFocus() else 45)
            painter.setPen(QPen(rim, 1))
            painter.setBrush(fill)
            painter.drawEllipse(QRectF(-15, -15, 30, 30))
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(ink, 1.65, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if action == "Copy":
            painter.drawRoundedRect(QRectF(-3.5, -3.5, 11, 11), 2.5, 2.5)
            path = QPainterPath()
            path.moveTo(-6.5, 3)
            path.quadTo(-8, 2.5, -8, .5)
            path.lineTo(-8, -5.5)
            path.quadTo(-8, -8, -5.5, -8)
            path.lineTo(.5, -8)
            path.quadTo(2.5, -8, 3, -6.5)
            painter.drawPath(path)
        elif action == "Copied":
            painter.drawLine(-7, 0, -2, 5)
            painter.drawLine(-2, 5, 7, -5)
        elif action == "Read aloud":
            speaker = QPainterPath()
            speaker.moveTo(-8, -3)
            for x, y in ((-5, -3), (-.5, -7), (-.5, 7), (-5, 3), (-8, 3)):
                speaker.lineTo(x, y)
            speaker.closeSubpath()
            for x, h in ((3, 3), (6, 5.5)):
                speaker.moveTo(x, -h)
                speaker.quadTo(x + h * .7, 0, x, h)
            painter.drawPath(speaker)
        else:
            painter.setPen(Qt.NoPen)
            painter.setBrush(ink)
            if action == "Stop reading":
                painter.drawRoundedRect(QRectF(-6, -6, 12, 12), 2, 2)
            else:
                for x in (-6, 0, 6):
                    painter.drawEllipse(QRectF(x - 1.55, -1.55, 3.1, 3.1))


class _Row(QWidget):
    def __init__(self, actions, index):
        super().__init__(actions.view.viewport())
        self.setFixedSize(100, 32)
        self.setAccessibleName(f"Reply {index + 1} actions")
        self.reveal = 1.
        self.copy = _Button(self, 0, "Copy")
        self.speak = _Button(self, 1, "Read aloud")
        self.more = _Button(self, 2, "More actions")
        self.copy.clicked.connect(lambda: actions.copy(index))
        self.speak.clicked.connect(lambda: actions.speak(index))
        self.more.clicked.connect(lambda: actions.open_menu(index))
        self.reset = QTimer(self, singleShot=True, interval=1400)
        self.reset.timeout.connect(lambda: self.copy.label("Copy"))

    def present(self):
        if not (self.isVisible() and theme().motion and theme().intensity > 0):
            return
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(360)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        self.animation.setStartValue(0.)
        self.animation.setEndValue(1.)
        self.animation.valueChanged.connect(self._progress)
        self._progress(0.)
        self.animation.start()

    def _progress(self, value):
        self.reveal = value
        for button in (self.copy, self.speak, self.more):
            button.update()


class _JumpToReply(QAbstractButton):
    """Let someone reading an earlier message return without stealing their scroll."""
    def __init__(self, view):
        super().__init__(view.viewport())
        self.view = view
        self.setAccessibleName("Jump to latest reply")
        self.setToolTip(self.accessibleName())
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(36, 36)
        self.setFocusPolicy(Qt.StrongFocus)
        self.clicked.connect(self.jump)
        self.hide()

    def jump(self):
        bar = self.view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def paintEvent(self, event):
        colors = surface_colors(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QColor(29, 18, 53, 240))
        painter.setPen(QPen(QColor(colors["accent"]) if self.hasFocus() or self.underMouse()
                            else QColor(218, 200, 255, 120), 1))
        painter.drawEllipse(QRectF(1, 1, 34, 34))
        painter.setPen(QPen(QColor("#fff7ff"), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawLine(18, 11, 18, 25)
        painter.drawLine(12, 19, 18, 25)
        painter.drawLine(24, 19, 18, 25)
        painter.end()


class ReplyActions(QObject):
    """Anchor native buttons to document blocks, creating only visible rows."""
    def __init__(self, page, view, options, error):
        super().__init__(page)
        self.page, self.view, self.options, self.error = page, view, options, error
        self.thinking = ThinkingShine(view)
        self.rows, self.items, self.blocks = {}, {}, {}
        self._anchors = []
        self.below = set()
        self.menu = None
        self.jump_button = _JumpToReply(view)
        self._layout = QTimer(self, singleShot=True)
        self._layout.timeout.connect(self.reposition)
        view.viewport().installEventFilter(self)
        view.verticalScrollBar().valueChanged.connect(self._schedule)
        view.horizontalScrollBar().valueChanged.connect(self._schedule)
        view.document().documentLayout().documentSizeChanged.connect(self._schedule)
        self.voice = reply_speech()
        self.voice.changed.connect(self._refresh_voice)
        self.voice.failed.connect(self._failed)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Resize, QEvent.Show):
            self._schedule()
        elif event.type() == QEvent.Hide:
            self.thinking.timer.stop()
        return False

    def _schedule(self, *_):
        # setHtml can invalidate all previous anchors mid-layout.
        self._layout.start(0)

    def reserve_space(self, blocks, below):
        """No speed caption? Reserve a margin instead of adding text to copies."""
        self.below = below
        document = self.view.document()
        root = document.rootFrame()
        bottom = document.documentMargin()
        edit = QTextCursor(document)
        edit.beginEditBlock()
        for index in below:
            block = blocks.get(index)
            if block is None:
                continue
            if not block.next().isValid():
                bottom += 40
            else:
                fmt = block.blockFormat()
                fmt.setBottomMargin(54)
                QTextCursor(block).setBlockFormat(fmt)
        frame = root.frameFormat()
        if frame.bottomMargin() != bottom:
            frame.setBottomMargin(bottom)
            root.setFrameFormat(frame)
        edit.endEditBlock()

    def set_items(self, items, blocks):
        if self.items != items:
            if self.menu is not None:
                self.menu.close()
            for index, (key, text) in self.items.items():
                if items.get(index) != (key, text):
                    self._remove(index)
                    if self.voice.is_playing(self.page, key):
                        self.stop()
        self.items, self.blocks = items, blocks
        self._anchors = [(block.blockNumber(), index) for index, block in blocks.items()]
        self.reposition()

    def _remove(self, index):
        row = self.rows.pop(index, None)
        if row is not None:
            row.hide()
            row.deleteLater()

    def reposition(self):
        self.thinking.refresh()
        viewport = self.view.viewport()
        margin = round(self.view.document().documentMargin())
        x = margin - self.view.horizontalScrollBar().value()
        # A stream can change document height on every line. Never measure
        # every previous answer on each update or scroll event.
        candidates = self._anchors
        if len(candidates) > 12:
            top = self.view.cursorForPosition(QPoint(0, 0)).blockNumber()
            bottom = self.view.cursorForPosition(viewport.rect().bottomLeft()).blockNumber()
            lo = max(0, bisect_left(candidates, (top,)) - 1)
            hi = bisect_right(candidates, (bottom + 1,)) + 1
            candidates = candidates[lo:hi]
        obsolete = set(self.rows)
        for _, index in candidates:
            block = self.blocks.get(index)
            if index not in self.items or block is None or not block.isValid():
                continue
            cursor = QTextCursor(block)
            if index in self.below:
                cursor.movePosition(QTextCursor.EndOfBlock)
                y = self.view.cursorRect(cursor).bottom() + 8
            else:
                y = self.view.cursorRect(cursor).center().y() - 15
            if y + 32 <= 0 or y >= viewport.height():
                continue
            obsolete.discard(index)
            if index not in self.rows:
                row = self.rows[index] = _Row(self, index)
                enabled = bool(self.items[index][1].strip())
                row.copy.setEnabled(enabled)
                row.speak.setEnabled(enabled)
                self._set_voice_label(index, row)
            row = self.rows[index]
            row.move(x, y)
            row.show()
        for index in obsolete:
            self._remove(index)
        scroll = self.view.verticalScrollBar()
        show = bool(self.items and scroll.maximum() - scroll.value() > 72 and viewport.height() > 93)
        self.jump_button.setVisible(show)
        if show:
            self.jump_button.move((viewport.width()-36)//2, viewport.height()-48)
            self.jump_button.raise_()

    def turn_finished(self, composer, *, current=True):
        """Only an actual terminal answer signals completion, never a history redraw."""
        window = self.page.window()
        if not window.isActiveWindow():
            QApplication.alert(window, 5000)
        if not current or not self.view.isVisible() or not self.items:
            return
        last = next(reversed(self.items))
        row = self.rows.get(last)
        if row:
            row.present()
        # A click on Send/Stop may leave focus on a hidden button. Respect
        # active selections, menus and anyone who moved on to another panel.
        focus = QApplication.focusWidget()
        if (window.isActiveWindow() and not self.view.textCursor().hasSelection()
                and (focus is None or not focus.isVisible() or focus is self.page)
                and composer.isVisible() and composer.isEnabled() and not composer.isReadOnly()):
            composer.setFocus(Qt.OtherFocusReason)

    def copy(self, index):
        if index not in self.items:
            return
        QApplication.clipboard().setText(self.items[index][1])
        row = self.rows.get(index)
        if row is not None:
            row.copy.label("Copied")
            row.reset.start()

    def speak(self, index):
        if index in self.items:
            self.voice.toggle(self.page, *self.items[index])

    def stop(self):
        self.voice.stop(self.page)

    def _set_voice_label(self, index, row):
        playing = self.voice.is_playing(self.page, self.items[index][0])
        row.speak.label("Stop reading" if playing else "Read aloud")

    def _refresh_voice(self):
        for index, row in self.rows.items():
            self._set_voice_label(index, row)

    def _failed(self, message):
        if self.voice.requested_by(self.page):
            self.error(message)

    def open_menu(self, index):
        if index not in self.rows:
            return
        if self.menu is not None:
            self.menu.close()
        button = self.rows[index].more
        menu = self.menu = GlassMenu(self.view, lift=True)
        self.options(menu, index)
        menu.aboutToHide.connect(self._dismiss)
        menu.popup(button.mapToGlobal(QPoint(0, button.height() + 4)))

    def _dismiss(self):
        menu = self.sender()
        if menu is self.menu:
            self.menu = None
        menu.deleteLater()
