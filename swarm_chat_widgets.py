# SPDX-License-Identifier: GPL-3.0-only
"""Goal entry and selectable outgoing messages in the swarm conversation."""
from PySide6.QtCore import QEasingCurve, QPoint, QPointF, QRect, QRectF, QSize, Qt, QUrl, QVariantAnimation, Signal
from PySide6.QtGui import (
    QColor, QFontMetricsF, QIcon, QLinearGradient, QPainter, QPainterPath, QPen,
    QPixmap, QRegion, QTextCursor, QTextDocument,
)
from PySide6.QtWidgets import QGraphicsEffect, QPlainTextEdit, QTextBrowser, QToolButton

from glass_theme import PINK, _alpha, _mix, surface_colors, theme
from sidebar_widgets import _paint_symbol


def _paint_swarm_mark(painter, side, color):
    """Fit the three arrow outlines from the original artwork to a square."""
    path = QPainterPath()
    for arrow in (
        ((344, 454), (779, 334), (1165, 222), (866, 556), (661, 688), (813, 448)),
        ((102, 655), (432, 558), (703, 485), (549, 707), (326, 867), (465, 649)),
        ((438, 816), (665, 731), (914, 664), (748, 875), (548, 1017), (682, 811)),
    ):
        path.moveTo(*arrow[0])
        for point in arrow[1:]:
            path.lineTo(*point)
        path.closeSubpath()
    bounds = path.boundingRect()
    scale = side / bounds.width()
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.translate(side / 2, side / 2)
    painter.scale(scale, scale)
    painter.translate(-bounds.center())
    painter.fillPath(path, color)
    painter.restore()


def swarm_icon() -> QIcon:
    """Return the pink Agent Swarm mark on a transparent background."""
    image = QPixmap(192, 192)
    image.fill(Qt.transparent)
    with QPainter(image) as painter:
        _paint_swarm_mark(painter, image.width(), QColor(PINK))
    return QIcon(image)


class SwarmIconButton(QToolButton):
    """A compact composer control with navigation glyphs and the Agent Swarm mark."""

    def __init__(self, glyph, name, *, primary=False, menu=False, circular_action=False, parent=None):
        super().__init__(parent)
        self.glyph = glyph
        self.primary = primary
        self.circular_action = circular_action
        self.with_menu = menu
        self.emphasized = False
        self.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(47 if menu else 36, 36)
        self.setIconSize(QSize(32 if menu else 22, 22))
        if menu:
            self.setPopupMode(QToolButton.InstantPopup)
        theme().changed.connect(self._update_appearance)
        self._update_appearance()

    def set_glyph(self, glyph):
        if self.glyph != glyph:
            self.glyph = glyph
            self._update_appearance()

    def set_emphasized(self, emphasized):
        if self.emphasized != emphasized:
            self.emphasized = emphasized
            self._update_appearance()

    def _update_appearance(self):
        c = surface_colors(self)
        filled = self.primary or self.emphasized
        base = c['selection'] if filled else 'transparent'
        border = c['line'] if filled else 'transparent'
        if self.glyph == "access_warning":
            base, border = "rgba(245,122,175,14)", "rgba(255,170,204,66)"
        if self.circular_action:
            self.setStyleSheet("QToolButton { background: transparent; border: none; padding: 0; }")
        else:
            self.setStyleSheet(f"""
                QToolButton {{background: {base}; border: 1px solid {border}; border-radius: 14px; padding: 0;}}
                QToolButton:hover, QToolButton:checked, QToolButton:pressed, QToolButton::menu-button:pressed {{
                    background: {c['raised']}; border: 1px solid {c['line']}; }}
                QToolButton:focus {{border: 2px solid {c['accent']};}}
                QToolButton:disabled {{background: transparent; border-color: transparent;}}
                QToolButton::menu-indicator {{image: none; width: 0; height: 0;}}
            """)
        icon = QIcon()
        for mode, key in ((QIcon.Normal, 'ink'), (QIcon.Disabled, 'quiet')):
            size = self.iconSize()
            image = QPixmap(size * 3)
            image.setDevicePixelRatio(3)
            image.fill(Qt.transparent)
            painter = QPainter(image)
            painter.setRenderHint(QPainter.Antialiasing)
            ink = QColor(c["field"] if self.circular_action and mode == QIcon.Normal else c[key])
            if self.glyph == "access_warning":
                from access_confirm import paint_access_warning
                painter.translate((size.width() - 22) / 2, 0)
                paint_access_warning(painter)
            elif self.glyph in ("chat", "shield", "tune", "refresh"):
                _paint_symbol(painter, self.glyph, QRectF(0, 0, 22, 22), ink)
            elif self.glyph == "swarm":
                _paint_swarm_mark(painter, 22, QColor(PINK) if mode == QIcon.Normal else ink)
            else:
                painter.setPen(QPen(ink, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                if self.glyph == "plus":
                    painter.drawLine(QPointF(4, 11), QPointF(18, 11))
                    painter.drawLine(QPointF(11, 4), QPointF(11, 18))
                elif self.glyph == "browser":
                    painter.drawEllipse(QRectF(2.5, 2.5, 17, 17))
                    painter.drawEllipse(QRectF(7.2, 2.5, 7.6, 17))
                    painter.drawLine(QPointF(3, 11), QPointF(19, 11))
                elif self.glyph == "send":
                    painter.drawLine(QPointF(11, 18), QPointF(11, 4))
                    painter.drawPolyline([QPointF(5, 10), QPointF(11, 4), QPointF(17, 10)])
                elif self.glyph == "stop":
                    painter.setBrush(ink)
                    painter.setPen(Qt.NoPen)
                    painter.drawRoundedRect(QRectF(5, 5, 12, 12), 2, 2)
                elif self.glyph == "image":
                    painter.drawRoundedRect(QRectF(2.5, 3.5, 17, 15), 3, 3)
                    painter.drawEllipse(QPointF(8, 8), 1.5, 1.5)
                    painter.drawPolyline([QPointF(3.5, 16), QPointF(8, 12), QPointF(11, 14),
                                          QPointF(15, 9.5), QPointF(19, 13.5)])
                elif self.glyph == "minimize":
                    painter.drawLine(QPointF(5, 12), QPointF(17, 12))
                elif self.glyph == "workspace":
                    painter.drawRoundedRect(QRectF(2.5, 4, 17, 14), 3, 3)
                    painter.drawLine(QPointF(13, 4), QPointF(13, 18))
                elif self.glyph == "expand":
                    for corner, inset in ((4, 10), (18, 12)):
                        painter.drawPolyline([QPointF(corner, inset), QPointF(corner, corner),
                                              QPointF(inset, corner)])
                        painter.drawLine(QPointF(corner, corner), QPointF(inset, inset))
                elif self.glyph == "remove":
                    painter.drawLine(QPointF(6, 6), QPointF(16, 16))
                    painter.drawLine(QPointF(16, 6), QPointF(6, 16))
            if self.with_menu and self.glyph != "access_warning":
                painter.setPen(QPen(ink, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                painter.drawPolyline([QPointF(23, 10), QPointF(26.5, 13.5), QPointF(30, 10)])
            painter.end()
            icon.addPixmap(image, mode)
        self.setIcon(icon)

    def paintEvent(self, event):
        if not self.circular_action:
            super().paintEvent(event)
            return
        colors = surface_colors(self)
        diameter = min(self.width(), self.height()) - 3
        disk = QRectF(0, 0, diameter, diameter)
        disk.moveCenter(QRectF(self.rect()).center())
        tint = _mix(colors["ink"], colors["accent"], theme().intensity * .26)
        top = colors["tint"] if self.isDown() else colors["ink"]
        bottom = colors["ink"] if self.underMouse() else tint
        enabled = self.isEnabled()
        light = QLinearGradient(disk.topLeft(), disk.bottomRight())
        light.setColorAt(0, _alpha(top, 255 if enabled else 40))
        light.setColorAt(1, _alpha(bottom, 255 if enabled else 24))
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setBrush(light)
            painter.setPen(QPen(_alpha(colors["accent"] if self.hasFocus() else colors["ink"],
                                       240 if enabled else 65), 2 if self.hasFocus() else 1))
            painter.drawEllipse(disk)
            glyph = QRect(QPoint(), self.iconSize())
            glyph.moveCenter(self.rect().center())
            self.icon().paint(painter, glyph, Qt.AlignCenter, QIcon.Normal if enabled else QIcon.Disabled)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not event.isAutoRepeat():
            if self.menu():
                self.showMenu()
            else:
                self.click()
            event.accept()
            return
        super().keyPressEvent(event)


class GoalComposer(QPlainTextEdit):
    send_requested = Signal()

    def __init__(self):
        super().__init__()
        self.composing = False

    def inputMethodEvent(self, event):
        self.composing = bool(event.preeditString())
        super().inputMethodEvent(event)

    def keyPressEvent(self, event):
        modifiers = event.modifiers() & ~Qt.KeypadModifier
        if (event.key() in (Qt.Key_Return, Qt.Key_Enter) and not self.composing
                and modifiers in (Qt.NoModifier, Qt.ControlModifier)):
            event.accept()
            if not self.isReadOnly() and not event.isAutoRepeat():
                self.send_requested.emit()
            return
        super().keyPressEvent(event)


class _BubblePop(QGraphicsEffect):
    """Composite just the new bubble. Other text, focus and scroll positions stay put."""

    def __init__(self, transcript):
        super().__init__(transcript.viewport())
        self.transcript = transcript
        self.run_number = None
        self.motion = QVariantAnimation(self)
        self.motion.setStartValue(0.)
        self.motion.setEndValue(1.)
        self.motion.setDuration(270)
        curve = QEasingCurve(QEasingCurve.OutBack)
        curve.setOvershoot(1.15)
        self.motion.setEasingCurve(curve)
        self.motion.valueChanged.connect(self.update)
        self.motion.finished.connect(self.stop)
        self.setEnabled(False)

    def play(self, run_number):
        self.stop()
        if (run_number in self.transcript.bubbles and self.transcript.isVisible()
                and theme().motion and theme().intensity > 0):
            self.run_number = run_number
            self.setEnabled(True)
            self.motion.start()

    def stop(self):
        self.motion.stop()
        self.run_number = None
        self.setEnabled(False)

    def draw(self, painter):
        area = self.transcript.bubble_rect(self.run_number).adjusted(-1, -1, 1, 1)
        if self.run_number not in self.transcript.bubbles or not area.intersects(self.transcript.viewport().rect()):
            self.drawSource(painter)
            return
        offset = QPoint()
        source = self.sourcePixmap(Qt.LogicalCoordinates, offset, QGraphicsEffect.NoPad)
        rectangle = area.toAlignedRect()
        painter.save()
        outside = QRegion(self.transcript.viewport().rect()).subtracted(QRegion(rectangle))
        painter.setClipRegion(outside, Qt.IntersectClip)
        painter.drawPixmap(offset, source)
        painter.restore()

        progress = self.motion.currentValue()
        scale = 0.83 + 0.17 * progress
        painter.save()
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.translate(area.bottomRight())
        painter.scale(scale, scale)
        painter.translate(-area.bottomRight())
        painter.setClipRect(rectangle, Qt.IntersectClip)
        painter.setOpacity(min(1., 0.76 + 0.24 * progress))
        painter.drawPixmap(offset, source)
        painter.restore()


class GoalTranscript(QTextBrowser):
    def __init__(self):
        super().__init__()
        self.bubbles = {}
        self.busy_labels = []
        self.reply_blocks = {}
        self.command_blocks = {}
        self.thought_blocks = {}
        self.thought_text = {}
        self.answer_blocks = {}
        self.answer_text = {}
        self.answer_styles = {}
        self._first_show = True
        self.pop = _BubblePop(self)
        self.viewport().setGraphicsEffect(self.pop)
        theme().changed.connect(self._appearance_changed)

    def _appearance_changed(self):
        if not theme().motion or theme().intensity <= 0:
            self.pop.stop()
        self.viewport().update()

    def showEvent(self, event):
        super().showEvent(event)
        # Restored history can be laid out before Qt knows the viewport
        # height. Follow it once, then respect the reader's position.
        if self._first_show:
            self._first_show = False
            scroll = self.verticalScrollBar()
            scroll.setValue(scroll.maximum())

    def hideEvent(self, event):
        self.pop.stop()
        super().hideEvent(event)

    def keyPressEvent(self, event):
        # Rebuilding a paragraph clears Qt's internal focused-link marker. Keep the
        # same disclosure usable from the keyboard after it has been toggled.
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and not (event.modifiers() & ~Qt.KeypadModifier):
            href = self.textCursor().charFormat().anchorHref()
            if href.startswith(("trace:", "receipt:")):
                self.anchorClicked.emit(QUrl(href))
                event.accept()
                return
        super().keyPressEvent(event)

    def set_goals_html(self, markup):
        self.bubbles.clear()
        self.busy_labels.clear()
        self.reply_blocks.clear()
        self.thought_blocks.clear()
        self.command_blocks.clear()
        self.thought_text.clear()
        self.answer_blocks.clear()
        self.answer_text.clear()
        self.answer_styles.clear()
        if not markup:
            self.clear()
            return
        self.setHtml(markup)
        metrics = QFontMetricsF(self.document().defaultFont())
        block = self.document().begin()
        while block.isValid():
            first = block.begin()
            if not first.atEnd():
                fragment = first.fragment()
                for name in fragment.charFormat().anchorNames():
                    if name.startswith("busy-"):
                        word = name.removeprefix("busy-")
                        end = block.position() + block.length() - 1
                        label = self.document().find(word, end, QTextDocument.FindBackward)
                        if not label.isNull() and label.block() == block:
                            self.busy_labels.append(label)
                    elif name.startswith("thought-"):
                        self.thought_blocks[name] = block
                    elif name.startswith("answer-"):
                        self.answer_blocks[name] = block
                    elif name.startswith("reply-actions-"):
                        self.reply_blocks[int(name.removeprefix("reply-actions-"))] = block
                    elif name.startswith("receipt-"):
                        self.command_blocks[name] = block
                    elif name.startswith("sent-goal-"):
                        width = max((metrics.horizontalAdvance(s) for s in block.text().splitlines()), default=0)
                        self.bubbles[int(name[10:])] = (block, width)
            block = block.next()
        self._fit_bubbles()

    def save_reading_position(self, rebuild):
        """Track the text being read while another worker writes above it."""
        scroll = self.verticalScrollBar()
        old_scroll = scroll.value()
        selection = self.textCursor()
        selected = selection.hasSelection()
        backwards = selection.anchor() > selection.position()
        start = QTextCursor(selection)
        start.setPosition(selection.selectionStart())
        end = QTextCursor(selection)
        end.setPosition(selection.selectionEnd())
        # Selecting the last word shouldn't also select every future token.
        end.setKeepPositionOnInsert(True)
        visible = selected and 0 <= self.cursorRect(start).top() < self.viewport().height()
        pin = start if visible else self.cursorForPosition(QPoint(1, 1))
        top = self.cursorRect(pin).top()
        if rebuild:
            # A role finishing can change line breaks and remove Markdown
            # delimiters. Character offsets alone would highlight other text.
            if not selected:
                selection = QTextCursor(pin)
                selection.movePosition(QTextCursor.EndOfLine, QTextCursor.KeepAnchor)
            anchor = selection.selectionStart()
            text = selection.selectedText().replace('\u2028', '\n').replace('\u2029', '\n').replace('\xa0', ' ')

        def restore():
            if rebuild:
                match = self._nearest_text(anchor, text)
                if not match:
                    scroll.setValue(old_scroll)
                    return
                start.setPosition(match[0])
                end.setPosition(match[1])
            cursor = self.textCursor()
            if selected and (rebuild or cursor.selectionEnd() != end.position()):
                cursor.setPosition(end.position() if backwards else start.position())
                cursor.setPosition(start.position() if backwards else end.position(), QTextCursor.KeepAnchor)
                self.setTextCursor(cursor)
            if rebuild and selected and not visible:
                scroll.setValue(old_scroll)
            else:
                current = self.cursorRect(start if rebuild else pin).top()
                scroll.setValue(scroll.value() + current - top)

        return restore

    def _nearest_text(self, anchor, text):
        # Qt uses UTF-16 positions. A selection may span paragraphs and contain
        # emoji, so neither a Python string index nor a single Qt find suffices.
        whole = self.toPlainText().encode('utf-16-le')
        query = text.encode('utf-16-le')
        left = whole.rfind(query, 0, 2 * anchor + len(query))
        right = whole.find(query, 2 * anchor)
        matches = [i for i in (left, right) if i >= 0 and i % 2 == 0]
        if query and matches:
            pos = min(matches, key=lambda i: abs(i - 2 * anchor)) // 2
            return pos, pos + len(query) // 2
        return None

    def update_streams(self, thoughts, answers):
        # One layout pass even if several workers published together.
        edit = QTextCursor(self.document())
        edit.beginEditBlock()
        try:
            self._write_blocks(thoughts, self.thought_blocks, self.thought_text)
            self._write_blocks(answers, self.answer_blocks, self.answer_text, self.answer_styles)
        finally:
            edit.endEditBlock()

    @staticmethod
    def _write_blocks(values, blocks, cache, styles=None):
        for key, text in values.items():
            previous = cache.get(key)
            if previous == text:
                continue
            block = blocks.get(key)
            if block is None or not block.isValid():
                continue
            cursor = QTextCursor(block)
            if previous and text.startswith(previous):
                cursor.movePosition(QTextCursor.EndOfBlock)
                changed = text[len(previous):]
                if styles is None and previous.endswith('\r') and changed.startswith('\n'):
                    changed = changed[1:]
            else:
                cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
                changed = text
            # Keep multiline text in its own paragraph, even if CRLF spans two packets.
            if styles is None:
                cursor.insertText(changed.replace('\r\n', '\n').replace('\r', '\n').replace('\n', '\u2028').replace('\u2029', '\u2028'))
            else:
                from reply_markup import LiveBlocks
                if not previous or not text.startswith(previous) or key not in styles:
                    cursor.removeSelectedText()
                    styles[key] = LiveBlocks(cursor.charFormat(), theme().zoom_percent, newline="\u2028")
                styles[key].write(cursor, changed)
            cache[key] = text

    def _fit_bubbles(self):
        available = self.viewport().width() - 2 * self.document().documentMargin()
        if available <= 28:
            return
        for block, natural in self.bubbles.values():
            if block.isValid():
                fmt = block.blockFormat()
                left = max(available * 0.20, available - 13 - natural - 2)
                if abs(fmt.leftMargin() - left) >= 0.5 or fmt.rightMargin() != 13:
                    fmt.setLeftMargin(left)
                    fmt.setRightMargin(13)
                    QTextCursor(block).setBlockFormat(fmt)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_bubbles()

    def bubble_rect(self, run_number):
        if run_number not in self.bubbles:
            return QRectF()
        block = self.bubbles[run_number][0]
        if not block.isValid() or not block.layout().lineCount():
            return QRectF()
        # Document geometry stays independent of the paragraph's writing direction.
        origin = self.document().documentLayout().blockBoundingRect(block).topLeft()
        x = origin.x() + block.blockFormat().leftMargin() - 12 - self.horizontalScrollBar().value()
        top = origin.y() - 6 - self.verticalScrollBar().value()
        right = self.viewport().width() - self.document().documentMargin()
        return QRectF(x, top, right - x, block.layout().boundingRect().height() + 12)

    def paintEvent(self, event):
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.Antialiasing)
        colors = surface_colors(self)
        intensity = theme().intensity
        rail = QColor(colors['secondary'])
        rail.setAlpha(125)
        for block in self.thought_blocks.values():
            if not block.isValid():
                continue
            start = self.cursorRect(QTextCursor(block))
            rect = QRectF(start.x() - 8, start.y() + 2, 2, max(3, block.layout().boundingRect().height() - 4))
            if rect.intersects(event.rect()):
                painter.setPen(Qt.NoPen)
                painter.setBrush(rail)
                painter.drawRoundedRect(rect, 1, 1)
        for block in self.command_blocks.values():
            if not block.isValid():
                continue
            origin = self.document().documentLayout().blockBoundingRect(block).topLeft()
            x = origin.x() + block.blockFormat().leftMargin() - 12 - self.horizontalScrollBar().value()
            y = origin.y() - 5 - self.verticalScrollBar().value()
            width = self.viewport().width() - self.document().documentMargin() - x
            rect = QRectF(x, y, width, block.layout().boundingRect().height() + 10)
            if rect.intersects(event.rect()):
                fill = QColor(colors['field'])
                fill.setAlpha(195)
                rim = QColor(colors['muted'])
                rim.setAlpha(55)
                painter.setPen(QPen(rim, 1))
                painter.setBrush(fill)
                painter.drawRoundedRect(rect.adjusted(.5, .5, -.5, -.5), 9, 9)
        for number in self.bubbles:
            rect = self.bubble_rect(number)
            if not rect.intersects(event.rect()):
                continue
            fill = QLinearGradient(rect.topLeft(), rect.bottomRight())
            for pos, key, opacity in ((0., "accent", .12 + .22 * intensity), (.42, "selection", .53),
                                      (1., "raised", .76)):
                color = QColor(colors[key])
                color.setAlphaF(opacity)
                fill.setColorAt(pos, color)
            rim = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            for pos, alpha in ((0., .35 + .33 * intensity), (.48, .22), (1., .31)):
                edge = QColor(colors["tint"])
                edge.setAlphaF(alpha)
                rim.setColorAt(pos, edge)
            painter.setBrush(fill)
            painter.setPen(QPen(rim, 1))
            radius = min(17, rect.height() / 2)
            painter.drawRoundedRect(rect.adjusted(.5, .5, -.5, -.5), radius, radius)
        painter.end()
        super().paintEvent(event)
