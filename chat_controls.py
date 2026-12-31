# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Direct chat controls, separate from model-training and architecture tools."""
from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLineEdit, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QStyleOptionMenuItem, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)

from widgets import label, number_box
from popup_widgets import GlassDialog, GlassMenu
from glass_theme import _rgba, theme
from motion_widgets import draw_glass_selection, selection_motion


def chat_model_title(tag):
    profile = tag.get("api_profile", {})
    if profile.get("provider") == "chatgpt":
        if profile.get("model") == "default":
            return "ChatGPT default"
        return profile.get("model_display_name") or profile.get("model") or "ChatGPT"
    if profile.get("name"):
        return profile["name"]
    name = tag.get("name") or ""
    if tag.get("backend") == "local" or tag.get("path"):
        return name.removesuffix(" · local")
    return name


class ChatModelMenu(GlassMenu):
    """A composer-anchored native menu with provider sections and optional search."""

    def __init__(self, parent):
        super().__init__(parent, anchored=True)
        self.setAccessibleName("Select model")
        self.setTitle("Select model")
        self.setToolTipsVisible(True)
        self.search = None
        self.empty = None
        self.setFixedWidth(286)
        self._anchor = None
        self._layout_timer = QTimer(self)
        self._layout_timer.setSingleShot(True)
        self._layout_timer.timeout.connect(self._position_open_menu)
        self.aboutToShow.connect(self._prepare_search)

    def _extra_style(self, c):
        return f"""
            QMenu#GlassMenu {{menu-scrollable: 1; padding: 6px;}}
            QMenu#GlassMenu::item {{padding: 6px 31px 6px 11px; margin: 0;}}
            QMenu#GlassMenu::separator {{height: 1px; margin: 5px 7px; background: {_rgba(c['tint'], 37)};}}
            QMenu#GlassMenu::scroller {{height: 15px;}}
            QLineEdit#ChatModelSearch {{
                background: {c['field']}; color: {c['ink']};
                border: 1px solid {_rgba(c['tint'], 58)}; border-radius: 8px;
                padding: 6px 9px; margin: 3px;
            }}"""

    def clear(self):
        self.search = None
        self.empty = None
        super().clear()

    def add_group(self, title):
        action = self.addAction(title)
        action.setData(("group", title))
        action.setEnabled(False)
        font = QFont(self.font())
        font.setPointSizeF(max(8., font.pointSizeF() - 1))
        font.setWeight(QFont.Medium)
        action.setFont(font)
        return action

    def add_model(self, title, callback, *, checked=False, enabled=True, key=None):
        action = self.addAction(key if key is not None else title)
        action.triggered.connect(lambda checked=False: callback())
        action.setData(("model", title))
        action.setToolTip(title)
        action.setCheckable(True)
        action.setChecked(checked)
        action.setEnabled(enabled)
        if self.isVisible() and self.search is None:
            self._layout_timer.start(0)
        return action

    def add_command(self, title, callback, *, enabled=True, icon="plus"):
        action = self.addAction(title)
        action.triggered.connect(lambda checked=False: callback())
        action.setData(("command", title, icon))
        action.setEnabled(enabled)
        return action

    def initStyleOption(self, option, action):
        super().initStyleOption(option, action)
        option.menuHasCheckableItems = False
        data = action.data()
        if isinstance(data, (tuple, list)) and len(data) >= 2:
            title = data[1].replace("&", "&&")
            option.text = option.fontMetrics.elidedText(title, Qt.ElideMiddle, max(120, self.width() - 62))
            option.checkType = QStyleOptionMenuItem.NotCheckable
            option.checked = False
            option.menuHasCheckableItems = False

    def _prepare_search(self):
        actions = self.actions()
        if self.search is None and sum(bool(a.data() and a.data()[0] == "model") for a in actions) > 8:
            self.search = QLineEdit()
            self.search.setObjectName("ChatModelSearch")
            self.search.setPlaceholderText("Search models")
            self.search.setAccessibleName("Search models")
            self.search.setClearButtonEnabled(True)
            self.search.installEventFilter(self)
            search_action = QWidgetAction(self)
            search_action.setDefaultWidget(self.search)
            self.insertAction(actions[0], search_action)
            self.empty = self.addAction("No matching models")
            self.empty.setEnabled(False)
            self.empty.setVisible(False)
            self.search.textChanged.connect(self._filter)

    def open_at(self, button):
        self._anchor = button
        if self.search:
            self.search.clear()
        self._prepare_search()
        self.setFixedWidth(min(button.screen().availableGeometry().width() - 14, 286))
        point = self._anchor_position()
        self.popup(point)
        self._layout_timer.start(0)
        if self.search is not None:
            self.search.setFocus(Qt.PopupFocusReason)

    def _anchor_position(self):
        button = self._anchor
        bounds = button.screen().availableGeometry().adjusted(7, 7, -7, -7)
        top = button.mapToGlobal(button.rect().topLeft())
        bottom = button.mapToGlobal(button.rect().bottomLeft())
        above = top.y() - bounds.top() - 6
        below = bounds.bottom() - bottom.y() - 6
        place_above = above >= below or self.sizeHint().height() <= above
        self.setMaximumHeight(max(50, above if place_above else below))
        height = min(self.maximumHeight(), self.sizeHint().height())
        left = min(max(top.x(), bounds.left()), bounds.right() - self.width() + 1)
        return QPoint(left, top.y() - height - 6 if place_above else bottom.y() + 6)

    def _position_open_menu(self):
        if not self.isVisible():
            return
        self._prepare_search()
        if self._anchor:
            self.move(self._anchor_position())
        elif isinstance(parent := self.parentWidget(), ChatModelMenu):
            screen = parent.screen().availableGeometry().adjusted(4, 4, -4, -4)
            self.setMaximumHeight(screen.height())
            parent_rect = parent.frameGeometry()
            row = parent.actionGeometry(self.menuAction())
            preferred_y = parent.mapToGlobal(row.topLeft()).y() - 7
            size = min(self.height(), screen.height())
            x = parent_rect.right() + 2
            if x + self.width() > screen.right():
                x = max(screen.left(), parent_rect.left() - self.width() - 2)
            self.move(x, max(screen.top(), min(preferred_y, screen.bottom() - size + 1)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_timer.start(0)

    def _filter(self, query):
        def search_text(value):
            # Model IDs use hyphens where people typically type spaces.
            return " ".join(value.casefold().replace("-", " ").replace("_", " ").split())

        query = search_text(query)
        self.setActiveAction(self.actions()[0])  # Bring the search field back into view after keyboard scrolling.
        group = None
        matches = 0
        for action in self.actions():
            data = action.data()
            if not data:
                continue
            if data[0] == "group":
                group = action
                group.setVisible(False)
            elif data[0] == "model":
                visible = (query in search_text(data[1]) or query in search_text(action.text())
                           or bool(group and query in search_text(group.text())))
                action.setVisible(visible)
                if visible:
                    matches += 1
                    if group is not None:
                        group.setVisible(True)
        self.empty.setVisible(matches == 0)

    def eventFilter(self, watched, event):
        if watched is getattr(self, "search", None) and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Down, Qt.Key_Up, Qt.Key_Enter, Qt.Key_Return):
                choices = [a for a in self.actions() if a.isVisible() and a.isEnabled() and a.isCheckable()]
                if choices:
                    action = choices[-1] if event.key() == Qt.Key_Up else choices[0]
                    self.setFocus(Qt.PopupFocusReason)
                    self.setActiveAction(action)
                    if event.key() in (Qt.Key_Enter, Qt.Key_Return):
                        self.keyPressEvent(event)
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        if self.search is not None and not self.search.hasFocus():
            if event.key() == Qt.Key_F and event.modifiers() == Qt.ControlModifier:
                self.setActiveAction(self.actions()[0])
                self.search.setFocus(Qt.ShortcutFocusReason)
                self.search.selectAll()
                event.accept()
                return
            if event.text().isprintable() and event.text().strip() and not (
                    event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)):
                self.setActiveAction(self.actions()[0])
                self.search.setFocus(Qt.OtherFocusReason)
                self.search.insert(event.text())
                event.accept()
                return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            for action in self.actions():
                data = action.data()
                if not data or not action.isVisible():
                    continue
                check = data[0] == "model" and action.isChecked()
                if not check and data[0] != "command":
                    continue
                box = self.actionGeometry(action)
                if not box.intersects(self.rect()) or self.actionAt(box.center()) != action:
                    continue
                center = QPointF(box.right() - 15, box.center().y())
                painter.save()
                painter.translate(center)
                ink = QColor(theme().colors["ink" if check else "muted"])
                if not action.isEnabled():
                    ink.setAlpha(90)
                painter.setPen(QPen(ink, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                if check:
                    painter.drawPolyline([QPointF(-4, 0), QPointF(-1, 3), QPointF(5, -4)])
                elif data[2] == "plus":
                    painter.drawLine(QPointF(-4, 0), QPointF(4, 0))
                    painter.drawLine(QPointF(0, -4), QPointF(0, 4))
                elif data[2] == "manage":
                    for x, y in ((-1.8, -2.6), (1.8, 2.6)):
                        painter.drawLine(QPointF(-5, y), QPointF(x - 1.7, y))
                        painter.drawLine(QPointF(x + 1.7, y), QPointF(5, y))
                        painter.drawEllipse(QPointF(x, y), 1.6, 1.6)
                else:
                    painter.drawEllipse(QPointF(0, -3), 2.2, 2.2)
                    painter.drawArc(QRectF(-4.5, 1, 9, 8), 0, 180 * 16)
                painter.restore()


class ComposerModelButton(QPushButton):
    """Keep native button actions while the glass and caption settle into a new model."""
    def __init__(self, parent=None):
        super().__init__("Add model", parent)
        self.setObjectName("Quiet")
        self.setAccessibleName("Chat model")
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._name = ""
        self._variant = self._summary = self._details = ""
        self._progress = 1.
        self._previous = QPixmap()
        self._from_width = 0
        self._keyboard_focus = False
        self.setFocusPolicy(Qt.StrongFocus)
        self._switch = selection_motion(self)
        self._switch.setStartValue(0.)
        self._switch.setEndValue(1.)
        self._switch.valueChanged.connect(self._advance)
        self._switch.finished.connect(self._settle)
        theme().changed.connect(self._appearance_changed)
        self.setToolTip("Select or add a chat model")
        self.setAccessibleDescription("Add a chat model")

    def set_variant(self, label, summary):
        self._variant, self._summary = label, summary
        self._sync_title()

    def _sync_title(self):
        description = self._name or "Add a chat model"
        if self._details:
            description += "\n" + self._details
        tooltip = f"Select model\n{description}" if self._name else description
        self.setToolTip(tooltip + ("\n" + self._summary if self._summary else ""))
        self.setAccessibleDescription(description)
        self.setAccessibleName(", ".join(filter(None, (self._name or "Add model", self._summary))))
        self.setText(" ".join(filter(None, (self._name or "Add model", self._variant))).replace("&", "&&"))
        self.updateGeometry()
        self.update()

    def set_model_name(self, name, switched, *, details=""):
        if name == self._name and details == self._details and not switched:
            return
        animate = switched and self.isVisible() and theme().motion and theme().intensity > 0
        self._switch.stop()
        if animate:
            # Retarget from the visible blend, including an interrupted previous switch.
            snapshot = QPixmap(self.size() * self.devicePixelRatioF())
            snapshot.setDevicePixelRatio(self.devicePixelRatioF())
            snapshot.fill(Qt.transparent)
            with QPainter(snapshot) as painter:
                self._draw_caption(painter)
            self._previous = snapshot
            self._from_width = self.width()
        self._name, self._details = name, details
        self._sync_title()
        if animate:
            self._advance(0.)
            self._switch.start()
        else:
            self._settle()

    def _advance(self, value):
        self._progress = float(value)
        self.updateGeometry()
        self.update()

    def _settle(self):
        self._switch.stop()
        self._previous = QPixmap()
        self._advance(1.)

    def _appearance_changed(self):
        if not theme().motion or theme().intensity <= 0:
            self._settle()
        self.update()

    def sizeHint(self):
        metrics = self.fontMetrics()
        model = min(metrics.horizontalAdvance(self._name or "Add model"), 152)
        suffix = metrics.horizontalAdvance(" " + self._variant) if self._variant else (12 if self._name else 0)
        hint = QSize(model + suffix + 24, max(34, metrics.height()+12))
        if getattr(self, "_progress", 1.) < 1.:
            hint.setWidth(round(self._from_width + (hint.width()-self._from_width)*self._progress))
        return hint

    def minimumSizeHint(self):
        hint = self.sizeHint()
        return QSize(min(92, hint.width()), hint.height())

    def hideEvent(self, event):
        self._settle()
        super().hideEvent(event)

    def focusInEvent(self, event):
        if event.reason() != Qt.PopupFocusReason:
            self._keyboard_focus = event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)
        super().focusInEvent(event)

    def mousePressEvent(self, event):
        self._keyboard_focus = False
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Down, Qt.Key_Up, Qt.Key_Return, Qt.Key_Enter):
            self.click()
            event.accept()
            return
        super().keyPressEvent(event)

    def _draw_caption(self, painter):
        inset = 6 if self._variant else 10
        area = QRectF(self.rect()).adjusted(inset, 1, -22 if self._name and not self._variant else -inset, -1)
        painter.save()
        painter.setClipRect(area)
        font = self.font()
        # Tighten tracking slightly on the floating row before truncating
        # the model. Keep the user's zoom and the full effort whenever possible.
        if self._variant and self.fontMetrics().horizontalAdvance(self._name + " " + self._variant) > area.width():
            font.setLetterSpacing(QFont.AbsoluteSpacing, -.4)
        painter.setFont(font)
        travel = self.fontMetrics().height()
        if not self._previous.isNull() and self._progress < 1.:
            painter.setOpacity(1.-self._progress)
            painter.drawPixmap(QPointF(0, -travel*self._progress), self._previous)
        painter.setOpacity(self._progress)
        painter.setPen(QColor(theme().colors["ink" if self.isEnabled() else "quiet"]))
        metrics = painter.fontMetrics()
        variant = self._variant
        if variant:
            variant = metrics.elidedText(variant, Qt.ElideRight, max(0, int(area.width())-34))
        suffix = " " + variant if variant else ""
        available = max(0, int(area.width()) - metrics.horizontalAdvance(suffix))
        model = self._name or "Add model"
        if model.startswith("GPT-") and metrics.horizontalAdvance(model) > available:
            model = model.partition(" ")[0]
        caption = metrics.elidedText(model, Qt.ElideRight if model.startswith("GPT-") else Qt.ElideMiddle, available)
        x = area.center().x() - metrics.horizontalAdvance(caption + suffix)/2
        y = area.center().y() + (metrics.ascent()-metrics.descent())/2 + travel*(1.-self._progress)
        painter.drawText(QPointF(x, y), caption)
        if suffix:
            dark = QColor(theme().colors["ink"]).lightness() > 128
            if self._variant == "Persistent":
                left = x + metrics.horizontalAdvance(caption)
                shade = QLinearGradient(left, y, left + max(1, metrics.horizontalAdvance(suffix)), y)
                shade.setColorAt(0, QColor("#ff9ddd" if dark else "#ab186e"))
                shade.setColorAt(1, QColor("#bc97ff" if dark else "#5e21c0"))
                painter.setPen(QPen(shade, 1))
            elif self.isEnabled():
                painter.setPen(QColor("#c69aff" if dark else "#6c26ce"))
            painter.drawText(QPointF(x + metrics.horizontalAdvance(caption), y), suffix)
        painter.restore()

    def paintEvent(self, event):
        state = theme()
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            focus = self.hasFocus() and self._keyboard_focus
            hover = self.underMouse() or self.isDown()
            if focus or self._progress < 1.:
                draw_glass_selection(painter, box, box.height()/2, state.colors, state.intensity,
                                     lift=1.-self._progress, keyboard_focus=focus)
            elif hover or self._variant:
                fill = QColor(state.colors["ink"])
                fill.setAlpha(32 if self.isDown() else 23 if hover else 14)
                painter.setPen(Qt.NoPen)
                painter.setBrush(fill)
                painter.drawRoundedRect(box, box.height()/2, box.height()/2)
            self._draw_caption(painter)
            if self._name and not self._variant:
                x, y = box.right()-10, box.center().y()
                painter.setPen(QPen(QColor(state.colors["muted" if self.isEnabled() else "quiet"]), 1.4,
                                    Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                painter.drawPolyline([QPointF(x-3,y-1.5), QPointF(x,y+1.5), QPointF(x+3,y-1.5)])


class ComposerGrip(QToolButton):
    """Follow a drag immediately, or toggle smoothly between two useful writing heights."""
    def __init__(self, editor, parent):
        super().__init__(parent)
        self.editor = editor
        self.start_y = None
        self.dragged = False
        self.short_height = 54
        self.editor.setFixedHeight(self.short_height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet("QToolButton { min-height: 16px; max-height: 16px; margin: 0; padding: 0; }")
        self.setFixedHeight(16)
        self.setCursor(Qt.SizeVerCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Resize message box")
        self.setAccessibleDescription("Drag up to expand. Click or press Space to toggle. Up and Down resize.")
        self.setToolTip(self.accessibleDescription())
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(175)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        self.animation.valueChanged.connect(lambda value: self.editor.setFixedHeight(round(value)))
        self.clicked.connect(self.toggle_height)
        theme().changed.connect(self._apply_motion)

    def _limit(self):
        return max(self.short_height, min(220, self.window().height() // 3))

    def _apply_motion(self):
        if self.animation.state() == QVariantAnimation.Running and (not theme().motion or theme().intensity <= 0):
            end = self.animation.endValue()
            self.animation.stop()
            self.editor.setFixedHeight(round(end))
        self.update()

    def toggle_height(self):
        current = self.editor.height()
        midpoint = self.short_height + (self._limit() - self.short_height) // 2
        expanded = self.animation.endValue() > midpoint if self.animation.state() == QVariantAnimation.Running else current > midpoint
        self.animation.stop()
        target = self.short_height if expanded else self._limit()
        if theme().motion and theme().intensity > 0:
            self.animation.setStartValue(current)
            self.animation.setEndValue(target)
            self.animation.start()
        else:
            self.editor.setFixedHeight(target)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.start_y = event.globalPosition().y()
            self.start_height = self.editor.height()
            self.dragged = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.start_y is not None:
            distance = self.start_y - event.globalPosition().y()
            if abs(distance) >= 4 or self.dragged:
                self.animation.stop()
                self.dragged = True
                self.editor.setFixedHeight(max(self.short_height, min(self._limit(), round(self.start_height + distance))))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.start_y is not None and event.button() == Qt.LeftButton:
            self.start_y = None
            if self.dragged:
                self.setDown(False)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Up, Qt.Key_Down):
            self.animation.stop()
            delta = 16 if event.key() == Qt.Key_Up else -16
            self.editor.setFixedHeight(max(self.short_height, min(self._limit(), self.editor.height()+delta)))
            event.accept()
            return
        if self.start_y is not None and event.key() == Qt.Key_Escape:
            self.editor.setFixedHeight(self.start_height)
            self.start_y = None
            self.setDown(False)
            self.releaseMouse()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(theme().colors["accent"] if self.hasFocus() else theme().colors["ink"])
        color.setAlpha(205 if self.underMouse() or self.hasFocus() else 90)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(QRectF((self.width()-36)/2, (self.height()-4)/2, 36, 4), 2, 2)


class ChatControls(GlassDialog):
    changed = Signal()

    def __init__(self, profile, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Chat settings")
        self.resize(640, min(806, max(340, self.screen().availableGeometry().height() - 84)))
        self.updating = False
        outer = QVBoxLayout(self)
        outer.addWidget(label(self.windowTitle(), "ModelTitle"))
        # Keep Done in reach on short desktops and at higher interface zoom.
        viewport = QScrollArea()
        viewport.setFrameShape(QScrollArea.NoFrame)
        viewport.setWidgetResizable(True)
        body = QWidget()
        viewport.setWidget(body)
        body.setAutoFillBackground(False)
        viewport.viewport().setAutoFillBackground(False)
        outer.addWidget(viewport, 1)
        layout = self.fields = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 3, 0)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.controls = {}
        for key, title, low, high, value, step, decimals in (
            ("history_turns", "Previous turns (0 = all)", -1, 500, 0, 1, 0),
            ("temperature", "Temperature", 0, 2, .7, .05, 3),
            ("top_p", "Top-p", .01, 1, .8, .01, 3),
            ("top_k", "Top-k", 0, 10000, 20, 1, 0),
            ("min_p", "Min-p", 0, 1, 0, .01, 3),
            ("repetition_penalty", "Repetition penalty", .5, 2, 1, .01, 3),
        ):
            widget = number_box(low, high, value, step, decimals)
            self.controls[key] = widget
            widget.valueChanged.connect(self.notify)
            form.addRow(title, widget)
        self.controls["history_turns"].setSpecialValueText("This message only")
        self.controls["temperature"].setToolTip("Set to 0 to choose the most likely token each time.")
        self.controls["top_k"].setToolTip("Set to 0 to turn off top-k sampling.")
        overflow = QComboBox()
        overflow.addItem("Stop and let me choose", "stop")
        overflow.addItem("Drop oldest complete turns", "drop_oldest")
        overflow.currentIndexChanged.connect(self.notify)
        self.controls["context_overflow"] = overflow
        form.insertRow(1, "When context is full", overflow)
        self.backend_note = label("Local chat preserves system instructions and the latest message when dropping older turns.", "SmallMuted", True)
        form.insertRow(2, self.backend_note)
        reply_format = QComboBox()
        reply_format.addItem("Text", "text")
        reply_format.addItem("JSON (pauses tool calls)", "json")
        reply_format.setAccessibleName("Reply format")
        reply_format.currentIndexChanged.connect(self.notify)
        self.controls["response_format"] = reply_format
        form.addRow("Reply format", reply_format)
        self.fixed_seed = QCheckBox("Fixed seed")
        self.seed = number_box(0, 2**31-1, 42)
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.fixed_seed)
        seed_row.addWidget(self.seed)
        self.fixed_seed.toggled.connect(self.seed.setEnabled)
        self.fixed_seed.toggled.connect(self.notify)
        self.seed.valueChanged.connect(self.notify)
        form.addRow("Reproducibility", seed_row)
        layout.addLayout(form)
        layout.addWidget(label("System instructions", "SectionTitle"))
        self.system_prompt = QPlainTextEdit()
        self.system_prompt.setToolTip("DREN includes these instructions in each request.")
        self.system_prompt.setPlaceholderText("Set the model’s role, style, response format and task instructions…")
        self.system_prompt.setMinimumHeight(110)
        self.system_prompt.textChanged.connect(self.notify)
        layout.addWidget(self.system_prompt, 1)
        layout.addWidget(label("Settings are included in saved profiles/sessions. Changing retained history leaves the visible transcript intact.", "SmallMuted", True))
        done = QPushButton("Done")
        done.setObjectName("Primary")
        done.clicked.connect(self.hide)
        outer.addWidget(done)
        self.set_profile(profile)

    def add_budgets(self, controls, budget_note):
        self.fields.insertLayout(0, controls)
        self.fields.insertWidget(1, budget_note)

    def notify(self, *_):
        if not self.updating:
            self.changed.emit()

    def set_backend(self, local, *, api=False, llama_server=False):
        reply_format = self.controls["response_format"]
        if local or (api and not llama_server):
            reply_format.setCurrentIndex(reply_format.findData("text"))
        reply_format.setEnabled(llama_server or (not local and not api))
        for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"):
            self.controls[key].setEnabled(not api or (llama_server and key == "temperature"))
        self.fixed_seed.setEnabled(not api)
        self.seed.setEnabled(not api and self.fixed_seed.isChecked())
        reply_format.setToolTip("API conversations use text replies." if api and not llama_server else "JSON replies require Ollama or local llama.cpp." if local else
                                "JSON replies use constrained decoding. Describe the fields you want in your message.")
        overflow = self.controls["context_overflow"]
        overflow.setEnabled(True)
        overflow.setItemText(overflow.findData("drop_oldest"),
                             "Keep recent turns and relevant excerpts" if local or api else
                             "Use excerpts, then let server trim input")
        self.backend_note.setText(
            "Excerpts preserve the latest message and instructions. The local tokenizer checks the final budget."
            if local else "DREN estimates how much history fits. The llama.cpp server controls its own context window."
            if llama_server else "DREN can shorten earlier turns to fit the estimated input budget. The provider sets the final limit."
            if api else "DREN can shorten earlier turns before Ollama applies its own context limit.")

    def set_profile(self, profile):
        self.updating = True
        try:
            for key, widget in self.controls.items():
                if isinstance(widget, QComboBox):
                    widget.setCurrentIndex(widget.findData(profile[key]))
                else:
                    widget.setValue(profile[key])
            self.fixed_seed.setChecked(profile["seed"] is not None)
            self.seed.setValue(profile["seed"] or 0)
            self.seed.setEnabled(self.fixed_seed.isEnabled() and self.fixed_seed.isChecked())
            self.system_prompt.setPlainText(profile["system_prompt"])
        finally:
            self.updating = False

    def values(self):
        values = {key: widget.currentData() if isinstance(widget, QComboBox) else widget.value()
                  for key, widget in self.controls.items()}
        values.update(seed=self.seed.value() if self.fixed_seed.isChecked() else None,
                      system_prompt=self.system_prompt.toPlainText())
        return values
