# SPDX-License-Identifier: GPL-3.0-only
"""Conversation-scoped tool permissions on DREN's glass surface."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import (
    QCheckBox, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from glass_theme import GlassFrame, _alpha, _mix, _rgba, theme
from motion_widgets import selection_motion
from popup_widgets import GlassChoiceBox, GlassDialog
from sidebar_widgets import _paint_symbol


def access_warning(tools, *, account=False, swarm=False):
    subject = "Agents" if swarm else "The model"
    if "run_command" in tools:
        action = "can run commands and change files without a prompt."
    elif tools.intersection({"browser", "read_web_tab", "read_file_tab"}):
        action = "can read enabled tabs without a prompt."
    elif tools.intersection({"search_web", "auto_research"}):
        action = "can send searches to public services without a prompt."
    else:
        action = "can use selected tools without a prompt."
    if account:
        action += " Results go to ChatGPT."
    return f"Full access is on\n{subject} {action}"


def paint_access_warning(painter):
    """22 logical pixels, also used by the Swarm permissions button."""
    painter.setRenderHint(QPainter.Antialiasing)
    ink = QColor("#ffaccb")
    painter.setPen(QPen(ink, 1.75, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.setBrush(QColor(246, 115, 162, 32))
    path = QPainterPath(QPointF(9.35, 3.6))
    path.quadTo(11, .8, 12.65, 3.6)
    path.lineTo(20.1, 16.7)
    path.quadTo(21.6, 19.6, 18.4, 19.6)
    path.lineTo(3.6, 19.6)
    path.quadTo(.4, 19.6, 1.9, 16.7)
    path.closeSubpath()
    painter.drawPath(path)
    painter.drawLine(QPointF(11, 8.1), QPointF(11, 12.2))
    painter.setPen(Qt.NoPen)
    painter.setBrush(ink)
    painter.drawEllipse(QPointF(11, 15.65), 1.1, 1.1)


class _AccessIndicator:
    warning_active = False

    def show_access(self, active, tools, name, hint, *, account=False):
        text = access_warning(tools, account=account) if active else hint
        self.setAccessibleName("Full access is on" if active else name)
        self.setAccessibleDescription(text)
        self.setToolTip(text)
        if active != self.warning_active:
            self.warning_active = active
            self.setMinimumWidth(42 if active else 0)
            self.setMaximumWidth(42 if active else 16777215)
            self.updateGeometry()
            self.update()

    def paintEvent(self, event):
        if not self.warning_active:
            return super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            highlight = self.underMouse() or self.hasFocus()
            painter.setPen(QPen(QColor(255, 170, 204, 190 if highlight else 66), 1))
            painter.setBrush(QColor(245, 122, 175, 42 if highlight else 14))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 14, 14)
            painter.translate((self.width()-22)/2, (self.height()-22)/2)
            paint_access_warning(painter)


class AccessChoice(_AccessIndicator, GlassChoiceBox):
    """Keep the real combo and its full-width popup for keyboard and pointer input."""


class AccountAccessButton(_AccessIndicator, QPushButton):
    """Use the same warning for a connected account's permissions menu."""


class _PermissionSwitch(QCheckBox):
    def __init__(self, title, checked, *, track=None):
        super().__init__(title)
        self.setAccessibleName(title)
        self.track = track or ("#54324e", "#3d253d", "#ff71b5", "#ee207d")
        self.label_ink = "#fff4fa"
        self.setToolTip(title)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setFixedHeight(max(39, self.fontMetrics().height() + 16))
        self.setChecked(checked)
        self.position = float(checked)
        self.slide = selection_motion(self)
        self.slide.setDuration(140)
        self.slide.valueChanged.connect(self._step)
        self.toggled.connect(self._change)

    def _step(self, position):
        self.position = position
        self.update()

    def _change(self, checked):
        self.slide.stop()
        if self.isVisible() and theme().motion and theme().intensity:
            self.slide.setStartValue(self.position)
            self.slide.setEndValue(float(checked))
            self.slide.start()
        else:
            self._step(float(checked))

    def hitButton(self, point):
        return self.rect().contains(point)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
            focus = self.hasFocus() and self.window().testAttribute(Qt.WA_KeyboardFocusChange)
            p.setPen(QPen(QColor("#ffc3e3"), 1) if focus else Qt.NoPen)
            p.setBrush(QColor(255, 189, 221, 22) if self.underMouse() or focus else Qt.NoBrush)
            p.drawRoundedRect(rect, 7, 7)
            x, y = self.width() - 45, rect.center().y()
            p.setPen(QColor(self.label_ink))
            label = self.rect().adjusted(10, 0, -56, 0)
            p.drawText(label, Qt.AlignVCenter, self.fontMetrics().elidedText(self.text(), Qt.ElideRight, label.width()))
            p.setPen(QPen(_alpha("#ffe2ef", 85 + 55 * self.position), 1))
            top, bottom, active_top, active_bottom = self.track
            track = QLinearGradient(x, y - 9.5, x, y + 9.5)
            track.setColorAt(0, QColor(_mix(top, active_top, self.position)))
            track.setColorAt(1, QColor(_mix(bottom, active_bottom, self.position)))
            p.setBrush(track)
            p.drawRoundedRect(QRectF(x, y - 9.5, 34, 19), 9.5, 9.5)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#fff7fb"))
            p.drawEllipse(QPointF(x + 9.5 + 15 * self.position, y), 6.7, 6.7)


class _AccessSheet(GlassDialog):
    def __init__(self, parent):
        super().__init__(parent, Qt.Dialog | Qt.FramelessWindowHint)
        self.setObjectName("AccessSheet")
        self.setWindowTitle("Full access")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowModality(Qt.WindowModal)
        self.backdrop = QPixmap()
        theme().register(self, animated=theme().palette_name == "pink-purple")

    def place(self):
        owner = self.parentWidget().window()
        bounds = owner.screen().availableGeometry()
        # adjustSize caps dialogs at two thirds of the screen, which can
        # overlap the last fixed-height tool row with the selection button.
        self.resize(self.width(), min(self.sizeHint().height(), bounds.height() - 8))
        center = owner.mapToGlobal(owner.rect().center())
        self.move(max(bounds.left(), min(center.x() - self.width() // 2, bounds.right() - self.width() + 1)),
                  max(bounds.top(), min(center.y() - self.height() // 2, bounds.bottom() - self.height() + 1)))
        # Sample only the application surface under this sheet. Downsampling
        # produces a soft, inexpensive backdrop without a live scene filter.
        region = self.rect().translated(owner.mapFromGlobal(self.pos()))
        self.backdrop = QPixmap()
        if owner.isVisible() and owner.rect().contains(region):
            self.backdrop = owner.grab(region).scaled(max(4, region.width() // 22), max(4, region.height() // 22),
                                                      Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self.update()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and isinstance(self.focusWidget(), QLineEdit):
            first = next((row for row in self.findChildren(_PermissionSwitch) if row.isVisible()), None)
            if first is not None:
                first.setFocus(Qt.TabFocusReason)
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            outline = QPainterPath()
            state = theme()
            rich, colors = state.intensity, state.colors
            radius = 14 + 10 * rich
            outline.addRoundedRect(rect, radius, radius)
            p.setClipPath(outline)
            if not self.backdrop.isNull():
                p.drawPixmap(self.rect(), self.backdrop)
            if state.palette_name == "pink-purple":
                GlassFrame.paint_vivid_material(p, rect, state, radius)
                # The shield sits in the same violet highlight as the other popups.
                bloom = QRadialGradient(QPointF(18, -20), rect.width() * .69)
                bloom.setColorAt(0, _alpha(colors["secondary"], 106 * rich))
                bloom.setColorAt(.52, _alpha(colors["secondary"], 34 * rich))
                bloom.setColorAt(1, _alpha(colors["secondary"], 0))
                p.fillPath(outline, bloom)
            else:
                base = QLinearGradient(rect.topLeft(), rect.bottomRight())
                for stop, key in ((0, "raised"), (.52, "surface"), (1, "base")):
                    base.setColorAt(stop, _alpha(colors[key], 255 - 32 * rich))
                p.fillPath(outline, base)
                p.setClipping(False)
                p.setPen(QPen(_alpha(colors["tint"], 45 + 70 * rich), 1))
                p.setBrush(Qt.NoBrush)
                p.drawPath(outline)


def _sheet_style(c):
    rim = c.get("glass_rim", c["tint"])
    light = _mix(rim, "#ffffff", .46)
    accent = _mix(c["secondary"] if "glass_rim" in c else c["accent"], light, .35)
    return f"""
QDialog#AccessSheet, QWidget#AccessRows, QDialogButtonBox, QScrollArea, QScrollArea > QWidget > QWidget {{
    background: transparent; border: none;
}}
QLabel {{ color: {c["ink"]}; background: transparent; border: none; }}
QLabel#AccessTitle {{ color: #ffffff; font-size: 24px; font-weight: 600; }}
QLabel#AccessCount {{ color: {c["tint"]}; }}
QScrollBar:vertical {{ background: transparent; width: 7px; }}
QScrollBar::handle:vertical {{ background: {_rgba(rim, 140)}; border-radius: 3px; min-height: 18px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QFrame#AccessList {{ background: {_rgba(c["field"], 134)}; border: 1px solid {_rgba(rim, 80)};
    border-top-color: {_rgba(light, 124)}; border-radius: 16px; }}
QLineEdit {{ color: {c["ink"]}; background: {_rgba(c["field"], 153)}; border: 1px solid {_rgba(rim, 92)};
    selection-background-color: {c["selection"]}; selection-color: white;
    border-radius: 10px; min-height: 27px; padding: 2px 9px; }}
QPushButton {{ color: {c["ink"]}; border: 1px solid {_rgba(rim, 100)}; border-radius: 14px;
    padding: 6px 14px; min-height: 22px; background: {_rgba(rim, 24)}; }}
QPushButton:hover {{ background: {_rgba(rim, 52)}; }}
QPushButton:pressed {{ background: {_rgba(rim, 70)}; }}
QPushButton#Grant {{ color: {c["field"]}; font-weight: 600; border-color: {light};
    background: qlineargradient(x1:0,y1:0,x2:1,y2:.6,stop:0 {light},stop:.5 {_mix(rim, light, .35)},stop:1 {accent}); }}
QPushButton#Grant:hover {{ background: {light}; }}
QPushButton#Grant:pressed {{ background: {accent}; }}
QPushButton#UseAllTools {{ min-height: 32px; font-size: 15px; font-weight: 600;
    border-color: {_rgba(light, 140)};
    background: qlineargradient(x1:0,y1:0,x2:1,y2:.35,stop:0 {_rgba(accent, 68)},stop:1 {_rgba(rim, 38)}); }}
QPushButton#UseAllTools:hover {{ background: {_rgba(rim, 75)}; }}
QPushButton#UseAllTools:pressed {{ background: {_rgba(rim, 94)}; }}
QPushButton#UseAllTools:disabled {{ color: {c["muted"]}; background: {_rgba(rim, 12)}; border-color: {_rgba(rim, 45)}; }}
QPushButton:focus, QPushButton#UseAllTools:focus, QLineEdit:focus {{ border: 1px solid {light}; }}
"""


def confirm_full_access(parent, detail, on_confirm, *, options=None, selected=None, editing=False):
    """Apply the staged selection only on accept. Legacy callers receive no arguments."""
    dialog = _AccessSheet(parent)
    colors = theme().colors
    dialog.setStyleSheet(_sheet_style(colors))
    width = min(466, parent.screen().availableGeometry().width() - 8, max(270, parent.window().width() - 20))
    dialog.setFixedWidth(width)
    outer = QVBoxLayout(dialog)
    compact = width < 360
    margin = 18 if compact else 24
    outer.setContentsMargins(margin, 16 if compact else 20, margin, 15 if compact else 19)
    outer.setSpacing(8 if compact else 13)
    header = QHBoxLayout()
    header.setSpacing(11)
    emblem = QPixmap(72, 72)
    emblem.fill(Qt.transparent)
    with QPainter(emblem) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        _paint_symbol(painter, "shield", QRectF(5, 5, 62, 62), QColor(colors["tint"]))
    emblem.setDevicePixelRatio(2)
    icon = QLabel()
    icon.setPixmap(emblem)
    header.addWidget(icon)
    title = QLabel("Full access")
    title.setObjectName("AccessTitle")
    header.addWidget(title, 1)
    outer.addLayout(header)
    message = QLabel(detail + " Saved chats can keep these permissions after restart.")
    message.setTextFormat(Qt.PlainText)
    message.setWordWrap(True)
    inner = width - 2 * margin
    message.setFixedWidth(inner)
    message.setMinimumHeight(message.heightForWidth(inner))
    outer.addWidget(message)

    rows = {}
    search = None
    if options is not None:
        options = tuple(options)
    if options:
        checked = set(selected or ())
        count = QLabel()
        count.setObjectName("AccessCount")
        header.addWidget(count)
        group = QFrame()
        group.setObjectName("AccessList")
        box = QVBoxLayout(group)
        box.setContentsMargins(5, 5, 5, 5)
        box.setSpacing(3)
        outer.addWidget(group)
        if len(options) > 6:
            search = QLineEdit()
            search.setPlaceholderText("Find a tool")
            search.setAccessibleName("Find a tool")
            search.setClearButtonEnabled(True)
            box.addWidget(search)

        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("AccessRows")
        stack = QVBoxLayout(body)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(1)
        active = colors["secondary"] if "glass_rim" in colors else colors["accent"]
        track = (_mix(colors["field"], colors["ink"], .23), _mix(colors["field"], colors["ink"], .12),
                 active, _mix(active, colors["raised"], .47))
        for key, name in options:
            switch = _PermissionSwitch(name, key in checked, track=track)
            switch.setProperty("permissionKey", key)
            rows[key] = switch
            stack.addWidget(switch)
        stack.addStretch()
        scroll.setWidget(body)
        box.addWidget(scroll)
        use_all = QPushButton("Use all tools")
        use_all.setObjectName("UseAllTools")
        use_all.setAutoDefault(True)
        use_all.setCursor(Qt.PointingHandCursor)
        use_all.setAccessibleDescription("Select every available tool, including filtered results. Confirm below to apply.")
        use_all.setToolTip(use_all.accessibleDescription())
        outer.addWidget(use_all)

        def select_all():
            for row in rows.values():
                if row.isEnabled():
                    row.setChecked(True)

        def update_selection():
            use_all.setEnabled(any(row.isEnabled() and not row.isChecked() for row in rows.values()))
            total = sum(row.isChecked() for row in rows.values())
            summary = f"{total} of {len(rows)} selected"
            count.setText(f"{total}/{len(rows)}" if compact else summary)
            count.setAccessibleName(summary)

        use_all.clicked.connect(select_all)
        for row in rows.values():
            row.toggled.connect(update_selection)
        update_selection()

        if search is not None:
            empty = QLabel("No matching tools")
            empty.setAlignment(Qt.AlignCenter)
            empty.setMinimumHeight(next(iter(rows.values())).height())
            stack.insertWidget(0, empty)
            empty.hide()

            def filter_rows(query):
                needle = query.casefold().strip()
                for key, row in rows.items():
                    row.setVisible(needle in row.text().casefold() or needle in key.casefold())
                scroll.verticalScrollBar().setValue(0)
                empty.setVisible(all(row.isHidden() for row in rows.values()))

            search.textChanged.connect(filter_rows)

    buttons = QDialogButtonBox()
    cancel = buttons.addButton(QDialogButtonBox.Cancel)
    enable = buttons.addButton("Save changes" if editing else "Enable Full access", QDialogButtonBox.AcceptRole)
    enable.setObjectName("Grant")
    enable.setAutoDefault(False)
    cancel.setDefault(True)
    buttons.rejected.connect(dialog.reject)
    buttons.accepted.connect(dialog.accept)
    if options is None:
        dialog.accepted.connect(on_confirm)
    else:
        dialog.accepted.connect(lambda: on_confirm({key for key, row in rows.items() if row.isChecked()}))
    outer.addWidget(buttons)
    if rows:
        # Keep the actions reachable on smaller displays and keyboard-scroll the list.
        line = next(iter(rows.values())).height() + 1
        available = min(parent.screen().availableGeometry().height() - 20, max(330, parent.window().height() - 8))
        fixed = outer.sizeHint().height() - scroll.sizeHint().height()
        # Open on complete rows, even in a short window.
        room = available - fixed
        visible_rows = max(1, min(len(rows), 10, (room + 1) // line))
        scroll.setFixedHeight(visible_rows * line - 1)
    dialog.open()
    dialog.place()
    (search if search is not None else cancel).setFocus(Qt.OtherFocusReason)
    return dialog
