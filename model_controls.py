# SPDX-License-Identifier: GPL-3.0-only
"""Composer controls shared by Chat and Swarm. No network calls or credentials."""
import hashlib
import json
from pathlib import Path
import re

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPoint, QPointF, QRectF, QSize, Qt, Signal, QVariantAnimation
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QPushButton, QWidget, QWidgetAction

import api_controls
from harness_context import LEVELS
from codex_account import CODEX_EFFORTS, CODEX_SERVICE_TIERS, _model_options
from effort_slider import EffortSlider
from chat_controls import ComposerModelButton
from glass_theme import scaled_px, theme
from popup_widgets import GlassMenu, GlassReveal


_LABELS = {"none": "Off", "xhigh": "Extra high", "max": "Max", "default": "Standard",
           "priority": "Fast", "ultrafast": "Ultrafast"}
_LOCAL = "ollama_effort"


def _label(value):
    return _LABELS.get(value, value.capitalize() if value else "Default")


def _known_model(model, protocol):
    return api_controls.openai_spec(model, protocol)


def _cached_models(home):
    """Read capability fields only from DREN's own Codex cache before model/list runs."""
    if not isinstance(home, Path):
        return []
    path = home / "models_cache.json"
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4_000_000:
            return []
        catalog = json.loads(path.read_bytes())
    except (ValueError, OSError, RecursionError):
        return []
    rows = catalog.get("models") if isinstance(catalog, dict) else None
    if not isinstance(rows, list):
        return []
    result = []
    for row in rows:
        if (not isinstance(row, dict) or row.get("visibility") != "list"
                or not isinstance(row.get("slug"), str)):
            continue
        raw = {"defaultReasoningEffort": row.get("default_reasoning_level")}
        levels = row.get("supported_reasoning_levels")
        if isinstance(levels, list):
            raw["supportedReasoningEfforts"] = [{"reasoningEffort": v.get("effort")}
                                                 for v in levels if isinstance(v, dict)]
        if isinstance(row.get("service_tiers"), list):
            raw["serviceTiers"] = row["service_tiers"]
        elif isinstance(row.get("additional_speed_tiers"), list):
            raw["additionalSpeedTiers"] = row["additional_speed_tiers"]
        result.append({"id": row["slug"], **_model_options(raw)})
    return result


class ModelPreferences(QObject):
    """Shared per-connection choices, outside both provider identity and model grants."""
    changed = Signal()

    def __init__(self, store):
        super().__init__(store)
        self.settings = store.settings
        self.account = store.account
        self._catalog = None
        self._reference = None
        self.account.models_ready.connect(self._loaded)
        self.account.signed_out.connect(self._clear)

    def _clear(self):
        self._reference, self._catalog = None, None
        self.changed.emit()

    def _loaded(self, models):
        from provider_settings import account_fingerprint
        self._reference = account_fingerprint(self.account.email)
        self._catalog = models
        self.changed.emit()

    def catalog(self, profile):
        if self._catalog is None:
            self._catalog = _cached_models(getattr(getattr(self.account, "rpc", None), "home", None))
        if self._reference and self._reference != profile.get("account_ref"):
            return []
        return self._catalog

    def read(self, key):
        try:
            value = json.loads(self.settings.value(key, "{}"))
            return value if isinstance(value, dict) else {}
        except (ValueError, TypeError, RecursionError):
            return {}

    def save(self, key, values):
        if values:
            self.settings.setValue(key, json.dumps(values))
        else:
            self.settings.remove(key)
        self.changed.emit()


def _icon(kind, color):
    pixmap = QPixmap(54, 54)
    pixmap.setDevicePixelRatio(3)
    pixmap.fill(Qt.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(color), 1.45, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if kind == "speed":
            path = QPainterPath(QPointF(10.8, 1.8))
            for x, y in ((2.9, 10.1), (8, 10.1), (7, 16.2), (15.1, 7.5), (10, 7.5)):
                path.lineTo(x, y)
            path.closeSubpath()
            painter.drawPath(path)
        elif kind == "reset":
            painter.drawArc(QRectF(2.6, 2.6, 12.8, 12.8), 158*16, -320*16)
            painter.drawPolyline([QPointF(2.6, 3), QPointF(2.6, 7), QPointF(6.6, 7)])
        elif kind == "models":
            painter.drawPolygon([QPointF(9, 2), QPointF(16, 5.5), QPointF(9, 9), QPointF(2, 5.5)])
            for y in (9, 12.5):
                painter.drawPolyline([QPointF(2, y), QPointF(9, y+3.5), QPointF(16, y)])
        else:
            path = QPainterPath(QPointF(9, 9))
            path.cubicTo(4, 1, -1, 7, 2, 11)
            path.cubicTo(4, 13, 6, 13, 9, 9)
            path.cubicTo(12, 5, 14, 5, 16, 7)
            path.cubicTo(19, 11, 14, 17, 9, 9)
            painter.drawPath(path)
    return QIcon(pixmap)


class _OptionsMenu(GlassMenu):
    """One anchored panel for the controls available on the current model."""
    slider = persistent_button = _swap = None

    def _heading(self, card, px, y, text):
        """Align the two decisions and their live values on the same margins."""
        inset = px(10)
        title = QLabel(text, card)
        title.setObjectName("EffortTitle")
        title.setGeometry(inset, y, px(117), px(22))
        value = QLabel(card)
        value.setObjectName("EffortValue")
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        left = title.geometry().right() + px(4)
        value.setGeometry(left, y, card.width() - inset - left, px(22))
        return title, value

    def _panel(self, width):
        card = QWidget()
        card.setObjectName("ModelCard")
        card.setFixedWidth(width)
        action = QWidgetAction(self)
        action.setDefaultWidget(card)
        self.addAction(action)
        return action, card

    def _tool(self, card, px, x, y, label):
        button = QPushButton(card)
        button.setGeometry(x, y, px(30), px(30))
        button.setIconSize(QSize(px(17), px(17)))
        button.setAccessibleName(label)
        button.setToolTip(label)
        button.setCursor(Qt.PointingHandCursor)
        button.setFocusPolicy(Qt.StrongFocus)
        button.installEventFilter(self)
        return button

    def _model_row(self, width, px, name, owner, hint):
        _, card = self._panel(width)
        card.setFixedHeight(px(40))
        y = px(5)
        self.speed_button = self._tool(card, px, px(4), y, "Speed")
        self.speed_button.setVisible(bool(self.speed_options and self.style_slider))
        self.speed_button.setCheckable(True)
        self.speed_button.clicked.connect(self.toggle_speed)
        self.reset_button = self._tool(card, px, width - px(34), y, "Use defaults")
        self.reset_button.setIcon(_icon("reset", theme().colors["muted"]))
        self.reset_button.clicked.connect(lambda: owner._select(None, None))
        start = px(38) if self.speed_options and self.style_slider else px(4)
        button = self.model_button = self._tool(card, px, start, y, "Choose model, " + name)
        button.setObjectName("ModelName")
        button.setFixedWidth(width - start - px(38))
        button.setIcon(_icon("models", theme().colors["muted"]))
        button.setIconSize(QSize(px(16), px(16)))
        self._model_text(button, name, px(32))
        button.setToolTip("Switch or add a model\n" + name + ("\n" + hint if hint else ""))
        button.setAccessibleDescription(hint)
        button.clicked.connect(self.open_picker)

    @staticmethod
    def _model_text(button, name, margin):
        button.ensurePolished()
        short = button.fontMetrics().elidedText(name, Qt.ElideMiddle, button.width() - margin)
        button.setText(short.replace("&", "&&"))

    def build(self, owner, name, field, choices, speeds):
        self.clear()
        self.slider = self.persistent_button = self.rail_action = None
        self.style_slider = self.style_action = None
        self.speed_options = {}
        self.speed_warning = self._swap = None
        self.field = field
        self.speed_field = owner.speed_field
        scale = min(120, theme().zoom_percent)
        def px(n):
            return scaled_px(n, scale)

        # Persistent is an explicit opt-in, never the last drag stop.
        persistent = field == owner.effort_field and "persistent" in choices
        levels = tuple(v for v in choices if v != "persistent" or not persistent)
        use_rail = len(levels) > 1 or (persistent and bool(levels))
        width = px(276)

        self.effort_label = None
        hint = ""
        if field or speeds:
            self.rail_action, detail = self._panel(width)
            title = "Thinking" if field == _LOCAL and levels == ("off", "on") else "Reasoning" if field else "Speed"
            _, self.effort_label = self._heading(detail, px, px(5), title)
            detail.setFixedHeight(px(32 if persistent else 27))
            if persistent:
                button = self.persistent_button = self._tool(detail, px, width - px(34), px(1), "Persistent")
                button.setObjectName("Persistent")
                button.setCheckable(True)
                button.setToolTip("Persistent can take hours and use more credits.")
                button.clicked.connect(lambda: owner._select(field, "persistent"))
                self.effort_label.resize(button.x() - px(6) - self.effort_label.x(), self.effort_label.height())
            if not use_rail:
                for value in levels:
                    self.add_choice(owner, field, value)

        if use_rail:
            slider = self.slider = EffortSlider(levels, tuple(map(_label, levels)), owner._active(field))
            slider.setParent(detail)
            slider.setGeometry(px(5), detail.height(), width - px(10), px(40))
            detail.setFixedHeight(detail.height() + slider.height())
            slider.setToolTip("  →  ".join(slider.labels))
            slider.preview.connect(self.show_effort)
            slider.sliderPressed.connect(lambda: self.setActiveAction(self.rail_action))
            slider.installEventFilter(self)

            def selected(index):
                if self.isVisible() and self.slider is slider and index >= 0:
                    owner._select(field, levels[index])
            slider.valueChanged.connect(selected)
        else:
            hint = ("Reasoning is always on." if owner._reasoning_required else
                    "One reasoning level available." if choices else
                    "No reasoning control for this model.")
        if owner._answer_detail_enabled or speeds:
            # Both pages occupy one slot. Resizing a Wayland popup here can
            # flip it below the draft and move the button far from the click.
            self.style_action, slot = self._panel(width)
            slot.setFixedHeight(px(64))
            if owner._answer_detail_enabled:
                self._add_answer_detail(owner, slot, px)
            if speeds:
                self._add_speeds(owner, slot, px, speeds)
        self._model_row(width, px, name, owner, hint)
        self.sync(owner)

    def _add_speeds(self, owner, slot, px, speeds):
        panel = self.speed_section = QWidget(slot)
        panel.setGeometry(slot.rect())
        note = "Faster speeds can cost more"
        if "performance" in speeds:
            note = "Performance requires Enterprise"
        elif speeds == ("default", "flex"):
            note = "Flex can take longer"
        label = self.speed_warning = QLabel(note, panel)
        label.setObjectName("EffortDetail")
        label.setAlignment(Qt.AlignCenter)
        label.setGeometry(0, px(38), slot.width(), px(23))
        for tier in speeds:
            button = self._tool(panel, px, 0, px(5), _label(tier))
            button.setObjectName("SpeedChoice")
            button.setCheckable(True)
            button.setText(_label(tier))
            button.setAccessibleDescription(note)
            button.setToolTip(note)
            button.clicked.connect(lambda checked, key=tier: owner._select(self.speed_field, key))
            button.ensurePolished()
            self.speed_options[tier] = button
        # Give the longer labels their share even at the smallest zoom.
        buttons = list(self.speed_options.values())
        widths = [b.fontMetrics().horizontalAdvance(b.text()) for b in buttons]
        gap = px(3)
        start = px(7)
        extra = slot.width() - 2*start - (len(buttons)-1)*gap - sum(widths)
        for i, (button, text_width) in enumerate(zip(buttons, widths)):
            width = text_width + extra//len(buttons) + int(i < extra % len(buttons))
            button.setGeometry(start, px(5), width, px(30))
            start += width+gap
        if self.style_slider is not None:
            panel.hide()
            effect = self._row_effect = GlassReveal(slot)
            effect.setEnabled(False)
            slot.setGraphicsEffect(effect)
            swap = self._swap = QVariantAnimation(slot)
            swap.setDuration(155)
            swap.setEasingCurve(QEasingCurve.OutCubic)
            swap.setStartValue(.20)
            swap.setEndValue(1.)
            swap.valueChanged.connect(effect.setOpacity)
            swap.finished.connect(self._finish_swap)

    def _finish_swap(self):
        if self._swap is not None:
            self._swap.stop()
            self._row_effect.setEnabled(False)

    def hideEvent(self, event):
        self._finish_swap()
        super().hideEvent(event)

    def _theme_changed(self):
        if not theme().motion or not theme().intensity:
            self._finish_swap()
        super()._theme_changed()

    def _add_answer_detail(self, owner, slot, px):
        section = self.style_section = QWidget(slot)
        section.setGeometry(slot.rect())
        width = slot.width()
        self.style_heading, self.style_label = self._heading(section, px, px(4), "Answer detail")
        slider = self.style_slider = EffortSlider(
            LEVELS, ("Auto", "Concise", "Standard", "Detailed"), owner.response_verbosity(), secondary=True)
        slider.setParent(section)
        slider.setAccessibleName(self.style_heading.text())
        slider.setToolTip("  →  ".join(slider.labels))
        slider.setGeometry(px(5), self.style_heading.geometry().bottom() + 1, width - px(10), px(35))
        slider.installEventFilter(self)
        slider.sliderPressed.connect(lambda: self.setActiveAction(self.style_action))
        slider.preview.connect(self.style_label.setText)
        self.style_label.setText(slider.accessibleDescription())

        def commit(index):
            if self.isVisible() and owner.isEnabled() and self.style_slider is slider and 0 <= index < len(LEVELS):
                owner._select_style(LEVELS[index])
        slider.valueChanged.connect(commit)

    def add_choice(self, owner, field, value):
        action = self.addAction(_label(value))
        action.setCheckable(True)
        action.setData((field, value))
        action.triggered.connect(lambda: owner._select(field, value))
        return action

    def show_effort(self, title):
        label = self.effort_label
        label.setText(label.fontMetrics().elidedText(title, Qt.ElideRight, label.width()))
        label.setToolTip(title)

    def open_picker(self):
        self.hide()
        self.parentWidget().picker_requested.emit()

    def toggle_speed(self, show_speeds):
        self._finish_swap()
        self.setActiveAction(None)
        self.style_section.setVisible(not show_speeds)
        self.speed_section.setVisible(show_speeds)
        self._speed_hint()
        if theme().motion and theme().intensity:
            self._finish_reveal()
            self._row_effect.slide_from_right = 10 if show_speeds else -10
            self._row_effect.setOpacity(self._swap.startValue())
            self._row_effect.setEnabled(True)
            self._swap.start()
        focus = self.speed_button
        if show_speeds:
            values = list(self.speed_options.values())
            focus = next((b for b in values if b.isChecked()), values[0])
        focus.setFocus(Qt.OtherFocusReason)

    def _speed_hint(self):
        speed = self.speed_button.accessibleName()
        action = "Show answer detail" if self.speed_button.isChecked() else "Choose speed"
        self.speed_button.setToolTip(speed + "\n" + action)
        self.speed_button.setAccessibleDescription(action)

    def sync(self, owner):
        tier = owner._active(self.speed_field)
        active = owner._active(self.field)
        if self.slider is not None:
            self.slider.set_active(active)
            self.slider.set_speed(tier)
        if self.persistent_button is not None:
            self.persistent_button.setChecked(active == "persistent")
            self.persistent_button.setIcon(_icon("persistent", "white" if active == "persistent" else self.accent()))
        if self.effort_label is not None:
            self.show_effort(_label(active) if self.field else _label(tier))
        fast = tier in ("priority", "fast", "performance", "ultrafast")
        self.speed_button.setIcon(_icon("speed", self.accent() if fast else theme().colors["muted"]))
        speed = "Speed, " + (_label(tier) if tier else "Project default")
        self.speed_button.setAccessibleName(speed)
        self._speed_hint()
        self.reset_button.setEnabled(owner.has_overrides())
        if self.style_slider is not None:
            self.style_slider.set_active(owner.response_verbosity())
            self.style_slider.set_speed(tier)
        for key, button in self.speed_options.items():
            button.setChecked(key == tier)
        for action in self.actions():
            data = action.data()
            if data:
                action.setChecked(owner._active(data[0]) == data[1])

    def eventFilter(self, watched, event):
        if event.type() == QEvent.KeyPress:
            key = event.key()
            # A focused QPushButton otherwise navigates to the nearest
            # widget outside the speed row, even on a horizontal key.
            if key in (Qt.Key_Tab, Qt.Key_Backtab) or (
                key in (Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right)
                and watched in self.speed_options.values()
            ):
                self.keyPressEvent(event)
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        # QMenu owns the keyboard grab on some platforms, the embedded
        # widgets own it on others. Keep the same tab order on both.
        key = event.key()
        if key in (Qt.Key_Tab, Qt.Key_Backtab):
            buttons = [self.slider, self.persistent_button, self.style_slider, *self.speed_options.values(),
                       self.speed_button, self.model_button, self.reset_button]
            order = [b for b in buttons if b and b.isVisible() and b.isEnabled()]
            step = -1 if key == Qt.Key_Backtab or event.modifiers() & Qt.ShiftModifier else 1
            # Keys already address the slider on open. With no slider, let
            # the first Tab land on the first available control.
            initial = 0 if self.slider is not None or step < 0 else -1
            current = next((i for i, b in enumerate(order) if b.hasFocus()), initial)
            self.setActiveAction(None)
            order[(current+step) % len(order)].setFocus(Qt.TabFocusReason)
            return
        for slider in (self.style_slider, self.slider):
            if slider is None:
                continue
            if key == Qt.Key_Escape:
                slider.cancel_drag()
            elif slider.hasFocus() and slider.step_key(key):
                return
        focused = self.focusWidget()
        if focused in self.speed_options.values() and key in (Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right):
            buttons = list(self.speed_options.values())
            offset = 1 if key in (Qt.Key_Right, Qt.Key_Down) else -1
            buttons[(buttons.index(focused) + offset) % len(buttons)].setFocus(Qt.TabFocusReason)
            return
        if key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            if isinstance(self.focusWidget(), QPushButton):
                self.focusWidget().click()
                return
        if self.slider and self.activeAction() in (None, self.rail_action) and self.slider.step_key(key):
            self.setActiveAction(self.rail_action)
            self.slider.setFocus(Qt.TabFocusReason)
            return
        super().keyPressEvent(event)

    def accent(self):
        return "#bb8aff" if QColor(theme().colors["ink"]).lightness() > 128 else "#6820c5"

    def _extra_style(self, colors):
        scale = min(120, theme().zoom_percent)
        radius = scaled_px(15, scale)
        return f"""
QMenu#GlassMenu::item {{ padding: 4px 21px 4px 12px; margin: 0; }}
QWidget#ModelCard {{ background: transparent; }}
QLabel#EffortTitle, QLabel#EffortValue, QLabel#EffortDetail {{ background: transparent; padding: 0;
    color: {colors['ink']}; font-size: {scaled_px(13, scale)}px; font-weight: 550; }}
QLabel#EffortValue {{ color: {self.accent()}; font-weight: 600; }}
QLabel#EffortDetail {{ color: {colors['muted']}; font-size: {scaled_px(12, scale)}px; font-weight: 400; }}
QWidget#ModelCard QPushButton {{ color: {colors['muted']}; background: transparent;
    min-width: 0; min-height: 0; padding: 0; margin: 0; border: 1px solid transparent; border-radius: 11px; }}
QWidget#ModelCard QPushButton#ModelName {{ color: {colors['ink']}; font-size: {scaled_px(14, scale)}px; font-weight: 600; }}
QWidget#ModelCard QPushButton:hover, QWidget#ModelCard QPushButton:checked {{ background: rgba(167,141,255,35); color: {colors['ink']}; }}
QWidget#ModelCard QPushButton:focus {{ border-color: {self.accent()}; }}
QWidget#ModelCard QPushButton#SpeedChoice {{ background: rgba(160,132,217,20); color: {colors['ink']};
    font-size: {scaled_px(12, scale)}px; font-weight: 550; border-radius: {radius}px; }}
QWidget#ModelCard QPushButton#SpeedChoice:hover {{ background: rgba(176,137,245,54); }}
QWidget#ModelCard QPushButton#SpeedChoice:checked {{
    color: white; background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #b52787, stop:1 #6131ce);
    border-color: rgba(247,183,255,174); }}
QWidget#ModelCard QPushButton#SpeedChoice:focus {{ border-color: {self.accent()}; }}
QWidget#ModelCard QPushButton#Persistent {{ border-radius: {radius}px; background: rgba(153,107,255,44); border-color: rgba(185,142,255,92); }}
QWidget#ModelCard QPushButton#Persistent:hover, QWidget#ModelCard QPushButton#Persistent:focus {{ border-color: {self.accent()}; }}
QWidget#ModelCard QPushButton#Persistent:checked {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #f04eac, stop:0.55 #ab32d2, stop:1 #6746fa);
    border-color: #ffd1fb; }}
"""


class ModelControls(ComposerModelButton):
    """Single composer entry point for the model, reasoning effort and speed."""
    picker_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.popup = _OptionsMenu(self, anchored=True)
        self.popup.setToolTipsVisible(True)
        self._prefs = self._profile = None
        self._answer_detail_enabled = False
        self._verbosity = "automatic"
        self.effort_field, self.speed_field = api_controls.fields(None)
        self._toggle = None
        self._reasoning_required = False
        self._local_level = None
        self._key = ""
        self._defaults = {}
        self._saved = {}
        self._choices = {}
        self._publishing = False
        self.clicked.connect(self.show_options)
        theme().changed.connect(self._caption)
        theme().zoom_changed.connect(self._caption)
        theme().zoom_changed.connect(self.popup.hide)
        theme().zoom_changed.connect(self.popup._theme_changed)

    def set_model_name(self, name, switched, *, details=""):
        match = re.fullmatch(r"gpt-(\d+(?:\.\d+)?)-(astra|sol|luna|terra)", name, re.I)
        if match:
            name = f"GPT-{match[1]} {match[2].capitalize()}"
        if switched or name != self._name or details != self._details:
            self._select_style("automatic")
        super().set_model_name(name, switched, details=details)

    def set_route(self, profile, store, *, reasoning_required=False):
        self._reasoning_required = reasoning_required
        if self._toggle is not None:
            self._toggle.toggled.disconnect(self._local_changed)
            self._toggle = None
        prefs = getattr(store, "model_preferences", None)
        if not isinstance(prefs, ModelPreferences):
            prefs = None
        if prefs is not self._prefs:
            if self._prefs is not None:
                self._prefs.changed.disconnect(self._preferences_changed)
            self._prefs = prefs
            if prefs is not None:
                prefs.changed.connect(self._preferences_changed)
        self._profile = dict(profile or {})
        self._reload()

    def enable_answer_detail(self, enabled=True):
        """Use only for selected models. The empty composer opens the picker directly."""
        if self._answer_detail_enabled == bool(enabled):
            return
        self.popup.hide()
        self._answer_detail_enabled = bool(enabled)
        self._caption()

    enable_agent_effort = enable_answer_detail

    def agent_effort(self):
        """Legacy callers receive the neutral default. Research is a model decision."""
        return "standard"

    def response_verbosity(self):
        return self._verbosity

    def turn_profile(self):
        """Freeze the displayed choices for this request, without the account or prompt."""
        if not self.has_overrides():
            return ()
        details = []
        for field, label in ((self.effort_field, "Reasoning"), (_LOCAL, "Thinking"), (self.speed_field, "Speed")):
            if field in self._choices and (active := self._active(field)):
                details.append((label, _label(active)))
        if self._answer_detail_enabled and self._verbosity != "automatic":
            details.append(("Answer detail", self._verbosity.title()))
        return tuple(details)

    def _select_style(self, value):
        if value in LEVELS and value != self._verbosity:
            self._verbosity = value
            self._caption()
            if self.popup.isVisible():
                self.popup.sync(self)

    def _select_agent(self, level):
        """Ignore obsolete research selections from older callers."""

    def set_local(self, toggle, metadata):
        """Use the existing local thinking switch and only advertised named levels."""
        metadata = metadata if isinstance(metadata, dict) else {}
        values = metadata.get("values")
        self.set_route(None, None, reasoning_required=values == [True])
        levels = tuple(dict.fromkeys(
            item for item in values if isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,32}", item)
        )) if isinstance(values, list) else ()
        if not levels and isinstance(values, list) and not (True in values and False in values):
            return
        self._toggle = toggle
        self._choices = {_LOCAL: levels or ("on",)}
        self._local_level = metadata.get("default") if metadata.get("default") in levels else None
        self._local_off = not levels or False in values
        if not self._local_off:
            toggle.setChecked(True)
        self._saved = {}
        self._local_default = (self._local_level, toggle.isChecked())
        self._toggle.toggled.connect(self._local_changed)
        self._caption()

    def _local_changed(self):
        self._caption()
        if self.popup.isVisible():
            self.popup.sync(self)

    def _preferences_changed(self):
        # Keep the active slider in place while the other composer reloads.
        if not self._publishing:
            self._reload()

    def _reload(self):
        self.popup.hide()
        profile = self._profile or {}
        provider = profile.get("provider")
        self.effort_field, self.speed_field = api_controls.fields(provider)
        self._choices = {}
        if provider not in ("openai", "chatgpt") and provider not in api_controls.PROVIDERS:
            self._saved = {}
            self._defaults = {}
            self._caption()
            return
        model = profile.get("model", "")
        protocol = "codex" if provider == "chatgpt" else profile.get("protocol", "chat")
        row = {}
        if protocol == "codex" and self._prefs:
            rows = self._prefs.catalog(profile)
            row = next((r for r in rows if (r.get("default") if model == "default" else r["id"] == model)), {})
        selected = row.get("id", model)
        if provider in api_controls.PROVIDERS:
            spec = api_controls.spec(provider, selected)
            efforts, tiers = spec["efforts"], spec["service_tiers"]
        else:
            spec = {**_known_model(selected, protocol), **row}
            if "efforts" in row:
                # A supplied list does not imply any particular default.
                spec["default_effort"] = row.get("default_effort")
            efforts = tuple(i for i in spec["efforts"] if i in CODEX_EFFORTS)
            tiers = tuple(i for i in spec["service_tiers"] if i != "default"
                          and (protocol != "codex" or i in CODEX_SERVICE_TIERS))
        if efforts:
            self._choices[self.effort_field] = efforts
        if tiers:
            self._choices[self.speed_field] = ("default", *tiers)
        self._defaults = {self.effort_field: spec.get("default_effort"),
                          self.speed_field: spec.get("default_service_tier")}
        if protocol == "codex" and not self._defaults[self.speed_field]:
            self._defaults[self.speed_field] = "default"
        for field, value in self._defaults.items():
            if value not in self._choices.get(field, ()):
                self._defaults[field] = None
        identity = [provider, profile.get("id"), profile.get("account_ref"), profile.get("base_url"), protocol, selected]
        key = "modelControls/" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        if self._prefs:
            self._saved = self._prefs.read(key)
        elif self._key != key:
            self._saved = {}
        self._key = key
        self._saved = self.options()
        self._caption()

    def options(self):
        if self._toggle is not None:
            if self._local_level and (self._toggle.isChecked() or not self._local_off):
                return {_LOCAL: self._local_level}
            return {}
        return {field: self._saved[field] for field, allowed in self._choices.items()
                if self._saved.get(field) in allowed}

    def _active(self, field):
        if self._toggle is not None:
            if field != _LOCAL:
                return None
            if self._local_off and not self._toggle.isChecked():
                return "off"
            return self._local_level or ("on" if self._choices[_LOCAL] == ("on",) else None)
        return self._saved.get(field, self._defaults.get(field))

    def _caption(self):
        tier = self._active(self.speed_field)
        parts = []
        if self.effort_field in self._choices:
            parts.append("Reasoning effort · " + _label(self._active(self.effort_field)))
        if self.speed_field in self._choices:
            parts.append("Speed · " + (_label(tier) if tier else "Project default"))
        if _LOCAL in self._choices:
            parts.append("Thinking · " + _label(self._active(_LOCAL)))
        label = (_label(self._active(self.effort_field)) if self.effort_field in self._choices
                 else _label(tier) if tier else "Speed")
        if _LOCAL in self._choices:
            label = {"on": "Thinking", "off": "Off"}.get(self._active(_LOCAL), _label(self._active(_LOCAL)))
        if not self._choices:
            label = ""
        if self._answer_detail_enabled:
            parts.append("Answer detail " + self._verbosity.title())
        self.set_variant(label, ", ".join(parts))

    def has_overrides(self):
        if self._verbosity != "automatic":
            return True
        if self._toggle is not None:
            return (self._local_level, self._toggle.isChecked()) != self._local_default
        return bool(self._saved)

    def _select(self, field, value):
        if not self.isEnabled():
            return
        if field is None:
            self._select_style("automatic")
        if not self._choices:
            return
        if self._toggle is not None:
            if field is None:
                self._local_level, checked = self._local_default
                self._toggle.setChecked(checked)
            elif field == _LOCAL:
                if value in self._choices[_LOCAL] and value != "on":
                    self._local_level = value
                self._toggle.setChecked(value != "off")
        elif field is None:
            self._saved = {}
        elif value in self._choices.get(field, ()):
            self._saved[field] = value
        else:
            return
        if self._prefs:
            self._publishing = True
            try:
                self._prefs.save(self._key, self.options())
            finally:
                self._publishing = False
        self._caption()
        if self.popup.isVisible():
            self.popup.sync(self)

    def show_options(self):
        if not self.isEnabled():
            return
        if not self._choices and not self._answer_detail_enabled:
            self.picker_requested.emit()
            return
        menu = self.popup
        field = _LOCAL if _LOCAL in self._choices else self.effort_field if self.effort_field in self._choices else None
        choices = self._choices.get(field, ())
        if field == _LOCAL and self._local_off:
            choices = ("off", *choices)
        name = self._name or (self._profile or {}).get("model") or "Choose model"
        menu.build(self, name, field, choices, self._choices.get(self.speed_field, ()))
        origin = self.popup_origin(menu.sizeHint())
        menu.popup(origin)
        # QMenu can clamp a negative layer-local coordinate to zero even
        # when the compositor has room above the floating panel.
        if self.window().windowType() == Qt.Tool and (origin.y() < 0 or origin.x() < 0):
            menu.move(origin)

    def popup_origin(self, size):
        # Keep the draft visible when comparing settings. Standalone
        # buttons anchor to their own row.
        composer = self.parentWidget()
        if composer is None or composer.objectName() != "ComposerGroup":
            composer = self
        host = self.window()
        if host.windowType() == Qt.Tool and host.width() <= 500:
            anchor = self.mapTo(host, self.rect().center())
            position = getattr(getattr(host, "controller", None), "position", None)
            frame = position.rect() if position else host.geometry()
            # Work in panel coordinates. Wayland's layer origin can differ
            # from Qt's global origin, including on a secondary monitor.
            bounds = self.screen().availableGeometry().translated(-frame.topLeft()).adjusted(5, 5, -5, -5)
            x = max(8, min(anchor.x() - size.width()//2, host.width() - size.width() - 8))
            y = composer.mapTo(host, QPoint()).y() - size.height() - 6
            if y < bounds.top():
                below = composer.mapTo(host, QPoint(0, composer.height() + 6)).y()
                if below + size.height() <= bounds.bottom() + 1:
                    y = below
                elif host.width() + 8 + size.width() <= bounds.right() + 1:
                    x = host.width() + 8
                    y = anchor.y() - size.height()//2
                elif -8 - size.width() >= bounds.left():
                    x = -8 - size.width()
                    y = anchor.y() - size.height()//2
            x = max(bounds.left(), min(x, bounds.right() - size.width() + 1))
            y = max(bounds.top(), min(y, bounds.bottom() - size.height() + 1))
            return host.mapToGlobal(QPoint(x, y))
        bounds = self.screen().availableGeometry()
        origin = self.mapToGlobal(QPoint(self.width() - size.width(), 0))
        origin.setY(composer.mapToGlobal(QPoint(0, -size.height() - 6)).y())
        if origin.y() < bounds.top():
            below = composer.mapToGlobal(QPoint(0, composer.height() + 6)).y()
            if below + size.height() <= bounds.bottom():
                origin.setY(below)
            else:
                # A tall catalog can straddle the middle of an empty conversation.
                left = self.mapToGlobal(QPoint(-size.width()-8, 0))
                origin.setX(max(bounds.left(), left.x()))
                origin.setY(max(bounds.top(), min(left.y() - size.height() // 2,
                                                  bounds.bottom() - size.height())))
        origin.setX(max(bounds.left(), min(origin.x(), bounds.right() - size.width() + 1)))
        return origin
