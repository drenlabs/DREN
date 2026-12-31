# SPDX-License-Identifier: GPL-3.0-only
"""Composer controls shared by Chat and Swarm. No network calls or credentials."""
import hashlib
import json
from pathlib import Path
import re

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget, QWidgetAction

import api_controls
from harness_context import LEVELS
from codex_account import CODEX_EFFORTS, CODEX_SERVICE_TIERS, _model_options
from effort_slider import EffortSlider, ModelSummaryButton
from chat_controls import ComposerModelButton
from glass_theme import scaled_px, theme
from popup_widgets import GlassMenu, _sample_backdrop


_LABELS = {"none": "Off", "xhigh": "Extra high", "max": "Max", "default": "Standard",
           "priority": "Fast", "ultrafast": "Ultrafast"}
_LOCAL = "ollama_effort"
_AGENT_LEVELS = ("standard", "high", "max")
_AGENT_TIPS = ("Use enabled tools without an extra search.", "Check the web.", "Check the web and papers.")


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
        elif kind == "more":
            painter.drawPolyline([QPointF(7, 4), QPointF(12, 9), QPointF(7, 14)])
        elif kind == "chevron":
            painter.drawPolyline([QPointF(4, 7), QPointF(9, 12), QPointF(14, 7)])
        else:
            path = QPainterPath(QPointF(9, 9))
            path.cubicTo(4, 1, -1, 7, 2, 11)
            path.cubicTo(4, 13, 6, 13, 9, 9)
            path.cubicTo(12, 5, 14, 5, 16, 7)
            path.cubicTo(19, 11, 14, 17, 9, 9)
            painter.drawPath(path)
    return QIcon(pixmap)


class _OptionsMenu(GlassMenu):
    """Start with a single rail. Reveal model-specific controls on demand."""
    slider = persistent_button = None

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

    def _tool(self, card, px, x, y, label, button_type=QPushButton):
        button = button_type(card)
        button.setGeometry(x, y, px(30), px(30))
        button.setIconSize(QSize(px(17), px(17)))
        button.setAccessibleName(label)
        button.setToolTip(label)
        button.setCursor(Qt.PointingHandCursor)
        button.setFocusPolicy(Qt.StrongFocus)
        button.installEventFilter(self)
        return button

    def _model_row(self, card, px, name, owner):
        # A shared footer keeps the disclosure at the same screen position.
        width = card.width()
        y = px(5)
        self.speed_button = self._tool(card, px, px(1), y, "Speed")
        self.speed_button.setCheckable(True)
        self.speed_button.clicked.connect(self.toggle_speed)
        reset_x = px(33 if self.speed_actions else 1)
        self.reset_button = self._tool(card, px, reset_x, y, "Use defaults")
        self.reset_button.setIcon(_icon("reset", theme().colors["muted"]))
        self.reset_button.clicked.connect(lambda: owner._select(None, None))
        start = reset_x + px(33)
        button = self.model_button = self._tool(card, px, start, y, "Choose model, " + name)
        button.setObjectName("ModelName")
        button.setFixedWidth(width - start - px(34))
        button.setLayoutDirection(Qt.RightToLeft)
        button.setIcon(_icon("more", theme().colors["muted"]))
        button.setIconSize(QSize(px(14), px(14)))
        self._model_text(button, name, px(28))
        button.setToolTip(name)
        button.clicked.connect(self.open_picker)

    @staticmethod
    def _model_text(button, name, margin):
        button.ensurePolished()
        short = button.fontMetrics().elidedText(name, Qt.ElideMiddle, button.width() - margin)
        button.setText(short.replace("&", "&&"))

    def build(self, owner, name, field, choices, speeds):
        self.clear()
        self.slider = self.persistent_button = self.summary_button = None
        self.agent_slider = self.style_slider = self.agent_action = None
        self.speed_actions = []
        self.speed_warning = None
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
        if speeds:
            self._add_speeds(owner, speeds)

        self.effort_label = None
        if field or speeds:
            _, detail = self._panel(width)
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

        if owner._agent_enabled:
            self._add_agent_section(owner, width, px)

        # Grow away from the composer, keeping the disclosure under the pointer.
        self.detail_actions = [a for a in self.actions()
                               if a not in self.speed_actions and a is not self.speed_warning]
        self.rail_action, rail = self._panel(width)
        rail.setFixedHeight(px(40))
        self.details_button = self._tool(rail, px, width - px(32), px(5), "Model settings")
        self.details_button.setCheckable(True)
        self.details_button.clicked.connect(self.toggle_details)
        self._model_row(rail, px, name, owner)
        if use_rail:
            slider = self.slider = EffortSlider(levels, tuple(map(_label, levels)), owner._active(field))
            slider.setParent(rail)
            slider.setToolTip("  →  ".join(slider.labels))
            self._compact_bounds = (px(3), 0, width - px(39), rail.height())
            self._expanded_bounds = (px(5), detail.height(), width - px(10), rail.height())
            detail.setFixedHeight(detail.height() + rail.height())
            slider.preview.connect(self.show_effort)
            slider.sliderPressed.connect(lambda: self.setActiveAction(self.rail_action))
            slider.installEventFilter(self)

            def selected(index):
                if self.isVisible() and self.slider is slider and index >= 0:
                    owner._select(field, levels[index])
            slider.valueChanged.connect(selected)
        else:
            message = ("Reasoning is always on." if owner._reasoning_required else
                       "One reasoning level available." if choices else
                       "No reasoning control for this model.")
            summary = self.summary_button = self._tool(rail, px, 0, 0, name, ModelSummaryButton)
            summary.setObjectName("ModelSummary")
            summary.setFixedSize(width - px(34), rail.height())
            self._model_text(summary, name, px(18))
            summary.setToolTip(name + "\n" + message)
            summary.setAccessibleDescription(message)
            summary.setFocusPolicy(Qt.NoFocus)
            summary.clicked.connect(self.details_button.click)
            self.details_button.setAccessibleDescription(name + ". " + message)
        self._display_details(False)
        self.sync(owner)

    def _add_speeds(self, owner, speeds):
        for tier in speeds:
            item = self.add_choice(owner, self.speed_field, tier)
            item.setVisible(False)
            self.speed_actions.append(item)
        note = "Faster speeds can cost more"
        if "performance" in speeds:
            note = "Performance requires Enterprise"
        elif speeds == ("default", "flex"):
            note = "Flex can take longer"
        label = QLabel(note)
        label.setObjectName("EffortDetail")
        label.setAlignment(Qt.AlignCenter)
        label.setContentsMargins(0, 3, 0, 4)
        warning = self.speed_warning = QWidgetAction(self)
        warning.setDefaultWidget(label)
        warning.setEnabled(False)
        warning.setVisible(False)
        self.addAction(warning)

    @staticmethod
    def _visible(action, visible):
        # A hidden QWidgetAction can otherwise leave its widget painted at
        # its last position when the menu shrinks.
        action.setVisible(visible)
        if isinstance(action, QWidgetAction):
            action.defaultWidget().setVisible(visible)

    def _display_details(self, expanded):
        for action in self.detail_actions:
            self._visible(action, expanded)
        if self.slider is not None:
            # Move the same control above the two extra settings, retaining
            # its value, preview connections and input handling.
            self.slider.compact = not expanded
            self.slider.setParent(self.effort_label.parentWidget() if expanded else self.rail_action.defaultWidget())
            self.slider.setGeometry(*(self._expanded_bounds if expanded else self._compact_bounds))
            self.slider.show()
        else:
            self.summary_button.setVisible(not expanded)
        self.model_button.setVisible(expanded)
        self.reset_button.setVisible(expanded)
        self.speed_button.setVisible(expanded and bool(self.speed_actions))
        button = self.details_button
        button.setIcon(_icon("chevron" if expanded else "more", theme().colors["ink"]))
        label = "Hide model settings" if expanded else "Show model settings"
        button.setAccessibleName(label)
        button.setToolTip(label)

    def _reposition(self):
        self.adjustSize()
        self.move(self.parentWidget().popup_origin(self.sizeHint()))
        self._backdrop = _sample_backdrop(self, self.parentWidget())
        self.update()

    def toggle_details(self, expanded):
        if not expanded and self.speed_button.isChecked():
            self._show_speeds(False)
        self.setActiveAction(None)
        self._display_details(expanded)
        self._reposition()
        self.details_button.setFocus(Qt.OtherFocusReason)

    def _add_agent_section(self, owner, width, px):
        self.agent_action, section = self._panel(width)

        def control(y, title, levels, labels, current, select):
            heading, value = self._heading(section, px, px(y), title)
            slider = EffortSlider(levels, labels, current, secondary=True)
            slider.setParent(section)
            slider.setAccessibleName(title)
            slider.setGeometry(px(5), heading.geometry().bottom() + 1, width - px(10), px(35))
            slider.installEventFilter(self)
            slider.sliderPressed.connect(lambda: self.setActiveAction(self.agent_action))
            slider.preview.connect(value.setText)
            value.setText(slider.accessibleDescription())

            def commit(index):
                if (self.isVisible() and owner.isEnabled() and slider in (self.agent_slider, self.style_slider)
                        and 0 <= index < len(levels)):
                    select(levels[index])
            slider.valueChanged.connect(commit)
            return heading, value, slider

        _, self.agent_label, self.agent_slider = control(
            4, "Agent effort", _AGENT_LEVELS, tuple(map(_label, _AGENT_LEVELS)),
            owner.agent_effort(), owner._select_agent)
        self.agent_slider.setToolTip("High checks the web. Max adds papers.")
        self.style_heading, self.style_label, self.style_slider = control(
            64, "Answer detail", LEVELS, ("Auto", "Concise", "Standard", "Detailed"),
            owner.response_verbosity(), owner._select_style)
        self.style_slider.setToolTip("Auto  →  Concise  →  Standard  →  Detailed")
        section.setFixedHeight(px(124))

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

    def _show_speeds(self, expand):
        self.speed_button.setChecked(expand)
        if self.agent_action and self.parentWidget().window().width() <= 500:
            self._visible(self.agent_action, not expand)
        self._visible(self.speed_warning, expand)
        for action in self.speed_actions:
            action.setVisible(expand)

    def toggle_speed(self):
        expand = not self.speed_actions[0].isVisible()
        self._show_speeds(expand)
        self._reposition()
        if expand:
            self.setFocus(Qt.OtherFocusReason)
            selected = next((item for item in self.speed_actions if item.isChecked()), self.speed_actions[0])
            self.setActiveAction(selected)
        else:
            self.setActiveAction(None)

    def sync(self, owner):
        tier = owner._active(self.speed_field)
        active = owner._active(self.field)
        if self.slider is not None:
            self.slider.set_active(active)
            self.slider.set_speed(tier)
        else:
            self.summary_button.set_speed(tier)
        if self.persistent_button is not None:
            self.persistent_button.setChecked(active == "persistent")
            self.persistent_button.setIcon(_icon("persistent", "white" if active == "persistent" else self.accent()))
        if self.effort_label is not None:
            self.show_effort(_label(active) if self.field else _label(tier))
        fast = tier in ("priority", "fast", "performance", "ultrafast")
        self.speed_button.setIcon(_icon("speed", self.accent() if fast else theme().colors["muted"]))
        speed = "Speed, " + (_label(tier) if tier else "Project default")
        self.speed_button.setToolTip(speed)
        self.speed_button.setAccessibleName(speed)
        self.reset_button.setEnabled(owner.has_overrides())
        if self.agent_slider is not None:
            self.agent_slider.set_active(owner.agent_effort())
            self.style_slider.set_active(owner.response_verbosity())
            self.agent_slider.set_speed(tier)
            self.style_slider.set_speed(tier)
            self.agent_label.setToolTip(_AGENT_TIPS[self.agent_slider.value()])
        for action in self.actions():
            data = action.data()
            if data:
                action.setChecked(owner._active(data[0]) == data[1])
                if action.isChecked() and action.isVisible() and action in self.speed_actions:
                    self.setActiveAction(action)

    def _pick_speed(self, action):
        data = action.data() if action and action.isEnabled() else None
        if data and data[0] == self.speed_field and not (self.slider and self.slider.isSliderDown()):
            action.trigger()
            return True
        return False

    def mouseReleaseEvent(self, event):
        action = self.actionAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and action is self.activeAction() and self._pick_speed(action):
            return
        super().mouseReleaseEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if QApplication.platformName().startswith("wayland") and self.windowHandle():
            self.windowHandle().installEventFilter(self)

    def eventFilter(self, watched, event):
        # Wayland can retain the old window-local pointer position when
        # the popup grows upward without a mouse move. Correct hit testing
        # before Qt dispatches a stationary click to the old row. Both the
        # settings chevron and the speed menu resize the popup from its foot.
        if (event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease)
                and watched is self.windowHandle() and event.button() == Qt.LeftButton):
            point = self.mapFromGlobal(event.globalPosition())
            if ((point - event.position()).manhattanLength() > 1
                    and self.childAt(point.toPoint()) in (self.details_button, self.speed_button)):
                click = QMouseEvent(event.type(), point, event.globalPosition(), event.button(),
                                    event.buttons(), event.modifiers(), event.pointingDevice())
                click.setTimestamp(event.timestamp())
                QApplication.sendEvent(watched, click)
                return True
        if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Tab, Qt.Key_Backtab):
            self.keyPressEvent(event)
            return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        # QMenu owns the keyboard grab on some platforms, the embedded
        # widgets own it on others. Keep the same tab order on both.
        key = event.key()
        if key in (Qt.Key_Tab, Qt.Key_Backtab):
            buttons = [self.slider, self.details_button, self.speed_button, self.model_button, self.reset_button,
                       self.persistent_button, self.agent_slider, self.style_slider]
            order = [b for b in buttons if b and b.isVisible() and b.isEnabled()]
            step = -1 if key == Qt.Key_Backtab or event.modifiers() & Qt.ShiftModifier else 1
            # Keys already address the slider on open. With no slider, let
            # the first Tab land on the first available control.
            initial = 0 if self.slider is not None or step < 0 else -1
            current = next((i for i, b in enumerate(order) if b.hasFocus()), initial)
            self.setActiveAction(None)
            order[(current+step) % len(order)].setFocus(Qt.TabFocusReason)
            return
        for slider in (self.agent_slider, self.style_slider, self.slider):
            if slider is None:
                continue
            if key == Qt.Key_Escape:
                slider.cancel_drag()
            elif slider.hasFocus() and slider.step_key(key):
                return
        if key in (Qt.Key_Up, Qt.Key_Down) and self.activeAction() in self.speed_actions:
            tiers = self.speed_actions
            index = tiers.index(self.activeAction()) + (1 if key == Qt.Key_Down else -1)
            self.setActiveAction(tiers[index % len(tiers)])
            return
        if key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            if self._pick_speed(self.activeAction()):
                return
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
QWidget#ModelCard QPushButton#ModelSummary {{ text-align: left; padding-left: {scaled_px(9, scale)}px; }}
QWidget#ModelCard QPushButton#ModelName, QWidget#ModelCard QPushButton#ModelSummary {{ color: {colors['ink']}; font-size: {scaled_px(14, scale)}px; font-weight: 600; }}
QWidget#ModelCard QPushButton:hover, QWidget#ModelCard QPushButton:checked {{ background: rgba(167,141,255,35); color: {colors['ink']}; }}
QWidget#ModelCard QPushButton:focus {{ border-color: {self.accent()}; }}
QWidget#ModelCard QPushButton#Persistent {{ border-radius: {radius}px; background: rgba(153,107,255,44); border-color: rgba(185,142,255,92); }}
QWidget#ModelCard QPushButton#Persistent:hover, QWidget#ModelCard QPushButton#Persistent:focus {{ border-color: {self.accent()}; }}
QWidget#ModelCard QPushButton#Persistent:checked {{ background: #7442d1; border-color: #ded0ff; }}
"""


class ModelControls(ComposerModelButton):
    """Single composer entry point for the model, reasoning effort and speed."""
    picker_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.popup = _OptionsMenu(self, anchored=True)
        self.popup.setToolTipsVisible(True)
        self._prefs = self._profile = None
        self._agent_enabled = False
        self._agent_effort = "standard"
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
            self._select_agent("standard")
            self._select_style("automatic")
        super().set_model_name(name, switched, details=details)

    def set_route(self, profile, store, *, reasoning_required=False):
        self._reasoning_required = reasoning_required
        self._agent_effort = "standard"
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

    def enable_agent_effort(self, enabled=True):
        """Use only for selected models. The empty composer opens the picker directly."""
        if self._agent_enabled == bool(enabled):
            return
        self.popup.hide()
        self._agent_enabled = bool(enabled)
        self._agent_effort = "standard"
        self._caption()

    def agent_effort(self):
        """Per-composer research choice, separate from provider request settings."""
        return self._agent_effort

    def response_verbosity(self):
        return self._verbosity

    def _select_style(self, value):
        if value in LEVELS and value != self._verbosity:
            self._verbosity = value
            self._caption()
            if self.popup.isVisible():
                self.popup.sync(self)

    def _select_agent(self, level):
        if self._agent_enabled and level in _AGENT_LEVELS and self._agent_effort != level:
            self._agent_effort = level
            self._caption()
            if self.popup.isVisible():
                self.popup.sync(self)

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
        if self._agent_enabled:
            parts.append("Agent effort " + _label(self._agent_effort))
            parts.append("Answer detail " + self._verbosity.title())
            if self._agent_effort != "standard":
                scope = "Web" if self._agent_effort == "high" else "Research"
                label = " · ".join(filter(None, (label, scope)))
        self.set_variant(label, ", ".join(parts))

    def _draw_caption(self, painter):
        # Keep the model and reasoning legible when the floating composer
        # can't fit a third word. The tooltip and accessible name stay full.
        effort, separator, _ = self._variant.partition(" · ")
        metrics = self.fontMetrics()
        model = self._name.partition(" ")[0] if self._name.startswith("GPT-") else self._name
        available = self.width() - 14
        if not separator or metrics.horizontalAdvance(model + " " + self._variant) <= available:
            return super()._draw_caption(painter)
        painter.save()
        painter.setFont(self.font())
        painter.setClipRect(self.rect())
        colors = theme().colors
        status = QColor(self.popup.accent() if self.isEnabled() else colors["quiet"])
        ink = QColor(colors["ink" if self.isEnabled() else "quiet"])
        if effort == "Persistent":
            effort = "∞"
        text = metrics.elidedText(effort, Qt.ElideRight, max(0, available - 53))
        suffix = " " + text
        remaining = available - 18 - metrics.horizontalAdvance(suffix)
        model = metrics.elidedText(model, Qt.ElideRight, max(0, remaining))
        x = 7 + (remaining - metrics.horizontalAdvance(model)) / 2
        y = (self.height() + metrics.ascent() - metrics.descent()) / 2
        painter.setPen(ink)
        painter.drawText(QPointF(x, y), model)
        x += metrics.horizontalAdvance(model)
        painter.setPen(status)
        painter.drawText(QPointF(x, y), suffix)
        painter.translate(x + metrics.horizontalAdvance(suffix) + 10, self.height()/2 - 1)
        painter.setPen(QPen(status, 1.5, Qt.SolidLine, Qt.RoundCap))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(), 4.6, 4.6)
        painter.drawLine(QPointF(3.5, 3.5), QPointF(7, 7))
        painter.restore()

    def has_overrides(self):
        if self._agent_effort != "standard" or self._verbosity != "automatic":
            return True
        if self._toggle is not None:
            return (self._local_level, self._toggle.isChecked()) != self._local_default
        return bool(self._saved)

    def _select(self, field, value):
        if not self.isEnabled():
            return
        if field is None:
            self._select_agent("standard")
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
        if not self._choices and not self._agent_enabled:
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
        # Keep the draft visible while comparing settings, even when the
        # speed list expands. Standalone buttons anchor to their own row.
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
