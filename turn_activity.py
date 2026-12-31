# SPDX-License-Identifier: GPL-3.0-only
"""Transient, local-only progress for the active Chat or Swarm turn."""
from threading import Lock
from time import monotonic

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFontDatabase, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from glass_theme import _alpha, scaled_px, surface_colors, theme
from persistent_status import duration


class ProcessPreview:
    """A bounded worker mailbox. GUI reads coalesce bursts without queuing stdout."""
    def __init__(self, forward=None):
        self._forward = forward
        self._lock = Lock()
        self._state = None
        self._partial = ""
        self._ended_cr = False

    def started(self, argv):
        from session_activity import command_preview
        view = command_preview(argv)
        with self._lock:
            self._partial = ""
            self._ended_cr = False
            self._state = (view["text"], monotonic(), "")

    def __call__(self, text):
        if self._forward:
            self._forward(text)
        from session_activity import preview_line
        with self._lock:
            if self._state is None or self._state[0] == "Hidden for privacy":
                return
            # A chunk can end halfway through a credential. Only consider
            # complete lines and discard an overlong line in its entirety.
            # Windows CRLF may straddle reads. Progress meters also use a
            # single carriage return to overwrite their previous line.
            if self._ended_cr and text.startswith("\n"):
                text = text[1:]
            self._ended_cr = text.endswith("\r")
            lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if len(lines) == 1:
                self._partial = (self._partial + text)[:2049]
                return
            last = (self._partial if len(lines) == 2 else "") + lines[-2]
            self._partial = lines[-1][:2049]
            self._state = (*self._state[:2], preview_line(last))

    def read(self):
        with self._lock:
            return self._state


def chat_tasks(page):
    """Only active task objects can supply progress. Never use a proposed argv."""
    tasks = (page.tool_runner.task, page.harness.task, page.local_operator.task,
             page.account_commands.task, page.diagnostics.runner, page.account_commands.fixed.runner)
    return ((task, "") for task in tasks)


def team_tasks(engine):
    bridge = engine.account_tools
    account = getattr(bridge, "runner", None)
    fixed = getattr(bridge, "fixed", None)
    entry = getattr(bridge, "entry", None)
    account_role = entry.get("role", "") if isinstance(entry, dict) else ""
    review_role = (engine._review or {}).get("role", "")
    return ((engine.tools.runner.task, (engine.tools.pending or {}).get("role", "")),
            (getattr(account, "task", None), account_role),
            (engine._operator_task, review_role), (engine._command_runner, review_role),
            (getattr(bridge, "operator", None), account_role),
            (getattr(fixed, "runner", None), account_role))


class _Moon(QWidget):
    """A countdown ring whose motion is driven by the actual remaining time."""
    remaining = 1.

    def paintEvent(self, event):
        colors = surface_colors(self)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(self.width()/24, self.height()/24)
        orbit = QRectF(1, 1, 22, 22)
        p.setPen(QPen(_alpha(colors["accent"], 55), 1.4))
        p.drawEllipse(orbit)
        gradient = QLinearGradient(3, 2, 20, 22)
        gradient.setColorAt(0, QColor(colors["secondary"]))
        gradient.setColorAt(1, QColor(colors["accent"]))
        p.setPen(QPen(gradient, 1.6, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(orbit, 90*16, -round(5760*self.remaining))
        moon, offset = QPainterPath(), QPainterPath()
        moon.addEllipse(QRectF(6, 6, 12.6, 12.6))
        offset.addEllipse(QRectF(10, 3, 11.5, 11.5))
        p.fillPath(moon.subtracted(offset), gradient)
        glint = QPainterPath()
        glint.moveTo(15.5, 5)
        for x, y in ((16.2, 7.6), (18.5, 8.3), (16.2, 9), (15.5, 11.5),
                     (14.8, 9), (12.4, 8.3), (14.8, 7.6)):
            glint.lineTo(x, y)
        p.fillPath(glint, QColor(colors["ink"]))
        p.end()


class _Elided(QLabel):
    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        self.full = ""

    def display(self, text):
        if self.full != text:
            self.full = text
            self.setAccessibleName(text)
            self.fit()

    def fit(self):
        from html import escape
        small = self.fontMetrics().elidedText(self.full, Qt.ElideMiddle, max(0, self.contentsRect().width()))
        self.setText(small)
        self.setToolTip("<qt>" + escape(self.full) + "</qt>" if small != self.full else "")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


class TurnActivity(QWidget):
    """Live process or tool, and an interruptible clock for the next sleeping agent."""
    def __init__(self, waits, tasks, role_name=str):
        super().__init__()
        self.waits, self.tasks, self.role_name = waits, tasks, role_name
        self._wake_actor = None
        self._sleep_text = ""
        self._notes = {}
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self.refresh)
        layout = QVBoxLayout(self)
        layout.setSpacing(0)
        self.line = QWidget()
        row = QHBoxLayout(self.line)
        row.setContentsMargins(0, 0, 0, 0)
        self.mark = QLabel(">_")
        self.title, self.tail = _Elided(), _Elided()
        self.elapsed = QLabel()
        self.elapsed.setTextFormat(Qt.PlainText)
        row.addWidget(self.mark)
        row.addWidget(self.title, 1)
        row.addWidget(self.elapsed)
        layout.addWidget(self.line)
        layout.addWidget(self.tail)
        self.sleep = QWidget()
        bar = QHBoxLayout(self.sleep)
        bar.setContentsMargins(0, 0, 0, 0)
        self.moon = _Moon()
        self.sleep_label = _Elided()
        self.sleep_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.time_left = QLabel()
        self.time_left.setAlignment(Qt.AlignCenter)
        self.time_left.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.wake = QPushButton("Wake now")
        self.wake.setObjectName("Quiet")
        self.wake.setCursor(Qt.PointingHandCursor)
        self.wake.clicked.connect(self._wake)
        bar.addWidget(self.moon)
        bar.addWidget(self.sleep_label)
        bar.addWidget(self.time_left)
        bar.addWidget(self.wake)
        layout.addWidget(self.sleep, 0, Qt.AlignHCenter)
        self.poll = QTimer(self)
        self.poll.setInterval(100)
        self.poll.timeout.connect(self.refresh)
        waits.changed.connect(self.refresh)
        theme().changed.connect(self._style)
        theme().zoom_changed.connect(self._style)
        self.hide()
        self._style()

    def progress(self, actor, text):
        # Only a provider's explicit assistant commentary is routed here.
        # Plain text and no links, execution, replay, or capture.
        self._notes.pop(actor, None)
        text = " ".join(text[:1024].split())
        if text and not text.startswith(("{", "<", "[")):
            self._notes[actor] = text
        if not self._debounce.isActive():
            self._debounce.start(60)

    def clear_progress(self):
        if self._notes or self._debounce.isActive():
            self._notes.clear()
            self._debounce.stop()
            self.refresh()

    def _wake(self):
        if self._wake_actor is not None:
            self.waits.wake(self._wake_actor)

    def _style(self):
        z = theme().zoom_percent
        colors = surface_colors(self)
        pad = scaled_px(10, z)
        self.layout().setContentsMargins(pad, pad//2, pad, pad//2)
        self.sleep.layout().setSpacing(scaled_px(8, z))
        self.moon.setFixedSize(scaled_px(23, z), scaled_px(23, z))
        radius = scaled_px(11, z)
        def fill(alpha):
            return _alpha(colors["accent"], alpha).name(QColor.HexArgb)
        self.wake.setStyleSheet(
            f'QPushButton#Quiet{{color:{colors["ink"]};background:{fill(34)};font-weight:600;'
            f'border:1px solid {fill(46)};border-radius:{radius}px;padding:0 {pad}px;'
            f'min-height:{scaled_px(24,z)}px;font-size:{scaled_px(13,z)}px}}'
            f'QPushButton#Quiet:hover{{background:{fill(64)}}}'
            f'QPushButton#Quiet:focus{{border-color:{colors["accent"]}}}'
            f'QPushButton#Quiet:pressed{{background:{fill(84)}}}')
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPixelSize(scaled_px(13, z))
        for widget in (self.mark, self.title, self.tail):
            widget.setFont(mono)
        for widget in (self.mark, self.title, self.tail, self.elapsed, self.time_left, self.sleep_label):
            key = "accent" if widget in (self.mark, self.time_left) else (
                "ink" if widget in (self.title, self.sleep_label) else "muted")
            widget.setStyleSheet(f'color:{colors[key]};background:transparent;font-size:{scaled_px(13,z)}px')
        self.tail.setContentsMargins(pad * 2, 0, 0, 0)
        for label in (self.title, self.tail, self.sleep_label):
            label.fit()
        self._fit_sleep()
        self.update()

    def _fit_sleep(self):
        if not self._sleep_text or self._wake_actor is None:
            return
        bar = self.sleep.layout()
        ticks = "".join("8" if ch.isdigit() else ch for ch in self.time_left.text())
        clock_width = self.time_left.fontMetrics().horizontalAdvance(ticks) + 2
        self.time_left.setFixedWidth(clock_width)
        usable = (self.width() - self.moon.width() - clock_width
                  - 3*bar.spacing() - 2*self.layout().contentsMargins().left())
        label = self._sleep_text
        measure = self.sleep_label.fontMetrics().horizontalAdvance
        short = "Sleeping" if self._wake_actor == "Chat" else self.role_name(self._wake_actor)
        button_text = "Wake" if usable < measure(short)+scaled_px(92, theme().zoom_percent) else "Wake now"
        if self.wake.text() != button_text:
            self.wake.setText(button_text)
        available = max(0, usable - self.wake.sizeHint().width())
        if measure(label)+3 > available:
            label = short
        width = measure(label)+3
        self.sleep_label.setFixedWidth(width if width <= available else 0)
        self.sleep_label.display(label)
        self.moon.setToolTip(self._sleep_text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_sleep()

    def paintEvent(self, event):
        colors = surface_colors(self)
        bg, edge = QColor(colors["field"]), QColor(colors["line"])
        edge.setAlpha(77)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        r = scaled_px(12, theme().zoom_percent)
        if self.line.isHidden() and not self.sleep.isHidden():
            pad = self.layout().contentsMargins().left()
            rect.setWidth(min(rect.width(), self.sleep.width()+2*pad))
            rect.moveCenter(QRectF(self.rect()).center())
            r = rect.height()/2
            edge = _alpha(colors["accent"], 82)
        bg.setAlpha(205)
        glass = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        glass.setColorAt(0, _alpha(colors["raised"], 188))
        glass.setColorAt(1, bg)
        p.setBrush(glass)
        p.setPen(QPen(edge, 1))
        p.drawRoundedRect(rect, r, r)
        p.end()

    def showEvent(self, event):
        super().showEvent(event)
        if not self.line.isHidden() and any(task is not None for task, _ in self.tasks()):
            self.poll.start()

    def hideEvent(self, event):
        self.poll.stop()
        super().hideEvent(event)

    def refresh(self, *_):
        running = None
        name = ""
        label = ""
        for task, role in self.tasks():
            if task is None:
                continue
            preview = getattr(task, "preview", None)
            if isinstance(preview, ProcessPreview) and (running := preview.read()):
                label = role + "   " if role else ""
                break
            candidate = getattr(task, "name", "")
            if candidate in ("host_run_command", "workspace_run_command"):
                candidate = ""  # Only a proposal at this stage.
            if isinstance(preview, ProcessPreview) and not candidate:
                candidate = "prepare"
            if not name and isinstance(candidate, str) and candidate:
                name = candidate
                label = role + "   " if role else ""
        if running:
            command, start, tail = running
            self.title.display(label + "Running  " + command)
            self.elapsed.setText(duration(monotonic() - start))
            self.tail.display(tail)
        elif name:
            from ai_tools import TOOL_TITLES
            action = {"prepare": "Preparing…", "run_command": "Starting command…",
                      "curl": "Connecting…", "search_web": "Searching the web…",
                      "calculate": "Calculating…"}.get(name, TOOL_TITLES.get(name, "Using tool") + "…")
            self.title.display(label + action)
            self.elapsed.clear()
            self.tail.display("")
        elif self._notes:
            actor = next(reversed(self._notes))
            label = "" if actor == "Chat" else self.role_name(actor) + "   "
            self.title.display(label + self._notes[actor])
            self.elapsed.clear()
            self.tail.display("")
        else:
            self.title.display("")
            self.tail.display("")
        self.mark.setVisible(bool(running))
        self.line.setVisible(bool(running or name or self._notes))
        self.tail.setVisible(bool(running and running[2]))
        waiting = self.waits.next_wait()
        self._wake_actor = waiting[0] if waiting else None
        self.sleep.setVisible(bool(waiting))
        if waiting:
            actor, remaining = waiting
            label = self.role_name(actor)
            others = len(self.waits.active) - 1
            self._sleep_text = (("Sleeping" if actor == "Chat" else label + " sleeping") +
                                (f"  +{others}" if others else ""))
            self.wake.setAccessibleName(f"Wake {label} now")
            self.time_left.setText(duration(remaining))
            self.moon.remaining = remaining / self.waits.active[actor].seconds
            self.moon.update()
            self._fit_sleep()
        else:
            self._sleep_text = ""
            self.sleep_label.setFixedWidth(0)
            self.sleep_label.display("")
        self.setVisible(bool(running or name or waiting or self._notes))
        if self.isVisible() and (running or name):
            if not self.poll.isActive():
                self.poll.start()
        else:
            self.poll.stop()
