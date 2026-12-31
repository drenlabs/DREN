# SPDX-License-Identifier: GPL-3.0-only
"""Capacity estimate, local placement and per-run RAM consent."""
from PySide6.QtCore import QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath
from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout, QWidget, QSizePolicy

from glass_theme import GlassFrame, theme
from motion_widgets import GlassTabBar
from popup_widgets import GlassDialog
from swarm_capacity import MODES, MIB
from widgets import label


def gib(value):
    return "unavailable" if value is None else f"{value / (1024 * MIB):.1f} GiB"


def confirm_ram(parent):
    dialog = GlassDialog(parent)
    dialog.setWindowTitle("Use system RAM")
    dialog.setMinimumWidth(362)
    dialog.resize(442, 240)
    body = dialog.backdrop_layout()
    body.setContentsMargins(24, 20, 24, 20)
    body.setSpacing(12)
    body.addWidget(label("Use VRAM and RAM?", "SectionTitle"))
    body.addWidget(label("System RAM gives the swarm more room. Moving data between the CPU and GPU "
                         "can delay the first token and reduce tokens per second.", "", True))
    body.addWidget(label("Applies to this swarm model only. Your Local Hardware settings stay unchanged.",
                         "SmallMuted", True))
    actions = QHBoxLayout()
    back, accept = QPushButton("Cancel"), QPushButton("Use RAM")
    back.setDefault(True)
    accept.setObjectName("Primary")
    actions.addStretch()
    actions.addWidget(back)
    actions.addWidget(accept)
    body.addLayout(actions)
    back.clicked.connect(dialog.reject)
    accept.clicked.connect(dialog.accept)
    try:
        return dialog.exec() == QDialog.Accepted
    finally:
        dialog.deleteLater()


class MemoryBar(QWidget):
    """The filled portion is available memory. Tracks use independent scales."""
    def __init__(self):
        super().__init__()
        self.setFixedHeight(7)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.fraction = 0.

    def set_memory(self, title, free, total):
        self.fraction = min(1., free / total) if total and free is not None else 0.
        self.setAccessibleName(f"{title} available {gib(free)} of {gib(total)}")
        self.setToolTip(self.accessibleName())
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        box = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(box, 3.5, 3.5)
        ink = QColor(theme().colors["ink"])
        ink.setAlpha(33)
        p.fillPath(path, ink)
        if self.fraction:
            p.setClipPath(path)
            width = max(2., self.width() * self.fraction)
            glow = QLinearGradient(0, 0, width, 0)
            glow.setColorAt(0, QColor("#625df1"))
            glow.setColorAt(.72, QColor("#a575ff"))
            glow.setColorAt(1, QColor("#d2afff"))
            p.setPen(Qt.NoPen)
            p.setBrush(glow)
            p.drawRoundedRect(QRectF(0, 0, width, self.height()), 3.5, 3.5)
        p.end()


class CapacityPanel(GlassFrame):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("Panel")
        self.mode = "auto"
        self.destination = None
        self.current = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 14)
        outer.setSpacing(9)
        row = QHBoxLayout()
        self.heading = label("Swarm capacity", "SectionTitle")
        self.explain = QPushButton("Details")
        self.explain.setObjectName("Quiet")
        self.explain.setCheckable(True)
        self.explain.setAccessibleName("Show capacity calculation")
        row.addWidget(self.heading)
        row.addStretch()
        row.addWidget(self.explain)
        outer.addLayout(row)
        self.tabs = GlassTabBar()
        self.tabs.setAccessibleName("Swarm memory")
        for title, detail in (("Auto", "Keep your Local Hardware placement"),
                              ("VRAM", "Request GPU placement for this swarm"),
                              ("VRAM + RAM", "Allow offload to system memory")):
            self.tabs.setTabToolTip(self.tabs.addTab(title), detail)
        self.tabs.currentChanged.connect(self._change)
        outer.addWidget(self.tabs, 0, Qt.AlignLeft)
        self.track, self.memory_label = MemoryBar(), label("", "Muted", True)
        outer.addWidget(self.memory_label)
        outer.addWidget(self.track)
        self.summary = label("", "", True)
        self.summary.setAccessibleName("Swarm capacity estimate")
        outer.addWidget(self.summary)
        self.detail = label("", "Muted", True)
        self.detail.hide()
        self.explain.toggled.connect(self.detail.setVisible)
        outer.addWidget(self.detail)

    def reset(self, destination):
        if destination != self.destination:
            self.destination = destination
            self.mode = "auto"
            with QSignalBlocker(self.tabs):
                self.tabs.setCurrentIndex(0)

    def _change(self, index):
        if index < 0:
            return
        mode = MODES[index]
        origin = self.destination
        if mode == "mixed" and not confirm_ram(self):
            mode = self.mode
        if origin != self.destination or not self.tabs.isEnabled():
            mode = self.mode
        with QSignalBlocker(self.tabs):
            self.tabs.setCurrentIndex(MODES.index(mode))
        self.mode = mode
        self.changed.emit()

    def display(self, memory, plan, *, active, requested, turns, parallel, live=None,
                native=False, interactive=False):
        self.current = plan
        self.tabs.setVisible(not memory.unified and
                             (memory.gpu_present or bool(memory.vram_total) or self.mode != "auto"))
        self.tabs.setEnabled(not active)
        mixed = plan.kind == "mixed"
        ram = plan.kind in ("ram", "unified", "unknown")
        free = memory.ram_available if ram else memory.vram_available
        total = memory.ram_total if ram else memory.vram_total
        source = ("Unified memory" if memory.unified else "RAM") if ram else "VRAM"
        description = f"{source}  {gib(free)} available" if free is not None else f"{source} reading unavailable"
        if mixed:
            description += f"   +   RAM  {gib(memory.ram_available)} available"
            free += memory.ram_available
            total = total + memory.ram_total if total and memory.ram_total else None
            source = "VRAM and RAM"
        self.memory_label.setText(description)
        self.track.setVisible(bool(total and free is not None))
        self.track.set_memory(source, free, total)
        suffix = ""
        if active and live:
            parallel = live["parallel"]
            summary = capacity_summary(live)
            if live["waiting_for"] == "memory":
                suffix = "Waiting for free memory."
        elif not plan.agents:
            summary = ("Waiting for a fresh memory reading." if plan.kind == "unavailable"
                       else "No room for a new context. Free memory or change placement.")
        else:
            summary = f"Up to {plan.agents:,} {'agent' if plan.agents == 1 else 'agents'}   ·   {parallel} at once"
            if plan.kind == "tight":
                suffix = "Low VRAM. Auto may offload to RAM."
            elif turns <= requested and requested > 1:
                suffix = "Allow more turns for the lead to combine replies."
        self.summary.setText(summary + ("\n" + suffix if suffix else ""))
        detail = f"Usable memory {gib(plan.pool)}"
        if plan.kind == "unknown":
            detail += "  ·  GPU reading unavailable"
        elif plan.context:
            detail += (f"  ·  Weights to load {gib(plan.load) if memory.weights else 'unknown'}"
                       f"  ·  8K context ≈ {gib(plan.context)}"
                       + (" (estimate)" if not memory.context_bytes else ""))
        detail += "\n"
        if self.mode == "auto":
            detail += "Auto keeps your Local Hardware settings."
        elif mixed:
            detail += "RAM offload may slow replies. The backend determines the split."
        else:
            detail += "Check actual GPU placement in Local Hardware."
        if native or interactive:
            detail += (" One native model worker serves these agents." if native else
                       " Interactive tools run one turn at a time.")
        detail += ("\n15% headroom  ·  32 MiB per agent  ·  "
                   f"Up to {plan.turns:,} shared turns")
        self.detail.setText(detail)


def capacity_summary(live):
    if live.get("sleeping"):
        return "   ".join(f"{live[key]} {key}" for key in ("running", "sleeping", "queued") if live[key])
    return f"{live['running']} running · {live['queued']} queued"
