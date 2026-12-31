# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Small native Qt widgets for truthful architecture and telemetry views."""
from __future__ import annotations

import math
from pathlib import Path
from time import time

from PySide6.QtCore import QUrl, QAbstractTableModel, QLineF, QModelIndex, QRectF, QSize, Qt, QSortFilterProxyModel
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget, QSpinBox, QDoubleSpinBox

from model_data import compact_number, generation_rate, human_bytes, model_specs, tensor_bytes, tensor_elements
from glass_theme import GlassFrame, GradientTitle, INK, MUTED, PINK, PURPLE, surface_colors, theme

ACCENT = PINK
VIOLET = PURPLE
GREEN = "#70dfb5"


def reply_speed_footer(reply, color, index=None):
    rate = generation_rate(reply)
    if rate is None:
        return ""
    if index is not None:
        return (f'<p style="color:{color}; font-size:12px; margin:4px 0 8px 110px; line-height:25px">'
                f'<a name="reply-actions-{index}"></a>{rate:,.1f} tokens/s</p>')
    return f'<p style="color:{color}; font-size:12px; margin:4px 0 12px">{rate:,.1f} tokens/s</p>'


def brand_logo():
    """A compact, uncaptioned emblem for existing workspace title rows."""
    widget = QLabel()
    widget.setObjectName("CornerLogo")
    widget.setAccessibleName("DREN logo")
    widget.setFixedSize(44, 44)
    pixmap = QPixmap(str(Path(__file__).resolve().parent / "assets/logo.png"))
    pixmap = pixmap.scaled(88, 88, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    pixmap.setDevicePixelRatio(2)
    widget.setPixmap(pixmap)
    return widget


def label(text="", role="", wrap=False):
    widget = GradientTitle(str(text)) if role in ("Brand", "ModelTitle", "SectionTitle") and not wrap else QLabel(str(text))
    widget.setTextFormat(Qt.PlainText)
    widget.setWordWrap(wrap)
    widget.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if role:
        widget.setObjectName(role)
    return widget


def font(size, bold=False, mono=False):
    result = QFont("monospace" if mono else "Noto Sans")
    result.setPixelSize(size)
    result.setWeight(QFont.DemiBold if bold else QFont.Normal)
    if mono:
        result.setStyleHint(QFont.Monospace)
    return result


def glass_panel(title, subtitle=""):
    frame = GlassFrame()
    frame.setObjectName("Panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(17, 15, 17, 16)
    layout.setSpacing(11)
    layout.addWidget(label(title, "SectionTitle"))
    if subtitle:
        layout.addWidget(label(subtitle, "SmallMuted", True))
    return frame, layout


def number_box(low, high, value, step=1, decimals=0):
    control = QDoubleSpinBox() if decimals else QSpinBox()
    if decimals:
        control.setDecimals(decimals)
    control.setRange(low, high)
    control.setSingleStep(step)
    control.setValue(value)
    return control


class MetricCard(GlassFrame):
    def __init__(self, title, value="—", note="", parent=None):
        super().__init__(parent)
        self.setObjectName("MetricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 13)
        layout.setSpacing(4)
        self.title = label(title, "Muted")
        self.value = label(value, "MetricValue")
        self.note = label(note, "SmallMuted", True)
        self.note.setVisible(bool(note))
        layout.addWidget(self.title)
        layout.addWidget(self.value)
        layout.addWidget(self.note)
        self.setMinimumHeight(94)

    def set_value(self, value, note=None):
        self.value.setText(str(value))
        if note is not None:
            self.note.setText(str(note))
            self.note.setVisible(bool(note))

    def paintEvent(self, event):
        if not self.property("inlineMetric"):
            return super().paintEvent(event)
        if self.property("metricDivider"):
            painter = QPainter(self)
            color = QColor(surface_colors(self)["ink"])
            color.setAlpha(24)
            painter.setPen(QPen(color, 1))
            painter.drawLine(0, 18, 0, max(18, self.height()-18))


class ModelListCard(QWidget):
    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.name = model["name"]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 10, 10, 10)
        layout.setSpacing(4)
        from chat_controls import chat_model_title
        self.title = label(chat_model_title(model), "ModelListTitle")
        self.title.setToolTip(self.title.text())
        self.title.setTextInteractionFlags(Qt.NoTextInteraction)
        details = model.get("details") or {}
        self.detail = label("  ".join(str(details[key]) for key in ("parameter_size", "quantization_level")
                                         if details.get(key)), "SmallMuted")
        self.state = label("", "SmallMuted")
        if model.get("backend") == "api":
            profile = model["api_profile"]
            default_account = profile.get("provider") == "chatgpt" and profile["model"] == "default"
            self.detail.setText("Account default model" if default_account else profile["model"])
            self.state.setText(QUrl(profile["base_url"]).host())
        layout.addWidget(self.title)
        layout.addWidget(self.detail)
        layout.addWidget(self.state)
        self.detail.setVisible(bool(self.detail.text()))
        self.state.setVisible(bool(self.state.text()))
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def set_interface_detail(self, level):
        # Provider destinations and live model status retain their own visibility rules.
        self.detail.setVisible(bool(self.detail.text()) and level in ("advanced", "super-deep"))

    def row_size_hint(self):
        # The styled list adds 2 px vertical margins and a 1 px border on each side.
        return QSize(0, self.sizeHint().height() + 6)

    def set_runtime_status(self, text):
        if self.state.text() == text:
            return False
        self.state.setText(text)
        self.state.setStyleSheet(f"color: {GREEN};" if text in ("Loaded", "Training") else "")
        self.state.setVisible(bool(text))
        return True


class HistoryChart(QWidget):
    def __init__(self, title, suffix, color=ACCENT, fixed_max=None, parent=None):
        super().__init__(parent)
        self.title, self.suffix, self.color = title, suffix, QColor(color)
        self.color_role = "accent" if color == ACCENT else "secondary" if color == VIOLET else None
        theme().changed.connect(self.update)
        self.fixed_max = fixed_max
        self.samples = []
        self.setMinimumHeight(185)

    def set_samples(self, samples, maximum=None):
        self.samples = samples[-120:]
        if maximum is not None:
            self.fixed_max = maximum
        self.update()

    def paintEvent(self, event):
        colors = surface_colors(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor(colors["ink"]))
        painter.setFont(font(13, True))
        painter.drawText(15, 23, self.title)
        values = [v for _, v in self.samples if v is not None and math.isfinite(v)]
        painter.setFont(font(12, mono=True))
        painter.setPen(QColor(colors[self.color_role]) if self.color_role else self.color)
        current = f"{values[-1]:.1f} {self.suffix}" if values else "—"
        painter.drawText(QRectF(self.width()-155, 6, 140, 25), Qt.AlignRight | Qt.AlignVCenter, current)
        box = QRectF(49, 42, max(1, self.width()-67), max(1, self.height()-72))
        maximum = self.fixed_max or max(values, default=1) * 1.15
        maximum = max(1, maximum)
        for i in range(4):
            y = box.top() + box.height() * i / 3
            painter.setPen(QPen(QColor(colors["line"]), 1))
            painter.drawLine(QLineF(box.left(), y, box.right(), y))
            painter.setPen(QColor(colors["muted"]))
            painter.setFont(font(10, mono=True))
            painter.drawText(QRectF(0, y-8, 40, 16), Qt.AlignRight | Qt.AlignVCenter,
                             f"{maximum * (1-i/3):.0f}")
        if not values:
            painter.setPen(QColor(colors["muted"]))
            painter.setFont(font(12))
            painter.drawText(box, Qt.AlignCenter, "Waiting for live samples")
            return
        now = time()
        path = QPainterPath()
        started = False
        for stamp, value in self.samples:
            if value is None or not math.isfinite(value):
                started = False
                continue
            x = box.right() - min(240, max(0, now-stamp))/240 * box.width()
            y = box.bottom() - min(1, max(0, value/maximum)) * box.height()
            if not started:
                path.moveTo(x, y)
                started = True
            else:
                path.lineTo(x, y)
        painter.setPen(QPen(QColor(colors[self.color_role]) if self.color_role else self.color, 2))
        painter.drawPath(path)
        if started:
            painter.setBrush(QColor(colors[self.color_role]) if self.color_role else self.color)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(path.currentPosition(), 3, 3)
        painter.setPen(QColor(colors["muted"]))
        painter.setFont(font(10))
        painter.drawText(int(box.left()), self.height()-9, "4 minutes ago")
        painter.drawText(QRectF(box.right()-50, self.height()-23, 50, 18), Qt.AlignRight, "Now")


class MemoryBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.weights = self.cache = self.capacity = self.budget = None
        theme().changed.connect(self.update)
        self.setMinimumHeight(45)

    def set_values(self, weights, cache, capacity, budget):
        self.weights, self.cache, self.capacity, self.budget = weights, cache, capacity, budget
        self.update()

    def paintEvent(self, event):
        colors = surface_colors(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(0, 12, self.width(), 9)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(colors["line"]))
        painter.drawRoundedRect(rect, 4, 4)
        if not self.weights:
            return
        capacity = max(1, self.capacity or 0, self.weights + (self.cache or 0))
        painter.save()
        clip = QPainterPath()
        clip.addRoundedRect(rect, 4, 4)
        painter.setClipPath(clip)
        weight_width = min(self.width(), self.weights / capacity * self.width())
        painter.setBrush(QColor(colors["accent"]))
        painter.drawRect(QRectF(0, 12, weight_width, 9))
        if self.cache:
            painter.setBrush(QColor(colors["secondary"]))
            painter.drawRect(QRectF(weight_width, 12, self.cache / capacity * self.width(), 9))
        painter.restore()
        if self.budget is not None:
            x = min(self.width()-1, max(1, self.budget / capacity * self.width()))
            painter.setPen(QPen(QColor(colors["ink"]), 2, Qt.DashLine))
            painter.drawLine(QLineF(x, 5, x, 33))


class ArchitectureDiagram(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.payload = {}
        self.cells = []
        theme().changed.connect(self.update)
        self.setMinimumHeight(335)
        self.setMouseTracking(True)

    def set_model(self, payload):
        self.payload = payload or {}
        self.update()

    def paintEvent(self, event):
        colors = surface_colors(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        self.cells = []
        if not self.payload:
            painter.setPen(QColor(colors["muted"]))
            painter.drawText(self.rect(), Qt.AlignCenter, "Select a model to inspect its architecture")
            return
        specs = model_specs(self.payload)
        vision = "vision" in specs["capabilities"]
        nodes = [
            ("INPUT", "Text + images" if vision else "Text / code"),
            ("ENCODING", "Tokens + vision" if vision else compact_number(specs["vocab"]) + " token entries"),
            ("HIDDEN STATE", compact_number(specs["hidden"]) + " dimensions"),
            ("MODEL STACK", str(specs["layers"] or "?") + " blocks"),
            ("OUTPUT", "Next-token scores"),
        ]
        margin, gap = 15, 20
        width = max(90, (self.width()-margin*2-gap*4)/5)
        for index, (title, subtitle) in enumerate(nodes):
            rect = QRectF(margin + index*(width+gap), 16, width, 67)
            painter.setPen(QPen(QColor(colors["line"] if index != 3 else colors["accent"]), 1))
            painter.setBrush(QColor(colors["surface"]))
            painter.drawRoundedRect(rect, 8, 8)
            painter.setFont(font(10, True))
            painter.setPen(QColor(colors["accent"] if index == 3 else colors["muted"]))
            painter.drawText(rect.adjusted(4, 7, -4, -33), Qt.AlignCenter, title)
            painter.setFont(font(12, True))
            painter.setPen(QColor(colors["ink"]))
            painter.drawText(rect.adjusted(3, 28, -3, -4), Qt.AlignCenter, subtitle)
            if index < 4:
                painter.setPen(QColor(colors["muted"]))
                painter.setFont(font(18))
                painter.drawText(QRectF(rect.right(), 29, gap, 30), Qt.AlignCenter, "→")
        layers = specs["layers"] or 0
        displayed = min(layers, 192)
        columns = max(8, min(16, int((self.width()-30)/58)))
        rows = math.ceil(displayed / columns) if displayed else 1
        cell_width = (self.width()-30)/columns
        cell_height = min(32, max(18, 170/max(1, rows)))
        kv_heads = specs["kv_heads"]
        painter.setFont(font(11, True))
        painter.setPen(QColor(colors["ink"]))
        painter.drawText(15, 113, "LANGUAGE BLOCK MAP")
        for index in range(displayed):
            is_full = (isinstance(kv_heads, list) and index < len(kv_heads) and bool(kv_heads[index])) or not specs["hybrid"]
            color = QColor(colors["accent"] if is_full else colors["secondary"])
            rect = QRectF(15 + index%columns*cell_width, 126 + index//columns*cell_height,
                          cell_width-6, cell_height-6)
            painter.setPen(QPen(color, 1))
            fill = QColor(color)
            fill.setAlpha(36)
            painter.setBrush(fill)
            painter.drawRoundedRect(rect, 4, 4)
            painter.setPen(QColor(colors["ink"]))
            painter.setFont(font(10, mono=True))
            painter.drawText(rect, Qt.AlignCenter, str(index))
            self.cells.append((rect, f"Language block {index}: " + ("full attention" if is_full else "linear / state-space")))
        y = 126 + rows*cell_height + 23
        painter.setPen(QColor(colors["accent"]))
        painter.setFont(font(11))
        legend = (f"Full attention: {specs['full_attention_layers']}     Linear/state-space: {specs['linear_layers']}"
                  if specs["hybrid"] else f"{layers} language processing blocks")
        painter.drawText(15, int(y), legend)
        painter.setPen(QColor(colors["muted"]))
        extra = f"Vision encoder: {specs['vision_layers']} blocks with {specs['vision_hidden']} dimensions" if specs["vision_layers"] else "Hover over a block to see its type"
        painter.drawText(15, int(y+23), extra)

    def mouseMoveEvent(self, event):
        tip = ""
        for rect, text in self.cells:
            if rect.contains(event.position()):
                tip = text
                break
        if self.toolTip() != tip:
            self.setToolTip(tip)
        super().mouseMoveEvent(event)


class TensorTableModel(QAbstractTableModel):
    HEADERS = ("Tensor", "Type", "Stored dimensions", "Stored elements", "Payload bytes / estimate")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []
        theme().changed.connect(self.refresh_colors)

    def refresh_colors(self):
        if self.rows:
            self.dataChanged.emit(self.index(0, 1), self.index(len(self.rows)-1, 1), [Qt.ForegroundRole])

    def set_tensors(self, tensors):
        self.beginResetModel()
        self.rows = [(dict(t), tensor_elements(t), tensor_bytes(t)) for t in tensors]
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.HEADERS[section]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        tensor, elements, size = self.rows[index.row()]
        column = index.column()
        values = (tensor.get("name", ""), tensor.get("type", "Unknown"),
                  " × ".join(str(d) for d in tensor.get("shape", [])),
                  f"{elements:,}" if elements is not None else "—", human_bytes(size))
        if role == Qt.DisplayRole:
            return str(values[column])
        if role == Qt.UserRole:
            if column == 3:
                return elements if elements is not None else -1
            if column == 4:
                return size if size is not None else -1
            return str(values[column]).lower()
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignVCenter | (Qt.AlignRight if column >= 3 else Qt.AlignLeft))
        if role == Qt.ForegroundRole and column == 1:
            return QColor(theme().colors["secondary"] if str(tensor.get("type", "")).startswith("F") else theme().colors["accent"])
        if role == Qt.FontRole:
            return font(12, mono=True)
        if role == Qt.ToolTipRole:
            if tensor.get("format") == "safetensors":
                return (str(tensor.get("name", "")) + "\nSafetensors/PyTorch storage order; exact payload bytes."
                        + ("\nLogical shape: " + str(tensor["logical_shape"]) if tensor.get("logical_shape") else "")
                        + ("\nQuantization buffer, not learned parameters." if not tensor.get("parameter") else ""))
            return str(tensor.get("name", "")) + "\nStored dimensions follow GGUF order. Payload excludes file headers/alignment."


class TensorFilter(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.text = ""
        self.tensor_type = "All types"
        self.setSortRole(Qt.UserRole)

    def set_text(self, text):
        self.text = text.casefold()
        self.invalidate()

    def set_type(self, value):
        self.tensor_type = value
        self.invalidate()

    def filterAcceptsRow(self, row, parent):
        tensor = self.sourceModel().rows[row][0]
        return (self.text in str(tensor.get("name", "")).casefold()
                and (self.tensor_type == "All types" or str(tensor.get("type")) == self.tensor_type))
