# SPDX-License-Identifier: GPL-3.0-only
"""Local hardware inventory, inference device selection, and runtime memory readings."""
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal, Slot
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QProgressBar,
                               QPushButton, QScrollArea, QSpinBox, QStackedWidget, QStyle,
                               QTabBar, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)
from shiboken6 import isValid

from backend import loopback_endpoint
from hardware_inventory import collect_inventory
from inference_placement import load_policy, save_policy
from model_data import human_bytes
from ollama_placement import read_gpu_layers, save_gpu_layers
from widgets import glass_panel, label


class _InventoryDone(QObject):
    ready = Signal(object)


class _InventoryJob(QRunnable):
    def __init__(self):
        super().__init__()
        self.signals = _InventoryDone()

    def run(self):
        try:
            result = collect_inventory()
        except Exception as exc:
            result = {"error": f"Hardware inventory failed ({type(exc).__name__}).", "devices": [], "cuda": []}
        try:
            self.signals.ready.emit(result)
        except RuntimeError:
            # Qt can destroy the signal object while the last inventory read finishes at exit.
            if isValid(self.signals):
                raise


def _amount(value):
    return type(value) is int and value >= 0


def _device_sizes(values):
    return ", ".join(f"{device}  {human_bytes(size, 1)}" for device, size in (values or {}).items()
                     if _amount(size) and size)


def runtime_text(native, models, endpoint, fresh):
    lines = []
    if native:
        name = Path(native.get("model_path") or "").name or "Native checkpoint"
        placement = native.get("placement") or {}
        weights = _device_sizes(placement.get("weight_bytes"))
        buffers = _device_sizes(placement.get("buffer_bytes"))
        engine = placement.get("engine") or "Native"
        lines.append(f"{name} ({engine})")
        if weights:
            lines.append("Weights on " + weights)
        if buffers:
            lines.append("Buffers on " + buffers)
        cuda = placement.get("cuda_devices") or []
        for device in cuda:
            # Per-device samples are captured at load; the worker also publishes the
            # combined allocator counters after each generation.
            single = len(cuda) == 1
            allocated = native.get("allocated_bytes") if single else None
            reserved = native.get("reserved_bytes") if single else None
            if not _amount(allocated):
                allocated = device.get("allocated_bytes")
                reserved = device.get("reserved_bytes")
            if _amount(allocated):
                title = device["device"] + " allocator" + ("" if single else " at load")
                lines.append(f"{title} ({human_bytes(allocated, 1)} allocated, {human_bytes(reserved, 1)} reserved)")
        if len(cuda) > 1 and _amount(native.get("allocated_bytes")):
            lines.append("CUDA allocator total (" + human_bytes(native["allocated_bytes"], 1) +
                         " allocated, " + human_bytes(native.get("reserved_bytes"), 1) + " reserved)")
        if placement.get("mode") == "mps" and _amount(native.get("allocated_bytes")):
            lines.append("Metal allocator (" + human_bytes(native["allocated_bytes"], 1) +
                         " allocated, " + human_bytes(native.get("reserved_bytes"), 1) + " driver allocation)")
        if not weights:
            lines.append("Weight placement was not reported.")
    server = QUrl(endpoint)
    location = server.host()
    if ":" in location:
        location = f"[{location}]"
    if server.port() >= 0:
        location += f":{server.port()}"
    origin = "Local Ollama" if loopback_endpoint(endpoint) else f"Ollama on {location or 'remote server'}"
    if not fresh:
        lines.append(f"Current model allocations unavailable for {origin}.")
    for model in models if fresh else ():
        name = model.get("name") or model.get("model") or "Ollama model"
        total, gpu = model.get("size"), model.get("size_vram")
        parts = []
        if _amount(gpu):
            parts.append("GPU " + human_bytes(gpu, 1))
        if _amount(total) and _amount(gpu) and total >= gpu:
            parts.append("outside GPU " + human_bytes(total - gpu, 1))
        elif _amount(total):
            parts.append("loaded " + human_bytes(total, 1))
        if not parts:
            parts.append("allocation unavailable")
        lines.append(f"{name} ({origin})  " + ", ".join(parts))
    if not native and not (models and fresh):
        lines.insert(0, "No native chat model loaded." if not fresh else f"No models loaded in native Chat or {origin}.")
    return "\n".join(lines)


class _MemoryMeter(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.caption = label("", "", True)
        layout.addWidget(self.caption)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        layout.addWidget(self.bar)

    def update_value(self, title, total, available, free_only=False):
        details = []
        if _amount(total):
            details.append(human_bytes(total, 1) + " total")
        if _amount(available):
            details.append(human_bytes(available, 1) + (" free" if free_only else " available"))
        self.caption.setText(f"{title}  " + (", ".join(details) or "Reading unavailable"))
        measured = _amount(total) and total > 0 and _amount(available) and 0 <= available <= total
        self.bar.setVisible(measured)
        if measured:
            occupied = human_bytes(total - available, 1)
            self.bar.setToolTip(f"{occupied} occupied")
            self.bar.setAccessibleName(f"{title}, {occupied} occupied")
            self.bar.setValue(round(1000 * (total - available) / total))


class LocalHardwarePage(QScrollArea):
    refresh_requested = Signal()
    policy_changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName("Local Hardware")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.info = {}
        self.telemetry = {}
        self.job = None
        self.gpu_choices = {}
        self.meters = []
        self.local_server = False
        self.inventory_loaded = False
        self.saved_policy = None
        self.saved_layers = None
        self.invalid_layers = False

        content = QWidget()
        self.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)
        heading = QHBoxLayout()
        heading.addWidget(label("Local Hardware", "ModelTitle"), 1)
        self.refresh_button = QToolButton()
        self.refresh_button.setIcon(self.style().standardIcon(QStyle.SP_BrowserReload))
        self.refresh_button.setAccessibleName("Refresh hardware")
        self.refresh_button.setToolTip("Refresh hardware and model allocations")
        self.refresh_button.clicked.connect(self.refresh)
        heading.addWidget(self.refresh_button)
        layout.addLayout(heading)
        self.machine = label("Reading this machine…", "Muted", True)
        layout.addWidget(self.machine)

        frame, self.memory_layout = glass_panel("Memory")
        layout.addWidget(frame)

        self.placement_toggle = QPushButton("Model placement settings")
        self.placement_toggle.setCheckable(True)
        layout.addWidget(self.placement_toggle, 0, Qt.AlignLeft)
        frame, body = glass_panel("Inference placement")
        self.placement_frame = frame
        self.placement_toggle.toggled.connect(frame.setVisible)
        layout.addWidget(frame)
        self.backends = QTabBar()
        self.backends.setAccessibleName("Inference backend")
        self.backends.setExpanding(False)
        self.backends.setDrawBase(False)
        self.backends.addTab("Native checkpoint")
        self.backends.addTab("Ollama")
        body.addWidget(self.backends)
        self.placement_pages = QStackedWidget()
        body.addWidget(self.placement_pages)
        self.backends.currentChanged.connect(self.placement_pages.setCurrentIndex)

        native_page = QWidget()
        native = QVBoxLayout(native_page)
        native.setContentsMargins(0, 4, 0, 0)
        native_row = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.setAccessibleName("Native inference device")
        for description, key in (("Automatic", "auto"), ("GPU (VRAM only)", "gpu"),
                                 ("GPU + system RAM", "hybrid"), ("CPU (system RAM)", "cpu"),
                                 ("Apple GPU (Metal)", "mps")):
            self.mode.addItem(description, key)
        native_row.addWidget(self.mode, 1)
        self.apply = QPushButton("Apply")
        self.apply.setAccessibleName("Apply native inference placement")
        native_row.addWidget(self.apply)
        native.addLayout(native_row)
        self.gpu_box = QWidget()
        self.gpu_layout = QVBoxLayout(self.gpu_box)
        self.gpu_layout.setContentsMargins(0, 0, 0, 0)
        native.addWidget(self.gpu_box)
        self.native_hint = label("", "SmallMuted", True)
        native.addWidget(self.native_hint)
        self.placement_pages.addWidget(native_page)

        server_page = QWidget()
        server = QVBoxLayout(server_page)
        server.setContentsMargins(0, 4, 0, 0)
        server_row = QHBoxLayout()
        server_row.addWidget(label("GPU layers"))
        self.layers = QSpinBox()
        self.layers.setAccessibleName("Local Ollama GPU layers")
        self.layers.setRange(-1, 999)
        self.layers.setSpecialValueText("Automatic")
        self.layers.setValue(-1)
        server_row.addWidget(self.layers, 1)
        self.apply_layers = QPushButton("Apply")
        self.apply_layers.setAccessibleName("Apply local Ollama GPU layers")
        server_row.addWidget(self.apply_layers)
        server.addLayout(server_row)
        self.server_hint = label("", "SmallMuted", True)
        server.addWidget(self.server_hint)
        self.placement_pages.addWidget(server_page)
        self.feedback = label("", "Muted", True)
        self.feedback.hide()
        body.addWidget(self.feedback)

        frame, body = glass_panel("Loaded models")
        self.runtime = label("Waiting for runtime readings…", "", True)
        body.addWidget(self.runtime)
        layout.addWidget(frame)
        self.devices_toggle = QPushButton("Device details")
        self.devices_toggle.setCheckable(True)
        layout.addWidget(self.devices_toggle, 0, Qt.AlignLeft)
        frame, body = glass_panel("Devices")
        self.devices_frame = frame
        self.devices_toggle.toggled.connect(frame.setVisible)
        self.device_tree = QTreeWidget()
        self.device_tree.setAccessibleName("Hardware device inventory")
        self.device_tree.setHeaderLabels(["Device", "Details"])
        self.device_tree.setUniformRowHeights(True)
        self.device_tree.setMinimumHeight(215)
        self.device_tree.header().setSectionResizeMode(QHeaderView.Interactive)
        self.device_tree.header().resizeSection(0, 330)
        body.addWidget(self.device_tree)
        self.discovery_error = label("", "Muted", True)
        self.discovery_error.hide()
        layout.addWidget(frame)
        layout.addWidget(self.discovery_error)
        self.devices_toggle.hide()
        self.placement_toggle.hide()
        layout.addStretch()

        try:
            self.saved_policy = load_policy()
            self.mode.setCurrentIndex(self.mode.findData(self.saved_policy["mode"]))
        except (OSError, ValueError) as error:
            self._message(str(error))
        try:
            self.saved_layers = read_gpu_layers()
            self.layers.setValue(-1 if self.saved_layers is None else self.saved_layers)
        except (OSError, ValueError) as error:
            self.invalid_layers = True
            self._message(str(error))
        self.mode.currentIndexChanged.connect(self._controls)
        self.layers.valueChanged.connect(self._controls)
        self.apply.clicked.connect(self._apply_native)
        self.apply_layers.clicked.connect(self._apply_layers)
        self._controls()

    def showEvent(self, event):
        super().showEvent(event)
        if not self.inventory_loaded and self.job is None:
            self.refresh()

    def set_interface_detail(self, level):
        from interface_detail import detail_index
        depth = detail_index(level)
        for toggle, frame, minimum in ((self.placement_toggle, self.placement_frame, 2),
                                       (self.devices_toggle, self.devices_frame, 1)):
            toggle.setVisible(depth < minimum)
            toggle.setChecked(depth >= minimum)
            frame.setVisible(depth >= minimum)

    def refresh(self):
        if self.job is not None:
            return
        self.refresh_button.setEnabled(False)
        self.job = _InventoryJob()
        self.job.signals.ready.connect(self._inventory_ready)
        QThreadPool.globalInstance().start(self.job)
        self.refresh_requested.emit()

    @Slot(object)
    def _inventory_ready(self, info):
        self.job = None
        self.refresh_button.setEnabled(True)
        # Preserve unapplied GPU selections on a manual inventory refresh.
        selected = (self._selected_gpus() if self.inventory_loaded else
                    (self.saved_policy or {}).get("gpu_uuids", ()))
        first_scan = not self.inventory_loaded
        self.inventory_loaded = True
        self.info = info
        summary = [info.get("machine"), info.get("cpu")]
        if info.get("logical_cpus"):
            summary.append(f"{info['logical_cpus']} logical CPUs")
        self.machine.setText(", ".join(x for x in summary if x) or "Hardware details unavailable")
        expanded = {self.device_tree.topLevelItem(i).text(0) for i in range(self.device_tree.topLevelItemCount())
                    if self.device_tree.topLevelItem(i).isExpanded()}
        self.device_tree.clear()
        rows = list(info.get("devices") or ())
        if info.get("cpu"):
            rows.append(("Processors", info["cpu"], info.get("architecture") or ""))
        groups = {}
        priority = {"Graphics": 0, "Memory modules": 1, "Storage": 2, "Processors": 3}
        for group, name, details in sorted(rows, key=lambda row: (priority.get(row[0], 4), row[0], row[1].casefold())):
            if group not in groups:
                groups[group] = QTreeWidgetItem(self.device_tree, [group])
            QTreeWidgetItem(groups[group], [name, details])
        for group, item in groups.items():
            item.setText(1, str(item.childCount()))
            item.setExpanded(group in expanded or first_scan and group == "Graphics")
        self.discovery_error.setText(info.get("error") or "")
        self.discovery_error.setVisible(bool(info.get("error")))
        while self.gpu_layout.count():
            self.gpu_layout.takeAt(0).widget().deleteLater()
        self.gpu_choices.clear()
        # The first UUID becomes cuda:0, so enumeration changes must not
        # silently change the worker's primary GPU or its block assignment.
        available = {gpu["uuid"]: gpu for gpu in info.get("cuda", [])}
        for key in dict.fromkeys([*selected, *available]):
            gpu = available.get(key)
            check = QCheckBox(f"{gpu['name']} ({human_bytes(gpu.get('total_bytes'), 1)})" if gpu
                              else f"Unavailable GPU ({key})")
            check.setToolTip(key)
            check.setChecked(key in selected)
            self.gpu_layout.addWidget(check)
            self.gpu_choices[key] = check
            check.toggled.connect(self._controls)
        self._refresh_memory()
        self._controls()

    def _selected_gpus(self):
        return [key for key, check in self.gpu_choices.items() if check.isChecked()]

    def _desired_policy(self):
        mode = self.mode.currentData()
        return {"mode": mode, "gpu_uuids": self._selected_gpus() if mode in ("gpu", "hybrid") else []}

    def _controls(self, *_):
        policy = self._desired_policy()
        visible = {gpu["uuid"] for gpu in self.info.get("cuda", [])}
        gpu_mode = policy["mode"] in ("gpu", "hybrid")
        self.gpu_box.setVisible(gpu_mode and bool(self.gpu_choices))
        usable = not gpu_mode or bool(visible) and set(policy["gpu_uuids"]) <= visible
        for mode in ("gpu", "hybrid"):
            item = self.mode.model().item(self.mode.findData(mode))
            item.setEnabled(bool(visible))
            item.setToolTip(self.info.get("cuda_error") or "" if not visible else "")
        apple = sys.platform == "darwin"
        self.mode.model().item(self.mode.findData("mps")).setEnabled(apple)
        if policy["mode"] == "mps" and not apple:
            usable = False
        self.apply.setEnabled(usable and policy != self.saved_policy)
        hints = {
            "auto": ("Use Metal when the PyTorch worker supports MPS, otherwise CPU." if apple else
                     "DREN chooses the device when it loads a native model."),
            "gpu": "Weights stay in GPU memory. With no GPU checked, DREN uses the default visible GPU.",
            "hybrid": "Allow CPU-backed weights. The VRAM and system RAM split depends on the checkpoint.",
            "cpu": "Run compatible checkpoints in system RAM.",
            "mps": "Use floating-point weights and an MPS-enabled PyTorch worker. Apple silicon shares CPU and GPU memory.",
        }
        self.native_hint.setText(hints[policy["mode"]] if usable else "The selected device is unavailable.")
        layers = self.layers.value()
        self.layers.setEnabled(self.local_server)
        self.apply_layers.setEnabled(self.local_server and (self.invalid_layers or
                                                           (None if layers < 0 else layers) != self.saved_layers))
        self.server_hint.setText("Request 0 for CPU or 999 for all layers. Ollama reports the actual GPU allocation."
                                 if self.local_server else "GPU layer selection is available for a local Ollama server.")

    def _message(self, text):
        self.feedback.setText(text)
        self.feedback.setVisible(bool(text))

    def _apply_native(self):
        try:
            self.saved_policy = save_policy(self._desired_policy())
        except (ValueError, OSError) as error:
            self._message(str(error))
            return
        self._message("Saved for the next native model request.")
        self._controls()
        self.policy_changed.emit(dict(self.saved_policy))

    def _apply_layers(self):
        if not self.local_server:
            return
        value = self.layers.value()
        try:
            layers = value if value >= 0 else None
            save_gpu_layers(layers)
            self.saved_layers = layers
            self.invalid_layers = False
        except (ValueError, OSError) as error:
            self._message(str(error))
            return
        self._message("Saved for the next local Ollama request.")
        self._controls()

    def set_telemetry(self, hardware):
        self.telemetry = hardware or {}
        self._refresh_memory()

    def _refresh_memory(self):
        memory = self.telemetry.get("memory") or self.info.get("memory") or {}
        unified = self.info.get("system") == "Darwin" and self.info.get("architecture") == "arm64"
        free_only = not _amount(memory.get("available")) and _amount(memory.get("free"))
        data = [("Unified memory" if unified else "System RAM", memory.get("total"),
                 memory.get("free") if free_only else memory.get("available"), free_only)]
        if self.telemetry.get("gpus"):
            for gpu in self.telemetry.get("gpus", []):
                data.append((gpu["name"] + " VRAM", gpu.get("memory_total"), gpu.get("memory_free"), True))
        else:
            for gpu in self.info.get("cuda", []):
                free = None if self.telemetry else gpu.get("free_bytes")
                data.append((gpu["name"] + " VRAM", gpu.get("total_bytes"), free, True))
        while len(self.meters) < len(data):
            meter = _MemoryMeter(self)
            self.memory_layout.addWidget(meter)
            self.meters.append(meter)
        for meter, values in zip(self.meters, data):
            meter.show()
            meter.update_value(*values)
        for meter in self.meters[len(data):]:
            meter.hide()

    def set_runtime(self, native, models, endpoint, fresh):
        local = loopback_endpoint(endpoint or "")
        if local != self.local_server:
            self.local_server = local
            self._controls()
        report = runtime_text(native or {}, models or [], endpoint or "", fresh)
        if self.runtime.text() != report:
            self.runtime.setText(report)
