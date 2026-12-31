# SPDX-License-Identifier: GPL-3.0-only
"""One-device inference sizing for dense decoder models, using available memory."""
from html import escape
from math import ceil
import re

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QTextBrowser, QVBoxLayout

from glass_theme import GlassBackdrop
from model_data import GIB, TENSOR_BLOCKS, human_bytes, kv_estimate, model_specs
from popup_widgets import GlassDialog
from widgets import label


# Illustrative layer counts and KV heads, not specifications for a particular family.
# The profiles use 128-dimensional keys and values and one FP16 cache.
PROFILES = ((0.5, 24, 2), (1, 24, 4), (3, 28, 4), (7, 32, 8), (14, 40, 8),
            (32, 64, 8), (70, 80, 8), (120, 96, 8))
FORMATS = (("Q4_K_M", "Q4_K"), ("Q8_0", "Q8_0"), ("BF16", "BF16"))
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)


def fit_devices(hardware):
    """Keep CPU and each physical GPU independent. Free memory can legitimately be 0."""
    memory = hardware.get("memory") or {}
    ram = memory.get("available")
    if hardware.get("unified"):
        if ram is None:
            ram = memory.get("free")
        return [("unified", "Unified memory", ram)] if type(ram) is int and ram >= 0 else []
    devices = []
    for n, gpu in enumerate(hardware.get("gpus") or []):
        free = gpu.get("memory_free")
        if type(free) is int and free >= 0:
            index = gpu.get("index", n)
            name = f"GPU {index}"
            if gpu.get("name"):
                name += f" ({gpu['name']})"
            devices.append((str(gpu.get("uuid") or f"gpu-{index}"), name, free))
    devices.sort(key=lambda entry: -entry[2])
    if type(ram) is int and ram >= 0:
        devices.append(("cpu", "CPU (system RAM)", ram))
    return devices


def working_set(weights, kv_bytes):
    """A planning envelope, not a measured memory allocation or confidence interval."""
    low = weights[0] + kv_bytes * .5 + max(.5 * GIB, weights[0] * .05)
    high = weights[1] + kv_bytes * 2 + max(GIB, weights[1] * .18)
    return int(low), ceil(high)


def model_options(free_bytes, context):
    options = []
    for name, block_type in FORMATS:
        elements, block_bytes = TENSOR_BLOCKS[block_type]
        for billions, layers, heads in reversed(PROFILES):
            base = billions * 1_000_000_000 * block_bytes / elements
            # Mixed tensors and packing vary across published artifacts.
            weights = (base, base * (1.20 if name == "Q4_K_M" else 1.08))
            kv = context * layers * heads * 128 * 2 * 2
            low, high = working_set(weights, kv)
            if high <= free_bytes:
                options.append((name, billions, low, high))
                break
    return options


def _context_limit(value):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([km]?)(?:\s+tokens?)?", str(value or "").replace(",", "").strip(), re.I)
    if m:
        return float(m[1]) * {"": 1, "k": 1024, "m": 1024**2}[m[2].lower()]
    return None


def catalog_assessment(variant, free, context, metadata=None):
    """A selected GGUF artifact has published weights but usually no attention geometry."""
    if not variant or variant.get("cloud") or variant.get("unavailable"):
        return ""
    size = variant.get("weight_bytes")
    if type(size) is not int or size <= 0:
        return ""
    name = escape(str(variant.get("name") or "Selected model"))
    limit = model_specs(metadata or {})["context"] or _context_limit(variant.get("context"))
    if limit and context > limit:
        return f"<b>{name}</b><br>The chosen context exceeds its listed {limit:,.0f}-token limit."
    kv = kv_estimate(metadata or {}, context)
    if kv is not None:
        low = size + kv + max(.5 * GIB, size * .05)
        high = size + kv + max(GIB, size * .18)
        verdict = ("Upper estimate fits" if high <= free else
                   "Lower estimate exceeds available memory" if low > free else "Limited headroom")
        return (f"<b>{name}</b><br>{verdict}. Published weights and the reported attention layout give "
                f"{low/GIB:.1f}–{high/GIB:.1f} GiB at {context:,} tokens, including {human_bytes(kv, 1)} "
                "of FP16 attention cache. Other model-specific allocations may exceed this range.")
    left = free - size
    if left <= 0:
        return f"<b>{name}</b><br>Weights alone need {human_bytes(size, 1)}, leaving no room for cache. Try a smaller tag."
    return (f"<b>{name}</b><br>{human_bytes(size, 1)} of published weights leave "
            f"{human_bytes(left, 1)} for runtime and cache. The allocation depends on this tag’s architecture.")


class ModelFitAdvisor(GlassDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model Fit Advisor")
        self.resize(620, 515)
        self.devices = []
        self.variant = {}
        self.metadata = {}
        self.remote = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        frame = GlassBackdrop()
        layout.addWidget(frame)
        body = QVBoxLayout(frame)
        body.setContentsMargins(20, 18, 20, 18)
        body.addWidget(label("Model Fit Advisor", "ModelTitle"))
        controls = QHBoxLayout()
        self.device = QComboBox()
        self.last_report = ""
        self.device.setAccessibleName("Inference device")
        self.context = QComboBox()
        self.context.setAccessibleName("Inference context length")
        for size in CONTEXTS:
            self.context.addItem(f"{size:,} tokens", size)
        self.context.setCurrentIndex(self.context.findData(4096))
        controls.addWidget(self.device, 2)
        controls.addWidget(self.context, 1)
        body.addLayout(controls)
        self.result = QTextBrowser()
        self.result.setAccessibleName("Inference size recommendations")
        self.result.setOpenLinks(False)
        body.addWidget(self.result, 1)
        self.context.currentIndexChanged.connect(self.render)
        self.device.currentIndexChanged.connect(self.render)

    def update_hardware(self, hardware, *, remote=False, variant=None, metadata=None):
        self.remote = remote
        self.variant = variant or {}
        self.metadata = metadata or {}
        self.devices = [] if remote else fit_devices(hardware)
        current = self.device.currentData()
        estimated = (hardware.get("memory") or {}).get("available") is not None
        labels = [(key, f"{name}, {human_bytes(free, 1)} " +
                   ("est. available" if key == "unified" and estimated else "free"))
                  for key, name, free in self.devices]
        with QSignalBlocker(self.device):
            if [self.device.itemData(i) for i in range(self.device.count())] == [key for key, _ in labels]:
                for i, (_, text) in enumerate(labels):
                    if self.device.itemText(i) != text:
                        self.device.setItemText(i, text)
            else:
                self.device.clear()
                for key, text in labels:
                    self.device.addItem(text, key)
                if labels:
                    self.device.setCurrentIndex(max(0, self.device.findData(current)))
        self.render()

    def render(self, *_):
        idx = self.device.currentIndex()
        self.device.setEnabled(bool(self.devices))
        self.context.setEnabled(bool(self.devices))
        if self.remote or idx < 0:
            self.last_report = ""
            self.result.setPlainText("Hardware readings for the remote Ollama server are unavailable. "
                                     "Open the advisor on the server that will run the model." if self.remote else
                                     "Waiting for available RAM or GPU memory readings.")
            return
        key, _, free = self.devices[idx]
        context = self.context.currentData()
        options = model_options(free, context)
        catalog = catalog_assessment(self.variant, free, context, self.metadata)
        sections = ["<h3>Recommended sizes</h3>"]
        if key == "unified":
            sections.append("<p>CPU and GPU share one memory pool. Quantized sizes apply to Ollama. "
                            "Native Metal chat needs floating-point weights.</p>")
        if options:
            sections.append(f"<p>Largest reference size within the planning range for each format at {context:,} tokens, one conversation.</p>")
            sections.append("<table cellspacing='8'><tr><th align='left'>Weights</th><th align='left'>Size</th>"
                            "<th align='left'>Estimated memory</th></tr>")
            for name, billions, low, high in options:
                sections.append(f"<tr><td>{name}</td><td>{billions:g}B</td>"
                                f"<td>{low/GIB:.1f}–{high/GIB:.1f} GiB</td></tr>")
            sections.append("</table>")
        else:
            sections.append("<p>Even the 0.5B reference profile exceeds the upper planning budget. "
                            "Try a shorter context, a device with more free memory, or free memory and refresh.</p>")
        if catalog:
            sections.append("<h3>Selected catalog model</h3><p>" + catalog + "</p>")
        sections.append("<h3>How to read the range</h3><p>Estimates cover dense text inference on one device. "
                        "The profiles vary weight packing, FP16 key/value cache size (½–2× the reference layout) "
                        "and runtime overhead (5–18% of weights, minimum 0.5–1 GiB). "
                        "Only sizes whose upper estimate fits are listed. Actual architecture, backend and other "
                        "processes can move usage outside the range. Training and split-device placement require separate estimates.</p>")
        report = "".join(sections)
        if self.last_report != report:
            scroll = self.result.verticalScrollBar().value()
            self.result.setHtml(report)
            self.result.verticalScrollBar().setValue(scroll)
            self.last_report = report
