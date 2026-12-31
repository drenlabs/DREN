# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Native model workbench: profiles, prompts, tokenizer, weights, LoRA and appearance."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from interface_detail import detail_index, show_detail_tabs
from appearance_controls import GlassIntensityPicker
from motion_widgets import GlassTabWidget
from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
    QPlainTextEdit, QPushButton, QScrollArea, QSplitter, QTabWidget,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)
from chat_view import table, fill
from glass_theme import GlassFrame, PALETTE_NAMES, SamplePlot, theme
from job_backend import LocalJob
from weight_view import WeightProgrammingPage
from local_models import read_json
from model_settings import MAX_CONTEXT, MAX_REPLY_TOKENS, MIN_CONTEXT, DEFAULT_PROFILE, PRESETS, conversation_messages, normalize_profile
from training_view import TrainingPage
from experiments_view import ExperimentsPage
from widgets import brand_logo, glass_panel, label, number_box


def scroll_content():
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    content = QWidget()
    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 12, 4, 4)
    layout.setSpacing(14)
    scroll.setWidget(content)
    return scroll, layout


class WorkshopPage(QWidget):
    busy_changed = Signal(bool)
    chat_requested = Signal()

    def __init__(self, chat, parent=None, persist=True):
        super().__init__(parent)
        self.chat = chat
        self.detail_level = "super-deep"
        self.persist = persist
        self.tag, self.payload = {}, {}
        self.inspection_task = ""
        self.sample = None
        self.template_dirty = False
        self.initial_model_selected = False
        self.inspector = LocalJob("inspection_worker.py", self)
        self.inspector.result.connect(self.inspection_done)
        self.inspector.failed.connect(self.show_error)
        self.inspector.busy_changed.connect(self.update_busy)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 12, 0, 0)
        title = QHBoxLayout()
        title.addWidget(label("Model Workshop", "ModelTitle"), 1)
        self.import_button = QPushButton("Import profile")
        self.import_button.clicked.connect(self.import_profile)
        self.save_button = QPushButton("Save profile")
        self.save_button.clicked.connect(self.save_profile)
        self.apply_button = QPushButton("Apply to chat")
        self.apply_button.setObjectName("Primary")
        self.apply_button.clicked.connect(self.apply_profile)
        chat_button = QPushButton("Open chat")
        chat_button.clicked.connect(self.chat_requested)
        for button in (self.import_button, self.save_button, self.apply_button, chat_button):
            title.addWidget(button)
        title.addWidget(brand_logo(), 0, Qt.AlignTop)
        outer.addLayout(title)
        self.status = label("", "Muted", True)
        outer.addWidget(self.status)
        self.status.hide()
        self.pages = GlassTabWidget()
        self.pages.tabBar().setStyleSheet("QTabBar::tab { padding: 8px 12px; }")
        outer.addWidget(self.pages, 1)
        self.controls = {}
        self.build_generation()
        self.build_tokenizer()
        self.build_structure()
        self.build_weights()
        self.training = TrainingPage(chat, self)
        self.training.busy_changed.connect(self.update_busy)
        self.training.adapter_created.connect(self.use_trained_adapter)
        self.pages.addTab(self.training, "Fine-tune")
        self.build_appearance()
        self.experiments = ExperimentsPage(chat, self.training, self, persist=persist)
        self.experiments.busy_changed.connect(self.update_busy)
        self.experiments.focus_requested.connect(lambda: self.pages.setCurrentWidget(self.experiments))
        self.training.queue_requested.connect(self.experiments.queue_view.add_current)
        self.pages.addTab(self.experiments, "Experiments")
        self.weight_programming = WeightProgrammingPage(chat=chat, parent=self)
        chat.weight_editor = self.weight_programming
        self.weight_programming.busy_changed.connect(self.update_busy)
        self.weight_programming.busy_changed.connect(chat.on_manual_tool_busy)
        self.weight_programming.adapter_created.connect(self.use_trained_adapter)
        self.pages.addTab(self.weight_programming, "Program weights")
        self.set_profile(chat.effective_profile())
        chat.runtime_changed.connect(self.update_controls)
        self.update_controls()
        self.pages.currentChanged.connect(self._update_detail_tabs)

    def _update_detail_tabs(self, *_):
        minima = [0, 2, 2, 3, 0, 0, 0, 3]
        if self.inspector.busy:
            minima[1 if self.inspection_task == "tokenizer" else 3] = 0
        if self.weight_programming.busy:
            minima[7] = 0
        show_detail_tabs(self.pages, minima, self.detail_level)
        depth = detail_index(self.detail_level)
        on_profile_page = self.pages.currentIndex() in (0, 1, 2, 3)
        self.apply_button.setVisible(depth >= 2 or on_profile_page)
        self.save_button.setVisible(depth >= 2 or (depth == 1 and on_profile_page))

    def set_interface_detail(self, level):
        self.detail_level = level
        depth = detail_index(level)
        self.import_button.setVisible(depth >= 2)
        self.profile_name.setVisible(depth >= 1)
        self.pages.setTabText(0, "Chat style" if depth < 2 else "Generation")
        self.prompt_panel_heading.setText("How should the model reply?" if depth < 2 else "Behavior & stopping")
        self.prompt_panel_help.setVisible(depth >= 2)
        self.prompt_panel_note.setText("Apply to chat uses these instructions for future replies." if depth < 2 else self.profile_help)
        self.system_prompt.setPlaceholderText("For example, explain new terms and keep answers short." if depth < 2 else
                                              "Optional system prompt: tone, role, format and task instructions…")
        self.sampler_panel.setVisible(depth >= 1)
        for key, control in self.controls.items():
            minimum = 3 if key in ("insight_candidates", "output_trace_limit", "prompt_trace_limit", "activation_position") else 2
            if key in ("max_new_tokens", "temperature"):
                minimum = 1
            self.sampler_form.setRowVisible(control, depth >= minimum)
        self.sampler_form.setRowVisible(self.insight_heading, depth >= 3)
        self.sampler_form.setRowVisible(self.seed_row, depth >= 2)
        self.sampler_description.setVisible(depth >= 2)
        self.stop_label.setVisible(depth >= 2)
        self.stops.setVisible(depth >= 2)
        self._update_detail_tabs()
        self.training.set_interface_detail(level)
        self.experiments.set_interface_detail(level)

    def set_status(self, text):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    @property
    def busy(self):
        return (self.inspector.busy or self.training.busy
                or (self.experiments.busy if hasattr(self, "experiments") else False)
                or (self.weight_programming.busy if hasattr(self, "weight_programming") else False))

    def build_generation(self):
        page, layout = scroll_content()
        bar = QHBoxLayout()
        self.profile_name = QLineEdit("Balanced")
        self.profile_name.setPlaceholderText("Profile name")
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS))
        use = QPushButton("Use preset")
        use.clicked.connect(self.use_preset)
        active = QPushButton("Read active chat settings")
        active.clicked.connect(lambda: self.set_profile(self.chat.effective_profile()))
        bar.addWidget(self.profile_name, 1)
        bar.addWidget(self.preset)
        bar.addWidget(use)
        bar.addWidget(active)
        layout.addLayout(bar)
        columns = QHBoxLayout()
        sampler, sample_layout = glass_panel("Generation controls", "A zero temperature uses greedy decoding. Sampling filters apply when temperature is above zero.")
        self.sampler_panel = sampler
        self.sampler_description = sample_layout.itemAt(1).widget()
        form = self.sampler_form = QFormLayout()
        context = number_box(MIN_CONTEXT, MAX_CONTEXT, 4096, 1024)
        context.setGroupSeparatorShown(True)
        context.setToolTip("Type an exact context budget. Includes system instructions, history, new input and reply. Larger contexts require more memory.")
        self.controls["context"] = context
        form.addRow("Execution context", context)
        definitions = [
            ("max_new_tokens", "Reply token cap", 1, MAX_REPLY_TOKENS, 512, 64, 0),
            ("temperature", "Temperature", 0, 2, .7, .05, 3),
            ("top_p", "Top-p nucleus", .01, 1, .8, .01, 3),
            ("top_k", "Top-k (0 = off)", 0, 10000, 20, 1, 0),
            ("min_p", "Min-p floor", 0, 1, 0, .01, 3),
            ("typical_p", "Typical-p", .01, 1, 1, .01, 3),
            ("repetition_penalty", "Repetition penalty", .5, 2, 1, .01, 3),
            ("no_repeat_ngram_size", "No-repeat n-gram (0 = off)", 0, 16, 0, 1, 0),
        ]
        for key, caption, low, high, value, step, decimals in definitions:
            control = number_box(low, high, value, step, decimals)
            self.controls[key] = control
            form.addRow(caption, control)
        self.controls["history_turns"] = number_box(-1, 500, 0)
        self.controls["history_turns"].setSpecialValueText("This message only")
        form.addRow("History turns (0 = all)", self.controls["history_turns"])
        overflow = QComboBox()
        overflow.addItem("Stop and let me choose", "stop")
        overflow.addItem("Drop oldest complete turns", "drop_oldest")
        self.controls["context_overflow"] = overflow
        form.addRow("When context is full", overflow)
        self.insight_heading = label("Insight capture", "SectionTitle")
        form.addRow(self.insight_heading)
        for key, caption, low, high, value in (
            ("insight_candidates", "Next-token candidates", 1, 50, 5),
            ("output_trace_limit", "Output trace limit", 0, 2048, 256),
            ("prompt_trace_limit", "Prompt trace limit", 0, 8192, 512),
            ("activation_position", "Activation token index (-1 = last)", -MAX_CONTEXT, MAX_CONTEXT-1, -1),
        ):
            control = number_box(low, high, value)
            control.setToolTip("Used by Deep/Super deep on the next response. Negative activation indices count from the end of the input; next-token candidates always describe the first response token.")
            self.controls[key] = control
            form.addRow(caption, control)
        seed_row = self.seed_row = QWidget()
        seed_layout = QHBoxLayout(seed_row)
        seed_layout.setContentsMargins(0, 0, 0, 0)
        self.seed_enabled = QCheckBox("Fixed seed")
        self.seed = number_box(0, 2**31-1, 42)
        self.seed_enabled.toggled.connect(self.seed.setEnabled)
        seed_layout.addWidget(self.seed_enabled)
        seed_layout.addWidget(self.seed)
        form.addRow("Reproducibility", seed_row)
        sample_layout.addLayout(form)
        columns.addWidget(sampler, 1)
        prompts, prompt_layout = glass_panel("Behavior & stopping", "The system prompt is included with each request.")
        self.prompt_panel_heading, self.prompt_panel_help = (prompt_layout.itemAt(i).widget() for i in (0, 1))
        self.system_prompt = QPlainTextEdit()
        self.system_prompt.setPlaceholderText("Optional system prompt: tone, role, format and task instructions…")
        self.system_prompt.setMinimumHeight(190)
        prompt_layout.addWidget(self.system_prompt, 1)
        self.stop_label = label("Enter one stop string per line", "Muted")
        prompt_layout.addWidget(self.stop_label)
        self.stops = QPlainTextEdit()
        self.stops.setPlaceholderText("Optional exact text that should end a response")
        self.stops.setMaximumHeight(110)
        prompt_layout.addWidget(self.stops)
        self.profile_help = "Apply uses this draft for the next request. Save profile writes a portable JSON file, including the prompt/template you choose."
        self.prompt_panel_note = label(self.profile_help, "SmallMuted", True)
        prompt_layout.addWidget(self.prompt_panel_note)
        columns.addWidget(prompts, 1)
        layout.addLayout(columns)
        layout.addStretch()
        self.pages.addTab(page, "Generation")

    def build_tokenizer(self):
        page, layout = scroll_content()
        top = QHBoxLayout()
        template, template_layout = glass_panel("Chat template", "Preview the checkpoint's actual formatting or supply a Jinja template override.")
        self.custom_template = QCheckBox("Use this custom template in chat")
        template_layout.addWidget(self.custom_template)
        self.template_edit = QPlainTextEdit()
        self.template_edit.textChanged.connect(lambda: setattr(self, "template_dirty", True))
        self.template_edit.setMinimumHeight(220)
        template_layout.addWidget(self.template_edit)
        reset = QPushButton("Restore checkpoint template")
        reset.clicked.connect(self.reset_template)
        template_layout.addWidget(reset)
        top.addWidget(template, 1)
        tokens, tokens_layout = glass_panel("Tokenizer", "Encode text, render the full chat prompt, decode token IDs, or search the vocabulary.")
        mode_row = QHBoxLayout()
        self.token_mode = QComboBox()
        for title, mode in (("Encode text", "encode"), ("Format chat prompt", "format"), ("Decode IDs", "decode"), ("Search vocabulary", "vocabulary")):
            self.token_mode.addItem(title, mode)
        self.special_tokens = QCheckBox("Add special tokens")
        mode_row.addWidget(self.token_mode, 1)
        mode_row.addWidget(self.special_tokens)
        tokens_layout.addLayout(mode_row)
        self.token_input = QPlainTextEdit()
        self.token_input.setPlaceholderText("Text to inspect, a vocabulary fragment, or comma-separated token IDs")
        self.token_input.setMaximumHeight(130)
        tokens_layout.addWidget(self.token_input)
        self.token_button = QPushButton("Inspect tokenizer")
        self.token_button.setObjectName("Primary")
        self.token_button.clicked.connect(self.inspect_tokenizer)
        tokens_layout.addWidget(self.token_button)
        self.token_note = label("Tokenizer inspection does not load the model's GPU weights.", "SmallMuted", True)
        tokens_layout.addWidget(self.token_note)
        top.addWidget(tokens, 1)
        layout.addLayout(top)
        bottom = QSplitter(Qt.Horizontal)
        self.token_table = table(["Token piece", "ID"])
        self.token_table.setMinimumHeight(240)
        self.token_rendered = QPlainTextEdit()
        self.token_rendered.setReadOnly(True)
        bottom.addWidget(self.token_table)
        bottom.addWidget(self.token_rendered)
        bottom.setSizes([400, 600])
        layout.addWidget(bottom)
        self.pages.addTab(page, "Prompt && tokens")

    def build_structure(self):
        page, layout = scroll_content()
        columns = QHBoxLayout()
        structure, inside = glass_panel("Checkpoint structure", "Searchable original configuration. Shape-defining architecture fields are read-only for this checkpoint.")
        self.structure_search = QLineEdit()
        self.structure_search.setPlaceholderText("Find a property or value…")
        self.structure_search.textChanged.connect(self.filter_structure)
        inside.addWidget(self.structure_search)
        self.structure = QTreeWidget()
        self.structure.setColumnCount(2)
        self.structure.setHeaderLabels(["Property", "Value"])
        self.structure.setMinimumHeight(420)
        self.structure.setColumnWidth(0, 250)
        inside.addWidget(self.structure)
        columns.addWidget(structure, 3)
        adapters, adapter_layout = glass_panel("LoRA adapter", "Select a trained adapter and control its contribution to the next response.")
        self.adapter_path = QLineEdit()
        self.adapter_path.setPlaceholderText("Base model only")
        self.adapter_path.setReadOnly(True)
        adapter_layout.addWidget(self.adapter_path)
        buttons = QHBoxLayout()
        choose = QPushButton("Choose adapter")
        choose.clicked.connect(self.choose_adapter)
        clear = QPushButton("Use base model")
        clear.clicked.connect(lambda: self.set_adapter_path(""))
        buttons.addWidget(choose)
        buttons.addWidget(clear)
        adapter_layout.addLayout(buttons)
        self.adapter_scale = number_box(0, 2, 1, .05, 3)
        form = QFormLayout()
        form.addRow("Adapter strength", self.adapter_scale)
        adapter_layout.addLayout(form)
        adapter_layout.addWidget(label("Set the scale to 0 to remove the adapter’s contribution or 1 to use the trained scale. Changing the adapter folder reloads the worker on the next request.", "SmallMuted", True))
        self.adapter_info = QPlainTextEdit()
        self.adapter_info.setReadOnly(True)
        self.adapter_info.setMinimumHeight(200)
        adapter_layout.addWidget(self.adapter_info)
        adapter_layout.addWidget(label("Use Fine-tune to create an adapter from your own examples, with selected module types and layer ranges.", "Muted", True))
        columns.addWidget(adapters, 2)
        layout.addLayout(columns)
        self.pages.addTab(page, "Structure && adapters")

    def build_weights(self):
        page, layout = scroll_content()
        controls, control_layout = glass_panel("Weight values", "Read a bounded sample from any stored tensor. NF4 previews decode the actual stored quantization state on CPU.")
        self.tensor_choice = QComboBox()
        self.tensor_choice.setEditable(True)
        self.tensor_choice.setInsertPolicy(QComboBox.NoInsert)
        self.tensor_choice.completer().setFilterMode(Qt.MatchContains)
        control_layout.addWidget(self.tensor_choice)
        row = QHBoxLayout()
        self.tensor_offset = number_box(0, 2**31-1, 0)
        self.tensor_count = number_box(1, 1024, 256, 32)
        self.tensor_decoded = QCheckBox("Decode quantized weights")
        self.tensor_decoded.setChecked(True)
        self.tensor_button = QPushButton("Read values")
        self.tensor_button.setObjectName("Primary")
        self.tensor_button.clicked.connect(self.inspect_tensor)
        row.addWidget(label("Flat offset", "Muted"))
        row.addWidget(self.tensor_offset)
        row.addWidget(label("Sample size", "Muted"))
        row.addWidget(self.tensor_count)
        row.addWidget(self.tensor_decoded)
        row.addWidget(self.tensor_button)
        control_layout.addLayout(row)
        layout.addWidget(controls)
        columns = QHBoxLayout()
        values, value_layout = glass_panel("Selected sample", "Read-only sample.")
        self.sample_note = label("Choose a tensor and read a sample.", "Muted", True)
        value_layout.addWidget(self.sample_note)
        self.sample_table = table(["Flat index", "Value"])
        self.sample_table.setMinimumHeight(260)
        value_layout.addWidget(self.sample_table)
        export = QPushButton("Export sample CSV")
        export.clicked.connect(self.export_sample)
        value_layout.addWidget(export)
        columns.addWidget(values, 1)
        distribution, dist_layout = glass_panel("Distribution & storage", "Statistics describe the selected sample, not the entire tensor.")
        self.histogram = SamplePlot()
        dist_layout.addWidget(self.histogram)
        self.sample_stats = label("", "Muted", True)
        dist_layout.addWidget(self.sample_stats)
        self.tensor_metadata = QPlainTextEdit()
        self.tensor_metadata.setReadOnly(True)
        self.tensor_metadata.setMinimumHeight(160)
        dist_layout.addWidget(self.tensor_metadata)
        columns.addWidget(distribution, 1)
        layout.addLayout(columns)
        self.pages.addTab(page, "Weight values")

    def build_appearance(self):
        page, layout = scroll_content()
        appearance, content = glass_panel("Appearance")
        self.palette = QComboBox()
        for key, name in PALETTE_NAMES.items():
            self.palette.addItem(f"Theme: {name}", key)
        self.motion = QCheckBox("Animate light and gradients")
        self.sweep = number_box(2, 40, 1/theme().speed, .5, 1)
        self.glass = GlassIntensityPicker()
        self.intensity = self.glass
        form = QFormLayout()
        form.setVerticalSpacing(18)
        form.addRow("Color theme", self.palette)
        form.addRow("Glass intensity", self.glass)
        form.addRow(self.motion)
        form.addRow("Seconds per sweep", self.sweep)
        content.addLayout(form)
        content.addWidget(label("Minimal turns off motion.", "SmallMuted", True))
        self.palette.currentIndexChanged.connect(self.apply_appearance)
        self.motion.toggled.connect(self.apply_appearance)
        self.sweep.valueChanged.connect(self.apply_appearance)
        self.glass.valueChanged.connect(self.apply_appearance)
        theme().changed.connect(self.sync_appearance)
        self.sync_appearance()
        layout.addWidget(appearance)
        layout.addStretch()
        self.pages.addTab(page, "Appearance")

    def sync_appearance(self):
        state = theme()
        for control, value in ((self.palette, self.palette.findData(state.palette_name)),
                               (self.motion, state.motion), (self.sweep, 1/state.speed),
                               (self.glass, state.intensity*100)):
            with QSignalBlocker(control):
                if isinstance(control, QComboBox):
                    control.setCurrentIndex(value)
                elif isinstance(control, QCheckBox):
                    control.setChecked(value)
                else:
                    control.setValue(value)
        self.sweep.setEnabled(state.motion and state.intensity > 0)

    def apply_appearance(self, *_):
        theme().configure(palette=self.palette.currentData(), intensity=self.glass.value()/100,
                          motion=self.motion.isChecked(), speed=1/self.sweep.value(), persist=self.persist)

    def set_model(self, tag, payload):
        self.tag, self.payload = tag, payload
        self.training.set_model(tag, payload)
        self.experiments.set_model(tag)
        self.weight_programming.set_model(tag, payload)
        if not self.custom_template.isChecked() and not self.template_dirty:
            with QSignalBlocker(self.template_edit):
                self.template_edit.setPlainText(payload.get("template", ""))
        self.structure.clear()
        def add(parent, key, value):
            composite = isinstance(value, (dict, list))
            text = f"{len(value)} {'properties' if isinstance(value, dict) else 'items'}" if composite else str(value)
            item = QTreeWidgetItem(parent, [str(key), text])
            item.setToolTip(1, text)
            if isinstance(value, dict):
                for child, nested in value.items():
                    add(item, child, nested)
            elif isinstance(value, list):
                for index, nested in enumerate(value[:256]):
                    add(item, index, nested)
        for key, value in {"Architecture & quantization": payload.get("config", payload.get("model_info", {})),
                           "Generation defaults": payload.get("generation_config", payload.get("parameters", {})),
                           "File metadata": payload.get("safetensors_metadata", {})}.items():
            add(self.structure, key, value)
        self.structure.expandToDepth(0)
        self.filter_structure(self.structure_search.text())
        names = [x["name"] for x in payload.get("tensors", [])]
        previous = self.tensor_choice.currentText()
        self.tensor_choice.clear()
        self.tensor_choice.addItems(names)
        preferred = previous if previous in names else next((name for name in names if name.endswith("layers.0.self_attn.q_proj.weight")), names[0] if names else "")
        self.tensor_choice.setCurrentText(preferred)
        self.update_controls()
        if tag.get("backend") == "local" and not self.initial_model_selected:
            self.initial_model_selected = True

    def filter_structure(self, text):
        query = text.casefold()
        def visit(item):
            child_matches = [visit(item.child(i)) for i in range(item.childCount())]
            matches = not query or query in (item.text(0)+" "+item.text(1)).casefold() or any(child_matches)
            item.setHidden(not matches)
            if query and child_matches:
                item.setExpanded(any(child_matches))
            return matches
        for i in range(self.structure.topLevelItemCount()):
            visit(self.structure.topLevelItem(i))

    def profile_data(self):
        if self.custom_template.isChecked() and not self.template_edit.toPlainText().strip():
            raise ValueError("The custom chat template is empty")
        data = {key: widget.currentData() if isinstance(widget, QComboBox) else widget.value() for key, widget in self.controls.items()}
        data.update(name=self.profile_name.text().strip() or "Custom", seed=self.seed.value() if self.seed_enabled.isChecked() else None,
                    stop_strings=[line for line in self.stops.toPlainText().splitlines() if line], system_prompt=self.system_prompt.toPlainText(),
                    chat_template=self.template_edit.toPlainText() if self.custom_template.isChecked() else "",
                    adapter_path=self.adapter_path.text(), adapter_scale=self.adapter_scale.value())
        data["thinking"] = self.chat.effective_profile()["thinking"]
        return normalize_profile(data)

    def set_profile(self, data):
        profile = normalize_profile(data)
        self.profile_name.setText(profile["name"])
        for key, widget in self.controls.items():
            widget.setCurrentIndex(widget.findData(profile[key])) if isinstance(widget, QComboBox) else widget.setValue(profile[key])
        self.seed_enabled.setChecked(profile["seed"] is not None)
        self.seed.setEnabled(profile["seed"] is not None)
        self.seed.setValue(profile["seed"] or 0)
        self.stops.setPlainText("\n".join(profile["stop_strings"]))
        self.system_prompt.setPlainText(profile["system_prompt"])
        self.custom_template.setChecked(bool(profile["chat_template"]))
        with QSignalBlocker(self.template_edit):
            self.template_edit.setPlainText(profile["chat_template"] or self.payload.get("template", ""))
        self.template_dirty = False
        self.set_adapter_path(profile["adapter_path"])
        self.adapter_scale.setValue(profile["adapter_scale"])

    def use_preset(self):
        try:
            data = self.profile_data()
            data.update(PRESETS[self.preset.currentText()])
            data["name"] = self.preset.currentText()
            self.set_profile(data)
            self.set_status("Preset loaded into the draft. Apply to chat when ready.")
        except ValueError as error:
            self.show_error(str(error))

    def apply_profile(self):
        if self.busy:
            self.show_error("Finish the active workshop job before applying a profile")
            return
        try:
            profile = self.profile_data()
            if profile["adapter_path"]:
                directory = Path(profile["adapter_path"]).expanduser()
                if not (directory/"adapter_model.safetensors").is_file():
                    raise ValueError("The selected adapter is missing adapter_model.safetensors")
                if read_json(directory/"adapter_config.json").get("peft_type") != "LORA":
                    raise ValueError("Choose a LoRA adapter for this runner")
            self.chat.apply_profile(profile)
            self.set_status(f"Applied {profile['name']} to the next chat request.")
        except (ValueError, OSError) as error:
            self.show_error(str(error))

    def import_profile(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import model profile", str(Path.home()/"Documents"), "JSON (*.json)")
        if path:
            try:
                document = read_json(path)
                self.set_profile(document.get("profile", document))
                self.set_status("Imported profile into the draft. Apply to chat when ready.")
            except (ValueError, OSError) as error:
                self.show_error(str(error))

    def save_profile(self):
        try:
            profile = self.profile_data()
            path, _ = QFileDialog.getSaveFileName(self, "Save model profile", str(Path.home()/"Documents/dren-profile.json"), "JSON (*.json)")
            if path:
                Path(path).write_text(json.dumps({"format": "dren-model-profile", "version": 1, "profile": profile}, indent=2, ensure_ascii=False)+"\n")
                self.set_status("Profile saved: " + path)
        except (ValueError, OSError) as error:
            self.show_error(str(error))

    def reset_template(self):
        self.custom_template.setChecked(False)
        with QSignalBlocker(self.template_edit):
            self.template_edit.setPlainText(self.payload.get("template", ""))
        self.template_dirty = False

    def choose_adapter(self):
        path = QFileDialog.getExistingDirectory(self, "Choose a LoRA adapter folder", str(Path.home()/"Models"))
        if path:
            self.set_adapter_path(path)

    def set_adapter_path(self, path):
        self.adapter_path.setText(path)
        try:
            self.adapter_info.setPlainText(json.dumps(read_json(Path(path)/"adapter_config.json"), indent=2) if path else "Base checkpoint selected. No adapter contribution.")
        except (ValueError, OSError) as error:
            self.adapter_info.setPlainText(str(error))

    def use_trained_adapter(self, path):
        try:
            active = self.chat.effective_profile()
            active["adapter_path"] = path
            self.chat.apply_profile(active)
            self.set_adapter_path(path)
            self.adapter_scale.setValue(active["adapter_scale"])
            self.set_status("Trained adapter selected for the next chat response.")
            self.pages.setCurrentIndex(2)
        except ValueError as error:
            self.show_error(str(error))

    def inspect_tokenizer(self):
        if self.inspector.busy:
            self.inspector.cancel()
            self.set_status("Stopping inspection…")
            return
        if self.tag.get("backend") != "local":
            return
        try:
            profile = self.profile_data()
            text = self.token_input.toPlainText()
            request = {"task": "tokenizer", "path": self.tag["path"], "mode": self.token_mode.currentData(),
                       "text": text, "add_special_tokens": self.special_tokens.isChecked(),
                       "messages": conversation_messages([], text, profile), "chat_template": profile["chat_template"]}
            self.inspection_task = "tokenizer"
            self.inspector.start(request)
            self.set_status("Inspecting tokenizer locally…")
        except ValueError as error:
            self.show_error(str(error))

    def inspect_tensor(self):
        if self.inspector.busy:
            self.inspector.cancel()
            self.set_status("Stopping inspection…")
            return
        if self.tag.get("backend") != "local":
            return
        self.inspection_task = "tensor"
        self.inspector.start({"task": "tensor", "path": self.tag["path"], "name": self.tensor_choice.currentText(),
                              "offset": self.tensor_offset.value(), "count": self.tensor_count.value(), "decoded": self.tensor_decoded.isChecked()})
        self.set_status("Reading the selected tensor sample…")

    def select_tensor(self, name):
        self.tensor_choice.setCurrentText(name)
        self.pages.setCurrentIndex(3)

    def inspection_done(self, result):
        if result.get("status") == "cancelled":
            self.set_status("Inspection cancelled.")
            return
        if self.inspection_task == "tokenizer":
            fill(self.token_table, [(item["piece"], item["id"]) for item in result["tokens"]])
            self.token_rendered.setPlainText(result.get("rendered", "") + "\n\nSpecial tokens:\n" + json.dumps(result.get("special_tokens", {}), indent=2, ensure_ascii=False))
            count = result.get("token_count", result.get("match_count", 0))
            self.token_note.setText(f"Showing {len(result['tokens']):,} rows for {count:,} {'matches' if result['mode'] == 'vocabulary' else 'tokens'}. "
                                    f"The tokenizer has {result['tokenizer_entries']:,} entries.")
            if result.get("model_vocab_size"):
                self.token_note.setText(self.token_note.text() + f" The model has {result['model_vocab_size']:,} embedding rows.")
            self.set_status("Tokenizer inspection complete.")
        else:
            self.sample = result
            fill(self.sample_table, [(result["offset"]+index, "non-finite" if value is None else f"{value:.9g}") for index, value in enumerate(result["values"])])
            self.sample_note.setText(f"{result['tensor']['name']}\n{result['total_elements']:,} elements with shape {result['shape']}\n{result['interpretation']}")
            if not result["tensor"].get("parameter"):
                self.sample_note.setText(self.sample_note.text()+"\nAuxiliary tensor / quantization metadata.")
            if result.get("non_finite"):
                self.sample_note.setText(self.sample_note.text()+f"\n{result['non_finite']} non-finite values; summary statistics use finite values only.")
            self.histogram.set_values(result["histogram"])
            self.sample_stats.setText("\n".join(f"{key} {value:.6g}" for key, value in result["sample_statistics"].items()))
            self.tensor_metadata.setPlainText(json.dumps(result["tensor"], indent=2))
            self.set_status("Tensor sample read. Statistics describe this sample only.")

    def export_sample(self):
        if not self.sample:
            self.show_error("Read a tensor sample first")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export tensor sample", str(Path.home()/"Documents/tensor-sample.csv"), "CSV (*.csv)")
        if path:
            try:
                with Path(path).open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["tensor", "flat_index", "value"])
                    for index, value in enumerate(self.sample["values"]):
                        writer.writerow([self.sample["tensor"]["name"], self.sample["offset"]+index, value])
                self.set_status("Tensor sample exported.")
            except OSError as error:
                self.show_error(str(error))

    def show_error(self, message):
        self.set_status(message)
        self.status.setToolTip(message)

    def update_busy(self, *_):
        self.update_controls()
        self._update_detail_tabs()
        self.busy_changed.emit(self.busy)

    def update_controls(self, *_):
        local = self.tag.get("backend") == "local"
        busy = self.busy
        self.apply_button.setEnabled(local and not busy and not getattr(self.chat, "busy", self.chat.client.busy))
        self.token_button.setEnabled(local)
        self.tensor_button.setEnabled(local)
        self.token_button.setText("Cancel inspection" if self.inspector.busy else "Inspect tokenizer")
        self.tensor_button.setText("Cancel inspection" if self.inspector.busy else "Read values")
        for index in range(5):
            self.pages.setTabEnabled(index, local)
        if hasattr(self, "experiments"):
            self.pages.setTabEnabled(self.pages.indexOf(self.experiments), local)

    def close_jobs(self):
        self.weight_programming.close_jobs()
        self.experiments.close_jobs()
        self.inspector.close()
        self.training.close_jobs()
