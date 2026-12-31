# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Native dataset validation, LoRA target selection, and real local training controls."""
import json
from pathlib import Path

from interface_detail import detail_index, show_detail_tabs
from motion_widgets import GlassTabWidget
from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QBoxLayout, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLineEdit,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter, QVBoxLayout, QWidget, QTabWidget, QHeaderView,
)
from glass_theme import SamplePlot
from job_backend import LocalJob
from model_data import compact_number, model_specs, human_bytes
from model_settings import TARGETS, TRAIN_DEFAULTS, adapter_parameter_estimate, normalize_training
from widgets import glass_panel, label, number_box, MetricCard
from chat_view import table, fill
from local_models import read_json
from runtime_paths import mac_cuda_notice
from training_data import checkpoint_info
from training_panels import RunHistory, TrainingCurve


class _GpuSignals(QObject):
    result = Signal(object)


class _GpuInventory(QRunnable):
    def __init__(self, signals):
        super().__init__()
        self.signals = signals

    def run(self):
        try:
            from gpu_runtime import query_gpus
            result = query_gpus()
        except Exception as error:
            result = {"gpus": [], "error": str(error)}
        try:
            self.signals.result.emit(result)
        except RuntimeError:
            pass  # The page may have closed while the bounded probe was running.


class TrainingPage(QWidget):
    busy_changed = Signal(bool)
    adapter_created = Signal(str)
    queue_requested = Signal(object)
    doctor_requested = Signal()
    explainer_requested = Signal()
    recipe_builder_requested = Signal()

    def __init__(self, chat, parent=None):
        super().__init__(parent)
        self.chat = chat
        self.detail_level = "super-deep"
        self.tag, self.payload = {}, {}
        self.validated_dataset = ""
        self.losses = []
        self.last_result = {}
        self.audit = {}
        self.dataset_kind = "conversations"
        self._conversation_options = None
        self.extra = {}
        self.runs = None
        self.loaded_template = None
        self.is_training = False
        self.model_loaded = False
        self.active_model_path = ""
        self.queue_owned = False
        self.swarm_gpu_busy = False
        self.monitor_values = {}
        self.responsive_columns = []
        self._compact_layout = None
        self.gpu_devices = []
        self.gpu_checks = {}
        self.gpu_probe_busy = False
        self.gpu_probe_closed = False
        self.gpu_signals = _GpuSignals(self)
        self.gpu_signals.result.connect(self.gpu_inventory_ready)
        self.validator = LocalJob("inspection_worker.py", self, timeout_ms=300000)
        self.trainer = LocalJob("training_worker.py", self, timeout_ms=0)
        self.validator.result.connect(self.dataset_checked)
        self.validator.failed.connect(self.dataset_error)
        self.trainer.result.connect(self.training_done)
        self.trainer.failed.connect(self.show_error)
        self.trainer.progress.connect(self.training_progress)
        for job in (self.validator, self.trainer):
            job.busy_changed.connect(self.update_busy)
        self.chat.runtime_changed.connect(self.update_controls)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 10, 0, 0)
        self.tabs = GlassTabWidget()
        self.tabs.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Ignored)
        outer.addWidget(self.tabs, 1)
        scroll = self.setup_scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.tabs.addTab(scroll, "Setup && recipe")
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(14)
        scroll.setWidget(content)
        recipe_bar = self.recipe_bar = QHBoxLayout()
        from workspace_data import RECIPE_PRESETS
        self.recipe_preset = QComboBox()
        self.recipe_preset.addItems(list(RECIPE_PRESETS))
        preset_button = self.preset_button = QPushButton("Apply training preset")
        preset_button.clicked.connect(self.apply_preset)
        import_recipe = self.import_recipe_button = QPushButton("Import recipe")
        import_recipe.clicked.connect(self.import_recipe)
        queue_recipe = self.queue_recipe_button = QPushButton("Queue recipe")
        queue_recipe.clicked.connect(self.enqueue_recipe)
        recipe_bar.addWidget(self.recipe_preset, 1)
        recipe_actions = QHBoxLayout()
        for button in (preset_button, import_recipe, queue_recipe):
            recipe_actions.addWidget(button)
        recipe_bar.addLayout(recipe_actions)
        layout.addLayout(recipe_bar)
        columns = QHBoxLayout()
        self.responsive_columns.append(columns)
        dataset_panel, data = glass_panel("Training data", "Local JSONL conversations or documents with a text field and optional source_id.")
        self.data_help = data.itemAt(1).widget()
        pick = QHBoxLayout()
        self.dataset = QLineEdit()
        self.dataset.setReadOnly(True)
        self.dataset.setPlaceholderText("Choose your local training dataset")
        self.browse = QPushButton("Choose JSONL")
        self.browse.clicked.connect(self.choose_dataset)
        pick.addWidget(self.dataset, 1)
        pick.addWidget(self.browse)
        data.addLayout(pick)
        self.dataset_note = label("Validate a dataset before starting training.", "Muted", True)
        data.addWidget(self.dataset_note)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMinimumHeight(150)
        data.addWidget(self.preview)
        self.audit_options = QWidget()
        audit_options = QHBoxLayout(self.audit_options)
        audit_options.setContentsMargins(0, 0, 0, 0)
        self.audit_tokens = QCheckBox("Audit token lengths")
        self.audit_tokens.setChecked(True)
        self.audit_limit = number_box(0, 100000, 1000, 100)
        self.audit_limit.setSpecialValueText("All examples")
        audit_options.addWidget(self.audit_tokens)
        audit_options.addWidget(label("Rows", "SmallMuted"))
        audit_options.addWidget(self.audit_limit)
        data.addWidget(self.audit_options)
        self.validate_button = QPushButton("Validate dataset")
        self.validate_button.clicked.connect(self.validate_dataset)
        check_data = QHBoxLayout()
        check_data.addWidget(self.validate_button)
        self.doctor_button = QPushButton("Dataset Doctor")
        self.doctor_button.clicked.connect(self.doctor_requested)
        check_data.addWidget(self.doctor_button)
        data.addLayout(check_data)
        columns.addWidget(dataset_panel, 1)

        adapter_panel, adapter = glass_panel("Adapter settings", "QLoRA trains new adapter matrices attached to selected projections.")
        self.adapter_panel = adapter_panel
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.rank = QComboBox()
        for rank in (4, 8, 16, 32, 64, 128):
            self.rank.addItem(str(rank), rank)
        self.rank.setCurrentIndex(2)
        self.alpha = number_box(1, 256, 16)
        self.dropout = number_box(0, .5, 0, .01, 2)
        form.addRow("Rank", self.rank)
        form.addRow("LoRA alpha", self.alpha)
        form.addRow("Dropout", self.dropout)
        adapter.addLayout(form)
        self.targets = {}
        target_row = QHBoxLayout()
        for index, name in enumerate(TARGETS):
            box = QCheckBox(name)
            box.setChecked(True)
            self.targets[name] = box
            box.toggled.connect(self.update_estimate)
            target_row.addWidget(box)
            if index == 3:
                adapter.addLayout(target_row)
                target_row = QHBoxLayout()
        adapter.addLayout(target_row)
        self.layer_range = QCheckBox("Train only this block range")
        adapter.addWidget(self.layer_range)
        layers = QHBoxLayout()
        self.first_layer = number_box(0, 35, 0)
        self.last_layer = number_box(0, 35, 35)
        layers.addWidget(self.first_layer)
        layers.addWidget(label("through", "Muted"))
        layers.addWidget(self.last_layer)
        adapter.addLayout(layers)
        self.estimate = label("", "Muted", True)
        adapter.addWidget(self.estimate)
        for control in (self.first_layer, self.last_layer):
            control.valueChanged.connect(self.update_estimate)
        self.rank.currentIndexChanged.connect(self.update_estimate)
        self.layer_range.toggled.connect(self.update_estimate)
        columns.addWidget(adapter_panel, 1)
        layout.addLayout(columns)

        run_panel, run = glass_panel("Training run", "Each run saves a new adapter folder.")
        self.run_description = run.itemAt(1).widget()
        self.recipe_builder_button = QPushButton("Build recipe from a request…")
        self.recipe_builder_button.clicked.connect(self.recipe_builder_requested)
        run.addWidget(self.recipe_builder_button, 0, Qt.AlignLeft)
        self.recipe_note = label("", "Muted", True)
        run.addWidget(self.recipe_note)
        self.review_recipe = QPushButton("Review run settings")
        self.review_recipe.clicked.connect(self.show_recipe)
        run.addWidget(self.review_recipe, 0, Qt.AlignLeft)
        self.build_gpu_controls(run)
        self.settings_panel = QWidget()
        settings = QHBoxLayout(self.settings_panel)
        settings.setContentsMargins(0, 0, 0, 0)
        self.responsive_columns.append(settings)
        left, right = QFormLayout(), QFormLayout()
        for form in (left, right):
            form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.rate = number_box(1e-7, .01, .0002, .00005, 7)
        self.epochs = number_box(.1, 10, 1, .1, 1)
        self.steps = number_box(0, 100000, 0)
        self.steps.setSpecialValueText("Use epochs")
        self.batch = number_box(1, 8, 1)
        self.accumulation = number_box(1, 128, 4)
        self.sequence = number_box(128, 8192, 1024, 128)
        self.seed = number_box(0, 2**31-1, 42)
        self.warmup = number_box(0, .2, .03, .01, 2)
        self.decay = number_box(0, 1, .01, .01, 3)
        self.scheduler = QComboBox()
        self.scheduler.addItems(["linear", "cosine"])
        self.assistant_only = QCheckBox("Train on assistant responses only")
        self.assistant_only.setChecked(True)
        for name, control in (("Learning rate", self.rate), ("Epochs", self.epochs), ("Maximum steps", self.steps),
                              ("Batch size", self.batch), ("Gradient accumulation", self.accumulation)):
            left.addRow(name, control)
        for name, control in (("Sequence length", self.sequence), ("Seed", self.seed), ("Warmup ratio", self.warmup),
                              ("Weight decay", self.decay), ("LR scheduler", self.scheduler)):
            right.addRow(name, control)
        settings.addLayout(left, 1)
        settings.addLayout(right, 1)
        run.addWidget(self.settings_panel)
        run.addWidget(self.assistant_only)
        self.use_template = QCheckBox("Use the active custom chat template")
        run.addWidget(self.use_template)
        self.mask_note = label("Assistant-only masking expects Qwen user/assistant markers. Oversized conversations are reported before training; no silent truncation.", "SmallMuted", True)
        run.addWidget(self.mask_note)
        self.advanced_panel = QWidget()
        advanced_layout = QVBoxLayout(self.advanced_panel)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        self.build_advanced(advanced_layout)
        run.addWidget(self.advanced_panel)
        output_row = QHBoxLayout()
        self.output = QLineEdit(TRAIN_DEFAULTS["output_root"])
        choose_output = QPushButton("Output folder")
        choose_output.clicked.connect(self.choose_output)
        output_row.addWidget(self.output, 1)
        output_row.addWidget(choose_output)
        run.addLayout(output_row)
        buttons = self.run_actions = QHBoxLayout()
        primary_actions, secondary_actions = QHBoxLayout(), QHBoxLayout()
        export = self.export_recipe_button = QPushButton("Export recipe")
        export.clicked.connect(self.export_recipe)
        self.start_button = QPushButton("Start QLoRA training")
        self.start_button.setObjectName("Primary")
        self.start_button.setToolTip("Start training with this recipe")
        self.start_button.clicked.connect(self.start_training)
        self.pause_button = QPushButton("Pause && checkpoint")
        self.pause_button.setToolTip("Pause training and save a full-state checkpoint")
        self.pause_button.clicked.connect(self.request_pause)
        self.stop_button = QPushButton("Cancel run")
        self.stop_button.clicked.connect(self.trainer.cancel)
        self.use_adapter = QPushButton("Use trained adapter")
        self.use_adapter.setToolTip("Use the adapter produced by the completed training run")
        self.use_adapter.clicked.connect(lambda: self.adapter_created.emit(self.last_result["adapter_path"]))
        for button in (self.start_button, self.pause_button, self.stop_button):
            primary_actions.addWidget(button)
        for button in (export, self.use_adapter):
            secondary_actions.addWidget(button)
        buttons.addLayout(primary_actions, 3)
        buttons.addLayout(secondary_actions, 2)
        outer.addLayout(buttons)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        outer.addWidget(self.progress_bar)
        self.status = label("No training run started.", "Muted", True)
        outer.addWidget(self.status)
        layout.addWidget(run_panel)
        layout.addStretch()
        self.build_audit()
        self.build_monitor()
        self.runs = RunHistory(self.output.text(), self)
        # Keep RunHistory as the tab/API object while giving its dense saved-run
        # controls a scrollable content area at compact window heights.
        history_content = QWidget()
        history_content.setLayout(self.runs.layout())
        self.runs_scroll = QScrollArea(self.runs)
        self.runs_scroll.setWidgetResizable(True)
        self.runs_scroll.setWidget(history_content)
        history_layout = QVBoxLayout(self.runs)
        history_layout.setContentsMargins(0, 0, 0, 0)
        history_layout.addWidget(self.runs_scroll)
        self.runs.resume_selected.connect(self.choose_resume)
        self.runs.recipe_selected.connect(self.load_recipe)
        self.runs.adapter_selected.connect(self.adapter_created)
        self.runs.busy_changed.connect(self.update_busy)
        self.tabs.addTab(self.runs, "Runs && checkpoints")
        self.output.textChanged.connect(self.runs.root.setText)
        self.tabs.currentChanged.connect(self._update_detail_tabs)
        for control in (self.epochs, self.steps):
            control.valueChanged.connect(self.update_recipe_note)
        for field in (self.resume_path, self.warm_adapter):
            field.textChanged.connect(self.update_recipe_note)
        self.extra["eval_fraction"].valueChanged.connect(self.update_controls)
        self.update_controls()
        self.update_estimate()
        self.update_responsive_layout()
        QTimer.singleShot(0, self.refresh_gpus)

    def _update_detail_tabs(self, *_):
        show_detail_tabs(self.tabs, (0, 2, 0, 1), self.detail_level)

    def set_interface_detail(self, level):
        self.detail_level = level
        depth = detail_index(level)
        self._update_detail_tabs()
        self.tabs.setTabText(0, "Training setup" if depth < 2 else "Setup && recipe")
        self.tabs.setTabText(2, "Progress" if depth < 2 else "Live monitor")
        self.browse.setText("Choose training file" if depth < 2 else "Choose JSONL")
        self.data_help.setText("Choose a .jsonl file with examples the model should learn from." if depth < 2 else
                               "Local JSONL conversations or documents with a text field and optional source_id.")
        self.run_description.setVisible(depth >= 3)
        for control in (self.review_recipe, self.recipe_note):
            control.setVisible(depth < 3)
        self.gpu_heading.setVisible(depth >= 1)
        self.gpu_scroll.setVisible(depth >= 1)
        if self.gpu_devices and not self.gpu_probe_busy:
            self.update_gpu_note()
        for control in (self.preview, self.recipe_preset, self.preset_button,
                        self.doctor_button, self.recipe_builder_button):
            control.setVisible(depth >= 1)
        for control in (self.import_recipe_button, self.queue_recipe_button, self.export_recipe_button,
                        self.adapter_panel, self.settings_panel, self.audit_options,
                        self.assistant_only, self.use_template, self.mask_note):
            control.setVisible(depth >= 2)
        self.advanced_panel.setVisible(depth >= 3)
        self.update_recipe_note()
        self.update_start_caption()

    def update_recipe_note(self, *_):
        if not hasattr(self, "resume_path"):
            return
        if self.steps.value():
            duration = f"up to {self.steps.value():,} training steps"
        else:
            epochs = self.epochs.value()
            duration = f"{epochs:g} {'pass' if epochs == 1 else 'passes'} through the data"
        start = ("Continue from a saved checkpoint" if self.resume_path.text() else
                 "Continue training a saved adapter" if self.warm_adapter.text() else
                 "Train a new adapter")
        self.recipe_note.setText(f"{start} using {duration}. An adapter saves what the model learns in a separate folder.")

    def show_recipe(self):
        try:
            recipe = self.collect_plan(require_dataset=False)
        except ValueError as error:
            self.show_error(str(error))
            return
        message = QMessageBox(self)
        message.setWindowTitle("Current training settings")
        message.setTextFormat(Qt.PlainText)
        message.setText(self.recipe_note.text())
        devices = ", ".join(str(value) for value in recipe["gpu_ids"])
        message.setInformativeText(f"Model: {self.tag.get('name') or self.tag.get('path') or 'Choose a local model'}"
                                   f"\nTraining file: {recipe['dataset'] or 'Choose a file'}"
                                   f"\nOutput folder: {recipe['output_root']}\nGPU: {devices}")
        message.setDetailedText(json.dumps(recipe, indent=2, ensure_ascii=False))
        message.exec()

    def build_gpu_controls(self, layout):
        self.gpu_heading = QWidget()
        heading = QHBoxLayout(self.gpu_heading)
        heading.setContentsMargins(0, 0, 0, 0)
        heading.addWidget(label("GPUs", "SectionTitle"))
        self.gpu_strategy = QComboBox()
        self.gpu_strategy.addItem("Single GPU", "single")
        self.gpu_strategy.addItem("Split model across GPUs", "model_parallel")
        self.gpu_strategy.setAccessibleName("Training GPU strategy")
        heading.addWidget(self.gpu_strategy, 1)
        self.refresh_gpu_button = QPushButton("Refresh GPUs")
        self.refresh_gpu_button.clicked.connect(self.refresh_gpus)
        heading.addWidget(self.refresh_gpu_button)
        layout.addWidget(self.gpu_heading)
        self.gpu_list = QWidget()
        self.gpu_list_layout = QVBoxLayout(self.gpu_list)
        self.gpu_list_layout.setContentsMargins(0, 0, 0, 0)
        self.gpu_scroll = QScrollArea()
        self.gpu_scroll.setWidgetResizable(True)
        self.gpu_scroll.setMaximumHeight(132)
        self.gpu_scroll.setMinimumHeight(46)
        self.gpu_scroll.setWidget(self.gpu_list)
        layout.addWidget(self.gpu_scroll)
        self.gpu_note = label("Checking available GPUs…", "SmallMuted", True)
        layout.addWidget(self.gpu_note)
        self.restore_gpu_selection([0])
        self.gpu_strategy.currentIndexChanged.connect(self.gpu_strategy_changed)

    def selected_gpu_ids(self):
        return [index for index, check in self.gpu_checks.items() if check.isChecked()]

    def restore_gpu_selection(self, selected):
        # Preserve missing devices instead of silently reassigning an imported recipe.
        while self.gpu_list_layout.count():
            item = self.gpu_list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.gpu_checks = {}
        devices = {int(row["index"]): row for row in self.gpu_devices}
        for index in dict.fromkeys([*selected, *devices]):
            row = devices.get(index)
            text = (f"GPU {index} ({row['name']}) has {human_bytes(row['free_bytes'])} free of {human_bytes(row['total_bytes'])}"
                    if row else f"GPU {index} was not detected")
            check = QCheckBox(text)
            check.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            check.setToolTip(text)
            check.setChecked(index in selected)
            check.toggled.connect(lambda checked, device=index: self.gpu_selection_changed(device, checked))
            self.gpu_checks[index] = check
            self.gpu_list_layout.addWidget(check)
        self.gpu_list_layout.addStretch()
        self.gpu_scroll.setFixedHeight(min(132, max(46, len(self.gpu_checks)*32+12)))

    def gpu_strategy_changed(self):
        if self.gpu_strategy.currentData() == "single":
            selected = self.selected_gpu_ids()
            if len(selected) > 1:
                self.restore_gpu_selection(selected[:1])
        self.update_gpu_note()
        self.update_controls()

    def gpu_selection_changed(self, index, checked):
        if checked and self.gpu_strategy.currentData() == "single":
            for other, check in self.gpu_checks.items():
                if other != index:
                    check.blockSignals(True)
                    check.setChecked(False)
                    check.blockSignals(False)
        self.update_gpu_note()

    def update_gpu_note(self):
        if notice := mac_cuda_notice("QLoRA training"):
            self.gpu_note.setText(notice + " You can still validate data and export recipes.")
            return
        devices = self.selected_gpu_ids()
        count = len(devices)
        if detail_index(self.detail_level) == 0:
            selected = [self.gpu_checks[i].text() for i in devices]
            self.gpu_note.setText("Training uses " + ", ".join(selected) if selected else
                                  "Choose a training GPU in Guided settings.")
            return
        if self.gpu_strategy.currentData() == "model_parallel":
            selection = f"{count} GPUs selected." if count >= 2 else "Select at least two GPUs."
            self.gpu_note.setText(selection + " The model is split by layer to fit more memory; batch size is unchanged. Speed depends on the connection between GPUs.")
        else:
            self.gpu_note.setText("Select one GPU for training." if count != 1 else "Training uses the selected GPU. Device availability is checked again before loading.")

    def refresh_gpus(self):
        if self.gpu_probe_closed or self.gpu_probe_busy or self.busy:
            return
        if mac_cuda_notice("QLoRA training"):
            self.update_gpu_note()
            return
        self.gpu_probe_busy = True
        self.refresh_gpu_button.setEnabled(False)
        self.gpu_note.setText("Checking available GPUs…")
        QThreadPool.globalInstance().start(_GpuInventory(self.gpu_signals))

    def gpu_inventory_ready(self, result):
        self.gpu_probe_busy = False
        if self.gpu_probe_closed:
            return
        selected = self.selected_gpu_ids()
        self.gpu_devices = result.get("gpus", [])
        self.restore_gpu_selection(selected)
        self.update_gpu_note()
        if result.get("error"):
            self.gpu_note.setText("GPU discovery: " + str(result["error"]))
        self.update_controls()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "monitor_card_layout"):
            self.update_responsive_layout()

    def update_responsive_layout(self):
        compact = self.width() < 1000
        if compact == self._compact_layout:
            return
        self._compact_layout = compact
        direction = QBoxLayout.TopToBottom if compact else QBoxLayout.LeftToRight
        for layout in (*self.responsive_columns, self.recipe_bar):
            layout.setDirection(direction)
        self.pause_button.setText("Checkpoint / pause" if compact else "Pause && checkpoint")
        self.use_adapter.setText("Use adapter" if compact else "Use trained adapter")
        self.update_start_caption()
        # Keep telemetry readable without forcing the scroll viewport wider.
        columns = 2 if compact else 4
        for card in self.monitor_cards:
            self.monitor_card_layout.removeWidget(card)
        for index, card in enumerate(self.monitor_cards):
            self.monitor_card_layout.addWidget(card, index // columns, index % columns)
        for column in range(4):
            self.monitor_card_layout.setColumnStretch(column, 1 if column < columns else 0)

    def update_start_caption(self):
        if self._compact_layout or detail_index(self.detail_level) < 2:
            caption = "Resume checkpoint" if self.resume_path.text() else "Continue training" if self.warm_adapter.text() else "Start training"
        else:
            caption = "Resume full checkpoint" if self.resume_path.text() else "Continue adapter training" if self.warm_adapter.text() else "Start QLoRA training"
        self.start_button.setText(caption)

    @property
    def busy(self):
        return self.validator.busy or self.trainer.busy or bool(self.runs and self.runs.busy)

    def set_model(self, tag, payload):
        self.tag, self.payload = tag, payload
        count = model_specs(payload)["layers"] or 36
        self.first_layer.setMaximum(count-1)
        self.last_layer.setMaximum(count-1)
        self.update_estimate()
        self.update_controls()

    def choose_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose training data", str(Path.home()), "JSON Lines (*.jsonl)")
        if path:
            self.dataset.setText(path)
            self.validated_dataset = ""
            self.validate_dataset()

    def validate_dataset(self):
        if self.validator.busy:
            self.validator.cancel()
            return
        if self.dataset.text() and not self.busy:
            self.validated_dataset = ""
            self.dataset_note.setText("Validating local training data…")
            template = self.current_template()
            if self.dataset_kind == "documents" and self._conversation_options and self._conversation_options[1]:
                # The next selection may be a conversation. Document auditing
                # ignores this value; chat auditing must use the restored choice.
                template = self.loaded_template if self.loaded_template is not None else self.chat.profile["chat_template"]
            self.validator.start({"task": "dataset", "path": self.dataset.text(),
                                  "model_path": self.tag.get("path") if self.audit_tokens.isChecked() else None,
                                  "token_limit": self.audit_limit.value(), "sequence_length": self.sequence.value(),
                                  "chat_template": template})

    def dataset_checked(self, result):
        if result.get("status") == "cancelled":
            self.dataset_note.setText("Dataset validation cancelled.")
            return
        if not self.dataset.text() or Path(result["path"]).resolve() != Path(self.dataset.text()).expanduser().resolve():
            self.validated_dataset = ""
            self.dataset_note.setText("The dataset selection changed. Validate the selected file before training.")
            self.update_controls()
            return
        self.audit = result
        self.validated_dataset = result["path"]
        self.set_dataset_kind(result.get("dataset_kind", "conversations"))
        documents = self.dataset_kind == "documents"
        self.dataset_note.setText(f"{result['characters']:,} characters across {result['examples']:,} {'documents' if documents else 'examples'}. "
                                  "Preview shows up to two rows.")
        if documents:
            self.preview.setPlainText("\n\n".join((row.get("source_id", "")+"\n" if row.get("source_id") else "")+row["text"] for row in result["preview"]))
        else:
            self.preview.setPlainText(json.dumps(result["preview"], indent=2, ensure_ascii=False))
        self.show_audit(result)
        self.update_controls()

    def set_dataset_kind(self, kind):
        """Keep chat-only controls out of document recipes, retaining user choices."""
        if kind == "documents" and self.dataset_kind != "documents":
            self._conversation_options = (self.assistant_only.isChecked(), self.use_template.isChecked(), self.extra["packing"].isChecked())
            self.assistant_only.setChecked(False)
            self.use_template.setChecked(False)
            self.extra["packing"].setChecked(False)
        elif kind != "documents" and self.dataset_kind == "documents" and self._conversation_options is not None:
            assistant, template, packing = self._conversation_options
            self.assistant_only.setChecked(assistant)
            self.use_template.setChecked(template)
            self.extra["packing"].setChecked(packing)
            self._conversation_options = None
        self.dataset_kind = kind
        self.mask_note.setText("Documents train directly on their text. Long documents use consecutive windows; source records stay together when splitting training and validation."
                               if kind == "documents" else
                               "Assistant-only masking expects Qwen user/assistant markers. Oversized conversations are reported before training; no silent truncation.")

    def dataset_error(self, message):
        self.validated_dataset = ""
        self.dataset_note.setText("Dataset validation failed: " + message)
        self.show_error(message)

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Adapter output folder", self.output.text())
        if path:
            self.output.setText(path)

    def collect_plan(self, require_dataset=True):
        count = model_specs(self.payload)["layers"] or 36
        return normalize_training({"dataset": self.dataset.text(), "output_root": self.output.text(),
            "rank": self.rank.currentData(), "alpha": self.alpha.value(), "dropout": self.dropout.value(),
            "targets": [name for name, check in self.targets.items() if check.isChecked()],
            "layer_range": self.layer_range.isChecked(), "first_layer": self.first_layer.value(), "last_layer": self.last_layer.value(),
            "learning_rate": self.rate.value(), "epochs": self.epochs.value(), "max_steps": self.steps.value(),
            "batch_size": self.batch.value(), "gradient_accumulation": self.accumulation.value(), "sequence_length": self.sequence.value(),
            "seed": self.seed.value(), "warmup_ratio": self.warmup.value(), "weight_decay": self.decay.value(),
            "lr_scheduler_type": self.scheduler.currentText(), "assistant_only": self.assistant_only.isChecked(),
            "chat_template": self.current_template(), "resume_checkpoint": self.resume_path.text(),
            "warm_start_adapter": self.warm_adapter.text(),
            "gpu_ids": self.selected_gpu_ids(), "gpu_strategy": self.gpu_strategy.currentData(),
            **{key: control.isChecked() if isinstance(control, QCheckBox) else control.currentData() if isinstance(control, QComboBox) else control.value()
               for key, control in self.extra.items()}}, count, require_dataset=require_dataset)

    def update_estimate(self, *_):
        enabled = self.layer_range.isChecked()
        self.first_layer.setEnabled(enabled)
        self.last_layer.setEnabled(enabled)
        layers = list(range(self.first_layer.value(), self.last_layer.value()+1)) if enabled else None
        count = adapter_parameter_estimate(self.payload.get("tensors", []), self.rank.currentData(),
                                            [name for name, box in self.targets.items() if box.isChecked()], layers)
        total = model_specs(self.payload)["parameters"]
        self.estimate.setText(f"Estimated {count:,} adapter parameters"
                              + (f" or {count/total*100:.3f}% of the base model’s parameter count" if total else ""))

    def start_training(self, *, from_queue=False, dataset_snapshot=None):
        if notice := mac_cuda_notice("QLoRA training"):
            self.status.setText(notice)
            return False
        if (self.busy or self.swarm_gpu_busy or getattr(self.chat, "busy", self.chat.client.busy) or self.tag.get("backend") != "local"
                or not from_queue and (self.queue_owned or self.chat.external_busy)):
            return False
        try:
            plan = self.collect_plan()
            if str(Path(plan["dataset"]).resolve()) != self.validated_dataset:
                raise ValueError("Validate the selected dataset before training")
            self.chat.client.unload()
            self.model_loaded = False
            self.active_model_path = self.tag["path"]
            self.losses, self.last_result = [], {}
            self.monitor_values = {}
            self.loss_plot.clear()
            self.events.clear()
            self.gradient_table.setRowCount(0)
            self.progress_bar.setRange(0, 0)
            if not self.trainer.start({"model_path": self.tag["path"], "plan": plan, "expected_dataset_signature": dataset_snapshot}):
                return False
            self.status.setText("Starting local QLoRA training…")
            self.tabs.setCurrentIndex(2)
            return True
        except (ValueError, OSError) as error:
            self.show_error(str(error))
            return False

    def training_progress(self, event):
        stage = event.get("stage", "")
        if stage == "model_loaded":
            self.model_loaded = True
        if stage == "training":
            self.is_training = True
        elif stage == "final_evaluation":
            self.is_training = False
        if event.get("total_steps"):
            self.progress_bar.setRange(0, event["total_steps"])
            self.progress_bar.setValue(event.get("step", 0))
        if event.get("loss") is not None:
            self.losses.append(event["loss"])
            self.loss_plot.add("Training", event.get("step", 0), event["loss"])
        if event.get("eval_loss") is not None:
            self.loss_plot.add("Validation", event.get("step", 0), event["eval_loss"])
            if stage == "baseline":
                self.monitor_values["baseline_eval_loss"] = event["eval_loss"]
        self.monitor_values.update({key: value for key, value in event.items() if value is not None and key not in ("gradients", "type")})
        self.update_monitor()
        if "gradients" in event:
            fill(self.gradient_table, [(row["name"], f"{row['l2']:.6g}", row["elements"], str(row["shape"])) for row in event["gradients"]])
        self.events.appendPlainText(json.dumps(event, ensure_ascii=False))
        text = event.get("message") or (stage or "Working").replace("_", " ").capitalize()
        split = event.get("split") or {}
        if stage == "loading" and "train_examples" in split and "eval_examples" in split:
            text = f"Loading the base model for {split['train_examples']:,} training and {split['eval_examples']:,} validation examples"
        if event.get("total_steps"):
            text += f" at step {event.get('step', 0):,} of {event['total_steps']:,}"
        if event.get("loss") is not None:
            text += f" with a loss of {event['loss']:.5f}"
        if event.get("trainable_parameters"):
            text += f" for {event['trainable_parameters']:,} trainable parameters"
        self.status.setText(text)
        self.update_controls()

    def training_done(self, result):
        self.is_training = False
        self.model_loaded = False
        self.last_result = result
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if result.get("status") == "complete" else int(result.get("steps", 0)/max(1, result.get("planned_steps", 1))*100))
        if result.get("status") == "paused":
            self.status.setText("Paused with optimizer/RNG state: " + str(result.get("checkpoint_path")))
        elif result.get("adapter_path"):
            self.status.setText("Adapter saved: " + result["adapter_path"])
        elif result.get("message"):
            self.status.setText(result["message"])
        else:
            self.status.setText("Run cancelled. Saved checkpoints, if any, remain available.")
        self.monitor_values.update(result)
        self.monitor_values["stage"] = result.get("status", "finished")
        self.update_monitor()
        self.update_controls()

    def show_error(self, message):
        self.is_training = False
        self.model_loaded = False
        self.progress_bar.setRange(0, 100)
        self.status.setText(message)
        self.status.setToolTip(message)
        self.update_controls()

    def update_busy(self, *_):
        self.update_controls()
        self.busy_changed.emit(self.busy)

    def update_controls(self, *_):
        local = self.tag.get("backend") == "local"
        split_ok = not self.audit or not self.extra["eval_fraction"].value() or self.audit.get("group_count", self.audit.get("prompt_groups", 0)) >= 2
        notice = mac_cuda_notice("QLoRA training")
        self.start_button.setEnabled(not notice and local and bool(self.validated_dataset) and split_ok and not self.busy and not self.swarm_gpu_busy
                                     and not getattr(self.chat, "busy", self.chat.client.busy) and not self.chat.external_busy and not self.queue_owned)
        grouping = "independent document groups" if self.dataset_kind == "documents" else "distinct prompt contexts"
        self.start_button.setToolTip(notice or (f"Held-out evaluation needs two {grouping}; use fraction 0 for training-only." if not split_ok else ""))
        self.update_start_caption()
        self.pause_button.setEnabled(self.trainer.busy and self.is_training)
        self.stop_button.setEnabled(self.trainer.busy)
        self.use_adapter.setEnabled(bool(self.last_result.get("adapter_path")) and not self.busy and not getattr(self.chat, "busy", self.chat.client.busy))
        self.browse.setEnabled(not self.busy and not self.queue_owned)
        self.validate_button.setEnabled(bool(self.dataset.text()) and not self.trainer.busy and (not self.queue_owned or self.validator.busy))
        self.validate_button.setText("Cancel validation" if self.validator.busy else "Validate dataset")
        frozen = bool(self.resume_path.text()) or self.queue_owned
        self.gpu_strategy.setEnabled(not self.busy and not frozen)
        self.refresh_gpu_button.setEnabled(not notice and not self.busy and not self.gpu_probe_busy)
        for check in self.gpu_checks.values():
            check.setEnabled(not self.busy and not frozen)
        for control in (self.rank, self.alpha, self.dropout, self.layer_range, self.rate, self.epochs,
                        self.steps, self.batch, self.accumulation, self.sequence, self.seed, self.warmup,
                        self.decay, self.scheduler, self.assistant_only, self.use_template,
                        *self.targets.values()):
            control.setEnabled(not self.busy and not frozen)
        for key, control in self.extra.items():
            control.setEnabled(not self.busy and not self.queue_owned and (not frozen or key in ("logging_steps", "pause_after_steps")))
        if self.dataset_kind == "documents":
            for control in (self.assistant_only, self.use_template, self.extra["packing"]):
                control.setEnabled(False)
        self.output.setEnabled(not self.busy and not self.queue_owned)
        self.first_layer.setEnabled(not self.busy and not frozen and self.layer_range.isChecked())
        self.last_layer.setEnabled(not self.busy and not frozen and self.layer_range.isChecked())
        if self.warm_adapter.text() and not frozen:
            for control in (self.rank, self.alpha, self.layer_range, self.first_layer, self.last_layer, *self.targets.values()):
                control.setEnabled(False)

    def export_recipe(self):
        try:
            plan = self.collect_plan(require_dataset=False)
            path, _ = QFileDialog.getSaveFileName(self, "Export training recipe", str(Path.home()/"Documents/dren-training.json"), "JSON (*.json)")
            if path:
                Path(path).write_text(json.dumps({"model_path": self.tag.get("path"), "plan": plan}, indent=2)+"\n")
                self.status.setText("Training recipe exported.")
        except (ValueError, OSError) as error:
            self.show_error(str(error))

    def close_jobs(self):
        self.gpu_probe_closed = True
        self.validator.close()
        self.trainer.close()
        if self.runs:
            self.runs.close_jobs()

    def current_template(self):
        if self.dataset_kind == "documents" or not self.use_template.isChecked():
            return ""
        return self.loaded_template if self.loaded_template is not None else self.chat.profile["chat_template"]

    def build_advanced(self, layout):
        layout.addWidget(label("Validation, optimization & state", "SectionTitle"))
        columns = QHBoxLayout()
        self.responsive_columns.append(columns)
        first, second = QFormLayout(), QFormLayout()
        for form in (first, second):
            form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        numbers = [
            ("eval_fraction", "Held-out fraction", 0, .4, .1, .05, 2, first),
            ("eval_steps", "Evaluate every N steps", 1, 10000, 10, 1, 0, first),
            ("logging_steps", "Log every N steps", 1, 1000, 1, 1, 0, first),
            ("max_grad_norm", "Gradient clipping (0 = off)", 0, 100, 1, .1, 3, first),
            ("adam_beta1", "Adam beta 1", 0, .99999, .9, .01, 5, first),
            ("adam_beta2", "Adam beta 2", 0, .999999, .999, .001, 6, first),
            ("adam_epsilon", "Adam epsilon", 1e-12, .01, 1e-8, 1e-8, 12, first),
            ("save_steps", "Checkpoint every N steps", 1, 10000, 25, 1, 0, second),
            ("save_total_limit", "Checkpoint retention", 1, 20, 3, 1, 0, second),
            ("early_stopping_patience", "Early-stop patience (checks)", 1, 100, 3, 1, 0, second),
            ("pause_after_steps", "Pause at global step (0 = off)", 0, 100000, 0, 1, 0, second),
        ]
        for key, title, low, high, value, step, decimals, form in numbers:
            control = number_box(low, high, value, step, decimals)
            self.extra[key] = control
            form.addRow(title, control)
        optimizer = QComboBox()
        optimizer.addItem("AdamW with 8-bit states", "adamw_8bit")
        optimizer.addItem("PyTorch AdamW", "adamw_torch")
        self.extra["optimizer"] = optimizer
        first.addRow("Optimizer", optimizer)
        for key, title, checked, form in (
            ("deduplicate", "Deduplicate exact examples", True, first),
            ("compare_baseline", "Evaluate starting and final model", True, first),
            ("gradient_checkpointing", "Activation checkpointing (VRAM)", True, first),
            ("packing", "Pack training examples", False, second),
            ("early_stopping", "Early stop / load best saved model", False, second),
            ("gradient_telemetry", "Detailed adapter gradient norms", False, second),
        ):
            control = QCheckBox(title)
            control.setChecked(checked)
            self.extra[key] = control
            form.addRow(control)
        columns.addLayout(first, 1)
        columns.addLayout(second, 1)
        layout.addLayout(columns)
        layout.addWidget(label("Validation groups identical prompt contexts together. Early stopping requires held-out data and aligned evaluation/checkpoint intervals. Gradient telemetry adds synchronization at logging steps.", "SmallMuted", True))
        self.resume_path = QLineEdit()
        self.resume_path.setReadOnly(True)
        self.resume_path.setPlaceholderText("Fresh optimizer state")
        self.warm_adapter = QLineEdit()
        self.warm_adapter.setReadOnly(True)
        self.warm_adapter.setPlaceholderText("Fresh adapter weights")
        for field, caption, callback in ((self.resume_path, "Resume checkpoint", self.choose_resume),
                                          (self.warm_adapter, "Continue adapter weights", self.choose_warm_start)):
            row = QHBoxLayout()
            row.addWidget(field, 1)
            button = QPushButton(caption)
            button.clicked.connect(callback)
            row.addWidget(button)
            layout.addLayout(row)
        clear = QPushButton("Set up a fresh run")
        clear.setToolTip("Clear the resume checkpoint and warm-start adapter.")
        clear.clicked.connect(self.clear_continuation)
        layout.addWidget(clear)
        self.resume_note = label("Full resume restores the saved recipe, optimizer, scheduler and RNG. Warm start reuses adapter weights with a new optimizer.", "SmallMuted", True)
        layout.addWidget(self.resume_note)

    def build_audit(self):
        page = QScrollArea()
        page.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        page.setWidget(content)
        self.audit_note = label("Choose and validate a dataset to inspect its structure and token lengths.", "Muted", True)
        layout.addWidget(self.audit_note)
        self.audit_facts = table(["Dataset measurement", "Value"])
        self.audit_facts.setMinimumHeight(240)
        self.audit_facts.setMaximumHeight(270)
        self.audit_facts.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.audit_facts.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        summary = QHBoxLayout()
        self.responsive_columns.append(summary)
        summary.addWidget(self.audit_facts, 3)
        self.token_histogram = SamplePlot()
        summary.addWidget(self.token_histogram, 2)
        layout.addLayout(summary)
        details = GlassTabWidget()
        self.audit_rows = table(["Row", "Formatted tokens", "Messages", "Answer tokens (standalone)", "Over sequence limit"])
        self.audit_rows.setMinimumHeight(250)
        details.addTab(self.audit_rows, "Token-length rows")
        self.formatted_preview = QPlainTextEdit()
        self.formatted_preview.setReadOnly(True)
        self.formatted_preview.setMinimumHeight(250)
        self.formatted_preview.setPlaceholderText("Actual formatted training text appears after token auditing.")
        details.addTab(self.formatted_preview, "Formatted training text")
        layout.addWidget(details)
        self.tabs.addTab(page, "Dataset audit")

    def show_audit(self, result):
        token = result.get("token_audit")
        documents = result.get("dataset_kind") == "documents"
        if documents:
            facts = [("Documents", result["examples"]), ("Exact duplicate documents", result.get("exact_duplicates")),
                     ("Independent document groups", result.get("document_groups")), ("Characters", result["characters"])]
            headers = ["Document", "Tokens", "Training windows", "Split into windows"]
        else:
            facts = [("Examples", result["examples"]), ("Exact duplicate examples", result.get("exact_duplicates")),
                     ("Distinct prompt contexts", result.get("prompt_groups")), ("Prompts with multiple answer variants", result.get("multi_answer_groups")),
                     ("Roles", json.dumps(result.get("roles", {}))), ("Characters", result["characters"])]
            headers = ["Row", "Formatted tokens", "Messages", "Answer tokens (standalone)", "Over sequence limit"]
        self.audit_rows.setColumnCount(len(headers))
        self.audit_rows.setHorizontalHeaderLabels(headers)
        if token:
            facts += [("Token rows analyzed", f"{token['analyzed']:,} / {token['total_examples']:,} ({token['scope']})"),
                      ("Token length min / mean / max", f"{token['min']} / {token['mean']:.1f} / {token['max']}"),
                      ("Token length p50 / p95 / p99", f"{token['p50']:.1f} / {token['p95']:.1f} / {token['p99']:.1f}"),
                      ("Documents needing windows" if documents else "Oversized rows in audited subset", f"{token['oversize']} at sequence length {token['sequence_length']}")]
            if documents:
                facts += [("Training windows in audited subset", token.get("prepared_sequences")), ("Next-token targets in audited subset", token.get("loss_tokens"))]
            self.token_histogram.set_values(token["histogram"])
            if documents:
                fill(self.audit_rows, [(x["row"], x["tokens"], x.get("sequences"), "Yes" if x["oversize"] else "No") for x in token["rows"]])
            else:
                fill(self.audit_rows, [(x["row"], x["tokens"], x["messages"], x["answer_tokens_standalone"], "Yes" if x["oversize"] else "No") for x in token["rows"]])
            self.formatted_preview.setPlainText("\n\n".join(
                f"{'Truncated preview of' if item['truncated_preview'] else 'Formatted text for'} row {item['row']}\n{item['text']}"
                for item in token.get("formatted_preview", [])))
        else:
            self.token_histogram.set_values([])
            self.audit_rows.setRowCount(0)
            self.formatted_preview.clear()
        fill(self.audit_facts, facts)
        self.audit_note.setText("Documents are validated without a chat template. Token statistics include document-end tokens and consecutive training windows; actual training prepares every document."
                               if documents else "Schema validated. Token statistics describe the audited subset; actual training checks every formatted example. Answer-token counts here use standalone answer text; exact loss-mask counts are reported during preparation.")

    def build_monitor(self):
        page = QScrollArea()
        page.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        page.setWidget(content)
        cards = self.monitor_card_layout = QGridLayout()
        self.monitor_cards = [MetricCard("Step"), MetricCard("Training loss"), MetricCard("Held-out loss"), MetricCard("Peak worker VRAM")]
        for index, card in enumerate(self.monitor_cards):
            cards.addWidget(card, 0, index)
        layout.addLayout(cards)
        self.loss_plot = TrainingCurve()
        layout.addWidget(self.loss_plot)
        self.monitor_facts = table(["Runtime measurement", "Value"])
        self.monitor_facts.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.monitor_facts.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.monitor_facts.setMinimumHeight(250)
        layout.addWidget(self.monitor_facts)
        layout.addWidget(label("Adapter gradients for up to 64 largest tensors, measured after clipping and before the optimizer update.", "SmallMuted", True))
        self.gradient_table = table(["Trainable tensor", "Gradient L2", "Elements", "Shape"])
        self.gradient_table.setMinimumHeight(220)
        layout.addWidget(self.gradient_table)
        self.events = QPlainTextEdit()
        self.events.setReadOnly(True)
        self.events.setMaximumBlockCount(300)
        self.events.setMinimumHeight(140)
        self.explainer_button = QPushButton("Explain training log…")
        self.explainer_button.clicked.connect(self.explainer_requested)
        layout.addWidget(self.explainer_button, 0, Qt.AlignLeft)
        layout.addWidget(self.events)
        self.tabs.addTab(page, "Live monitor")

    def update_monitor(self):
        m = self.monitor_values
        self.monitor_cards[0].set_value(f"{m.get('step', m.get('steps', 0))} / {m.get('total_steps', m.get('planned_steps', '—'))}", m.get("stage", "No run"))
        self.monitor_cards[1].set_value(f"{m['loss']:.5f}" if m.get("loss") is not None else "—", "Logged optimizer-step window")
        evaluation = m.get("final_eval_loss", m.get("eval_loss"))
        self.monitor_cards[2].set_value(f"{evaluation:.5f}" if evaluation is not None else "—", "Same held-out split")
        self.monitor_cards[3].set_value(human_bytes(m.get("peak_allocated_bytes")), "PyTorch allocated peak")
        formatted = lambda key: f"{m[key]:.7g}" if isinstance(m.get(key), (int, float)) else m.get(key)
        split = m.get("split", {})
        prepared = m.get("prepared_dataset", {})
        preparation = "; ".join(f"{name}: {value['sequences']} sequences / {value['loss_tokens']} loss targets" for name, value in prepared.items() if value)
        checkpoint = m.get("checkpoint_path", m.get("latest_checkpoint"))
        topology = m.get("gpu_topology", {}).get("devices", [])
        gpu_rows = []
        for device in m.get("gpus", []):
            local_index = device.get("index", 0)
            physical = topology[local_index].get("index", local_index) if isinstance(local_index, int) and 0 <= local_index < len(topology) else local_index
            gpu_rows.append((f"GPU {physical} allocated / reserved", f"{human_bytes(device.get('allocated_bytes'))} / {human_bytes(device.get('reserved_bytes'))}"))
        fill(self.monitor_facts, [
            ("Starting held-out loss", formatted("baseline_eval_loss")), ("Final held-out loss", formatted("final_eval_loss")),
            ("Held-out perplexity", formatted("final_perplexity")), ("Epoch", formatted("epoch")),
            ("Learning rate", formatted("learning_rate")), ("Global gradient norm", formatted("grad_norm")),
            ("Input tokens processed (incl. padding)", m.get("input_tokens_seen")),
            ("Current segment input tokens / second", formatted("input_tokens_per_second")),
            ("Training phase wall seconds", formatted("training_wall_seconds")),
            ("Worker allocated / reserved", f"{human_bytes(m.get('allocated_bytes'))} / {human_bytes(m.get('reserved_bytes'))}"),
            *gpu_rows,
            ("Train / validation split", f"{split.get('train_examples', '—')} training and {split.get('eval_examples', '—')} validation examples after removing {split.get('duplicates_removed', 0)} duplicates"),
            ("Prepared sequences / loss targets", preparation or "—"),
            ("Latest checkpoint", str(Path(checkpoint).parent.parent.name)+" / "+Path(checkpoint).name if checkpoint else None),
        ])

    def request_pause(self):
        if self.trainer.busy and self.is_training:
            if self.trainer.pause():
                self.status.setText("Saving the full state at the next step boundary before pausing…")

    def clear_continuation(self):
        if not self.busy:
            self.resume_path.clear()
            self.warm_adapter.clear()
            self.resume_note.setText("Fresh adapter and optimizer state selected.")
            self.update_controls()

    def choose_resume(self, path=None):
        if self.busy:
            self.status.setText("Finish or pause the active job before changing the training recipe.")
            return
        if not isinstance(path, str) or not path:
            path = QFileDialog.getExistingDirectory(self, "Choose a DREN full-state checkpoint", self.output.text())
        if path:
            try:
                info = checkpoint_info(path)
                if info["trainer_state"]["global_step"] >= info["trainer_state"]["max_steps"]:
                    raise ValueError("This checkpoint reached its endpoint. Use Continue adapter weights for a new optimization run.")
                self.load_recipe({**info["plan"], "resume_checkpoint": info["path"], "pause_after_steps": 0})
                self.resume_note.setText(f"Resume from optimizer step {info['trainer_state']['global_step']} of {info['trainer_state']['max_steps']}. Recipe fields are locked; Model/tokenizer files are checked before loading; prepared inputs are checked before optimizer state is restored.")
            except (OSError, ValueError, KeyError) as error:
                self.show_error(str(error))

    def choose_warm_start(self):
        if self.busy:
            self.status.setText("Finish or pause the active job before choosing a starting adapter.")
            return
        path = QFileDialog.getExistingDirectory(self, "Choose an adapter to continue training", self.output.text())
        if path:
            try:
                config = read_json(Path(path)/"adapter_config.json")
                if config.get("peft_type") != "LORA" or config.get("use_dora") or config.get("use_rslora"):
                    raise ValueError("Choose an ordinary LoRA adapter")
                layers = config.get("layers_to_transform")
                if isinstance(layers, int):
                    layers = [layers]
                if config.get("r") not in (4, 8, 16, 32, 64, 128) or not isinstance(config.get("target_modules"), list) or set(config["target_modules"]) - set(TARGETS):
                    raise ValueError("Adapter rank/target modules are not supported by the native recipe editor")
                if layers and sorted(layers) != list(range(min(layers), max(layers)+1)):
                    raise ValueError("The native layer selector requires a contiguous adapter block range")
                self.resume_path.clear()
                self.warm_adapter.setText(path)
                self.rank.setCurrentIndex(self.rank.findData(config["r"]))
                self.alpha.setValue(config["lora_alpha"])
                self.dropout.setValue(config.get("lora_dropout", 0))
                for name, check in self.targets.items():
                    check.setChecked(name in config["target_modules"])
                self.layer_range.setChecked(bool(layers))
                if layers:
                    self.first_layer.setValue(min(layers))
                    self.last_layer.setValue(max(layers))
                self.resume_note.setText("Adapter weights will be reused; optimizer/scheduler state starts fresh.")
                self.update_controls()
            except (OSError, ValueError, KeyError) as error:
                self.show_error(str(error))

    def load_recipe(self, values, *, from_queue=False):
        if self.busy or self.queue_owned and not from_queue:
            self.status.setText("Finish or pause the active job before loading another recipe.")
            return
        try:
            plan = normalize_training(values, model_specs(self.payload)["layers"] or 36, require_dataset=False)
            self.set_dataset_kind("conversations")
            self._conversation_options = None
            self.gpu_strategy.blockSignals(True)
            self.gpu_strategy.setCurrentIndex(self.gpu_strategy.findData(plan.get("gpu_strategy", "single")))
            self.gpu_strategy.blockSignals(False)
            self.restore_gpu_selection(plan.get("gpu_ids", [0]))
            self.update_gpu_note()
            mapping = {"alpha": self.alpha, "dropout": self.dropout, "first_layer": self.first_layer, "last_layer": self.last_layer,
                       "learning_rate": self.rate, "epochs": self.epochs, "max_steps": self.steps, "batch_size": self.batch,
                       "gradient_accumulation": self.accumulation, "sequence_length": self.sequence, "seed": self.seed,
                       "warmup_ratio": self.warmup, "weight_decay": self.decay}
            for key, control in mapping.items():
                control.setValue(plan[key])
            self.rank.setCurrentIndex(self.rank.findData(plan["rank"]))
            self.scheduler.setCurrentText(plan["lr_scheduler_type"])
            self.layer_range.setChecked(plan["layer_range"])
            self.assistant_only.setChecked(plan["assistant_only"])
            for name, check in self.targets.items():
                check.setChecked(name in plan["targets"])
            for key, control in self.extra.items():
                if isinstance(control, QCheckBox):
                    control.setChecked(plan[key])
                elif isinstance(control, QComboBox):
                    control.setCurrentIndex(control.findData(plan[key]))
                else:
                    control.setValue(plan[key])
            self.loaded_template = plan["chat_template"] or None
            self.use_template.setChecked(bool(plan["chat_template"]))
            self.use_template.setText("Use custom template restored from recipe" if plan["chat_template"] else "Use the active custom chat template")
            self.dataset.setText(plan["dataset"])
            self.audit = {}
            self.preview.clear()
            self.audit_facts.setRowCount(0)
            self.audit_rows.setRowCount(0)
            self.formatted_preview.clear()
            self.token_histogram.set_values([])
            self.dataset_note.setText("Choose and validate a dataset for this recipe.")
            self.output.setText(plan["output_root"])
            self.resume_path.setText(plan["resume_checkpoint"])
            self.warm_adapter.setText(plan["warm_start_adapter"])
            self.validated_dataset = ""
            self.tabs.setCurrentIndex(0)
            if plan["dataset"]:
                self.validate_dataset()
            else:
                self.status.setText("Recipe loaded. Choose and validate a dataset before starting.")
            self.update_controls()
        except (OSError, ValueError) as error:
            self.show_error(str(error))

    def import_recipe(self):
        if self.busy or self.queue_owned:
            self.show_error("Stop the active workflow before importing a recipe")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Import training recipe", str(Path.home()/"Documents"), "JSON (*.json)")
        if path:
            try:
                document = read_json(path)
                self.load_recipe(document.get("plan", document))
            except (ValueError, OSError) as error:
                self.show_error(str(error))

    def apply_preset(self):
        if self.busy or self.queue_owned:
            return
        try:
            from workspace_data import RECIPE_PRESETS
            plan = self.collect_plan(require_dataset=False)
            if plan["resume_checkpoint"] or plan["warm_start_adapter"]:
                raise ValueError("Clear continuation mode before applying a fresh training preset")
            plan.update(RECIPE_PRESETS[self.recipe_preset.currentText()])
            self.load_recipe(plan)
        except ValueError as error:
            self.show_error(str(error))

    def enqueue_recipe(self):
        try:
            if self.tag.get("backend") != "local":
                raise ValueError("Select the local Qwen checkpoint first")
            self.queue_requested.emit({"model_path": self.tag["path"], "plan": self.collect_plan()})
        except ValueError as error:
            self.show_error(str(error))
