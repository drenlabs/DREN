# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Browse published models and install the selected variant in DREN."""
from html import escape
from pathlib import Path
import shutil
from urllib.parse import quote

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox, QHeaderView, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QProgressBar,
    QPushButton, QSizePolicy, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QTextBrowser, QWidget,
)

from glass_theme import GlassBackdrop, GlassFrame
from account_panel import AccountPanel
from hf_catalog import HubCatalog, HubInstaller, checkpoint_directory
from model_catalog import ModelCatalog
from backend import loopback_endpoint
from model_fit_advisor import ModelFitAdvisor
from interface_detail import detail_index
from model_data import human_bytes
from model_install import ModelInstaller
from motion_widgets import GlassTabWidget
from provider_settings import ProviderEditor, ProviderStore
from popup_widgets import GlassDialog
from widgets import label


def _tag(name):
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"


class ModelBrowser(GlassDialog):
    installed = Signal(str, str)
    api_saved = Signal(str)

    def __init__(self, endpoint, parent=None, *, metadata_for=None, provider_store=None):
        super().__init__(parent)
        self.interface_depth = 3
        self.setWindowTitle("Add model")
        self.resize(852, 610)
        self.setMinimumSize(590, 430)
        self.endpoint = endpoint.rstrip("/")
        self.catalogs = {"ollama": ModelCatalog(self), "huggingface": HubCatalog(self)}
        self.installers = {"ollama": ModelInstaller(self), "huggingface": HubInstaller(self)}
        self.source = "ollama"
        self.query_timer = QTimer(self)
        self.query_timer.setSingleShot(True)
        self.query_timer.setInterval(300)
        self.query_timer.timeout.connect(self._load_models)
        self.tag_timer = QTimer(self)
        self.tag_timer.setSingleShot(True)
        self.tag_timer.setInterval(220)
        self.tag_timer.timeout.connect(self._load_selected_tag)
        self.catalogs["ollama"].tag_ready.connect(self._tag_fields_ready)
        self.known = set()
        self.local_known = set()
        self.free_bytes = None
        self.hardware_data = {}
        self.metadata_for = metadata_for
        self.fit_advisor = None
        self.pagination_pending = False
        self.variants_pending = False
        self.models = []
        self.family = ""
        self.started = False
        self.closed = False
        self.transfer = None
        self.catalog_error = None
        self._build(provider_store if provider_store is not None else ProviderStore(self))
        for source, catalog in self.catalogs.items():
            catalog.families_ready.connect(lambda rows, key=source: self._show_models(rows) if key == self.source else None)
            catalog.variants_ready.connect(lambda name, rows, key=source: self._show_versions(name, rows) if key == self.source else None)
            catalog.failed.connect(lambda name, error, key=source: self._failed(name, error) if key == self.source else None)
        for installer in self.installers.values():
            installer.progress.connect(self._progress)
            installer.finished.connect(self._finished)

    @property
    def catalog(self):
        return self.catalogs[self.source]

    @property
    def installer(self):
        return self.installers[self.source]

    @property
    def hub(self):
        return self.source == "huggingface"

    def _build(self, provider_store):
        shell = QVBoxLayout(self)
        shell.setContentsMargins(0, 0, 0, 0)
        backdrop = GlassBackdrop()
        shell.addWidget(backdrop)
        layout = QVBoxLayout(backdrop)
        layout.setContentsMargins(13, 10, 13, 10)
        self.pages = GlassTabWidget()
        self.pages.tabBar().setExpanding(False)
        self.pages.tabBar().setAccessibleName("Add model source")
        layout.addWidget(self.pages)
        self.downloads_page = QWidget()
        self.pages.addTab(self.downloads_page, "Download")
        self.account_page = QWidget()
        account_layout = QVBoxLayout(self.account_page)
        account_layout.setContentsMargins(6, 12, 6, 6)
        self.account_panel = AccountPanel(provider_store)
        self.account_panel.saved.connect(self._api_saved)
        account_row = QHBoxLayout()
        account_row.addStretch(1)
        account_row.addWidget(self.account_panel, 8)
        account_row.addStretch(1)
        account_layout.addLayout(account_row)
        account_layout.addStretch()
        self.pages.addTab(self.account_page, "Connect account")
        provider_store.changed.connect(self._update_account_tab)
        self._update_account_tab()
        self.api_page = QWidget()
        api_layout = QVBoxLayout(self.api_page)
        api_layout.setContentsMargins(6, 12, 6, 6)
        self.provider_editor = ProviderEditor(provider_store)
        self.provider_editor.saved.connect(self._api_saved)
        self.provider_editor.cancelled.connect(self.reject)
        form_row = QHBoxLayout()
        form_row.addStretch(1)
        form_row.addWidget(self.provider_editor, 8)
        form_row.addStretch(1)
        api_layout.addLayout(form_row)
        api_layout.addStretch(1)
        self.pages.addTab(self.api_page, "API and CLI")
        body = QVBoxLayout(self.downloads_page)
        body.setContentsMargins(4, 8, 4, 4)
        panes = QHBoxLayout()
        panes.setSpacing(16)
        body.addLayout(panes, 1)

        library = QVBoxLayout()
        panes.addLayout(library, 5)
        self.source_choice = QComboBox()
        self.source_choice.setAccessibleName("Model source")
        self.source_choice.addItem("Ollama library", "ollama")
        self.source_choice.addItem("Hugging Face", "huggingface")
        library.addWidget(self.source_choice)
        self.task_filter = QComboBox()
        self.task_filter.setAccessibleName("Model type")
        self.task_filter.addItem("All models", "")
        self.task_filter.addItem("Text generation", "text-generation")
        self.task_filter.addItem("Stable Diffusion images", "text-to-image")
        self.task_filter.currentIndexChanged.connect(lambda: self._query_changed() if self.hub else None)
        library.addWidget(self.task_filter)
        self.task_filter.hide()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search models")
        self.search.setAccessibleName("Search Ollama models")
        self.search.setClearButtonEnabled(True)
        library.addWidget(self.search)
        self.families = QListWidget()
        self.families.setObjectName("DocumentSources")
        self.families.setAccessibleName("Model families")
        self.families.setUniformItemSizes(True)
        self.families.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        library.addWidget(self.families, 1)

        self.more = QPushButton("Load more")
        self.more.setAutoDefault(False)
        self.more.clicked.connect(self._load_more)
        library.addWidget(self.more)
        self.more.hide()

        details = GlassFrame()
        details.setObjectName("Panel")
        panes.addWidget(details, 9)
        right = QVBoxLayout(details)
        right.setContentsMargins(16, 14, 16, 14)
        self.title = label("Models", "ModelTitle")
        right.addWidget(self.title)
        self.description = label("", "Muted", True)
        self.description.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        right.addWidget(self.description)
        self.version_search = QLineEdit()
        self.version_search.setAccessibleName("Filter versions")
        self.version_search.setPlaceholderText("Filter versions")
        self.version_search.setClearButtonEnabled(True)
        right.addWidget(self.version_search)
        self.versions = QTreeWidget()
        self.versions.setAccessibleName("Available versions")
        self.versions.setColumnCount(2)
        self.versions.setHeaderLabels(["Version", "Download"])
        self.versions.setRootIsDecorated(False)
        self.versions.setUniformRowHeights(True)
        self.versions.setAlternatingRowColors(True)
        self.versions.header().setStretchLastSection(False)
        self.versions.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.versions.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.versions.setMinimumHeight(60)
        right.addWidget(self.versions, 1)
        self.memory_fit = label("", "Muted", True)
        self.memory_fit.setAccessibleName("Weight memory estimate")
        right.addWidget(self.memory_fit)
        self.facts = QTextBrowser()
        self.facts.setAccessibleName("Model details")
        self.facts.document().setDocumentMargin(1)
        self.facts.setFrameShape(QTextBrowser.NoFrame)
        self.facts.document().documentLayout().documentSizeChanged.connect(self._fit_details_height)
        self.facts.setStyleSheet("QTextBrowser { background: transparent; border: none; padding: 0; }")
        right.addWidget(self.facts)
        self.card = QPushButton("Model card ↗")
        self.card.setAccessibleName("Open model card in browser")
        self.card.setObjectName("Quiet")
        self.card.setAutoDefault(False)
        self.card.clicked.connect(self._open_card)
        right.addWidget(self.card, 0, Qt.AlignLeft)
        self.notice = label("", "Muted", True)
        self.notice.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        right.addWidget(self.notice)
        self.retry = QPushButton("Retry")
        self.retry.clicked.connect(self._retry)
        right.addWidget(self.retry, 0, Qt.AlignLeft)
        right.setAlignment(Qt.AlignTop)
        self.status = label("", "Muted", True)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        body.addWidget(self.status)
        self.progress_bar = QProgressBar()
        self.progress_bar.setAccessibleName("Model installation progress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setMaximumHeight(8)
        body.addWidget(self.progress_bar)
        footer = QHBoxLayout()
        self.server = label("", "SmallMuted", True)
        self.server.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.server, 1)
        self.fit_button = QPushButton("Model Fit Advisor")
        self.fit_button.clicked.connect(self.show_fit_advisor)
        footer.addWidget(self.fit_button)
        self.cancel_button = QPushButton("Cancel download")
        self.cancel_button.clicked.connect(lambda: self.installer.cancel())
        footer.addWidget(self.cancel_button)
        self.install_button = QPushButton("Install")
        self.install_button.setObjectName("Primary")
        self.install_button.clicked.connect(self._install)
        footer.addWidget(self.install_button)
        body.addLayout(footer)
        for button in (self.install_button, self.cancel_button, self.retry):
            button.setAutoDefault(False)
        self.search.textChanged.connect(self._query_changed)
        self.source_choice.currentIndexChanged.connect(self._switch_source)
        self.families.currentItemChanged.connect(self._select_family)
        self.version_search.textChanged.connect(self._filter_versions)
        self.versions.currentItemChanged.connect(self._version_selected)
        self._server_label()
        self._clear_detail()
        self.status.hide()
        self.progress_bar.hide()
        self._actions()
        self.pages.currentChanged.connect(self._activate_page)

    def _api_saved(self, identifier):
        self.accept()
        self.api_saved.emit(identifier)

    def hideEvent(self, event):
        self.provider_editor.key.clear()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self.provider_editor.reset_form()
        self._activate_page()

    def _update_account_tab(self):
        linked = any(p["provider"] == "chatgpt" for p in self.account_panel.store.profiles())
        self.pages.setTabText(self.pages.indexOf(self.account_page), "OpenAI models" if linked else "Connect account")

    def _activate_page(self, *_):
        if not self.isVisible() or self.closed:
            return
        if self.pages.currentWidget() is self.account_page:
            self.account_panel.activate()
        elif self.pages.currentWidget() is self.api_page:
            self.provider_editor.model.setFocus(Qt.OtherFocusReason)
        else:
            if not self.started:
                self.started = True
                self._load_models()
            self.search.setFocus(Qt.OtherFocusReason)

    def _server_label(self):
        self.free_bytes = None
        if self.hub and self.family:
            path = checkpoint_directory(self.family)
            destination = str(path)
            try:
                parent = next(p for p in path.parents if p.exists())
                self.free_bytes = shutil.disk_usage(parent).free
            except (OSError, StopIteration):
                pass
            try:
                display = str(Path("~") / path.relative_to(Path.home()))
            except ValueError:
                display = destination
        else:
            destination = display = "Local checkpoints" if self.hub else self.endpoint
        self.server.setText("Install to " + display)
        self.server.setToolTip(destination)

    def _open_card(self):
        if not self.family:
            return
        origin = "https://huggingface.co/" if self.hub else "https://ollama.com/library/"
        name = self.family if self.hub else (self._variant() or {}).get("name", self.family)
        url = origin + quote(name, safe="/:")
        QDesktopServices.openUrl(QUrl(url))

    def show_image_models(self):
        if self.transfer or self.closed:
            return
        self.task_filter.blockSignals(True)
        self.task_filter.setCurrentIndex(self.task_filter.findData("text-to-image"))
        self.task_filter.blockSignals(False)
        if not self.hub:
            self.source_choice.setCurrentIndex(self.source_choice.findData("huggingface"))
        elif self.search.text():
            self.search.clear()
        else:
            self._query_changed()

    def _switch_source(self):
        self.catalog.cancel()
        self.query_timer.stop()
        self.source = self.source_choice.currentData()
        self.task_filter.setVisible(self.hub)
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.search.setAccessibleName("Search " + self.source_choice.currentText() + " models")
        self.status.hide()
        self._reset_results()
        self._load_models()

    def _reset_results(self):
        self.models = []
        self.families.clear()
        self.pagination_pending = False
        self.variants_pending = False
        self.families.setEnabled(True)
        self.more.hide()
        self._clear_detail()
        self._server_label()
        self._actions()

    def _query_changed(self):
        if self.hub:
            self.catalog.cancel()
            if not self.transfer:
                self.status.hide()
            self._reset_results()
            self._notice("Searching models…")
            self.query_timer.start()
        elif self.models:
            self._filter_models()

    def set_endpoint(self, endpoint):
        endpoint = endpoint.rstrip("/")
        if endpoint == self.endpoint:
            return
        self.endpoint = endpoint
        if not self.hub:
            self.transfer = None
            self.installer.cancel()
            self.status.hide()
            self.progress_bar.hide()
            self._server_label()
        self.set_installed(())
        self._update_fit()
        self._actions()

    def set_installed(self, names):
        known = {_tag(name) for name in names}
        if self.known != known:
            self.known = known
            if not self.hub:
                self._mark_installed()

    def set_local_installed(self, names):
        self.local_known = set(names)
        if self.hub:
            self._actions()

    def _mark_installed(self):
        for index in range(self.versions.topLevelItemCount()):
            self._version_text(self.versions.topLevelItem(index))
        self._actions()

    def _load_models(self):
        self.catalog_error = None
        self._notice("Loading models…")
        if self.hub:
            self.catalog.load_families(self.search.text().strip(), self.task_filter.currentData())
        else:
            self.catalog.load_families()

    def _load_more(self):
        self.pagination_pending = True
        self.families.setEnabled(False)
        self.more.setText("Loading…")
        self.more.setToolTip("")
        self.more.setAccessibleDescription("")
        self.more.setEnabled(False)
        self.catalog.load_more()

    def _update_pagination(self, error=""):
        self.more.setText("Retry loading more" if error else "Load more")
        self.more.setToolTip(error)
        self.more.setAccessibleDescription(error)
        self.more.setVisible(self.hub and self.catalog.has_more)
        self.more.setEnabled(not self.variants_pending and not self.pagination_pending)

    def _notice(self, text):
        self.notice.setText(text)
        self.notice.setVisible(bool(text))
        self.retry.setVisible(self.catalog_error is not None)

    def _clear_detail(self):
        self.family = ""
        self.title.setText("Models")
        self.description.hide()
        self.version_search.clear()
        self.version_search.hide()
        self.versions.clear()
        self.versions.hide()
        self.card.hide()
        self.facts.hide()
        self.memory_fit.hide()
        self._update_advisor()
        self.catalog_error = None
        self._notice("")

    def _show_models(self, models):
        if self.closed:
            return
        self.pagination_pending = False
        self.families.setEnabled(True)
        self.models = models
        self._filter_models()
        self._update_pagination()

    def _filter_models(self):
        previous = self.family
        query = self.search.text().casefold().strip()
        self.families.blockSignals(True)
        self.families.clear()
        selected = None
        for model in self.models:
            if not self.hub and query and query not in model["name"].casefold():
                continue
            item = QListWidgetItem(model["name"], self.families)
            item.setData(Qt.UserRole, model)
            item.setToolTip(model["name"])
            if model["name"] == previous:
                selected = item
        selected = selected or self.families.item(0)
        self.families.setCurrentItem(selected)
        self.families.blockSignals(False)
        if selected is None:
            self.catalog.cancel()
            self._clear_detail()
            self._server_label()
            self._notice("No matching models." if query else "No models available.")
            self._actions()
        elif previous != selected.text():
            self._select_family(selected)

    def _select_family(self, item, previous=None):
        if not item:
            return
        self._clear_detail()
        data = item.data(Qt.UserRole)
        self.family = data["name"]
        self.title.setText(self.family.rsplit("/", 1)[-1] if self.hub else self.family)
        self.title.setToolTip(self.family)
        self._description(data, {})
        self.card.show()
        self._server_label()
        self.variants_pending = True
        self._update_pagination()
        self._notice("Loading model details…" if self.hub else "Loading versions…")
        self._actions()
        self.catalog.load_variants(self.family)

    def _description(self, model, version):
        summary = version.get("description") or model.get("description") or ""
        if self.hub:
            if summary.replace("-", " ").casefold() == version.get("task", "").replace("-", " ").casefold():
                summary = ""
            publisher, separator, _ = self.family.partition("/")
            if separator:
                summary = "\n".join(part for part in (publisher, summary) if part)
        self.description.setToolTip(summary)
        shown = summary if len(summary) <= 215 else summary[:212].rsplit(" ", 1)[0] + "…"
        self.description.setText(shown)
        self.description.setVisible(bool(shown))

    def _failed(self, family, message):
        if self.closed:
            return
        if not family and self.pagination_pending:
            self.pagination_pending = False
            self.families.setEnabled(True)
            self._update_pagination(message)
            return
        if self.family != family:
            return
        self.variants_pending = False
        self._update_pagination()
        self.catalog_error = family
        self._notice(message)

    def _retry(self):
        if self.catalog_error:
            self._select_family(self.families.currentItem())
        elif self.catalog_error == "":
            self._load_models()

    def _version_text(self, item):
        version = item.data(0, Qt.UserRole)
        name = version["name"]
        tag = (version.get("revision", "")[:10] if self.hub else name.partition(":")[2]) or "latest"
        item.setText(0, tag + (" (installed)" if self._is_installed(name) else ""))
        item.setText(1, "Cloud only" if version.get("cloud") else version.get("size") or "—")
        item.setToolTip(0, name)
        item.setToolTip(1, item.text(1))

    def _show_versions(self, family, versions):
        if self.closed or family != self.family:
            return
        self.catalog_error = None
        self.variants_pending = False
        self._update_pagination()
        self.versions.clear()
        self.versions.setUpdatesEnabled(False)
        default = None
        for version in versions:
            item = QTreeWidgetItem(self.versions)
            item.setData(0, Qt.UserRole, version)
            self._version_text(item)
            if not version.get("cloud") and (default is None or version["name"] == family + ":latest"):
                default = item
        self.versions.setUpdatesEnabled(True)
        self.versions.setVisible(bool(versions) and not self.hub)
        self.version_search.setVisible(len(versions) > 12 and not self.hub)
        self.versions.setCurrentItem(default or self.versions.topLevelItem(0))
        version = self._variant()
        self._notice(version.get("unavailable", "") if version else "No installable versions available.")
        self._version_selected()

    def _filter_versions(self, text):
        selected = self.versions.currentItem()
        first = None
        for index in range(self.versions.topLevelItemCount()):
            item = self.versions.topLevelItem(index)
            match = text.strip().casefold() in item.data(0, Qt.UserRole)["name"].casefold()
            item.setHidden(not match)
            if match and first is None:
                first = item
        if selected is None or selected.isHidden():
            self.versions.setCurrentItem(first)
        if self.versions.topLevelItemCount():
            self._notice("" if first else "No matching versions.")
        self._actions()

    def _variant(self):
        current = self.versions.currentItem()
        return current.data(0, Qt.UserRole) if current and not current.isHidden() else None

    def _is_installed(self, name):
        return name in self.local_known if self.hub else _tag(name) in self.known

    def _load_selected_tag(self):
        version = self._variant()
        if not self.closed and not self.hub and version and not version.get("cloud"):
            self.catalog.load_tag(version["name"])

    def _tag_fields_ready(self, name, fields):
        version = self._variant()
        if self.closed or self.hub or not version or version["name"] != name:
            return
        version.update(fields)
        if fields.keys() - {"weight_bytes", "manifest_digest"}:
            version["registry_checked"] = True
        self.versions.currentItem().setData(0, Qt.UserRole, version)
        self._render_details()

    def _version_selected(self):
        self.tag_timer.stop()
        self.catalogs["ollama"].cancel_tag()
        version = self._variant()
        if not self.hub and version and not version.get("cloud") and not version.get("registry_checked"):
            self.tag_timer.start()
        self._render_details()

    def set_hardware(self, data):
        self.hardware_data = data
        self._update_fit()

    def show_fit_advisor(self):
        if self.fit_advisor is None:
            self.fit_advisor = ModelFitAdvisor(self)
        self._update_advisor()
        self.fit_advisor.show()
        self.fit_advisor.raise_()
        self.fit_advisor.activateWindow()

    def _update_advisor(self):
        if self.fit_advisor is None:
            return
        variant = self._variant()
        if self.hub and variant and variant.get("task") != "text-generation":
            variant = None
        metadata = self.metadata_for(variant) if self.metadata_for and variant and not self.hub else {}
        self.fit_advisor.update_hardware(self.hardware_data, remote=not self.hub and not loopback_endpoint(self.endpoint),
                                         variant=variant, metadata=metadata)

    def _update_fit(self):
        if self.fit_advisor and self.fit_advisor.isVisible():
            self._update_advisor()
        variant = self._variant() or {}
        size = variant.get("weight_bytes")
        text = ""
        if type(size) is int and size > 0 and not variant.get("cloud"):
            weights = human_bytes(size, 1) + " of weight files"
            if not self.hub and not loopback_endpoint(self.endpoint):
                text = weights + "\nRemote Ollama GPU memory unavailable."
            else:
                gpus = [gpu for gpu in self.hardware_data.get("gpus", [])
                        if type(gpu.get("memory_free")) is int and gpu["memory_free"] >= 0]
                if gpus:
                    gpu = max(gpus, key=lambda item: item["memory_free"])
                    headroom = gpu["memory_free"] - size
                    device = gpu.get("name") or "GPU"
                    if headroom < 0:
                        text = f"{weights} exceed free VRAM on {device} by {human_bytes(-headroom, 1)}."
                    else:
                        text = f"{weights} leave {human_bytes(headroom, 1)} of free VRAM on {device} before runtime allocations."
                else:
                    available = self.hardware_data.get("memory", {}).get("available")
                    text = weights + "\nGPU memory unavailable."
                    if type(available) is int and available >= 0:
                        text += f" Available system RAM: {human_bytes(available, 1)}."
        self.memory_fit.setText(text)
        self.memory_fit.setVisible(bool(text))

    def _fit_details_height(self, size):
        # Let the variants list use the space left by shorter metadata tables.
        height = min(320 if self.hub else 170, round(size.height()) + 6)
        self.facts.setMaximumHeight(max(24, height))

    def set_interface_detail(self, level):
        self.interface_depth = detail_index(level)
        self._render_details()

    def _render_details(self):
        version = self._variant()
        family_item = self.families.currentItem()
        model = family_item.data(Qt.UserRole) if family_item else {}
        self._update_fit()
        if version:
            self._description(model, version)
        if self.hub:
            keys = [("Architecture", "architecture"), ("Parameters", "parameters"), ("Context", "context"),
                    ("Format", "format"), ("Download", "size"), ("Free disk", "free_disk"), ("Task", "task"), ("License", "license"),
                    ("Downloads", "downloads"), ("Updated", "updated"), ("Revision", "revision")]
        else:
            keys = [("Tag", "name"), ("Architecture", "architecture"), ("Parameters", "parameters"),
                    ("Quantization", "quantization"), ("Format", "format"), ("Context", "context"),
                    ("Input", "input"), ("Capabilities", "capabilities"), ("License", "license"),
                    ("Manifest SHA-256", "manifest_digest")]
        minimum = {"parameters": 1, "context": 1, "format": 2, "architecture": 2,
                   "quantization": 2, "downloads": 3, "updated": 3, "manifest_digest": 3}
        rows = []
        for title, key in keys:
            if self.interface_depth < minimum.get(key, 0):
                continue
            if self.interface_depth < 2:
                title = {"Tag": "Version", "Capabilities": "What it can do",
                         "Input": "Accepts", "Context": "Context length"}.get(title, title)
            # Parameter ranges in the library describe the entire family; only
            # metadata for the selected tag describes its own parameter size.
            fallback = model.get(key) if self.hub or key in ("capabilities", "license") else None
            value = (version or {}).get(key, fallback)
            if key == "free_disk" and self.free_bytes is not None:
                value = human_bytes(self.free_bytes, 1)
            if value is None or value == "" or value == []:
                continue
            if isinstance(value, (list, tuple)):
                value = ", ".join(map(str, value))
            if key == "downloads" and isinstance(value, int):
                value = f"{value:,}"
            rows.append("<tr><td>" + escape(title) + "&nbsp;&nbsp;</td><td><b>" + escape(str(value)) + "</b></td></tr>")
        self.facts.setHtml('<table cellspacing="2" cellpadding="1">' + "".join(rows) + "</table>")
        self.facts.setVisible(bool(rows and version))
        self._fit_details_height(self.facts.document().size())
        self._actions()

    def _actions(self):
        version = self._variant()
        installed = bool(version and self._is_installed(version["name"]))
        self.install_button.setText("Installed" if installed else "Install")
        self.install_button.setEnabled(bool(version and not version.get("cloud") and not version.get("unavailable") and not installed
                                           and not self.transfer and not self.installer.busy))
        self.install_button.setVisible(not self.transfer)
        self.cancel_button.setVisible(bool(self.transfer))
        self.source_choice.setEnabled(not self.transfer)

    def _install(self):
        if not self.install_button.isEnabled() or self.closed:
            return
        name = self.versions.currentItem().data(0, Qt.UserRole)["name"]
        destination = "huggingface" if self.hub else self.endpoint
        self.transfer = (destination, name)
        self._progress("Starting download…", None, None)
        self._actions()
        self.installer.start(self._variant()["revision"] if self.hub else self.endpoint, name)

    def _progress(self, status, completed, total):
        if not self.transfer:
            return
        message = self.transfer[1] + " — " + status
        if total and completed is not None:
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(min(1000, round(1000 * completed / total)))
            message += f" ({human_bytes(completed, 1)} of {human_bytes(total, 1)})"
        else:
            self.progress_bar.setRange(0, 0)
        self.status.setText(message)
        self.status.show()
        self.progress_bar.show()

    def _finished(self, name, error):
        transfer, self.transfer = self.transfer, None
        self.progress_bar.hide()
        if self.closed or transfer != ("huggingface" if self.hub else self.endpoint, name):
            self._actions()
            return
        if not error:
            if self.hub:
                self.set_local_installed(self.local_known | {name})
            else:
                self.set_installed(self.known | {_tag(name)})
            self.status.setText(f"Installed {name}.")
            self.installed.emit(transfer[0], name)
        elif error == "Cancelled":
            self.status.setText(f"Download cancelled for {name}.")
        else:
            self.status.setText(f"Couldn’t install {name}. {error}")
        self.status.show()
        self._actions()

    def shutdown(self):
        self.closed = True
        self.tag_timer.stop()
        self.transfer = None
        self.query_timer.stop()
        for catalog in self.catalogs.values():
            catalog.cancel()
        for installer in self.installers.values():
            installer.close()
        self.close()
