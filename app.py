#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""DREN Model Insights — native local-model chat, inspection and GPU telemetry."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from functools import partial
import json
import os
from pathlib import Path
import sqlite3
import sys
from time import time

from motion_widgets import GlassTabWidget
from PySide6.QtCore import QEasingCurve, QEvent, QIODevice, QSaveFile, QSettings, QSignalBlocker, Qt, QTimer, QUrl, QVariantAnimation, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QKeySequence, QPalette, QPixmap
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (
    QAbstractScrollArea, QAbstractSpinBox, QApplication, QComboBox, QDialog, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QListView, QTextEdit,
    QGraphicsOpacityEffect, QHeaderView, QLabel, QLineEdit, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QStackedWidget, QTabWidget, QTableView,
    QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget,
)

from appearance_controls import AppearanceDialog, GlassIntensityPicker, MotionSwitch, PaletteTabs
from appearance_setup import AppearanceSetup, choose_on_first_launch
from backend import HardwareProbe, OllamaClient, loopback_endpoint
from account_panel import AccountModelMenu
from chat_controls import ChatModelMenu, chat_model_title
from model_browser import ModelBrowser
from cli_provider_specs import CLI_PROVIDERS
from provider_settings import ProviderStore
from research_workbench import ResearchWorkbench
from hf_catalog import installed_checkpoints, installed_pipelines
from chat_view import ChatPage
from ollama_chat import thinking_options as ollama_thinking_options
from swarm_chat_widgets import swarm_icon
from workshop import WorkshopPage
from lab_controller import LabController
from glass_theme import GLASS_STYLE, GlassBackdrop, GlassFrame, scaled_px, surface_colors, theme
from sidebar_widgets import GlassSelectionList, SessionList, SidebarButton, SidebarGlassFrame, SidebarSplitter
from interface_detail import DETAIL_KEY, DETAIL_LEVELS, detail_index, show_detail_tabs, stored_detail
from popup_widgets import GlassChoiceBox, GlassMenu, GlassDialog
from command_palette import CommandPalette
from local_models import DEFAULT_CHECKPOINT, inspect_local, local_catalog
from model_data import (
    GIB, architecture_description, compact_metadata, compact_number, human_bytes,
    integer, kv_estimate, model_blob_path, model_specs, number, parameter_rows,
    readable_date, speed_report, tensor_summary,
)
from widgets import (
    ACCENT, GREEN, INK, MUTED, VIOLET, ArchitectureDiagram, HistoryChart,
    MemoryBar, MetricCard, ModelListCard, TensorFilter, TensorTableModel, brand_logo, label,
)

ROOT = Path(__file__).resolve().parent
APP_ID = "org.local.dren.modelinsights.public"
VERSION = "2.68.47"

SIDEBAR_RAIL = 68
SIDEBAR_MIN = 232
SIDEBAR_MAX = 420

def panel(title, subtitle=""):
    frame = GlassFrame()
    frame.setObjectName("Panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 16, 18, 17)
    layout.setSpacing(12)
    layout.addWidget(label(title, "SectionTitle"))
    if subtitle:
        layout.addWidget(label(subtitle, "SmallMuted", True))
    return frame, layout


def scroll_page():
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    content = QWidget()
    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 15, 4, 4)
    layout.setSpacing(14)
    scroll.setWidget(content)
    return scroll, layout


def facts_table():
    table = QTableWidget(0, 2)
    table.setObjectName("FactsTable")
    table.setHorizontalHeaderLabels(["Property", "Value"])
    table.verticalHeader().hide()
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectRows)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
    table.setMinimumHeight(250)
    return table


def fill_facts(table, rows):
    table.setRowCount(len(rows))
    for row, (key, value) in enumerate(rows):
        for column, text in enumerate((key, value)):
            item = QTableWidgetItem(str(text if text is not None else "—"))
            item.setToolTip(str(text if text is not None else "—"))
            table.setItem(row, column, item)
    table.resizeRowsToContents()


def read_only():
    edit = QPlainTextEdit()
    edit.setReadOnly(True)
    edit.setLineWrapMode(QPlainTextEdit.NoWrap)
    return edit


class MainWindow(QMainWindow):
    model_ready = Signal(str)

    def __init__(self, endpoint=None, persist=True, local_path=DEFAULT_CHECKPOINT):
        super().__init__()
        self.persist = persist
        self.settings = QSettings("DREN", "ModelInsightsPublic")
        self.interface_level = stored_detail(self.settings) if persist else "very-basic"
        self.endpoint = endpoint or self.settings.value("endpoint", "http://127.0.0.1:11434")
        self.client = OllamaClient(self.endpoint, self)
        self.client.finished.connect(self.api_finished)
        self.hardware = HardwareProbe(self)
        self.hardware.updated.connect(self.hardware_finished)
        self.models = []
        self.remote_models = []
        self.local_path = local_path
        self.model_browser = None
        self._model_browser_composer = None
        self.api_providers = ProviderStore(self, settings=self.settings)
        self.swarm_chat = None
        self.swarm_pages = []
        self.saved_swarms = {}
        self.swarm_pool = None
        self._swarm_sequence = 0
        self.saved_swarm_title = ""
        self.saved_swarm_revision = None
        self.local_swarm_active = False
        self.swarm_checks = {}
        self.swarm_thinking_search = None
        self.swarm_probe = self.swarm_probe_error = None
        self.hub_pipelines = {}
        self.local_models = []
        self.local_error = ""
        self.model_widgets = {}
        self.model_items = {}
        self.cache = {}
        self.detail_requests = {}
        self.selected_name = ""
        self.preferred_name = self.settings.value("selected_model", "") if persist else ""
        self._restart = None
        self.catalog_selection = False
        self.payload = {}
        self.running_models = []
        self.hardware_page = None
        self.live_panel = None
        self.live_only = False
        self.hardware_data = {}
        self.hardware_history = deque(maxlen=120)
        self.online = False
        self.runtime_fresh = False
        self.version = ""
        self.last_tags = 0
        self.last_runtime = 0
        self.action = None
        self.benchmarks = {}
        self.closing = False
        self.sidebar_collapsed = False
        self._inspector_fold = False
        self._inspector_override = False
        self.sidebar_expanded_width = 256
        self._sidebar_drag = None
        self._sidebar_target = None
        self._sidebar_content_width = self.sidebar_expanded_width - 24
        self._sidebar_animation = QVariantAnimation(self)
        self._sidebar_animation.setEasingCurve(QEasingCurve.OutCubic)
        self._sidebar_animation.valueChanged.connect(self._apply_sidebar_width)
        self._sidebar_animation.finished.connect(self._finish_sidebar_settle)
        self.setWindowTitle("DREN Model Insights " + VERSION)
        self.setWindowIcon(QIcon(str(ROOT / "assets/logo.png")))
        self.setMinimumSize(1030, 710)
        self.resize(1440, 940)
        self._zoomed = False
        # Resize actual fonts before Chat and Swarm rebuild their rich text.
        theme().zoom_changed.connect(self._apply_zoom)
        theme().material_applied.connect(self._apply_zoom)
        self.build_ui()
        if (QApplication.platformName() in ("wayland", "wayland-egl", "xcb")
                and self.chat_page.workspace_dock.available):
            # Ask Qt for a composited window before the first show. Otherwise
            # adding WebEngine replaces the visible native window and KDE
            # plays its close/open effects in the middle of a search.
            try:
                from PySide6.QtOpenGLWidgets import QOpenGLWidget
            except ImportError:
                pass
            else:
                self._browser_surface = QOpenGLWidget(self)
                self._browser_surface.hide()
        self.apply_interface_detail()
        self.api_providers.changed.connect(self.api_providers_changed)
        if persist:
            try:
                profiles = json.loads(self.settings.value("chat_profiles", "{}"))
                self.chat_page.saved_profiles = profiles if isinstance(profiles, dict) else {}
            except (ValueError, TypeError):
                self.chat_page.saved_profiles = {}
            saved = self.settings.value("chat_profile", "")
            if saved:
                try:
                    self.chat_page.apply_profile(json.loads(saved))
                except (ValueError, TypeError):
                    self.chat_page.status.setText("Saved chat controls could not be restored; defaults are active.")
        try:
            saved_depth = int(self.settings.value("insight_depth", 1)) if persist else 1
        except (TypeError, ValueError, OverflowError):
            saved_depth = 1
        self.chat_page.depth.setCurrentIndex(max(0, min(3, saved_depth)))
        if persist:
            geometry = self.settings.value("geometry")
            if geometry:
                self.restoreGeometry(geometry)
            splitter = self.settings.value("splitter")
            if splitter:
                self.splitter.restoreState(splitter)
                self.splitter.setHandleWidth(14)
            try:
                self.sidebar_expanded_width = max(SIDEBAR_MIN, min(SIDEBAR_MAX, int(self.settings.value("sidebar/expanded_width", self.splitter.sizes()[0]))))
            except (TypeError, ValueError):
                self.sidebar_expanded_width = 256
        collapsed = str(self.settings.value("sidebar/collapsed", False)).lower() in ("true", "1") if persist else False
        self.sidebar_collapsed = collapsed
        self.set_sidebar_collapsed(collapsed, save=False)
        self.update_actions()
        self.timer = QTimer(self)
        self.timer.setInterval(2000)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        QTimer.singleShot(0, self.refresh_all)

    def build_ui(self):
        root = GlassBackdrop()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)
        self.export_button = QPushButton("Export JSON")
        self.export_button.clicked.connect(self.export_json)
        self.export_button.setObjectName("Quiet")
        self.export_button.setToolTip("Save the full metadata for this model to a JSON file (Ctrl+E).")
        # Transient feedback should never reserve an empty strip under the chat.
        status = self.statusBar()
        status.setSizeGripEnabled(False)
        status.hide()
        status.messageChanged.connect(lambda message: status.setVisible(bool(message)))
        self.splitter = SidebarSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        outer.addWidget(self.splitter, 1)
        sidebar = self.sidebar = SidebarGlassFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(SIDEBAR_RAIL)
        sidebar.setMaximumWidth(SIDEBAR_MAX)
        side = self.sidebar_layout = QVBoxLayout(sidebar)
        side.setContentsMargins(12, 14, 12, 12)
        side.setSpacing(8)
        self.workspace_label = QWidget()
        self.workspace_label.setAccessibleName("DREN")
        wordmark = QHBoxLayout(self.workspace_label)
        wordmark.setContentsMargins(8, 0, 0, 0)
        wordmark.setSpacing(0)
        logo = brand_logo()
        logo.setFixedSize(32, 32)
        logo.setScaledContents(True)
        wordmark.addWidget(logo)
        brand = label("REN")
        brand.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent;")
        wordmark.addWidget(brand)
        wordmark.addStretch()
        self.sidebar_heading_opacity = QGraphicsOpacityEffect(self.workspace_label)
        self.workspace_label.setGraphicsEffect(self.sidebar_heading_opacity)
        heading_row = QWidget()
        heading_row.setFixedHeight(38)
        heading_layout = QHBoxLayout(heading_row)
        heading_layout.setContentsMargins(0, 0, 0, 0)
        heading_layout.setSpacing(0)
        self.workspace_label.setMinimumWidth(0)
        self.workspace_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        heading_layout.addWidget(self.workspace_label, 1)
        self.command_button = SidebarButton("Search commands", "search")
        self.command_button.set_compact(True)
        self.command_button.setFixedSize(44, 34)
        self.command_button.setToolTip("Find a command or jump to a workspace (Ctrl+K).")
        self.command_button.clicked.connect(self.show_command_palette)
        heading_layout.addWidget(self.command_button)
        side.addWidget(heading_row)
        self.chat_button = SidebarButton("Chat", "chat")
        self.chat_button.setToolTip("Return to your conversation and its current draft.")
        self.chat_button.clicked.connect(self.open_chat)
        self.tools_button = SidebarButton("AI tools", "tools")
        self.tools_button.setToolTip("Review tool access and run individual tools.")
        self.tools_button.clicked.connect(self.open_tools)
        self.insights_button = SidebarButton("Model insights", "insights")
        self.insights_button.setToolTip("Explore the model’s architecture, tensors, memory use and live telemetry.")
        self.insights_button.clicked.connect(self.open_insights)
        self.fine_tune_button = SidebarButton("Fine-tune", "tune")
        self.fine_tune_button.setToolTip("Train an adapter from your examples and review checkpoints (Ctrl+Shift+T).")
        self.fine_tune_button.clicked.connect(self.open_fine_tune)
        self.experiments_button = SidebarButton("Experiments", "experiments")
        self.experiments_button.setToolTip("Compare responses and queue evaluation runs.")
        self.experiments_button.clicked.connect(self.open_experiments)
        self.workshop_button = SidebarButton("Workshop", "workshop")
        self.workshop_button.setToolTip("Adjust generation settings, fine-tune models and compare experiments.")
        self.workshop_button.clicked.connect(self.open_workshop)
        self.hardware_button = SidebarButton("Local Hardware", "hardware")
        self.hardware_button.setToolTip("Check CPU, GPU and memory use on this computer.")
        self.hardware_button.clicked.connect(self.open_local_hardware)
        self.navigation_buttons = (self.chat_button, self.tools_button, self.insights_button,
                                   self.fine_tune_button, self.experiments_button, self.workshop_button,
                                   self.hardware_button)
        navigation = QVBoxLayout()
        navigation.setSpacing(4)
        for button in self.navigation_buttons:
            button.setObjectName("Navigation")
            button.setCheckable(True)
            button.setAutoExclusive(True)
            navigation.addWidget(button)
        self.more_workspaces = SidebarButton("More workspaces", "more")
        self.more_workspaces.setToolTip("Find AI tools, training, experiments and hardware.")
        self.workspace_menu = GlassMenu(self.more_workspaces, anchored=True)
        self.workspace_menu.setToolTipsVisible(True)
        self.workspace_menu.aboutToShow.connect(self.populate_workspace_menu)
        self.more_workspaces.setMenu(self.workspace_menu)
        navigation.addWidget(self.more_workspaces)
        for button in self.navigation_buttons:
            button.toggled.connect(self.refresh_navigation_detail)
            button.activity_changed.connect(self.refresh_navigation_detail)
        side.addLayout(navigation)
        sidebar.set_navigation_buttons(self.navigation_buttons)
        # Both lower presentations share one slot. Neither can reflow navigation
        # when captions and controls fade away during a collapse.
        self.sidebar_body = QWidget()
        self.sidebar_body.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        side.addWidget(self.sidebar_body, 1)
        self.sidebar_details = QWidget(self.sidebar_body)
        self.sidebar_details_opacity = QGraphicsOpacityEffect(self.sidebar_details)
        self.sidebar_details.setGraphicsEffect(self.sidebar_details_opacity)
        details = QVBoxLayout(self.sidebar_details)
        details.setContentsMargins(0, 4, 0, 0)
        details.setSpacing(6)
        sessions_heading = QHBoxLayout()
        sessions_heading.setContentsMargins(0, 0, 0, 0)
        self.new_chat_button = SidebarButton("New chat", "compose")
        self.new_chat_button.setFixedHeight(36)
        self.new_chat_button.setToolTip("Start a separate conversation and keep this session (Ctrl+N).")
        self.new_chat_button.clicked.connect(self.new_chat)
        sessions_heading.addWidget(self.new_chat_button, 1)
        self.find_session_button = SidebarButton("Search sessions", "search")
        self.find_session_button.set_compact(True)
        self.find_session_button.setFixedSize(36, 36)
        self.find_session_button.setToolTip("Filter saved conversations by title (Ctrl+F).")
        self.find_session_button.clicked.connect(self.toggle_session_search)
        sessions_heading.addWidget(self.find_session_button)
        details.addLayout(sessions_heading)
        self.session_search = QLineEdit()
        self.session_search.setPlaceholderText("Find a session…")
        self.session_search.setAccessibleName("Find a session")
        self.session_search.setClearButtonEnabled(True)
        self.session_search.setToolTip("Type part of a title. Enter opens the first match. Escape clears the search.")
        self.session_search.installEventFilter(self)
        self.session_search.hide()
        details.addWidget(self.session_search)
        session_label = self.session_label = label("Sessions", "SmallMuted")
        session_label.hide()
        session_label.setContentsMargins(10, 4, 0, 2)
        details.addWidget(session_label)
        self.session_list = SessionList()
        self.session_list.setMinimumHeight(0)
        self.session_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.session_list.row_chosen.connect(self.open_session)
        self.session_list.delete_requested.connect(self.confirm_session_delete)
        self.session_search.textChanged.connect(self.session_list.filter_titles)
        self.session_search.returnPressed.connect(self.session_list.open_first_result)
        details.addWidget(self.session_list, 1)
        self.settings_button = SidebarButton("Settings", "settings")
        self.settings_button.setToolTip("Change appearance, interface detail, plugins or the Ollama server (Ctrl+,).")
        self.settings_button.clicked.connect(self.show_app_settings)
        from live_chat import LiveButton
        self.live_button = LiveButton()
        self.live_button.setCheckable(False)
        self.live_start_hint = ("Share a display for view-only guidance (⌘⇧Space)" if sys.platform == "darwin"
                                else "Start DREN Live with screen and microphone (Ctrl+Shift+Space)")
        self.live_button.setToolTip(self.live_start_hint)
        self.live_button.clicked.connect(self.toggle_live)
        footer = QHBoxLayout()
        footer.addWidget(self.settings_button, 1)
        self.live_button.hide()
        footer.addWidget(self.live_button)
        details.addLayout(footer)
        self.build_connection_popup()
        self.rail_tools = QWidget(self.sidebar_body)
        self.sidebar_rail_opacity = QGraphicsOpacityEffect(self.rail_tools)
        self.rail_tools.setGraphicsEffect(self.sidebar_rail_opacity)
        rail = QVBoxLayout(self.rail_tools)
        rail.setContentsMargins(0, 0, 0, 0)
        rail.setSpacing(6)
        rail.addStretch(1)
        self.rail_live = LiveButton()
        self.rail_live.setCheckable(False)
        self.rail_live.setToolTip(self.live_button.toolTip())
        self.rail_live.clicked.connect(self.toggle_live)
        self.rail_live.hide()
        rail.addWidget(self.rail_live, 0, Qt.AlignHCenter)
        self.rail_sessions_button = SidebarButton("Sessions", "sessions")
        self.rail_sessions_button.setToolTip("Open a saved conversation or start a new one.")
        self.rail_settings_button = SidebarButton("App settings", "settings")
        self.rail_settings_button.setToolTip(self.settings_button.toolTip())
        for button in (self.rail_sessions_button, self.rail_settings_button):
            button.setObjectName("SidebarUtility")
            button.set_compact(True)
            rail.addWidget(button, 0, Qt.AlignLeft)
        self.rail_sessions_button.clicked.connect(self.show_sessions_menu)
        self.rail_settings_button.clicked.connect(self.show_app_settings)
        self.sessions_menu = GlassMenu(self.rail_sessions_button, anchored=True)
        self.settings_menu = GlassMenu(self, lift=True)
        self.settings_menu.setAccessibleName("App settings")
        self.settings_menu.addAction("Appearance", self.show_appearance)
        from plugin_panel import show_plugins
        self.settings_menu.addAction("Plugins", lambda: show_plugins(self, manage=True))
        self.settings_menu.addAction("Ollama server", self.show_connection_settings)
        from usage_counts import ActivityCounts
        self.activity_counts = ActivityCounts(self, self.settings)
        self.activity_counts.add_to(self.settings_menu)
        self.settings_menu.addSeparator()
        self.about_action = self.settings_menu.addAction("About DREN", self.show_about)
        self.build_model_manager()
        self.rail_tools.hide()
        self.sidebar_body.installEventFilter(self)
        self.build_appearance_popup()
        theme().changed.connect(self.sync_appearance)
        theme().material_applied.connect(self.update_memory)
        self.sync_appearance()
        self.splitter.addWidget(sidebar)

        self.content_stack = QStackedWidget()
        self.splitter.addWidget(self.content_stack)
        self.splitter.setHandleWidth(14)
        self.splitter.setSizes([256, 1160])
        self.splitter.setStretchFactor(1, 1)
        self.splitter.resizeStarted.connect(self._begin_sidebar_drag)
        self.splitter.resizeDragged.connect(self._drag_sidebar)
        self.splitter.resizeFinished.connect(self._end_sidebar_drag)
        self.splitter.resizeCancelled.connect(self._cancel_sidebar_drag)
        self.splitter.toggleRequested.connect(self.toggle_sidebar)
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.setContentsMargins(8, 10, 8, 12)
        empty_layout.addWidget(brand_logo(), 0, Qt.AlignRight)
        empty_layout.addStretch()
        self.empty_title = label("Connecting to your local models", "ModelTitle")
        self.empty_description = label("Model details appear here when Ollama responds.", "Muted", True)
        empty_layout.addWidget(self.empty_title)
        empty_layout.addWidget(self.empty_description)
        empty_install = QPushButton("Add model")
        empty_install.setObjectName("Primary")
        empty_install.clicked.connect(self.show_model_browser)
        empty_layout.addWidget(empty_install, 0, Qt.AlignLeft)
        self.empty_hint = read_only()
        self.empty_hint.setMaximumHeight(100)
        self.empty_hint.setPlainText("ollama serve\nollama list")
        empty_layout.addWidget(self.empty_hint)
        empty_layout.addStretch()
        self.empty_swarm_button = QPushButton("Agent Swarm")
        self.empty_swarm_button.setIcon(swarm_icon())
        self.empty_swarm_button.clicked.connect(self.show_swarm)
        empty_layout.addWidget(self.empty_swarm_button, 0, Qt.AlignRight)
        self.content_stack.addWidget(empty)
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(8, 10, 8, 12)
        body.setSpacing(12)
        self.model_heading = QWidget()
        heading = QHBoxLayout(self.model_heading)
        heading.setContentsMargins(0, 0, 0, 0)
        self.model_title = label("", "ModelTitle")
        heading.addWidget(self.model_title, 1)
        self.load_button = QPushButton("Load")
        self.load_button.clicked.connect(lambda: self.run_action("load"))
        self.unload_button = QPushButton("Unload")
        self.unload_button.clicked.connect(lambda: self.run_action("unload"))
        self.benchmark_button = QPushButton("Measure speed")
        self.benchmark_button.clicked.connect(lambda: self.run_action("benchmark"))
        self.load_button.setToolTip("Load this model into memory for local inference.")
        self.unload_button.setToolTip("Release the memory occupied by this model.")
        self.benchmark_button.setToolTip("Run a short prompt to measure generation speed.")
        heading.addWidget(self.export_button)
        for button in (self.load_button, self.unload_button, self.benchmark_button):
            heading.addWidget(button)
        heading.addWidget(brand_logo(), 0, Qt.AlignTop | Qt.AlignRight)
        body.addWidget(self.model_heading)
        self.banner = label("", "Banner", True)
        self.banner.hide()
        body.addWidget(self.banner)
        activity = QHBoxLayout()
        self.activity = label("", "SmallMuted")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(lambda: self.client.cancel("action"))
        activity.addWidget(self.activity, 1)
        activity.addWidget(self.progress, 1)
        activity.addWidget(self.cancel_button)
        body.addLayout(activity)
        self.metric_strip = GlassFrame()
        self.metric_strip.setObjectName("MetricStrip")
        metrics = QHBoxLayout(self.metric_strip)
        metrics.setContentsMargins(0, 0, 0, 0)
        metrics.setSpacing(0)
        self.cards = [MetricCard("Parameters"), MetricCard("Storage"),
                      MetricCard("Layers"), MetricCard("Max context")]
        for index, card in enumerate(self.cards):
            card.setMinimumHeight(82)
            card.setProperty("inlineMetric", True)
            card.setProperty("metricDivider", index > 0)
            metrics.addWidget(card, 1)
        body.addWidget(self.metric_strip)
        self.tabs = GlassTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.currentChanged.connect(self.tab_changed)
        self.build_overview()
        self.build_architecture()
        self.build_tensors()
        self.build_live()
        self.build_configuration()
        self.build_raw()
        self.chat_page = ChatPage(self)
        self.chat_page.context_hardware = lambda: self.hardware_data
        from swarm_memory import model_input
        self.chat_page.context_runtime = lambda name: model_input(self, name)["runtime"]
        from floating_conversation import FloatingConversation
        self.chat_page.desktop = FloatingConversation(self, self.chat_page, chat=True)
        self.chat_page.minimize_chat.show()
        self.chat_page.minimize_chat.clicked.connect(self.minimize_chat)
        self.chat_page.inspector_visibility_requested.connect(self._inspector_changed)
        self.chat_page.provider_store = self.api_providers
        self.chat_page.sessions_changed.connect(self.sync_sessions)
        self.chat_page.local_client.state_changed.connect(self.sync_gpu_controls)
        if self.persist:
            from swarm_history import additional_sessions, saved_session_info
            self.saved_swarm_title, self.saved_swarm_revision = saved_session_info()
            self.saved_swarms = additional_sessions()
            self.chat_page.history_cleared.connect(self.clear_swarm_history)
            self.chat_page.enable_session_history()
            if self.chat_page.session_history:
                self._restart = self.chat_page.session_history.resume
                if self._restart.start:
                    # The private route includes the server/profile. A display name
                    # alone could resolve to a different model in an early catalog.
                    self.preferred_name = ""
                self.chat_page.prompt.textChanged.connect(self._draft_during_startup)
            self.sync_sessions()
        self.chat_model_menu = ChatModelMenu(self.chat_page.model_button)
        self.chat_account_menu = self._account_model_menu(self.chat_model_menu, self.chat_page)
        self.chat_page.choose_model_requested.connect(self.show_chat_model_menu)
        self.chat_page.delegation_menu.catalog = self.delegation_catalog
        self.chat_page.swarm_requested.connect(lambda: self.show_swarm(from_composer=True))
        self.chat_page.live_setup_requested.connect(self.prepare_live)
        self.chat_page.live_start_requested.connect(self.start_live)
        self.chat_page.live_stop_requested.connect(self.stop_live)
        self.chat_page.tools_panel.browse_image_models.connect(self.show_image_model_browser)
        self.chat_page.runtime_changed.connect(self.update_runtime)
        self.chat_page.benchmark_finished.connect(self.local_benchmark_finished)
        self.tabs.addTab(self.chat_page, "Chat")
        self.workshop = WorkshopPage(self.chat_page, self, persist=self.persist)
        self.chat_page.waits.jobs = self._experiment_jobs
        self.chat_page.memory_training_requested.connect(self.review_memory_dataset)
        self.chat_page.runtime_changed.connect(self.workshop.experiments.comparison.update_controls)
        self.workshop.weight_programming.focus_requested.connect(self.open_weight_programming)
        self.lab_controller = LabController(self.chat_page, self.workshop.training,
                                            self.workshop.experiments, self)
        self.research = ResearchWorkbench(self)
        self.workshop.busy_changed.connect(self.workshop_state_changed)
        self.close_after_training = False
        self.workshop.training.trainer.busy_changed.connect(self.training_close_ready)
        self.workshop.chat_requested.connect(self.open_local_chat)
        self.chat_page.customize_requested.connect(self.open_workshop)
        self.tabs.addTab(self.workshop, "Workshop")
        from harness_inspector import HarnessInspector
        self.harness_inspector = HarnessInspector()
        self.tabs.addTab(self.harness_inspector, "Harness")
        self.tabs.setTabToolTip(self.tabs.indexOf(self.harness_inspector), "Harness Inspector")
        self.chat_page.response_panels.currentChanged.connect(self.sync_navigation)
        self.workshop.pages.currentChanged.connect(self.sync_navigation)
        body.addWidget(self.tabs, 1)
        self.content_stack.addWidget(content)
        self.content_stack.currentChanged.connect(self.refresh_detail_chrome)
        self.content_stack.currentChanged.connect(self.sync_swarm_sheet)
        self.content_stack.currentChanged.connect(self._sync_inspector_width)
        self.tabs.currentChanged.connect(self._sync_inspector_width)
        refresh_action = QAction(self)
        refresh_action.setShortcut(QKeySequence.Refresh)
        refresh_action.triggered.connect(self.refresh_all)
        self.addAction(refresh_action)
        export_action = QAction(self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self.export_json)
        self.addAction(export_action)
        search_action = QAction(self)
        search_action.setShortcut(QKeySequence.Find)
        search_action.triggered.connect(self.focus_search)
        self.addAction(search_action)
        self.settings_action = QAction("App settings", self)
        self.settings_action.setShortcut(QKeySequence("Ctrl+,"))
        self.settings_action.triggered.connect(self.show_app_settings)
        self.addAction(self.settings_action)
        self.new_chat_action = QAction("New chat", self)
        self.new_chat_action.setShortcut(QKeySequence("Ctrl+N"))
        self.new_chat_action.triggered.connect(self.new_chat)
        self.addAction(self.new_chat_action)
        self.new_swarm_action = QAction("New swarm", self)
        self.new_swarm_action.setShortcut(QKeySequence("Ctrl+Shift+N"))
        self.new_swarm_action.triggered.connect(self.new_swarm)
        self.addAction(self.new_swarm_action)
        self.session_actions = (self.new_chat_action, self.new_swarm_action)
        self._add_session_menu(self.chat_page)
        self.chat_page.attach_menu.addAction("Fix a sample website…", self.open_sample_project)
        fine_tune_action = QAction(self)
        fine_tune_action.setShortcut(QKeySequence("Ctrl+Shift+T"))
        fine_tune_action.triggered.connect(self.open_fine_tune)
        self.addAction(fine_tune_action)
        self.sidebar_action = QAction("Toggle sidebar", self)
        self.sidebar_action.setShortcut(QKeySequence("Ctrl+B"))
        self.sidebar_action.triggered.connect(self.toggle_sidebar)
        self.addAction(self.sidebar_action)
        # Attach keyboard hints only to frequently used controls. A global
        # input filter would put Python on the paint and typing paths.
        self._focus_help = QTimer(self)
        self._focus_help.setSingleShot(True)
        self._focus_help.setInterval(350)
        self._focus_help.timeout.connect(self._show_focus_help)
        chat = self.chat_page
        for control in (chat.attach_button, chat.insights_button, chat.browser_button, chat.send_button,
                        chat.session_button, chat.model_button, chat.live_button,
                        chat.settings_button, chat.harness.mode, chat.depth,
                        self.load_button, self.unload_button, self.benchmark_button,
                        self.export_button, self.all_workspaces, self.detail_choice,
                        self.appearance_motion, self.appearance_preview):
            control.installEventFilter(self)
        self._wheel_delta = 0
        self._watch_zoom_wheel(self)
        self.zoom_actions = []
        for title, step, keys in (
                ("Zoom in", 1, ("+", "=")), ("Zoom out", -1, ("-", "_")), ("Reset zoom", 0, ("0", ")"))):
            action = QAction(title, self)
            action.setShortcuts([QKeySequence(prefix + key)
                                 for prefix in ("Ctrl+", "Ctrl+Shift+") for key in keys])
            action.triggered.connect(lambda checked=False, step=step: self._zoom(step))
            self.addAction(action)
            self.zoom_actions.append(action)
        self.command_palette = CommandPalette(self)
        command_action = QAction("Search commands", self)
        command_action.setShortcut(QKeySequence("Ctrl+K"))
        command_action.triggered.connect(self.show_command_palette)
        self.addAction(command_action)
        live_action = QAction("DREN Live", self)
        live_action.setShortcut(QKeySequence("Ctrl+Shift+Space"))
        live_action.setShortcutContext(Qt.ApplicationShortcut)
        live_action.triggered.connect(self.toggle_live)
        self.addAction(live_action)
        self.connect_activity_indicators()
        self.sync_navigation()

    def set_interface_detail(self, value, *, save=True):
        value = DETAIL_LEVELS[detail_index(value)][0]
        if self.interface_level == value:
            return
        self.interface_level = value
        if self.persist and save:
            self.settings.setValue(DETAIL_KEY, value)
            self.settings.sync()
        self.apply_interface_detail()

    def refresh_navigation_detail(self, *_):
        if not hasattr(self, "all_workspaces"):
            return
        pinned = (self.chat_button, self.insights_button, self.workshop_button)
        for button in self.navigation_buttons:
            button.setVisible(self.all_workspaces.isChecked() or button in pinned
                              or button.isChecked() or button._activity_state != "idle")
        self.more_workspaces.setVisible(any(button.isHidden() for button in self.navigation_buttons))

    def populate_workspace_menu(self):
        self.workspace_menu.clear()
        for button in self.navigation_buttons:
            if button.isHidden():
                action = self.workspace_menu.addAction(button.text(), button.click)
                action.setToolTip(button.toolTip())
                action.setEnabled(button.isEnabled())

    def refresh_detail_chrome(self, *_):
        current = self.content_stack.currentWidget()
        self.export_button.setVisible(detail_index(self.interface_level) == 3 and
                                     current not in (self.swarm_chat, self.hardware_page))

    def apply_interface_detail(self):
        level = self.interface_level
        depth = detail_index(level)
        with QSignalBlocker(self.detail_choice):
            self.detail_choice.setCurrentIndex(depth)
        self.refresh_navigation_detail()
        self.refresh_detail_chrome()
        self.empty_hint.setVisible(depth >= 2)
        self.empty_swarm_button.setVisible(depth >= 1)
        self.identity_panel.show()
        self.planning_panel.setVisible(depth >= 1)
        self.stored_panel.setVisible(depth >= 2)
        self.memory_note.setVisible(depth == 3)
        for name, card in self.model_widgets.items():
            card.set_interface_detail(level)
            self.model_items[name].setSizeHint(card.row_size_hint())
        self.tab_changed(self.tabs.currentIndex())
        self.chat_page.set_interface_detail(level)
        self.workshop.set_interface_detail(level)
        self.chat_page.tools_panel.set_interface_detail(level)
        if self.model_browser is not None:
            self.model_browser.set_interface_detail(level)
        if self.hardware_page is not None:
            self.hardware_page.set_interface_detail(level)
        for page in self.swarm_pages:
            page.set_interface_detail(level)

    def toggle_live(self):
        if self.live_panel and self.live_panel.isVisible():
            self.live_panel.close()
            return
        self.open_live()

    def open_live(self):
        if self.live_panel and self.live_panel.active:
            self.live_panel.open_panel()
            return
        self.start_live()

    def prepare_live(self):
        # Opening this sheet checks the selected route without starting devices.
        if self.live_panel is None:
            from live_panel import LivePanel
            self.live_panel = LivePanel(self)
            self.live_panel.state_changed.connect(self.sync_live)
            self.live_panel.destroyed.connect(self._live_closed)
        if not self.live_panel.active:
            self.live_panel.bind_chat_model(refresh=True)
        self.sync_live()
        return self.live_panel

    def sync_live(self):
        panel = self.live_panel
        if panel is None or self.closing:
            return
        for button in (self.live_button, self.rail_live):
            button.setVisible(panel.active)
            button.set_active(panel.active)
            stop = "End DREN Live (⌘⇧Space)" if sys.platform == "darwin" else "End DREN Live (Ctrl+Shift+Space)"
            button.setToolTip(stop if panel.active else self.live_start_hint)
        status = (panel.note.text() if panel.waiting_for or panel.proposal or panel.instruction
                  else panel.indicator.text() or panel.note.text())
        self.chat_page.set_live_state(panel.model_name, panel.active, panel.operation.currentIndex() == 0,
                                      panel.mic.isChecked() if panel.active else True, panel.blocked or status,
                                      ready=panel.ready, binding=panel.binding, title=panel.model_label.name)

    def start_live(self, model="", guide=False, microphone=True, command=""):
        panel = self.live_panel or self.prepare_live()
        panel.start_session(model, guide, microphone, command)

    def stop_live(self):
        if self.live_panel:
            self.live_panel.close()

    def _live_closed(self):
        # A standalone --live launch can be promoted to a full window by Chat.
        if self.live_only and not self.closing and not self.isVisible() and self.live_panel is None:
            self.persist = False
            self.close()
            QApplication.instance().quit()

    def show_command_palette(self):
        if self.command_palette.isVisible():
            self.command_palette.hide()
            return
        chat, training = self.chat_page, self.workshop.training
        commands = []
        def add(title, callback, detail='', enabled=True, reason='Finish the active operation first', keywords=''):
            commands.append(dict(title=title, callback=callback, detail=detail, enabled=enabled,
                                 reason=reason, keywords=keywords))
        for title, callback, detail in (
                ('Chat', self.open_chat, 'Conversation and response insights'),
                ('AI tools', self.open_tools, 'Local tool permissions and results'),
                ('Model insights', self.open_insights, 'Architecture, tensors and memory'),
                ('Local Hardware', self.open_local_hardware, 'CPU, GPUs, memory and inference placement'),
                ('Fine-tune', self.open_fine_tune, 'Datasets, training and checkpoints'),
                ('Experiments', self.open_experiments, 'Compare responses and queue runs'),
                ('Program weights', self.open_weight_programming, 'Inspect and edit actual loaded tensor values'),
                ('Security report', self.open_cybersecurity, 'Review a SARIF report in Agent Swarm'),
                ('Workshop', self.open_workshop, 'Generation controls and model inspection')):
            add(title, callback, detail, keywords='workspace open')
        add("Published research", self.open_published_research, "Open DREN Labs research in your browser",
            keywords="recursive self-improvement RSI evidence")
        for title, callback, detail in (
                ("AI Dataset Doctor", self.research.show_doctor, "Preview repairs to JSONL data"),
                ("Training Failure Explainer", self.research.show_explainer, "Diagnose training logs and review checks"),
                ("Research Goal Planner", self.research.show_planner, "Design measurable experiments"),
                ("Experiment Report Generator", self.research.show_report, "Export a reproducibility report"),
                ("Natural-Language Recipe Builder", self.research.show_recipe, "Draft and validate a QLoRA recipe"),
                ("Model Fit Advisor", self.show_model_fit_advisor, "Estimate suitable model sizes and quantization")):
            add(title, callback, detail)
        for action in self.zoom_actions:
            add(action.text(), action.trigger, f"{action.shortcut().toString()}   ·   {theme().zoom_percent}%")
        add('Agent Swarm', chat.swarm_button.click, 'Draft a goal and follow the team in Chat', keywords='agents goal loop parallel sequential team review')
        add('DREN Live', self.toggle_live, self.live_start_hint if sys.platform == "darwin" else 'Control your computer (Ctrl+Shift+Space)',
            keywords='skydive computer use voice desktop pointer')
        for token, title in DETAIL_LEVELS:
            add("Set interface detail to " + title, lambda value=token: self.set_interface_detail(value),
                "Use this detail level across DREN", keywords="basic guided advanced expert super deep")
        add('App settings', self.show_app_settings, 'Appearance and Ollama server (Ctrl+,)',
            keywords='signature pink purple red obsidian graphite crimson frost theme glass motion endpoint')
        add('Appearance', self.show_appearance, 'Theme, glass, motion and workspace layout',
            keywords='colors pink obsidian density navigation sidebar')
        add('About DREN', self.show_about, 'Version and license')
        add('New chat', self.new_chat, 'Start a separate conversation (Ctrl+N)', self.new_chat_action.isEnabled())
        add('Fix a sample website', self.open_sample_project, 'Test one local model against a team of four',
            keywords='starter project orbit tutorial demo example')
        add('New swarm', self.new_swarm, 'Start an independent team (Ctrl+Shift+N)')
        add('Toggle sidebar', self.toggle_sidebar, 'Collapse to icons or restore your width (Ctrl+B)')
        add('Chat response settings', chat.show_context_controls, 'Context, sampling and reply behavior')
        add('Add files to Chat', chat.choose_files, 'Attach documents or images', chat.add_files_action.isEnabled(), keywords='open attach documents images files')
        add('Manage memory', chat.open_memory, 'Saved notes, session commands and optional local training')
        add('Save chat session', chat.save_session, 'Portable JSON session', chat.session_button.isEnabled())
        add('Load chat session', chat.load_session, 'Open a saved JSON session', chat.session_button.isEnabled())
        add('Export chat as Markdown', chat.export_markdown, 'Transcript and unsent draft')
        add('Clear conversation', chat.clear_chat, 'Start fresh; Undo restores this conversation', chat.clear_button.isEnabled(), reason=chat.clear_button.toolTip())
        add('Undo chat change', chat.undo_session, 'Restore the previous conversation and draft', chat.undo_button.isEnabled() and chat.previous_session is not None,
            reason='No chat change to undo' if chat.previous_session is None else 'Finish the active operation first')
        add('Stop response', chat.stop, 'Stop the active response or tool run', chat.stop_button.isEnabled(), reason='No response is running')
        add('Pause training with checkpoint', training.request_pause, 'Save optimizer state for a later resume', training.pause_button.isEnabled(), reason='Training has not reached a pausable step')
        add('API and CLI connections', self.show_api_providers, 'Use a provider or an installed model CLI in Chat and Agent Swarm')
        linked = any(m.get("api_profile", {}).get("provider") == "chatgpt" for m in self.models)
        if linked:
            add('OpenAI models', self.show_account_connection, 'Choose a model from your ChatGPT account',
                keywords='manage connect account codex')
        else:
            add('Connect account', self.show_account_connection, 'Sign in to ChatGPT via Codex with a device code')
        add('Add model', self.show_model_browser, 'Browse models and choose a download', keywords='install download library hugging face ollama')
        add('Refresh models', self.refresh_all, 'Reload available models and hardware metadata', self.refresh_button.isEnabled())
        enabled = self.model_list.isEnabled()
        for model in self.models:
            name = model['name']
            add('Use ' + name, lambda name=name: self.select_sidebar_model(name),
                'Current model' if name == self.selected_name else 'Switch model; keep each conversation in memory', enabled, keywords='model switch')
        self.command_palette.open_commands(commands)

    def connect_activity_indicators(self):
        chat = self.chat_page
        for backend in (chat.local_client, chat.ollama_client, chat.api_client):
            backend.state_changed.connect(lambda state, backend=backend: self.chat_activity_state(backend, state))
            backend.event.connect(lambda event, backend=backend: self.chat_activity_event(backend, event))
            backend.failed.connect(lambda error, backend=backend: self.chat_button.set_activity('error', detail='Response failed') if backend is chat.client else None)
        chat.tool_runner.busy_changed.connect(lambda busy: self.tools_button.set_activity('busy' if busy else 'idle', detail='Tool running' if busy else ''))
        chat.tools_panel.busy_changed.connect(lambda busy: self.tools_button.set_activity('busy' if busy else 'idle', detail='Tool running' if busy else ''))
        trainer = self.workshop.training.trainer
        trainer.busy_changed.connect(lambda busy: self.job_activity_busy(self.fine_tune_button, busy, 'Training'))
        trainer.progress.connect(self.training_activity_progress)
        trainer.result.connect(self.training_activity_done)
        trainer.failed.connect(lambda error: self.fine_tune_button.set_activity('error', detail='Training failed'))
        for job, button, detail in ((self.workshop.inspector, self.workshop_button, 'Inspecting model'),
                                    (self.workshop.experiments.builder.job, self.experiments_button, 'Building dataset')):
            job.busy_changed.connect(lambda busy, button=button, detail=detail: self.job_activity_busy(button, busy, detail))
            job.result.connect(lambda result, button=button: button.set_activity('idle' if button.isChecked() or result.get('status') == 'cancelled' else 'complete'))
            job.failed.connect(lambda error, button=button: button.set_activity('error'))

    def chat_activity_state(self, backend, state):
        if backend is not self.chat_page.client:
            return
        if state in ('loading', 'generating', 'stopping', 'inspecting', 'editing'):
            self.chat_button.set_activity('busy', detail={'loading': 'Loading model', 'generating': 'Responding',
                'stopping': 'Stopping', 'inspecting': 'Reading weights', 'editing': 'Updating weights'}[state])
        elif self.chat_button._activity_state == 'busy':
            self.chat_button.set_activity('idle')

    def chat_activity_event(self, backend, event):
        if backend is not self.chat_page.client or event.get('type') != 'done':
            return
        if event.get('tool_calls'):
            return
        self.chat_button.set_activity('idle' if event.get('cancelled') or self.chat_button.isChecked() else 'complete', detail='' if event.get('cancelled') else 'Response ready')

    def job_activity_busy(self, button, busy, detail):
        if busy:
            button.set_activity('busy', detail=detail)
        elif button._activity_state == 'busy':
            button.set_activity('idle')

    def training_activity_progress(self, event):
        total = event.get('total_steps')
        progress = event.get('step', 0) / total if isinstance(total, (int, float)) and total > 0 else None
        detail = event.get('message') or str(event.get('stage', 'Training')).replace('_', ' ').capitalize()
        if total:
            detail += f" ({event.get('step', 0)}/{total} steps)"
        self.fine_tune_button.set_activity('busy', progress, detail)

    def training_activity_done(self, result):
        state = {'complete': 'complete', 'paused': 'paused', 'cancelled': 'idle'}.get(result.get('status'), 'error')
        if state == 'complete' and self.fine_tune_button.isChecked():
            state = 'idle'
        self.fine_tune_button.set_activity(state)

    def _inspector_changed(self, split):
        self._inspector_override = False
        self._sync_inspector_width()

    def _sync_inspector_width(self, *_):
        if self._sidebar_drag is not None or self.closing:
            return
        # Leave the saved sidebar width and collapsed preference untouched.
        # Allow for the content margins as well as both splitter handles.
        room = self.splitter.width() - self.splitter.handleWidth() - self.sidebar_expanded_width - 16
        fold = (self.chat_page.inspector_split_requested() and not self._inspector_override and
                self.content_stack.currentIndex() == 1 and self.tabs.currentWidget() is self.chat_page
                and room < 850)
        if fold == self._inspector_fold:
            return
        if fold and not self.sidebar_collapsed:
            self.set_sidebar_collapsed(True, save=False)
            self._inspector_fold = True
        elif self._inspector_fold:
            self._inspector_fold = False
            self.set_sidebar_collapsed(False, save=False)

    def toggle_session_search(self):
        if self.session_search.isHidden():
            self._focus_sessions()
        else:
            self.session_search.clear()
            self.session_search.hide()
            self.find_session_button.setFocus(Qt.OtherFocusReason)

    def _focus_sessions(self):
        if self.sidebar_collapsed or self._sidebar_target is not None or not self.sidebar_details.isEnabled():
            self.set_sidebar_collapsed(False, save=False)
            self._save_sidebar()
        self.session_search.show()
        self.session_search.setFocus(Qt.ShortcutFocusReason)
        self.session_search.selectAll()

    def toggle_sidebar(self, *_):
        self.set_sidebar_collapsed(not self.sidebar_collapsed)

    def focus_search(self):
        if self.content_stack.currentIndex() == 1 and self.tabs.currentIndex() == 2:
            self.tensor_search.setFocus(Qt.ShortcutFocusReason)
        else:
            self._focus_sessions()

    def _sidebar_limit(self):
        # Keep the active workspace usable without changing the outer window.
        content_minimum = max(600, self.content_stack.minimumSizeHint().width(), self.content_stack.minimumWidth())
        available = self.splitter.width() - self.splitter.handleWidth() - content_minimum
        return max(SIDEBAR_MIN, min(SIDEBAR_MAX, available))

    def _apply_sidebar_width(self, width):
        width = max(SIDEBAR_RAIL, min(self._sidebar_limit(), round(float(width))))
        detailed = width >= SIDEBAR_MIN
        focused = QApplication.focusWidget()
        disappearing = self.rail_tools if detailed else self.sidebar_details
        focus_will_hide = focused is not None and disappearing.isAncestorOf(focused)
        reveal = max(0., min(1., (width - 96) / 136))
        self.sidebar_heading_opacity.setOpacity(reveal)
        detail_reveal = max(0., min(1., (width - 184) / (SIDEBAR_MIN - 184)))
        rail_reveal = max(0., min(1., (184 - width) / 84))
        self.sidebar_details_opacity.setOpacity(detail_reveal)
        self.sidebar_rail_opacity.setOpacity(rail_reveal)
        self.sidebar_details.setVisible(detail_reveal > 0)
        self.sidebar_details.setEnabled(detailed)
        self.sidebar_details.setAttribute(Qt.WA_TransparentForMouseEvents, not detailed)
        self.rail_tools.setVisible(rail_reveal > 0)
        self.rail_tools.setEnabled(not detailed)
        for button in (*self.navigation_buttons, self.more_workspaces):
            button.set_reveal(reveal)
        self.sidebar.setFixedWidth(width)
        self.sidebar_layout.invalidate()
        self.sidebar_layout.activate()
        self.splitter.setSizes([width, max(1, self.splitter.width() - self.splitter.handleWidth() - width)])
        # Below the readable width, clip and fade a stable native layout rather
        # than squeezing its fields and wrapping its labels into new rows.
        if detailed:
            self._sidebar_content_width = width - 24
        content_width = max(SIDEBAR_MIN - 24, self._sidebar_content_width)
        self.sidebar_details.setGeometry(0, 0, content_width, self.sidebar_body.height())
        self.rail_tools.setGeometry(0, 0, 44, self.sidebar_body.height())
        if focus_will_hide:
            self.splitter.handle(1).setFocus(Qt.OtherFocusReason)

    def _save_sidebar(self):
        if self.persist:
            self.settings.setValue("sidebar/collapsed", self.sidebar_collapsed and not self._inspector_fold)
            self.settings.setValue("sidebar/expanded_width", self.sidebar_expanded_width)

    def _finish_sidebar_settle(self):
        target, self._sidebar_target = self._sidebar_target, None
        if target is None:
            return
        width, save = target
        self._apply_sidebar_width(width)
        self.splitter.set_snap_preview(False)
        if save:
            self._save_sidebar()

    def _settle_sidebar(self, width, *, save=True, animate=True):
        self._sidebar_animation.stop()
        self._sidebar_target = (width, save)
        state = theme()
        if animate and self.isVisible() and not self.isMinimized() and state.motion and state.intensity > 0:
            self._sidebar_animation.setDuration(210)
            self._sidebar_animation.setStartValue(self.sidebar.width())
            self._sidebar_animation.setEndValue(width)
            self._sidebar_animation.start()
        else:
            self._finish_sidebar_settle()

    def set_sidebar_collapsed(self, collapsed, *, save=True):
        if self._inspector_fold or (save and self.chat_page.inspector_split_requested()):
            self._inspector_fold = False
            self._inspector_override = True
        self.splitter.handle(1).cancel_drag()
        self._sidebar_drag = None
        self.sidebar_collapsed = bool(collapsed)
        self.splitter.set_collapsed(self.sidebar_collapsed)
        width = SIDEBAR_RAIL if self.sidebar_collapsed else min(self.sidebar_expanded_width, self._sidebar_limit())
        self._settle_sidebar(width, save=save, animate=save)

    def _begin_sidebar_drag(self):
        self._sidebar_animation.stop()
        self._sidebar_target = None
        self._sidebar_drag = (self.sidebar_collapsed, self.sidebar_expanded_width, self.sidebar.width())
        self._sidebar_drag_moved = False
        self._sidebar_snap = self.sidebar_collapsed
        self.appearance_dialog.close()
        self.settings_menu.close()
        self.sessions_menu.close()
        self.connection_dialog.close()

    def _drag_sidebar(self, width):
        if self._sidebar_drag is None:
            return
        self._sidebar_drag_moved |= width != self._sidebar_drag[2]
        # Separate thresholds avoid flickering intent at the snap boundary.
        if width < 148:
            self._sidebar_snap = True
        elif width > 172:
            self._sidebar_snap = False
        self.splitter.set_snap_preview(self._sidebar_snap)
        self._apply_sidebar_width(width)

    def _end_sidebar_drag(self):
        if self._sidebar_drag is None:
            return
        if not self._sidebar_drag_moved:
            self._cancel_sidebar_drag()
            return
        self._sidebar_drag = None
        if self.chat_page.inspector_split_requested():
            self._inspector_override = True
            self._inspector_fold = False
        self.sidebar_collapsed = self._sidebar_snap
        if not self.sidebar_collapsed:
            self.sidebar_expanded_width = max(SIDEBAR_MIN, min(self._sidebar_limit(), self.sidebar.width()))
        self.splitter.set_collapsed(self.sidebar_collapsed)
        width = SIDEBAR_RAIL if self.sidebar_collapsed else self.sidebar_expanded_width
        self._settle_sidebar(width)

    def _cancel_sidebar_drag(self):
        if self._sidebar_drag is None:
            return
        self.sidebar_collapsed, self.sidebar_expanded_width = self._sidebar_drag[:2]
        self._sidebar_drag = None
        self.splitter.set_collapsed(self.sidebar_collapsed)
        width = SIDEBAR_RAIL if self.sidebar_collapsed else self.sidebar_expanded_width
        self._settle_sidebar(width, save=False, animate=False)

    def _fit_sidebar(self):
        if self._sidebar_drag is None and self._sidebar_target is None and not self.closing:
            self._sync_inspector_width()
            self._apply_sidebar_width(SIDEBAR_RAIL if self.sidebar_collapsed else self.sidebar_expanded_width)

    def _show_focus_help(self):
        target = QApplication.focusWidget()
        if (target is not None and target.window().isActiveWindow() and target.isVisible()
                and self.isAncestorOf(target) and target.toolTip() and not QApplication.activePopupWidget()):
            QToolTip.showText(target.mapToGlobal(target.rect().bottomLeft()), target.toolTip(),
                              target, target.rect(), 4500)

    def _apply_zoom(self):
        # Replacing the application stylesheet would repolish thousands of widgets.
        # Only change text metrics, keeping the original size for an exact reset.
        percent = theme().zoom_percent
        if percent == 100 and not self._zoomed:
            return
        self._zoomed = percent != 100
        for cls in (QPlainTextEdit, QTextEdit, QTableView, QListView, QLineEdit, QLabel, QPushButton, QComboBox):
            widgets = self.findChildren(cls)
            floats = [self.chat_page.desktop]
            floats.extend(page.sheet.desktop for page in self.swarm_pages)
            for floating in floats:
                if floating and floating.detached and not floating.docked:
                    widgets.extend(floating.window.findChildren(cls))
            for widget in widgets:
                font = widget.font()
                if font.pixelSize() <= 0 or widget.styleSheet():
                    continue
                if not hasattr(widget, "_unscaled_px"):
                    if percent == 100:
                        continue
                    widget._unscaled_px = font.pixelSize()
                scale = percent if isinstance(widget, (QPlainTextEdit, QTextEdit)) else min(percent, 120)
                size = scaled_px(widget._unscaled_px, scale)
                if font.pixelSize() != size:
                    font.setPixelSize(size)
                    widget.setFont(font)

    def _zoom(self, steps):
        current = theme()
        current.set_zoom(current.zoom_percent + 10 * steps if steps else 100, persist=self.persist)

    def _watch_zoom_wheel(self, root):
        # These controls normally consume wheel events before the window sees them.
        for view in root.findChildren(QAbstractScrollArea):
            view.viewport().installEventFilter(self)
        for control in root.findChildren(QAbstractSpinBox) + root.findChildren(QComboBox):
            control.installEventFilter(self)

    def _zoom_wheel(self, event):
        if event.modifiers() not in (Qt.ControlModifier, Qt.ControlModifier | Qt.ShiftModifier):
            self._wheel_delta = 0
            return False
        delta = event.angleDelta().y() or event.angleDelta().x()
        if self._wheel_delta * delta < 0 or event.phase() == Qt.ScrollBegin:
            self._wheel_delta = 0
        self._wheel_delta += delta
        steps = int(self._wheel_delta / 120)
        if steps:
            self._wheel_delta -= 120 * steps
            self._zoom(steps)
        event.accept()
        return True

    def wheelEvent(self, event):
        if not self._zoom_wheel(event):
            super().wheelEvent(event)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel and self._zoom_wheel(event):
            return True
        if (event.type() == QEvent.FocusIn and event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason)
                and watched.toolTip()):
            self._focus_help.start()
        elif event.type() in (QEvent.FocusOut, QEvent.MouseButtonPress, QEvent.KeyPress) and hasattr(self, "_focus_help"):
            self._focus_help.stop()
            if QToolTip.isVisible():
                QToolTip.hideText()
        if (event.type() == QEvent.KeyPress and watched is getattr(self, "session_search", None)
                and event.key() == Qt.Key_Escape):
            self.toggle_session_search()
            return True
        if event.type() == QEvent.Resize and watched is getattr(self, "sidebar_body", None):
            # Detail changes resize the navigation without resizing the window.
            for section in (self.sidebar_details, self.rail_tools):
                section.resize(section.width(), event.size().height())
        return super().eventFilter(watched, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "content_stack"):
            QTimer.singleShot(0, self._fit_sidebar)

    def changeEvent(self, event):
        super().changeEvent(event)
        if (event.type() == QEvent.ActivationChange and self.isActiveWindow() and self.persist
                and hasattr(self, "command_palette")):
            self.settings.sync()
            self.set_interface_detail(stored_detail(self.settings), save=False)
        if event.type() == QEvent.WindowStateChange and self.isMinimized():
            self._cancel_sidebar_drag()
            self._sidebar_animation.stop()
            self._finish_sidebar_settle()

    def hideEvent(self, event):
        self._cancel_sidebar_drag()
        self._sidebar_animation.stop()
        self._finish_sidebar_settle()
        super().hideEvent(event)

    def _swarm_by_key(self, key):
        return next((p for p in self.swarm_pages if p.session_key == key), None)

    def clear_swarm_history(self):
        import session_resume
        session_resume.clear_group("swarm")
        from swarm_history import additional_sessions, clear_saved_history
        try:
            for page in self.swarm_pages:
                page.clear_session_history()
            for key in ("swarm", *additional_sessions()):
                if not self._swarm_by_key(key):
                    clear_saved_history(key)
            self.saved_swarm_title = ""
            self.saved_swarm_revision = None
            self.saved_swarms.clear()
        except OSError:
            self.statusBar().showMessage("Swarm history could not be removed.", 6000)
        self.sync_sessions()

    def _session_rows(self):
        rows = self.chat_page.session_rows()
        active = self.chat_page.active_session_id
        if not self.chat_page._session_title():
            rows = [row for row in rows if row[0] != active]
        teams = {}
        if self.saved_swarm_title:
            teams["swarm"] = self.saved_swarm_title
        teams.update((key, info[0]) for key, info in self.saved_swarms.items())
        for page in self.swarm_pages:
            if self.content_stack.currentWidget() is page:
                active = page.session_key
            title = page.session_title()
            if title or active == page.session_key or page.explicit_session or len(self.swarm_pages) > 1:
                teams[page.session_key] = title or page.team_name
            else:
                teams.pop(page.session_key, None)
        return [(key, title, "") for key, title in teams.items()] + rows, active

    def sync_sessions(self):
        chat = self.chat_page
        blank = None if chat._session_title() else chat.active_session_id
        rows, active = self._session_rows()
        # Do not repeat the New chat action as an empty item in Sessions.
        self.session_label.setVisible(bool(rows))
        self.session_list.sync(rows, active, blank=blank)

    def _delete_swarm_session(self, key="swarm"):
        page = self._swarm_by_key(key)
        if page is None:
            from swarm_history import delete_saved_session
            revision = self.saved_swarm_revision if key == "swarm" else self.saved_swarms[key][1]
            delete_saved_session(revision, key)
        else:
            if page.engine.busy or page.outgoing_task:
                raise ValueError("Finish the current task before deleting this swarm.")
            page._session.delete_session()
            page.sheet.entrance.finish()
            page.sheet.clear_dismissal()
            page.sheet.desktop.dispose()
            if self.content_stack.currentWidget() is page:
                self.open_chat()
            if page._shared_dock and page.browser_dock.engine is page.engine:
                self._mount_tabs(False)
            page.shutdown()
            self.swarm_pages.remove(page)
            for team in self.swarm_pages:
                team.sheet.desktop.refresh_team_label()
            if self.swarm_chat is page:
                self.swarm_chat = self.swarm_pages[-1] if self.swarm_pages else None
                self.swarm_thinking_search = None
            if self._model_browser_composer is page:
                self._model_browser_composer = None
            self.content_stack.removeWidget(page)
            page.deleteLater()
            self.swarm_state_changed({"status": "idle"})
        if key == "swarm":
            self.saved_swarm_title = ""
            self.saved_swarm_revision = None
        self.saved_swarms.pop(key, None)
        self.sync_sessions()

    def confirm_session_delete(self, key):
        item = self.session_list._items.get(key)
        if (not item or not self.session_list.itemWidget(item).removable
                or not self.session_list.isEnabledTo(self.sidebar_details)):
            return
        swarm = key == "swarm" or key.startswith("swarm-")
        if not swarm and not self.new_chat_action.isEnabled():
            return
        team = self._swarm_by_key(key) if swarm else None
        if team and (team.engine.busy or team.outgoing_task):
            self.statusBar().showMessage("Stop the running swarm before deleting it.", 5000)
            return
        title = item.data(Qt.AccessibleTextRole)
        dialog = GlassDialog(self)
        dialog.setObjectName("DeleteSession")
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setWindowTitle("Delete Agent Swarm session?" if swarm else "Delete session?")
        dialog.setFixedWidth(min(402, self.screen().availableGeometry().width() - 24))
        body = dialog.backdrop_layout()
        body.setContentsMargins(22, 18, 22, 18)
        body.setSpacing(12)
        name = label("", "SectionTitle")
        name.setText(name.fontMetrics().elidedText(title, Qt.ElideRight, dialog.width() - 46))
        body.addWidget(name)
        detail = ("Delete this swarm’s history? Chat keeps its shared tabs." if key == "swarm" else
                  "Delete this swarm’s history and close its tabs?" if swarm else
                  "Delete this chat and its draft from this device?")
        body.addWidget(label(detail + " This can’t be undone.", wrap=True))
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.setDefault(True)
        cancel.clicked.connect(dialog.reject)
        buttons.addWidget(cancel)
        delete = QPushButton("Delete")
        delete.setObjectName("Primary")
        delete.setAutoDefault(False)
        buttons.addWidget(delete)
        body.addLayout(buttons)

        def apply_delete():
            try:
                current = self.session_list._items.get(key)
                if not current or current.data(Qt.AccessibleTextRole) != title:
                    raise ValueError("The session changed. Select it again.")
                if not self.session_list.isEnabledTo(self.sidebar_details):
                    raise ValueError("Wait for the current operation to finish.")
                if swarm:
                    self._delete_swarm_session(key)
                elif not self.chat_page.delete_session(key):
                    raise ValueError("The session is no longer available or is busy.")
            except (OSError, sqlite3.Error, ValueError) as exc:
                self.statusBar().showMessage(f"Could not delete the session. {exc}", 7000)
                dialog.reject()
                return
            dialog.accept()

        delete.clicked.connect(apply_delete)
        dialog.open()
        cancel.setFocus(Qt.OtherFocusReason)
        return dialog

    def _cancel_resume(self):
        self.preferred_name = ""
        if self._restart:
            self._restart.cancel_start()

    def _draft_during_startup(self):
        if not self.catalog_selection and self.chat_page.prompt.toPlainText():
            self._cancel_resume()

    def open_last_conversation(self):
        if self._restart and self.chat_page.session_history.enabled:
            import session_resume
            key = session_resume.read("active-swarm").get("team")
            if isinstance(key, str) and (key in self.saved_swarms or (key == "swarm" and self.saved_swarm_title)):
                self.open_session(key)
                return
        self.open_chat()

    def new_chat(self, *, origin=None):
        self._cancel_resume()
        if not self.new_chat_button.isEnabledTo(self.sidebar_details):
            return
        if not self.chat_page.tag:
            self.open_chat()
            self.show_model_browser()
            return
        floating = origin is not None or self._from_floating_window()
        desktop = self.chat_page.desktop
        if floating and desktop.mode == "icon":
            desktop.open()
        if self.chat_page.new_chat_session():
            self.session_search.clear()
            self.sync_sessions()
            if floating and not desktop.docked:
                desktop.ensure_icon(screen=origin)
                desktop.open()
                desktop.window.raise_()
                desktop.window.activateWindow()
            else:
                self.open_chat()
            self.chat_page.prompt.setFocus()

    def open_session(self, key):
        chat = self.chat_page
        if key == "swarm" or key in self.saved_swarms or self._swarm_by_key(key):
            self.session_search.clear()
            self.show_swarm(page=self._swarm_by_key(key) or self._create_swarm(key))
            return
        if not self.new_chat_action.isEnabled() or not self.session_list.isEnabledTo(self.sidebar_details):
            self.sync_sessions()
            return
        self._cancel_resume()
        identity = next((path for sid, _, path in chat.session_rows() if sid == key), None)
        if identity and identity != chat.model_identity():
            # Model names can be reused by another server or API profile.
            target = next((m for m in self.models if chat.model_identity(m, self.endpoint) == identity), None)
            if target is None:
                self.statusBar().showMessage("Reconnect this chat’s model to open the session.", 5000)
                self.sync_sessions()
                return
            self.select_sidebar_model(target["name"])
        if identity and chat.activate_session(key):
            self.session_search.clear()
            self.open_chat()
            chat.set_workspace_focus(False)
            chat.prompt.setFocus()
        self.sync_sessions()

    def show_sessions_menu(self):
        menu = self.sessions_menu
        menu.clear()
        self.populate_session_tools(menu, self.swarm_chat if self.swarm_chat is self.content_stack.currentWidget() else self.chat_page)
        rows, active = self._session_rows()
        if rows:
            menu.addSeparator()
        for key, title, _ in rows:
            text = menu.fontMetrics().elidedText(title, Qt.ElideRight, 260).replace("&", "&&")
            action = menu.addAction(text, lambda checked=False, sid=key: self.open_session(sid))
            action.setCheckable(True)
            action.setChecked(key == active)
        current = self.session_list._items.get(active)
        if current and self.session_list.itemWidget(current).removable:
            menu.addSeparator()
            menu.addAction("Delete current session…", lambda: self.confirm_session_delete(active))
        menu.popup(self.rail_sessions_button.mapToGlobal(self.rail_sessions_button.rect().topRight()))

    def settings_anchor(self):
        return self.rail_settings_button if self.rail_tools.isVisible() else self.settings_button

    def show_app_settings(self):
        button = self.settings_anchor()
        point = button.mapToGlobal(button.rect().topLeft())
        point.setY(point.y() - self.settings_menu.sizeHint().height() - 6)
        self.settings_menu.popup(point)

    def build_model_manager(self):
        self.model_dialog = GlassDialog(self)
        self.model_dialog.setWindowTitle("Manage models")
        self.model_dialog.resize(380, 460)
        body = self.model_dialog.backdrop_layout()
        body.setContentsMargins(14, 14, 14, 14)
        row = QHBoxLayout()
        self.model_count = label("Models", "SectionTitle")
        row.addWidget(self.model_count, 1)
        refresh = SidebarButton("Refresh models", "refresh")
        refresh.set_compact(True)
        refresh.setFixedSize(34, 32)
        refresh.clicked.connect(self.refresh_button.click)
        self.manager_refresh = refresh
        row.addWidget(refresh)
        body.addLayout(row)
        self.model_search = QLineEdit()
        self.model_search.setPlaceholderText("Find a model…")
        self.model_search.setAccessibleName("Find a model")
        self.model_search.setClearButtonEnabled(True)
        self.model_search.textChanged.connect(self.filter_models)
        body.addWidget(self.model_search)
        self.model_list = GlassSelectionList()
        self.model_list.setAccessibleName("Models")
        self.model_list.setAccessibleDescription("Click a model for actions, or drag to switch. Shift+F10 opens actions.")
        self.model_list.setSpacing(3)
        self.model_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.model_list.currentItemChanged.connect(self.selection_changed)
        self.row_actions = GlassMenu(self.model_list, lift=True)
        self._row_action_guards = {}
        self.model_list.model().modelAboutToBeReset.connect(self.row_actions.close)
        self.model_list.actions_requested.connect(self.show_model_actions)
        body.addWidget(self.model_list, 1)

    def show_model_manager(self):
        self.model_search.clear()
        self.model_dialog.show()
        self.model_dialog.raise_()
        self.model_dialog.activateWindow()
        self.model_search.setFocus(Qt.OtherFocusReason)
        if self.model_list.currentItem():
            self.model_list.scrollToItem(self.model_list.currentItem())

    def _account_model_menu(self, parent, composer):
        menu = AccountModelMenu(self.api_providers, parent)
        menu.saved.connect(lambda identifier: self.select_saved_provider(identifier, composer=composer))
        menu.manage_requested.connect(lambda: self.show_account_connection(composer=composer))
        menu.selection_error.connect(lambda message: self.statusBar().showMessage(message, 5000))
        return menu

    def show_chat_model_menu(self):
        if not self.models:
            self.show_model_browser(composer=self.chat_page)
            return
        menu = self.chat_model_menu
        menu.clear()
        groups = {"ChatGPT": [], "On this device": [], "Ollama": [], "Connections": []}
        for model in self.models:
            profile = model.get("api_profile", {})
            if profile.get("provider") == "chatgpt":
                group = "ChatGPT"
            elif model.get("backend") == "local":
                group = "On this device"
            elif model.get("backend") == "api":
                group = "Connections"
            else:
                group = "Ollama"
            groups[group].append(model)
        enabled = self.model_list.isEnabled()
        for group, models in groups.items():
            if not models:
                continue
            menu.add_group(group)
            for model in models:
                name = model["name"]
                menu.add_model(chat_model_title(model), lambda selected=name: self.select_sidebar_model(selected),
                               checked=name == self.selected_name, enabled=enabled, key=name)
            if group == "ChatGPT":
                menu.addMenu(self.chat_account_menu)
        menu.addSeparator()
        menu.add_command("Add model", lambda: self.show_model_browser(composer=self.chat_page),
                         enabled=enabled, icon="plus")
        menu.add_command("Manage models", self.show_model_manager, enabled=enabled, icon="manage")
        if not groups["ChatGPT"]:
            menu.add_command("Connect account…", lambda: self.show_account_connection(composer=self.chat_page),
                             enabled=self.connection_api_button.isEnabled(), icon="account")
        menu.open_at(self.chat_page.model_button)

    def show_model_actions(self, name, position):
        if name != self.selected_name or name not in self.model_items or self.model_items[name].isHidden():
            return
        menu = self.row_actions
        self._row_action_guards.clear()
        menu.clear()
        def add(title, callback, guard):
            def trigger():
                item = self.model_items.get(name)
                if (name == self.selected_name and item is not None and not item.isHidden()
                        and self.model_list.isEnabled() and guard()):
                    self.model_dialog.hide()
                    callback()
            action = menu.addAction(title, trigger)
            action.setEnabled(guard())
            self._row_action_guards[action] = guard
        add("Open chat", self.open_chat, lambda: True)
        if self.selected_tag().get("backend") != "api":
            add("Model insights", self.open_insights, self.insights_button.isEnabled)
            menu.addSeparator()
            add("Load", lambda: self.run_action("load"), self.load_button.isEnabled)
            add("Unload", lambda: self.run_action("unload"), self.unload_button.isEnabled)
        elif self.selected_tag().get("api_profile", {}).get("provider") == "chatgpt":
            add("Manage account…", self.show_account_connection, self.connection_api_button.isEnabled)
        else:
            add("Manage connection…", self.show_api_providers, self.connection_api_button.isEnabled)
        menu.popup(position)

    def select_sidebar_model(self, name):
        if not self.model_list.isEnabled() or name not in self.model_items:
            return
        self._cancel_resume()
        item = self.model_items[name]
        if item.isHidden():
            self.model_search.clear()
        self.model_list.setCurrentItem(item)

    def build_connection_popup(self):
        self.connection_dialog = GlassDialog(self, Qt.Popup)
        self.connection_dialog.setObjectName("ConnectionPopup")
        self.connection_dialog.setWindowTitle("Ollama server")
        self.connection_dialog.setFixedWidth(320)
        layout = QVBoxLayout(self.connection_dialog)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(9)
        self.local_connection_note = label("", "SmallMuted", True)
        layout.addWidget(self.local_connection_note)
        heading = QHBoxLayout()
        heading.addWidget(label("Ollama server", "SectionTitle"), 1)
        self.engine_version = label("Checking…", "SmallMuted")
        heading.addWidget(self.engine_version)
        layout.addLayout(heading)
        self.endpoint_edit = QLineEdit(self.endpoint)
        self.endpoint_edit.setAccessibleName("Ollama server address")
        self.endpoint_edit.setToolTip("Press Enter to connect to this Ollama server")
        self.endpoint_edit.returnPressed.connect(self.change_endpoint)
        layout.addWidget(self.endpoint_edit)
        self.sidebar_note = label("", "SmallMuted", True)
        self.sidebar_note.hide()
        layout.addWidget(self.sidebar_note)
        actions = QHBoxLayout()
        self.connection_api_button = QPushButton("API and CLI connections…")
        self.connection_api_button.setAutoDefault(False)
        self.connection_api_button.clicked.connect(self.open_api_from_connections)
        actions.addWidget(self.connection_api_button)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setAutoDefault(False)
        self.refresh_button.clicked.connect(self.refresh_all)
        actions.addWidget(self.refresh_button)
        layout.addLayout(actions)

    def open_api_from_connections(self):
        self.connection_dialog.hide()
        self.show_api_providers()

    def show_connection_settings(self):
        self.show_sidebar_popup(self.connection_dialog, self.settings_anchor())
        self.endpoint_edit.setFocus(Qt.OtherFocusReason)
        self.endpoint_edit.selectAll()

    def build_appearance_popup(self):
        self.appearance_dialog = AppearanceDialog(self)
        layout = QVBoxLayout(self.appearance_dialog)
        layout.setContentsMargins(17, 14, 17, 12)
        layout.setSpacing(0)
        header = QHBoxLayout()
        heading = QLabel("Theme")
        heading.setObjectName("AppearanceHeading")
        header.addWidget(heading)
        header.addStretch()
        self.appearance_preview = QPushButton("Preview…")
        self.appearance_preview.setObjectName("Quiet")
        self.appearance_preview.setAutoDefault(False)
        self.appearance_preview.setToolTip("Try themes and glass intensity in a full-size preview.")
        self.appearance_preview.clicked.connect(self.show_appearance_preview)
        header.addWidget(self.appearance_preview)
        layout.addLayout(header)
        layout.addSpacing(6)
        self.appearance_palette = PaletteTabs()
        self.theme_palette = self.appearance_palette
        layout.addWidget(self.appearance_palette)
        self.appearance_dialog.setFixedWidth(max(510, self.appearance_palette.sizeHint().width()+42))
        layout.addSpacing(10)
        divider = QFrame()
        divider.setObjectName("AppearanceDivider")
        divider.setFixedHeight(1)
        layout.addWidget(divider)
        layout.addSpacing(11)
        intensity_row = QHBoxLayout()
        intensity_row.addWidget(QLabel("Glass intensity"))
        intensity_row.addSpacing(16)
        self.appearance_intensity = GlassIntensityPicker()
        intensity_row.addWidget(self.appearance_intensity, 1)
        layout.addLayout(intensity_row)
        layout.addSpacing(10)
        self.appearance_motion = MotionSwitch()
        layout.addWidget(self.appearance_motion)
        self.theme_palette.currentChanged.connect(self.apply_appearance)
        self.appearance_intensity.valueChanged.connect(self.apply_appearance)
        self.appearance_motion.toggled.connect(self.apply_appearance)
        layout.addSpacing(10)
        self.all_workspaces = MotionSwitch()
        self.all_workspaces.setText("Show all workspaces")
        self.all_workspaces.setAccessibleName("Show all workspaces")
        self.all_workspaces.setToolTip("Keep all eight workspace tabs visible in the sidebar.")
        self.all_workspaces.setChecked(self.persist and self.settings.value("sidebar/showAll", False, type=bool))
        self.all_workspaces.toggled.connect(self.set_all_workspaces)
        layout.addWidget(self.all_workspaces)
        layout.addSpacing(10)
        self.detail_bar = QWidget()
        detail_row = QHBoxLayout(self.detail_bar)
        detail_row.setContentsMargins(0, 0, 0, 0)
        self.detail_choice = GlassChoiceBox()
        self.detail_choice.setAccessibleName("Interface detail")
        self.detail_choice.setToolTip("Choose how many controls appear. Change response measurements separately in Inspect.")
        for value, title in DETAIL_LEVELS:
            self.detail_choice.addItem(title, value)
        detail_label = QLabel("Interface detail")
        detail_label.setBuddy(self.detail_choice)
        detail_row.addWidget(detail_label, 1)
        detail_row.addWidget(self.detail_choice)
        layout.addWidget(self.detail_bar)
        self.detail_choice.currentIndexChanged.connect(lambda _: self.set_interface_detail(self.detail_choice.currentData()))

    def set_all_workspaces(self, visible):
        self.refresh_navigation_detail()
        if self.persist:
            self.settings.setValue("sidebar/showAll", visible)

    def show_sidebar_popup(self, popup, button):
        popup.adjustSize()
        anchor = button.mapToGlobal(button.rect().topLeft())
        screen = button.screen() or self.screen()
        bounds = screen.availableGeometry().adjusted(8, 8, -8, -8)
        x = min(anchor.x(), bounds.right() - popup.width() + 1)
        y = anchor.y() - popup.height() - 6
        if y < bounds.top():
            y = min(anchor.y() + button.height() + 6, bounds.bottom() - popup.height() + 1)
        popup.move(max(bounds.left(), x), max(bounds.top(), y))
        popup.show()

    def show_appearance(self):
        self.show_sidebar_popup(self.appearance_dialog, self.settings_anchor())
        self.theme_palette.setFocus(Qt.OtherFocusReason)

    def show_appearance_preview(self):
        self.appearance_dialog.close()
        dialog = AppearanceSetup(self, persist=self.persist)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.open()

    def apply_appearance(self, *_):
        theme().configure(palette=self.theme_palette.currentData(),
                          intensity=self.appearance_intensity.value()/100,
                          motion=self.appearance_motion.isChecked(),
                          persist=self.persist)

    def sync_appearance(self):
        state = theme()
        if self._sidebar_target is not None and (not state.motion or state.intensity <= 0):
            self._sidebar_animation.stop()
            self._finish_sidebar_settle()
        index = self.theme_palette.findData(state.palette_name)
        value = state.intensity*100
        with QSignalBlocker(self.theme_palette), QSignalBlocker(self.appearance_intensity), QSignalBlocker(self.appearance_motion):
            self.theme_palette.setCurrentIndex(index)
            self.appearance_intensity.setValue(value)
            self.appearance_motion.setChecked(state.motion)

    def show_about(self):
        dialog = GlassDialog(self)
        dialog.setWindowTitle("About DREN")
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setFixedWidth(460)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        heading = QHBoxLayout()
        heading.setSpacing(14)
        emblem = QLabel()
        emblem.setFixedSize(44, 44)
        emblem.setPixmap(QPixmap(str(ROOT / "assets/logo.png")).scaled(
            44, 44, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        heading.addWidget(emblem)
        title = QVBoxLayout()
        title.setSpacing(3)
        title.addWidget(label("DREN Model Insights", "SectionTitle"))
        title.addWidget(label("Version " + VERSION, "SmallMuted"))
        heading.addLayout(title, 1)
        layout.addLayout(heading)
        layout.addWidget(label("Copyright © 2026 DREN contributors", "SmallMuted"))
        layout.addWidget(label("GNU General Public License v3.0 only", "SectionTitle", True))
        layout.addWidget(label("You may use, modify and redistribute DREN under GPLv3, including commercially. "
                               "Distributed derivatives must follow GPLv3 and its source-code requirements.", wrap=True))
        layout.addWidget(label("DREN comes with no warranty, to the extent permitted by law.", "Muted", True))
        layout.addWidget(label("Third-party components retain their own license terms.", "SmallMuted", True))
        license_status = label("", "SmallMuted", True)
        license_status.hide()
        layout.addWidget(license_status)
        buttons = QHBoxLayout()
        view_license = QPushButton("View license")
        view_license.setObjectName("Quiet")
        def open_license():
            path = ROOT / "LICENSE"
            if not path.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                license_status.setText("The license could not be opened. It is included as LICENSE in the application folder.")
                license_status.show()
        view_license.clicked.connect(open_license)
        buttons.addWidget(view_license)
        buttons.addStretch()
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(dialog.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.about_dialog = dialog
        dialog.finished.connect(lambda _: setattr(self, "about_dialog", None))
        dialog.resize(dialog.width(), layout.heightForWidth(dialog.width()))
        dialog.open()

    def build_overview(self):
        page, layout = scroll_page()
        columns = QHBoxLayout()
        columns.setSpacing(14)
        identity, identity_layout = panel("Model identity")
        self.identity_panel = identity
        self.identity_table = facts_table()
        identity_layout.addWidget(self.identity_table)
        columns.addWidget(identity, 1)
        planning, planning_layout = panel("Memory planner", "Planning estimates, separate from the live allocation")
        self.planning_panel = planning
        controls = QHBoxLayout()
        context_label = QVBoxLayout()
        context_label.addWidget(label("Context tokens", "SmallMuted"))
        self.context_spin = QSpinBox()
        self.context_spin.setRange(256, 1048576)
        self.context_spin.setSingleStep(1024)
        self.context_spin.setGroupSeparatorShown(True)
        self.context_spin.setValue(4096)
        self.context_spin.valueChanged.connect(self.update_memory)
        context_label.addWidget(self.context_spin)
        controls.addLayout(context_label, 1)
        cache_label = QVBoxLayout()
        cache_label.addWidget(label("KV-cache type", "SmallMuted"))
        self.cache_combo = QComboBox()
        self.cache_combo.addItems(["F16", "Q8_0", "Q4_0"])
        self.cache_combo.currentTextChanged.connect(self.update_memory)
        cache_label.addWidget(self.cache_combo)
        controls.addLayout(cache_label)
        planning_layout.addLayout(controls)
        self.memory_bar = MemoryBar()
        planning_layout.addWidget(self.memory_bar)
        self.memory_facts = label("Waiting for model metadata", "", True)
        self.memory_facts.setMinimumHeight(68)
        planning_layout.addWidget(self.memory_facts)
        self.memory_verdict = label("", "", True)
        planning_layout.addWidget(self.memory_verdict)
        self.memory_note = label("Primary color: package-size weight proxy. Secondary color: estimated attention KV cache. "
                                 "Dashed line: currently available budget.\n"
                                 "Working buffers, recurrent states and backend overhead are additional. "
                                 "Cache-format support depends on the runtime.", "SmallMuted", True)
        planning_layout.addWidget(self.memory_note)
        columns.addWidget(planning, 1)
        layout.addLayout(columns)
        location, location_layout = panel("Stored model")
        self.stored_panel = location
        row = QHBoxLayout()
        self.blob_path = QLineEdit()
        self.blob_path.setReadOnly(True)
        self.open_folder = QPushButton("Open folder")
        self.open_folder.clicked.connect(self.open_model_folder)
        row.addWidget(self.blob_path, 1)
        row.addWidget(self.open_folder)
        location_layout.addLayout(row)
        self.digest_text = label("", "SmallMuted", True)
        location_layout.addWidget(self.digest_text)
        layout.addWidget(location)
        layout.addStretch()
        self.tabs.addTab(page, "Overview")

    def build_architecture(self):
        page, layout = scroll_page()
        box, inner = panel("Architecture")
        self.architecture_note = label("", "Muted", True)
        inner.addWidget(self.architecture_note)
        self.diagram = ArchitectureDiagram()
        inner.addWidget(self.diagram)
        layout.addWidget(box)
        details, details_layout = panel("Dimensions and attention")
        self.architecture_table = facts_table()
        self.architecture_table.setMinimumHeight(340)
        details_layout.addWidget(self.architecture_table)
        layout.addWidget(details)
        layout.addStretch()
        self.tabs.addTab(page, "Architecture")

    def build_tensors(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 15, 0, 0)
        search = QHBoxLayout()
        self.tensor_search = QLineEdit()
        self.tensor_search.setPlaceholderText("Filter tensors by name — e.g. blk.0, attn, vision…")
        self.tensor_type = QComboBox()
        self.tensor_type.addItem("All types")
        search.addWidget(self.tensor_search, 1)
        search.addWidget(self.tensor_type)
        copy = QPushButton("Copy selected")
        copy.clicked.connect(self.copy_tensor)
        search.addWidget(copy)
        self.inspect_tensor_button = QPushButton("Inspect values")
        self.inspect_tensor_button.clicked.connect(self.inspect_selected_tensor)
        search.addWidget(self.inspect_tensor_button)
        layout.addLayout(search)
        self.tensor_summary_label = label("", "SmallMuted", True)
        layout.addWidget(self.tensor_summary_label)
        self.tensor_model = TensorTableModel(self)
        self.tensor_proxy = TensorFilter(self)
        self.tensor_proxy.setSourceModel(self.tensor_model)
        self.tensor_view = QTableView()
        self.tensor_view.setModel(self.tensor_proxy)
        self.tensor_view.setAlternatingRowColors(True)
        self.tensor_view.setShowGrid(False)
        self.tensor_view.setSelectionBehavior(QTableView.SelectRows)
        self.tensor_view.setSelectionMode(QTableView.SingleSelection)
        self.tensor_view.setSortingEnabled(True)
        self.tensor_view.sortByColumn(0, Qt.AscendingOrder)
        self.tensor_view.verticalHeader().hide()
        self.tensor_view.verticalHeader().setDefaultSectionSize(30)
        self.tensor_view.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for column, width in ((1, 72), (2, 176), (3, 134), (4, 150)):
            self.tensor_view.setColumnWidth(column, width)
        layout.addWidget(self.tensor_view, 1)
        self.tensor_search.textChanged.connect(self.tensor_proxy.set_text)
        self.tensor_search.textChanged.connect(self.update_tensor_count)
        self.tensor_type.currentTextChanged.connect(self.tensor_proxy.set_type)
        self.tensor_type.currentTextChanged.connect(self.update_tensor_count)
        self.tensor_note = label("Dimensions use GGUF order. Payload estimates include quantization blocks, "
                                 "but exclude file headers and alignment.", "SmallMuted", True)
        layout.addWidget(self.tensor_note)
        self.tabs.addTab(page, "Tensors")

    def build_live(self):
        page, layout = scroll_page()
        mac = sys.platform == "darwin"
        self.gpu_title = label("Memory" if mac else "GPU telemetry", "SectionTitle")
        layout.addWidget(self.gpu_title)
        row = QHBoxLayout()
        row.setSpacing(12)
        titles = (("Physical RAM", "Est. available", "PyTorch tensors", "Metal driver") if mac else
                  ("VRAM used", "VRAM free", "GPU utilization", "GPU temperature"))
        self.gpu_cards = [MetricCard(title) for title in titles]
        for card in self.gpu_cards:
            row.addWidget(card, 1)
        layout.addLayout(row)
        charts = QHBoxLayout()
        memory_box, memory_layout = panel("Memory history")
        self.memory_chart = HistoryChart("Est. available" if mac else "GPU memory", "GiB", ACCENT)
        memory_layout.addWidget(self.memory_chart)
        charts.addWidget(memory_box, 1)
        utilization_box, utilization_layout = panel("Metal allocations" if mac else "Activity history")
        self.util_chart = (HistoryChart("PyTorch tensors", "GiB", VIOLET) if mac else
                           HistoryChart("GPU utilization", "%", VIOLET, 100))
        utilization_layout.addWidget(self.util_chart)
        charts.addWidget(utilization_box, 1)
        layout.addLayout(charts)
        self.system_note = label("", "Muted", True)
        layout.addWidget(self.system_note)
        self.local_runtime_note = label("Local checkpoint worker: not loaded", "Muted", True)
        layout.addWidget(self.local_runtime_note)
        running, running_layout = panel("Loaded Ollama models", "Actual allocations from /api/ps")
        self.running_note = label("Checking loaded models…", "Muted", True)
        running_layout.addWidget(self.running_note)
        self.running_table = QTableWidget(0, 6)
        self.running_table.setHorizontalHeaderLabels(["Model", "Loaded size", "GPU allocation", "GPU share", "Context", "Expires"])
        self.running_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.running_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.running_table.verticalHeader().hide()
        self.running_table.setShowGrid(False)
        self.running_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.running_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.running_table.setMinimumHeight(120)
        running_layout.addWidget(self.running_table)
        layout.addWidget(running)
        performance, performance_layout = panel("Measured performance", "A short, local 96-token generation test. Results belong to the selected model.")
        self.benchmark_note = label("No measurement yet. Measure speed loads the selected model with the planner's context "
                                    "and keeps it available for five minutes. Generated-token throughput excludes loading.", "Muted", True)
        performance_layout.addWidget(self.benchmark_note)
        self.benchmark_table = facts_table()
        self.benchmark_table.setMinimumHeight(210)
        performance_layout.addWidget(self.benchmark_table)
        layout.addWidget(performance)
        processes, processes_layout = panel("GPU processes", "Reported by NVIDIA; includes desktop and graphics applications")
        self.process_table = QTableWidget(0, 3)
        self.process_table.setHorizontalHeaderLabels(["Process", "PID", "GPU memory"])
        self.process_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.process_table.verticalHeader().hide()
        self.process_table.setShowGrid(False)
        self.process_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.process_table.setMinimumHeight(150)
        processes_layout.addWidget(self.process_table)
        layout.addWidget(processes)
        if mac:
            processes.hide()
        layout.addStretch()
        self.tabs.addTab(page, "Live")

    def build_configuration(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 15, 0, 0)
        layout.addWidget(label("Model-provided settings. The calling application can override generation options and messages.", "Muted", True))
        row = QHBoxLayout()
        self.config_choice = QComboBox()
        self.config_choice.addItems(["Generation parameters", "System prompt", "Chat template", "Modelfile", "License"])
        self.config_choice.currentTextChanged.connect(self.update_configuration)
        row.addWidget(self.config_choice, 1)
        copy = QPushButton("Copy text")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(self.config_text.toPlainText()))
        row.addWidget(copy)
        layout.addLayout(row)
        self.config_text = read_only()
        layout.addWidget(self.config_text, 1)
        self.tabs.addTab(page, "Prompts && settings")

    def build_raw(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 15, 0, 0)
        layout.addWidget(label("Compact JSON view. Long vocabulary and tensor arrays are summarized here; "
                               "Export JSON retains the full server response.", "Muted", True))
        self.raw_text = read_only()
        layout.addWidget(self.raw_text, 1)
        self.tabs.addTab(page, "Raw metadata")

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_zoom()
        theme().wake()
        if hasattr(self, "timer"):
            QTimer.singleShot(0, self.poll)

    def selected_tag(self):
        return next((model for model in self.models if model["name"] == self.selected_name), {})

    def selected_runtime(self):
        if self.selected_tag().get("backend") == "api":
            return None
        if self.selected_tag().get("backend") == "local":
            client = self.chat_page.local_client
            if client.runtime and client.model_path == self.selected_tag().get("path"):
                return {"size_vram": client.runtime.get("reserved_bytes"), "context_length": client.context,
                        "backend": "local"}
            return None
        if not self.runtime_fresh:
            return None
        return next((model for model in self.running_models
                     if model.get("name", model.get("model")) == self.selected_name), None)

    def cache_key(self, model):
        return (model.get("name", ""), model.get("digest", ""))

    def minimize_chat(self):
        page = self.chat_page
        dock = page.workspace_dock
        if not dock.tabs.count():
            dock.open_start()
        else:
            dock.show_workspace()
        page.set_workspace_focus(True)

    def open_sample_project(self):
        try:
            from orbit_project import open_project
            return open_project(self)
        except (ImportError, OSError) as error:
            QMessageBox.warning(self, "Orbit unavailable", str(error))

    def _add_session_menu(self, page):
        menu = page.attach_menu.addMenu("Sessions")
        menu.aboutToShow.connect(lambda: self._refresh_session_tools(menu, page))

    def _refresh_session_tools(self, menu, page):
        menu.clear()
        self.populate_session_tools(menu, page)
        if len(self.swarm_pages) > 1:
            menu.addSeparator()
            for other in self.swarm_pages:
                if page is not other:
                    caption = other.team_name
                    if other.session_title():
                        caption += " — " + other.session_title()
                    caption = menu.fontMetrics().elidedText(caption, Qt.ElideRight, 255)
                    menu.addAction(caption.replace("&", "&&"), lambda checked=False, p=other: self._visit_swarm(p))

    def populate_session_tools(self, menu, page):
        if menu.actions():
            menu.addSeparator()
        controller = self.chat_page.desktop if page is self.chat_page else page.sheet.desktop
        if controller.mode != "workspace" and not controller.docked:
            # KDE can change the active window when the menu closes. Keep
            # the originating display until this action finishes instead.
            screen = controller.window.screen()
            new_chat = menu.addAction("New chat", lambda: self.new_chat(origin=screen))
            new_chat.setEnabled(self.new_chat_action.isEnabled())
            menu.addAction("New swarm", lambda: self.new_swarm(origin=screen))
        else:
            menu.addAction(self.new_chat_action)
            menu.addAction(self.new_swarm_action)
        if page in self.swarm_pages:
            menu.addAction("Send task to swarm…", lambda: self.delegate_task(page))
            close = menu.addAction("Close swarm", lambda: self.close_swarm(page))
            close.setToolTip("Hide this swarm. Its tasks continue. Reopen it from Sessions.")

    def close_swarm(self, page):
        """Dismiss only this team's surfaces. Keep the live session in the sidebar."""
        if page not in self.swarm_pages:
            return
        page.explicit_session = True
        sheet = page.sheet
        sheet.icon_dismissed = True
        sheet.clear_dismissal()
        sheet.desktop.embed()
        if self.content_stack.currentWidget() is page:
            self.content_stack.setCurrentIndex(1)
            self.sync_navigation()
        self.sync_sessions()

    def delegate_task(self, page):
        from swarm_handoff import HandoffDialog
        if page not in self.swarm_pages:
            return
        if page.outgoing_task:
            self._visit_swarm(page.outgoing_task.target)
            return
        if page.handoff_dialog is None:
            page.handoff_dialog = HandoffDialog(self, page)
        page.handoff_dialog.open()
        page.handoff_dialog.raise_()
        return page.handoff_dialog

    def _visit_swarm(self, page):
        if page not in self.swarm_pages:
            return
        desktop = page.sheet.desktop
        if desktop.mode == "icon":
            desktop.open()
        if desktop.detached and not desktop.docked:
            desktop.window.raise_()
            desktop.window.activateWindow()
            page.focus_current_stage()
        else:
            self.show_swarm(page=page)
            self.activate()

    def _from_floating_window(self):
        from conversation_position import owner_minimized
        return owner_minimized(self) or any(
            desktop.mode != "workspace" and not desktop.docked and desktop.window.isActiveWindow()
            for desktop in (self.chat_page.desktop, *(p.sheet.desktop for p in self.swarm_pages)))

    def new_swarm(self, *, origin=None):
        from uuid import uuid4
        current = self.content_stack.currentWidget()
        floating = origin is not None or self._from_floating_window()
        if floating and origin is None:
            window = QApplication.activeWindow()
            if window and window is not self:
                origin = window.screen()
        key = ("swarm" if not self._swarm_by_key("swarm") and not self.saved_swarm_revision
               else "swarm-" + uuid4().hex)
        page = self._create_swarm(key)
        page.explicit_session = True
        self.session_search.clear()
        if floating:
            if not self.swarm_chat or current not in self.swarm_pages:
                self.swarm_chat = page
            self.update_swarm_models()
            page.sheet.desktop.ensure_icon(screen=origin)
            self._visit_swarm(page)
        else:
            self.show_swarm(page=page)
        self.sync_sessions()
        return page

    def _create_swarm(self, key):
        from swarm_view import SwarmChatPage
        from floating_conversation import FloatingConversation
        from swarm_account_tools import SwarmAccountTools
        from swarm_engine import SwarmPool
        from ai_tools import agent_command_context
        if self.swarm_pool is None:
            self.swarm_pool = SwarmPool()
        # The original conversation keeps its shared Chat workspace. Every
        # additional team owns its own tabs, editor, callbacks and grants.
        page = SwarmChatPage(self.endpoint, parent=self.content_stack,
                             model_in_use=self.ollama_model_in_use, chat_underlay=self.content_stack.widget(1),
                             sheet_settings=self.settings if self.persist else None,
                             shared_dock=self.chat_page.workspace_dock if key == "swarm" else None)
        self._swarm_sequence += 1
        page.session_key = page._session.key = key
        page.team_name = "Swarm " + str(self._swarm_sequence)
        page.explicit_session = key != "swarm"
        self.swarm_pages.append(page)
        page.engine.set_pool(self.swarm_pool)
        page.engine.waits.jobs = self._experiment_jobs
        page.sheet.desktop = FloatingConversation(self, page)
        page.sheet.desktop.title = page.team_name
        for team in self.swarm_pages:
            team.sheet.desktop.refresh_team_label()
        page.sheet.bubble.setAccessibleName(page.team_name)
        page.handoff_button.clicked.connect(lambda: self.delegate_task(page))
        self._add_session_menu(page)
        self._watch_zoom_wheel(page)
        page.branch_to_chat = lambda pairs: self.branch_swarm(pairs, page)
        page.memory_available = lambda: self.chat_page.auto_recall
        page.engine.memory_reader = partial(self._swarm_memory, page=page)
        page.sample_requested.connect(lambda: self._sample_swarm_memory(page))
        page.engine.account_tools = SwarmAccountTools(page, self.chat_page)
        tools = page.engine.tools
        tools.memory_available = page.memory_available
        tools.context_provider = self.chat_page.tool_context
        tools.command_provider = lambda: agent_command_context(self.chat_page)
        tools.weight_handler = self.chat_page.route_weight_tool
        tools.review_requested.connect(self.lab_controller.receive)
        self.content_stack.addWidget(page)
        page.set_interface_detail(self.interface_level)
        page.back_requested.connect(lambda: self.minimize_swarm(page))
        page.sheet.restore_requested.connect(lambda: self.show_swarm(page=page))
        page.session_changed.connect(self.sync_sessions)
        if self.persist:
            self.chat_page.history_toggled.connect(page.set_history_enabled)
            page.enable_session_history()
        self.chat_page.transcript.document().contentsChanged.connect(page.sheet.refresh_later)
        page.browse_models_requested.connect(lambda: self.show_model_browser(composer=page))
        page.account_menu = self._account_model_menu(page.model_menu, page)
        page.account_menu.setEnabled(self.connection_api_button.isEnabled())
        page.set_api_providers(self.api_providers)
        page.model.currentIndexChanged.connect(self.update_swarm_models)
        page.recheck_model.connect(self.retry_swarm_model_check)
        page.find_thinking_model.connect(self.find_swarm_thinking_model)
        page.engine.changed.connect(lambda state: self.swarm_state_changed(state, page))
        return page

    def _ensure_swarm(self):
        if self.swarm_chat is None:
            self.swarm_chat = self._create_swarm("swarm")
        return self.swarm_chat

    def show_swarm(self, *, from_composer=False, page=None):
        if from_composer and page is None:
            waiting = [p for p in self.swarm_pages if getattr(p, "activity", "") == "Needs you"]
            if waiting and self.swarm_chat not in waiting:
                page = waiting[0]
        if page is not None and page not in self.swarm_pages:
            return
        if page is not None and page is not self.swarm_chat:
            old = self.swarm_chat
            if old and self.content_stack.currentWidget() is old:
                self.content_stack.setCurrentIndex(1)
            self.swarm_chat = page
            self.swarm_thinking_search = None
        if self.swarm_chat:
            self.swarm_chat.sheet.icon_dismissed = False
        # Floating Chat can outlive the visible main window. Keep both drafts
        # in their own panels, without switching the workspace underneath.
        if from_composer and self.chat_page.desktop.detached and not self.chat_page.desktop.docked:
            page = self._ensure_swarm()
            desktop = page.sheet.desktop
            self.update_swarm_models()
            if desktop.docked or (desktop.mode == "workspace" and self.content_stack.currentWidget() is page
                                  and not self.isMinimized()):
                self.activate()
            else:
                desktop.ensure_icon()
                desktop.open()
                desktop.window.raise_()
                desktop.window.activateWindow()
            page.focus_current_stage()
            return
        if self.swarm_chat:
            self.swarm_chat.sheet.desktop.embed()
        if self.swarm_chat is not None and self.content_stack.currentWidget() is self.swarm_chat:
            self.swarm_chat.sheet.set_focused(False)
            self.swarm_chat.focus_current_stage()
            return
        if self.content_stack.currentIndex() != 1 or self.tabs.currentWidget() is not self.chat_page:
            self.open_chat()
        button = self.chat_page.swarm_origin()
        animate = from_composer and self.isAncestorOf(button) and button.isVisible() and theme().motion and theme().intensity
        if animate:
            start = button.mapTo(self, button.rect().center())
            previous = self.grab()
        self._ensure_swarm()
        self.content_stack.setCurrentWidget(self.swarm_chat)
        self._apply_zoom()
        self.sync_navigation()
        self.update_swarm_models()
        self.sync_gpu_controls()
        page = self.swarm_chat
        if page.sheet.focused:
            page.sheet.set_focused(False)
        page.focus_current_stage()
        self.sync_sessions()
        if animate:
            page.sheet.entrance.start(previous, start, self)

    def _mount_tabs(self, swarm):
        chat = self.chat_page
        dock = chat.workspace_dock
        page = self.swarm_chat if swarm and self.swarm_chat._shared_dock else None
        if dock.engine is (page.engine if page else None):
            return
        swarm = page is not None
        dock.set_conversation(page)
        visible = not dock.panel.isHidden()
        if swarm:
            sheet = page.sheet
            sheet.workspace.layout().addWidget(dock)
            dock.show()
            if sheet.work_open != visible:
                sheet.show_workspace(visible)
            page._workspace_focus(sheet.focused)
        else:
            chat.browser_splitter.addWidget(dock)
            chat._workspace_opened(visible)
            dock.focus_button.set_glyph("chat" if chat.workspace_focused else "expand")
            label = "Restore chat" if chat.workspace_focused else "Focus workspace"
            dock.focus_button.setAccessibleName(label)
            dock.focus_button.setToolTip(label)

    def sync_swarm_sheet(self, index):
        if self.swarm_chat is None:
            return
        self.sync_sessions()
        sheet = self.swarm_chat.sheet
        self._mount_tabs(self.content_stack.currentWidget() is self.swarm_chat)
        if self.content_stack.currentWidget() is self.swarm_chat:
            sheet.reveal()
        else:
            if index != 1:
                sheet.underlay.hide()
                sheet.clear_dismissal()
            if (self.swarm_chat.engine.busy or self.swarm_chat.session_title() or sheet.work_open
                    or sheet.bubble.parentWidget() is self.content_stack):
                sheet.float_over_chat()

    def branch_swarm(self, pairs, page=None):
        from reply_branch import branch_swarm_to_chat
        if branch_swarm_to_chat(self.chat_page, pairs):
            self.minimize_swarm(page)
        else:
            (page or self.swarm_chat)._image_error(self.chat_page.status.text())

    def minimize_swarm(self, page=None):
        page = page or self.swarm_chat
        if page is not self.swarm_chat:
            page.sheet.desktop.minimize()
            return
        self.content_stack.setCurrentIndex(1)
        page.sheet.float_over_chat()
        self.sync_navigation()
        prompt = self.chat_page.prompt
        (prompt if prompt.isVisible() and prompt.isEnabled() else self.chat_page.swarm_origin()).setFocus()

    def focusNextPrevChild(self, forward):
        page = getattr(self, "swarm_chat", None)
        if page is None or self.content_stack.currentWidget() is not page:
            return super().focusNextPrevChild(forward)
        # Chat stays painted behind the sheet. Skip its controls in either
        # direction, while keeping normal keyboard access to the sidebar.
        underlay = page.sheet.underlay
        seen = set()
        while super().focusNextPrevChild(forward):
            focused = QApplication.focusWidget()
            if focused is None or not (focused is underlay or underlay.isAncestorOf(focused)):
                return True
            if focused in seen:
                break
            seen.add(focused)
        page.back.setFocus()
        return True

    def ollama_model_in_use(self, model):
        client = self.chat_page.ollama_client
        return bool((client.busy and client.model_path == model) or
                    any(p.engine.busy and p.selected_model == (model, "") for p in self.swarm_pages) or
                    (self.live_panel and self.live_panel.model.busy and self.live_panel.model_name == model) or
                    (self.action and self.action["model"] == model))

    def retry_swarm_model_check(self):
        self.swarm_probe_error = None
        self.update_swarm_models()

    def _sample_swarm_memory(self, page=None):
        page = page or self.swarm_chat
        if self.closing or page is None:
            return
        if time() - self.hardware_data.get("timestamp", 0) > 3:
            self.hardware.refresh(False)
        if not page.selected_api_profile and not page.selected_local_path:
            if time() - (self.last_runtime or 0) > 3:
                self.client.request("runtime", "/api/ps")

    def _swarm_memory(self, name, path, mode, remote, *, page=None):
        from swarm_memory import model_input, snapshot
        data = dict(self.hardware_data)
        if not remote and mode != "auto":
            if path:
                from inference_placement import load_policy
                try:
                    data["native_policy"] = {**load_policy(), "mode": "hybrid" if mode == "mixed" else "gpu"}
                except (OSError, ValueError):
                    pass  # The native loader reports invalid saved device settings.
            else:
                data["ollama_gpu_layers"] = None if mode == "mixed" else 999
        return snapshot(data, model=None if remote else model_input(self, name, path, page=page),
                        local_path=path, remote=remote)

    def delegation_catalog(self):
        """Resolve worker routes even while Chat is busy and the sidebar is frozen."""
        yield from self.local_models
        page = self.chat_page
        active = self.cache_key(page.tag) if page.tag.get("backend", "ollama") == "ollama" else None
        for tag in self.remote_models:
            if (not isinstance(tag, dict) or not isinstance(tag.get("name"), str)
                    or tag.get("backend", "ollama") != "ollama"
                    or not isinstance(tag.get("digest", ""), str)):
                continue
            key = self.cache_key(tag)
            checks = (self.cache.get(key), self.swarm_checks.get(key),
                      page._model_details if key == active else None)
            records = [row for row in checks if isinstance(row, dict) and row] + [tag]
            capabilities = [row["capabilities"] for row in records if row.get("capabilities")]
            if any(not isinstance(c, list) or "completion" not in c for c in capabilities):
                continue
            caps = capabilities[0] if capabilities else ()
            worker = dict(tag)
            for field in ("remote_host", "remote_model"):
                values = [row[field] for row in records if row.get(field)]
                if any(not isinstance(value, str) or value != values[0] for value in values):
                    break  # Never guess between contradictory destinations.
                worker[field] = values[0] if values else None
            else:
                # A loopback Ollama endpoint can forward requests to cloud models.
                # A summary tag alone does not establish that its weights are local.
                worker["_unverified"] = len(records) == 1
                worker["tools_supported"] = "tools" in caps
                options = next((info for row in records if (info := ollama_thinking_options(row))), {})
                values = options.get("values", [])
                worker["thinking_required"] = values == [True]
                worker["thinking_supported"] = (any(v is True or isinstance(v, str) and v for v in values)
                                                if values else "thinking" in caps)
                yield worker
        # ProviderStore checks current profile membership and credentials separately.
        yield from (tag for tag in self.models if tag.get("backend") == "api")

    def update_swarm_models(self, *_):
        pages = getattr(self, "swarm_pages", None) or ([self.swarm_chat] if self.swarm_chat else [])
        if not pages:
            return
        keys, thinking, vision, verified = {}, [], [], set()
        thinking_options = {}
        parameter_counts = {}
        current_keys = set()
        for tag in self.remote_models:
            if not isinstance(tag, dict) or not isinstance(tag.get("name"), str):
                continue
            name = tag["name"]
            key = self.cache_key(tag)
            current_keys.add(key)
            details, probe = self.cache.get(key, {}), self.swarm_checks.get(key, {})
            if (name.endswith((":cloud", "-cloud")) or
                    any(record.get("remote_model") or record.get("remote_host") for record in (tag, details, probe))):
                continue
            caps = details.get("capabilities") or probe.get("capabilities") or tag.get("capabilities") or []
            if caps and "completion" not in caps:
                continue
            keys[name] = key
            for record in (details, probe, tag):
                info = record.get("model_info")
                count = info.get("general.parameter_count") if isinstance(info, dict) else None
                if type(count) is int and count > 0:
                    parameter_counts[name] = count
                    break
            if caps or key in self.cache or key in self.swarm_checks:
                verified.add(key)
            if "thinking" in caps:
                thinking.append(name)
            for record in (details, probe, tag):
                metadata = ollama_thinking_options(record)
                if isinstance(metadata, dict) and isinstance(metadata.get("values"), list) and metadata["values"]:
                    thinking_options[name] = metadata
                    break
            if "vision" in caps:
                vision.append(name)
        self.swarm_checks = {k: v for k, v in self.swarm_checks.items() if k in current_keys}
        checkpoints = [(tag["name"], tag["path"]) for tag in self.local_models
                       if tag.get("backend") == "local" and tag.get("name") and tag.get("path")]
        native_modes = {tag["path"]: tag["native_thinking_mode"] for tag in self.local_models
                        if tag.get("path") and tag.get("native_thinking_mode")}
        verified_names = {name for name,key in keys.items() if key in verified}
        for page in pages:
            page.private_model_check = verified_names.__contains__
            page.context_parameters = parameter_counts
            page.set_models(keys, thinking_models=thinking, vision_models=vision,
                                       local_models=checkpoints, native_thinking_modes=native_modes,
                                       thinking_options=thinking_options)
            name, local_path = page.selected_model
            selected = None if local_path else keys.get(name)
            if selected is None or selected in verified:
                page.set_model_check()
                continue
            if self.swarm_probe_error and self.swarm_probe_error[0] == selected:
                page.set_model_check(self.swarm_probe_error[1], retry=True)
                continue
            page.set_model_check("Checking this model’s Ollama capabilities…")
            if self.swarm_probe is None and (page.isVisible() or page.stages.isVisible()):
                self.swarm_probe = selected
                if not self.client.request("swarm-model", "/api/show", {"model": selected[0]}, 12000):
                    self.swarm_probe = None
                    self.swarm_probe_error = (selected, "The model check could not start.")
                    page.set_model_check(self.swarm_probe_error[1], retry=True)
        self.sync_gpu_controls()

    def find_swarm_thinking_model(self):
        page = self.sender() if self.sender() in self.swarm_pages else self.swarm_chat
        if self.swarm_thinking_search is not None or page is None:
            return
        choices = {page.model.itemData(i)[0] for i in range(page.model.count()) if not page.model.itemData(i)[1]}
        remaining = deque(self.cache_key(tag) for tag in self.remote_models if tag.get("name") in choices
                          and self.cache_key(tag) not in self.swarm_checks
                          and not (self.cache.get(self.cache_key(tag), {}).get("capabilities") or tag.get("capabilities")))
        self.swarm_thinking_search = {"page": page, "origin": page.selected_model, "remaining": remaining, "failed": False}
        self.advance_swarm_thinking_search()

    def advance_swarm_thinking_search(self):
        search = self.swarm_thinking_search
        page = (search or {}).get("page", self.swarm_chat)
        if (not search or page not in self.swarm_pages or page.engine.busy or not page.stages.isVisible()
                or page.stages.currentWidget() is not page.setup or page.selected_model != search["origin"]):
            self.swarm_thinking_search = None
            return
        if page.select_known_thinking_model():
            self.swarm_thinking_search = None
            self.statusBar().showMessage("Thinking model selected. Choose Continue to use it.", 6000)
            return
        if search["remaining"]:
            key = search["remaining"].popleft()
            search["pending"] = key
            self.statusBar().showMessage("Checking installed models for thinking support…", 6000)
            if self.client.request("swarm-thinking", "/api/show", {"model": key[0]}, 5000):
                return
            search["failed"] = True
        self.swarm_thinking_search = None
        message = ("Could not check every model. Select one to retry its capability check." if search["failed"] else
                   "No installed model reported a separate thinking stream.")
        self.statusBar().showMessage(message, 8000)

    def swarm_state_changed(self, state, page=None):
        if self.closing:
            return
        running = state["status"] == "running"
        button = self.chat_page.swarm_button
        caption = {"completed": "Finished", "failed": "Failed", "limited": "Limit reached",
                   "cancelled": "Stopped"}.get(state["status"], "")
        if running:
            roles = [step for step in state.get("steps", ()) if step["status"] == "running"]
            caption = "Working" if not roles else roles[0]["role"] if len(roles) == 1 else f"{len(roles)} working"
            review = state.get("command_review") or {}
            browser = state.get("browser_request") or {}
            if (state.get("pending_question") or review.get("status") == "pending" or state.get("image_review")
                    or browser.get("needs_approval") or browser.get("action") == "read_tab"):
                caption = "Needs you"
        if page is not None:
            page.sheet.bubble.set_activity(caption, running, caption in ("Needs you", "Failed", "Limit reached"))
            page.activity = caption if running else ""
            page.using_native = running and state.get("backend") == "local"
            page.using_local = page.using_native or (running and state.get("backend") != "api"
                                                     and loopback_endpoint(state.get("endpoint", "")))
        active = [p.activity for p in self.swarm_pages if getattr(p, "activity", "")]
        if active:
            caption = "Needs you" if "Needs you" in active else active[0] if len(active) == 1 else f"{len(active)} swarms working"
        if button.property("swarmActivity") != caption or running != bool(active):
            button.setProperty("swarmActivity", caption)
            button.setToolTip(f"Open Agent Swarm\n{caption}" if caption else "Open Agent Swarm")
            button.setAccessibleName(button.toolTip())
            button.set_emphasized(bool(active))
        native = any(getattr(p, "using_native", False) for p in self.swarm_pages)
        busy = any(getattr(p, "using_local", False) for p in self.swarm_pages)
        if self.local_swarm_active != busy or self.chat_page.native_swarm_busy != native:
            self.local_swarm_active = busy
            self.chat_page.native_swarm_busy = native
            self.chat_page.update_controls()
            self.sync_gpu_controls()
            self.update_actions()

    def api_providers_changed(self):
        self.apply_catalog(self.remote_models)
        if self.live_panel:
            self.live_panel.bind_chat_model()
        for page in self.swarm_pages:
            page.set_api_providers(self.api_providers)

    def show_api_providers(self):
        if self.chat_page.busy or self.workshop.busy or self.action:
            self.statusBar().showMessage("Finish the active operation before editing API connections.", 5000)
            return
        self.show_model_browser(api=True)

    def select_saved_provider(self, identifier, *, composer=None):
        # A floating composer can sit over the other conversation's workspace.
        target = self.content_stack.currentWidget() if composer is None else composer
        if target in self.swarm_pages:
            target.select_api_provider(identifier)
            return
        model = next((m for m in self.models if m.get("api_profile", {}).get("id") == identifier), None)
        if model:
            self.select_sidebar_model(model["name"])
            if composer is not self.chat_page or not self.chat_page.desktop.detached:
                self.open_chat()

    def show_account_connection(self, *, composer=None):
        if self.connection_api_button.isEnabled():
            self.show_model_browser(account=True, composer=composer)

    def prepare_model_browser(self):
        if self.model_browser is None:
            self.model_browser = ModelBrowser(self.endpoint, self, metadata_for=self.catalog_model_metadata,
                                              provider_store=self.api_providers)
            self.model_browser.set_interface_detail(self.interface_level)
            self.model_browser.installed.connect(self.model_installed)
            self.model_browser.api_saved.connect(
                lambda identifier: self.select_saved_provider(identifier, composer=self._model_browser_composer))
        self.update_browser_models()
        self.model_browser.set_hardware(self.hardware_data)
        self.model_browser.provider_editor.setEnabled(self.connection_api_button.isEnabled())
        self.model_browser.account_panel.setEnabled(self.connection_api_button.isEnabled())

    def show_model_browser(self, *, api=False, account=False, composer=None):
        self.prepare_model_browser()
        self._model_browser_composer = composer
        picker = self.model_browser
        page = picker.account_page if account else picker.api_page if api else picker.downloads_page
        picker.pages.setCurrentWidget(page)
        picker.show()
        picker.raise_()
        picker.activateWindow()

    def catalog_model_metadata(self, variant):
        digest = variant.get("manifest_digest")
        if not digest:
            return {}
        for tag in self.remote_models:
            if (isinstance(tag, dict) and tag.get("name") == variant["name"]
                    and str(tag.get("digest", "")).removeprefix("sha256:") == digest):
                return self.cache.get(self.cache_key(tag), {})
        return {}

    def show_model_fit_advisor(self):
        self.prepare_model_browser()
        self.model_browser.show_fit_advisor()

    def show_image_model_browser(self):
        self.show_model_browser()
        self.model_browser.show_image_models()

    def update_browser_models(self):
        if self.model_browser is not None:
            self.model_browser.set_local_installed({m["hub_repo"] for m in self.local_models if "hub_repo" in m} | self.hub_pipelines.keys())
            self.model_browser.set_installed(m["name"] for m in self.remote_models if isinstance(m, dict) and isinstance(m.get("name"), str))

    def model_installed(self, destination, name):
        if destination == "huggingface":
            self.refresh_image_models()
            if name in self.hub_pipelines:
                self.chat_page.tools_panel.select_installed_pipeline(name)
                self.update_browser_models()
                self.statusBar().showMessage(f"Installed {name} for Generate image in AI tools.", 6000)
                return
        if destination == "huggingface" or destination == self.endpoint.rstrip("/"):
            self.statusBar().showMessage(f"Installed {name}", 5000)
            self.refresh_all()

    def refresh_image_models(self):
        self.hub_pipelines = installed_pipelines()
        self.chat_page.tools_panel.set_installed_pipelines(self.hub_pipelines)

    def refresh_all(self):
        if self.closing:
            return
        try:
            self.local_models = local_catalog(self.local_path) if self.local_path is not None else []
            self.local_error = ""
        except (OSError, ValueError, TypeError) as error:
            self.local_models = []
            self.local_error = str(error)
        if self.local_path is not None:
            self.local_models.extend(installed_checkpoints())
        self.refresh_image_models()
        self.apply_catalog(self.remote_models)
        self.client.request("tags", "/api/tags")
        self.client.request("runtime", "/api/ps")
        self.client.request("version", "/api/version")
        self.last_tags = time()
        self.hardware.refresh(self.tabs.currentIndex() == 3)
        if self.selected_name:
            self.fetch_details(force=True)

    def poll(self):
        if self.closing or not self.isVisible() or self.isMinimized():
            return
        self.client.request("runtime", "/api/ps")
        if time()-self.last_tags >= 15:
            self.client.request("tags", "/api/tags")
            self.last_tags = time()
        detailed = (self.content_stack.currentWidget() is self.hardware_page or
                    (self.content_stack.currentIndex() == 1 and self.tabs.currentIndex() == 3))
        if detailed or time() - self.hardware_data.get("timestamp", 0) >= 15:
            self.hardware.refresh(detailed)

    def change_endpoint(self):
        value = self.endpoint_edit.text().strip().rstrip("/")
        url = QUrl(value)
        if url.scheme() not in ("http", "https") or not url.host() or url.userName() or url.password():
            self.statusBar().showMessage("Enter an HTTP(S) Ollama address, such as http://127.0.0.1:11434", 7000)
            return
        if self.action:
            self.statusBar().showMessage("Finish or cancel the current model operation before changing endpoints.", 6000)
            return
        if self.live_panel and value != self.endpoint:
            self.live_panel.close()
        self.client.close()
        self.client.deleteLater()
        self.endpoint = value
        self.version = ""
        self.swarm_probe = self.swarm_probe_error = None
        self.swarm_checks.clear()
        self.swarm_thinking_search = None
        for page in self.swarm_pages:
            page.set_endpoint(value)
            self.sync_gpu_controls()
        if self.model_browser is not None:
            self.model_browser.set_endpoint(value)
        self.client = OllamaClient(value, self)
        self.client.finished.connect(self.api_finished)
        self.cache.clear()
        self.detail_requests.clear()
        self.models = []
        self.remote_models = []
        self.research.refresh_models()
        self.running_models = []
        self.runtime_fresh = self.online = False
        self.model_list.clear()
        self.model_items.clear()
        self.model_widgets.clear()
        self.selected_name, self.payload = "", {}
        self.preferred_name = ""
        if self.content_stack.currentWidget() not in (self.chat_page.tools_panel, self.swarm_chat, self.hardware_page):
            self.content_stack.setCurrentIndex(0)
        self.empty_title.setText("Connecting to Ollama")
        self.empty_description.setText(value)
        self.update_connection()
        self.refresh_all()

    def api_finished(self, key, payload, error):
        if self.closing:
            return
        if key in ("tags", "runtime"):
            self.online = not bool(error)
            self.update_connection(error)
        if key == "tags":
            if error:
                self.sidebar_note.show()
                self.sidebar_note.setText("Ollama catalog unavailable. Local checkpoints remain available." if self.local_models
                                          else "Ollama catalog unavailable. Retrying.")
                if not self.models:
                    self.empty_title.setText("Ollama is unavailable")
                    self.empty_description.setText(error + "\n\nCheck the endpoint or start Ollama, then Refresh.")
                return
            self.remote_models = payload.get("models", [])
            self.apply_catalog(self.remote_models)
        elif key == "runtime":
            self.runtime_fresh = not bool(error)
            if not error:
                self.running_models = payload.get("models", [])
                self.last_runtime = time()
            self.update_runtime()
        elif key == "swarm-thinking":
            search = self.swarm_thinking_search
            if search is not None:
                candidate = search["pending"]
                if error or not isinstance(payload, dict):
                    search["failed"] = True
                elif candidate in {self.cache_key(tag) for tag in self.remote_models}:
                    self.swarm_checks[candidate] = {field: payload.get(field) for field in
                                                    ("capabilities", "remote_host", "remote_model")}
                    self.swarm_checks[candidate]["thinking"] = ollama_thinking_options(payload)
                    from swarm_memory import context_info
                    self.swarm_checks[candidate]["model_info"] = context_info(payload)
                    self.update_swarm_models()
                self.advance_swarm_thinking_search()
        elif key == "swarm-model":
            selected, self.swarm_probe = self.swarm_probe, None
            if selected is not None:
                if error:
                    self.swarm_probe_error = (selected, "Could not check the model. " + error)
                else:
                    self.swarm_probe_error = None
                    self.swarm_checks[selected] = {field: payload.get(field)
                        for field in ("capabilities", "remote_host", "remote_model")}
                    self.swarm_checks[selected]["thinking"] = ollama_thinking_options(payload)
                    from swarm_memory import context_info
                    self.swarm_checks[selected]["model_info"] = context_info(payload)
                self.update_swarm_models()
        elif key == "version":
            if not error:
                self.version = str(payload.get("version", ""))
                self.update_connection()
        elif key.startswith("details:"):
            model_key = self.detail_requests.pop(key, None)
            if model_key is None:
                return
            if not error:
                self.cache[model_key] = payload
                self.update_swarm_models()
            if model_key == self.cache_key(self.selected_tag()):
                if error:
                    self.banner.setText("Could not inspect this model: " + error)
                    self.banner.show()
                    self._set_activity("Refresh to retry loading metadata")
                else:
                    self.apply_details(payload)
            self.update_actions()
        elif key == "action":
            operation = self.action
            self.action = None
            self.cancel_button.hide()
            self.progress.hide()
            if operation is None:
                return
            name = operation["model"]
            if error:
                self._set_activity(f"{name}: {error}")
                if error != "Cancelled":
                    self.banner.setText("Model operation failed: " + error)
                    self.banner.show()
            else:
                if operation["kind"] == "benchmark":
                    result = {"timestamp": time(), "context": operation["context"],
                              "model": name, "digest": operation["digest"],
                              "metrics": speed_report(payload), "response": payload}
                    self.benchmarks[operation["cache_key"]] = result
                    self._set_activity(f"Measurement complete for {name}")
                    self.update_benchmark()
                else:
                    self._set_activity(f"{name}: " + ("loaded" if operation["kind"] == "load" else "unloaded"))
            self.client.request("runtime", "/api/ps")
            self.hardware.refresh(True)
            self.update_actions()

    def update_connection(self, error=""):
        self.engine_version.setText(self.version if self.online and self.version else ("Online" if self.online else "Offline"))
        self.engine_version.setToolTip(error or self.endpoint)
        self.update_actions()

    def apply_catalog(self, models):
        self.research.refresh_models()
        self.update_swarm_models()
        self.update_browser_models()
        incoming = self.local_models + [m for m in models if isinstance(m, dict) and isinstance(m.get("name"), str)]
        if hasattr(self, "workshop") and (self.workshop.busy or self.chat_page.busy):
            self.update_runtime()
            return
        count = len(self.local_models)
        self.local_connection_note.setText(f"{count} local checkpoint" + ("" if count == 1 else "s"))
        names = {m["name"] for m in incoming}
        for profile in self.api_providers.profiles():
            base = profile["name"]
            if profile["provider"] == "llamacpp":
                base += " (llama.cpp)"
            elif profile["provider"] in CLI_PROVIDERS:
                base += " (" + CLI_PROVIDERS[profile["provider"]][0] + ")"
            elif profile["provider"] != "chatgpt" and not base.casefold().endswith(" api"):
                base += " (API)"
            name = base
            number = 2
            while name in names:
                name = f"{base} ({number})"
                number += 1
            names.add(name)
            incoming.append({"name": name, "backend": "api", "api_profile": profile,
                             "digest": (profile["id"], profile["provider"], profile["base_url"], profile["model"],
                                        profile.get("protocol"), profile.get("auth"))})
        fingerprint = lambda values: [(m.get("name"), m.get("digest"), m.get("size"), m.get("modified_at")) for m in values]
        if self.model_items and fingerprint(incoming) == fingerprint(self.models):
            self.models = incoming
            self.update_runtime()
            return
        self.models = incoming
        preferred = self._restart.startup_model(incoming, self.endpoint) if self._restart else ""
        desired = preferred or self.preferred_name or self.selected_name
        self.model_list.blockSignals(True)
        self.model_list.clear()
        self.model_items.clear()
        self.model_widgets.clear()
        for model in self.models:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, model["name"])
            card = ModelListCard(model)
            card.set_interface_detail(self.interface_level)
            self.model_list.addItem(item)
            self.model_list.setItemWidget(item, card)
            item.setSizeHint(card.row_size_hint())
            self.model_items[model["name"]] = item
            self.model_widgets[model["name"]] = card
        self.model_list.blockSignals(False)
        self.model_count.setText(f"Models ({len(self.models)})")
        self.sidebar_note.clear()
        self.sidebar_note.hide()
        self.filter_models(self.model_search.text())
        if not self.models:
            self.selected_name, self.payload = "", {}
            tools_open = self.content_stack.currentWidget() is self.chat_page.tools_panel or (
                self.content_stack.currentIndex() == 1 and self.tabs.currentWidget() is self.chat_page
                and self.chat_page.response_panels.currentWidget() is self.chat_page.tools_panel)
            if self.chat_page.tag:
                self.chat_page.set_model({}, endpoint=self.endpoint)
                self.workshop.set_model({}, {})
            if tools_open:
                self.show_standalone_tools()
            elif (self.tabs.currentWidget() is not self.chat_page and
                  self.content_stack.currentWidget() not in (self.swarm_chat, self.hardware_page)):
                self.content_stack.setCurrentIndex(0)
            self.empty_title.setText("No chat models installed")
            self.empty_description.setText("Add a model to chat, or open AI tools to run tools directly.")
            self.update_actions()
            return
        selected = self.model_items.get(desired) or self.model_list.item(0)
        if desired in self.model_items:
            self.preferred_name = ""
        self.catalog_selection = True
        try:
            self.model_list.setCurrentItem(selected)
        finally:
            self.catalog_selection = False
        self.update_runtime()

    def filter_models(self, text):
        self.model_list.cancel_gesture()
        for name, item in self.model_items.items():
            item.setHidden(text.casefold() not in name.casefold())
        selected = self.model_items.get(self.selected_name)
        if selected is None or selected.isHidden():
            self.row_actions.close()

    def selection_changed(self, item, previous):
        if item is None:
            return
        name = item.data(Qt.UserRole)
        if self.selected_name != name:
            self.row_actions.close()
        if not self.catalog_selection:
            self._cancel_resume()
        key = self.cache_key(next((m for m in self.models if m["name"] == name), {}))
        self.selected_name = name
        tools = self.chat_page.tools_panel
        restore_tools = self.content_stack.currentWidget() is tools
        current_page = self.content_stack.currentWidget()
        keep_page = current_page in (self.swarm_chat, self.hardware_page)
        if self.content_stack.indexOf(tools) >= 0:
            self.content_stack.removeWidget(tools)
            self.chat_page.response_panels.insertTab(self._tools_tab_index, tools, "Tools")
            tools.policy_panel.show()
        self.chat_page.set_model(self.selected_tag(), self.cache.get(key) or self.swarm_checks.get(key), self.endpoint)
        if self.catalog_selection and self._restart:
            self._restart.reopen()
        self.workshop.set_model(self.selected_tag(), {})
        if not keep_page:
            self.content_stack.setCurrentIndex(1)
            self.sync_navigation()
        if restore_tools:
            self.tabs.setCurrentWidget(self.chat_page)
            self.chat_page.open_tools()
        self.model_title.setText(chat_model_title(self.selected_tag()) or name)
        if self.selected_tag().get("backend") == "api" and not keep_page:
            self.tabs.setCurrentWidget(self.chat_page)
        self.banner.hide()
        self.fetch_details()
        self.update_benchmark()
        self.update_actions()

    def _set_activity(self, text):
        self.activity.setText(text)
        chat_visible = self.tabs.currentWidget() in (self.chat_page, self.workshop)
        self.activity.setVisible(bool(text) and (not chat_visible or self.action is not None))

    def fetch_details(self, force=False):
        model = self.selected_tag()
        if not model:
            return
        model_key = self.cache_key(model)
        if model.get("backend") == "api":
            self.payload = {}
            self._set_activity("")
            self.model_ready.emit(model["name"])
            return
        if model_key in self.cache and not force:
            self.apply_details(self.cache[model_key])
            return
        if model.get("backend") == "local":
            try:
                payload = inspect_local(model["path"])
                self.cache[model_key] = payload
                self.apply_details(payload)
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.payload = {}
                self.banner.setText("Local checkpoint metadata could not be read: " + str(error))
                self.banner.show()
                self.update_actions()
            return
        if model_key not in self.cache:
            self.payload = {}
            self._set_activity("Loading model metadata")
            self.tensor_model.set_tensors([])
            self.raw_text.clear()
            self.config_text.clear()
            self.diagram.set_model({})
            self.architecture_note.setText("Reading model structure…")
            fill_facts(self.identity_table, [])
            fill_facts(self.architecture_table, [])
            self.blob_path.clear()
            self.digest_text.clear()
            self.open_folder.setEnabled(False)
            self.memory_facts.setText("Waiting for model metadata")
            self.memory_verdict.setText("")
            self.memory_bar.set_values(None, None, None, None)
            for card in self.cards:
                card.set_value("—", "Reading metadata")
        if model_key in self.detail_requests.values():
            return
        key = "details:" + str(time()) + ":" + self.selected_name
        self.detail_requests[key] = model_key
        self.client.request(key, "/api/show", {"model": self.selected_name, "verbose": True}, 20000)
        self.update_actions()

    def apply_details(self, payload):
        self.payload = payload
        specs = model_specs(payload)
        tag = self.selected_tag()
        self.banner.hide()
        if not self.action:
            self._set_activity("")
        self.cards[0].set_value(compact_number(specs["parameters"]), "")
        self.cards[0].setToolTip(f"{specs['parameters']:,} parameters" if specs["parameters"] else specs["parameter_label"])
        self.cards[1].set_value(human_bytes(tag.get("size")), "")
        self.cards[1].setToolTip("Model files on disk. Runtime memory is shown in Live.")
        self.cards[2].set_value(specs["layers"] or "—", "")
        self.cards[3].set_value(f"{specs['context']:,}" if specs["context"] else "—", "")
        self.cards[3].setToolTip("The model's declared context limit; available memory may limit usable context.")
        capability_names = {"completion": "Text", "vision": "Vision", "tools": "Tools", "thinking": "Thinking",
                            "insert": "Code insert", "embedding": "Embeddings"}
        info = payload.get("model_info") or {}
        fill_facts(self.identity_table, [
            ("Architecture", specs["architecture"]), ("File format", specs["format"].upper()),
            ("Capabilities", ", ".join(capability_names.get(value, value) for value in specs["capabilities"]) or "—"),
            ("Quantization", specs["quantization"]),
            ("Vocabulary entries", f"{specs['vocab']:,}" if specs["vocab"] else "—"),
            ("Tokenizer family", info.get("tokenizer.ggml.pre", "—")),
            ("Package modified", readable_date(tag.get("modified_at"))),
            ("License", info.get("general.license") or ("Apache 2.0" if "Apache License" in payload.get("license", "") else "See Prompts & settings")),
            ("Model ID", str(tag.get("digest", ""))[:16] or "—"),
        ])
        limit = min(1048576, specs["context"] or 262144)
        self.context_spin.setMaximum(max(256, limit))
        self.update_memory()
        blob = model_blob_path(payload)
        self.blob_path.setText(blob or "The backend did not report a local model-file path")
        self.open_folder.setEnabled(bool(blob and Path(blob).parent.is_dir()))
        self.digest_text.setText(("Metadata fingerprint (sizes / modification times): " if tag.get("backend") == "local"
                                 else "Full package digest: ") + str(tag.get("digest", "—")))
        self.tensor_note.setText(payload.get("inventory_note") or
                                 "Dimensions use GGUF order. Payload estimates include quantization blocks, but exclude file headers and alignment.")
        self.architecture_note.setText(architecture_description(specs))
        self.diagram.set_model(payload)
        kv = specs["kv_heads"]
        kv_label = (", ".join(str(v) for v in sorted(set(kv))) + " across layer types"
                    if isinstance(kv, list) else kv)
        fill_facts(self.architecture_table, [
            ("Hidden / embedding width", specs["hidden"]), ("Feed-forward intermediate", specs["ffn"]),
            ("Query heads", specs["heads"]), ("Key/value heads", kv_label),
            ("Explicit key dimension", specs["key_length"]), ("Explicit value dimension", specs["value_length"]),
            ("Vocabulary entries (incl. padding)", specs["vocab"]), ("RoPE frequency base", specs["rope_base"]),
            ("RMS normalization epsilon", specs["epsilon"]),
            ("Vision encoder blocks", specs["vision_layers"]), ("Vision hidden width", specs["vision_hidden"]),
            ("Expert count, if declared", specs["expert_count"]),
        ])
        tensors = payload.get("tensors") or []
        self.tensor_model.set_tensors(tensors)
        previous_type = self.tensor_type.currentText()
        self.tensor_type.blockSignals(True)
        self.tensor_type.clear()
        self.tensor_type.addItems(["All types"] + sorted({str(t.get("type", "Unknown")) for t in tensors}))
        self.tensor_type.setCurrentText(previous_type if self.tensor_type.findText(previous_type)>=0 else "All types")
        self.tensor_type.blockSignals(False)
        self.tensor_proxy.set_type(self.tensor_type.currentText())
        self.update_tensor_count()
        self.update_configuration()
        compact = {k: v for k, v in payload.items() if k not in ("license", "modelfile", "template", "system")}
        self.raw_text.setPlainText(json.dumps(compact_metadata(compact), indent=2, ensure_ascii=False))
        self.workshop.set_model(tag, payload)
        keep_tools = self.tabs.currentWidget() is self.chat_page and self.chat_page.response_panels.currentWidget() is self.chat_page.tools_panel
        self.chat_page.set_model(tag, payload, self.endpoint)
        if keep_tools:
            self.chat_page.open_tools()
        self.update_actions()
        self.model_ready.emit(self.selected_name)

    def update_tensor_count(self, *_):
        tensors = self.payload.get("tensors") or []
        counts, sizes, unknown = tensor_summary(tensors)
        types = ", ".join(f"{kind} {count:,}" for kind, count in sorted(counts.items()))
        self.tensor_summary_label.setText(f"{self.tensor_proxy.rowCount():,} / {len(tensors):,} tensors  {types}")

    def update_configuration(self, *_):
        keys = {"Generation parameters":"parameters", "System prompt":"system", "Chat template":"template", "Modelfile":"modelfile", "License":"license"}
        key = keys[self.config_choice.currentText()]
        value = self.payload.get(key)
        if not value:
            value = ("No model-specific sampling overrides were returned. Runtime defaults and per-request options apply."
                     if key == "parameters" else "No separate " + self.config_choice.currentText().lower() + " was returned by the backend.")
        self.config_text.setPlainText(str(value))

    def update_actions(self):
        if not hasattr(self, "load_button"):
            return
        for page in self.swarm_pages:
            page.update_unload_action()
        local = self.selected_tag().get("backend") == "local"
        busy = self.chat_page.busy if hasattr(self, "chat_page") else False
        busy = busy or (self.workshop.busy if hasattr(self, "workshop") else False)
        api = self.selected_tag().get("backend") == "api"
        self.insights_button.setEnabled(not api)
        self.insights_button.setToolTip("Model structure is available for local and Ollama models." if api else
                                       "Explore the model’s architecture, tensors, memory use and live telemetry.")
        available = not api and (self.online or local) and bool(self.selected_name) and self.action is None and not busy
        can_load = available and bool(self.payload) and not (local and self.chat_page.native_swarm_busy)
        self.load_button.setEnabled(can_load)
        self.unload_button.setEnabled(available and self.selected_runtime() is not None)
        self.benchmark_button.setEnabled(can_load)
        self.export_button.setEnabled(bool(self.payload))
        self.model_list.setEnabled(not busy)
        self.endpoint_edit.setEnabled(not busy)
        self.refresh_button.setEnabled(not busy)
        self.connection_api_button.setEnabled(not busy and not self.action)
        self.chat_account_menu.setEnabled(self.connection_api_button.isEnabled())
        for page in self.swarm_pages:
            if page.account_menu is not None:
                page.account_menu.setEnabled(self.connection_api_button.isEnabled())
        if self.row_actions.isVisible():
            for action, guard in self._row_action_guards.items():
                action.setEnabled(not busy and guard())
        can_switch = not (busy or self.action or self.chat_page.external_busy or
                          self.chat_page.pending is not None or self.chat_page.swarm_blocks_generation)
        self.session_list.setEnabled(can_switch or bool(self.swarm_pages))
        self.new_chat_button.setEnabled(can_switch)
        self.new_chat_action.setEnabled(can_switch)
        self.rail_sessions_button.setEnabled(can_switch)
        self.chat_page.model_button.setEnabled(can_switch)
        if self.model_browser is not None:
            self.model_browser.provider_editor.setEnabled(not busy and not self.action)
            self.model_browser.account_panel.setEnabled(not busy and not self.action)
        self.manager_refresh.setEnabled(not busy)
        self.fine_tune_button.setEnabled(not busy)
        self.workshop_button.setEnabled(not busy)
        self.experiments_button.setEnabled(not busy)
        self.inspect_tensor_button.setEnabled(local and bool(self.payload) and not busy)

    def update_runtime(self):
        self.update_hardware_runtime()
        names = {m.get("name", m.get("model")) for m in self.running_models} if self.runtime_fresh else set()
        for model in self.models:
            card = self.model_widgets.get(model["name"])
            if not card or model.get("backend") == "api":
                continue
            if model.get("backend") == "local":
                client = self.chat_page.local_client
                status = "Loaded" if client.runtime and client.model_path == model.get("path") else ""
                if hasattr(self, "workshop") and self.workshop.training.trainer.busy and self.workshop.training.active_model_path == model.get("path"):
                    status = "Training" if self.workshop.training.model_loaded else "Preparing training"
            elif self.runtime_fresh:
                status = "Loaded" if model["name"] in names else ""
            else:
                status = "Status unavailable"
            if card.set_runtime_status(status):
                self.model_items[model["name"]].setSizeHint(card.row_size_hint())
        if hasattr(self, "chat_page"):
            client = self.chat_page.local_client
            if self.chat_page.client.busy:
                self.preferred_name = ""
            worker_note = "Local checkpoint worker: " + client.state
            if client.runtime:
                if sys.platform == "darwin":
                    mode = client.runtime.get("placement", {}).get("mode")
                    if mode in ("mps", "cpu"):
                        worker_note += " on " + ("Apple Metal" if mode == "mps" else "CPU")
                worker_note += f" with a {client.context:,}-token context."
                if sys.platform != "darwin":
                    worker_note += (f" PyTorch allocated {human_bytes(client.runtime.get('allocated_bytes'))} "
                                    f"and reserved {human_bytes(client.runtime.get('reserved_bytes'))}.")
            self.local_runtime_note.setText(worker_note)
        if not self.runtime_fresh:
            self.running_note.setText("Runtime status is unavailable. Previously reported allocations may be stale.")
        elif not self.running_models:
            self.running_note.setText("No model is loaded. Your GPU can still be used by the desktop and other applications.")
        else:
            self.running_note.setText(f"Memory use for {len(self.running_models)} loaded model" + ("s" if len(self.running_models) != 1 else "") + " at "
                                      + datetime.fromtimestamp(self.last_runtime).strftime("%H:%M:%S"))
        self.running_table.setRowCount(len(self.running_models))
        for row, model in enumerate(self.running_models):
            size, vram = number(model.get("size")), number(model.get("size_vram"))
            share = min(100, max(0, vram / size * 100)) if size and vram is not None else None
            values = [model.get("name", model.get("model", "—")), human_bytes(model.get("size")),
                      human_bytes(model.get("size_vram")),
                      f"{share:.1f}%" if share is not None else "—",
                      f"{integer(model.get('context_length')):,}" if integer(model.get("context_length")) is not None else "—",
                      readable_date(model.get("expires_at"))]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if column == 3:
                    item.setToolTip("GPU allocation divided by the backend's reported loaded size; not a per-layer profiler.")
                self.running_table.setItem(row, column, item)
        self.running_table.resizeRowsToContents()
        self.update_memory()
        self.update_actions()

    def update_memory(self, *_):
        if not hasattr(self, "memory_bar"):
            return
        if not self.payload:
            self.memory_facts.setText("Waiting for model metadata")
            self.memory_verdict.setText("")
            self.memory_bar.set_values(None, None, None, None)
            return
        specs = model_specs(self.payload)
        weights = number(self.selected_tag().get("size"))
        cache = kv_estimate(self.payload, self.context_spin.value(), self.cache_combo.currentText())
        gpus = self.hardware_data.get("gpus", [])
        capacity = sum(g["memory_total"] for g in gpus if g.get("memory_total") is not None) or None
        free_values = [g["memory_free"] for g in gpus if g.get("memory_free") is not None]
        free = sum(free_values) if free_values else None
        runtime = self.selected_runtime()
        reusable = number(runtime.get("size_vram")) if runtime else 0
        unified = self.hardware_data.get("unified")
        if unified:
            memory = self.hardware_data.get("memory") or {}
            native = self.selected_tag().get("backend") == "local"
            local = native or loopback_endpoint(self.endpoint)
            capacity = number(memory.get("total")) if local else None
            free = number(memory.get("available")) if local else None
            # Keep remote allocations out of the local budget. Only credit
            # this model's weights, never the entire Metal driver footprint.
            if runtime and native:
                placement = self.chat_page.local_client.runtime.get("placement") or {}
                reusable = sum((placement.get("weight_bytes") or {}).values())
            elif runtime:
                reusable = number(runtime.get("size")) or reusable
            reusable = min(weights or 0, reusable or 0)
        budget = free + (reusable or 0) if free is not None else None
        if unified and capacity is not None and budget is not None:
            budget = min(budget, capacity)
        self.memory_bar.set_values(weights, cache, capacity, budget)
        total = weights + cache if weights is not None and cache is not None else None
        self.memory_facts.setText(f"Weight proxy: {human_bytes(weights)}\n"
                                  f"Attention KV estimate: {human_bytes(cache)}\n"
                                  f"Combined estimate: {human_bytes(total)}\n"
                                  f"Available model budget: {human_bytes(budget)}")
        if unified:
            detail = ("Estimated shared CPU and GPU memory, including reusable weights. " if local else
                      "Memory readings for the remote server are unavailable. ")
        elif runtime:
            detail = "Budget includes this model's current GPU allocation. "
        else:
            detail = "Budget is currently free NVIDIA VRAM. "
        if total is None:
            self.memory_verdict.setText("The model does not expose enough compatible metadata for a KV estimate.")
            self.memory_verdict.setStyleSheet("color: " + surface_colors(self.memory_verdict)["muted"])
        elif budget is None:
            self.memory_verdict.setText(("Memory" if unified else "GPU") + " budget unavailable. The model estimate remains visible.")
            self.memory_verdict.setStyleSheet("color: " + surface_colors(self.memory_verdict)["muted"])
        elif total > budget:
            self.memory_verdict.setText(
                "Exceeds estimated unified memory budget by " + human_bytes(total-budget) + ". Try a smaller context or model."
                if unified else "Exceeds current GPU budget by " + human_bytes(total-budget) + ". CPU offload or a smaller context may be needed.")
            self.memory_verdict.setStyleSheet("color: " + surface_colors(self.memory_verdict).get("warning", "#efb06a"))
        else:
            self.memory_verdict.setText("Estimated headroom: " + human_bytes(budget-total) + " before working buffers and other overhead.")
            self.memory_verdict.setStyleSheet("color: " + surface_colors(self.memory_verdict).get("success", GREEN))
        self.memory_bar.setToolTip(detail + ("Hybrid recurrent state is additional to attention KV." if specs["hybrid"] else "Allocation is an estimate, not a backend reservation."))

    def hardware_finished(self, data):
        self.hardware_data = data
        for page in self.swarm_pages:
            page.refresh_capacity()
        if self.hardware_page is not None and self.content_stack.currentWidget() is self.hardware_page:
            self.hardware_page.set_telemetry(data)
        if self.model_browser is not None and (self.model_browser.isVisible() or
                (self.model_browser.fit_advisor is not None and self.model_browser.fit_advisor.isVisible())):
            self.model_browser.set_hardware(data)
        gpus = data.get("gpus", [])
        memory = data.get("memory", {})
        if sys.platform == "darwin":
            self.gpu_title.setText("Unified memory" if data.get("unified") else "System memory")
            native = self.chat_page.local_client.runtime
            metal = native if native.get("placement", {}).get("mode") == "mps" else {}
            available = memory.get("available")
            allocated = metal.get("allocated_bytes")
            self.gpu_cards[0].set_value(human_bytes(memory.get("total")), human_bytes(memory.get("free")) + " free")
            self.gpu_cards[1].set_value(human_bytes(available), "Free and inactive pages")
            self.gpu_cards[2].set_value(human_bytes(allocated), "Native Chat on Metal")
            self.gpu_cards[3].set_value(human_bytes(metal.get("reserved_bytes")), "Includes tensor memory")
            self.hardware_history.append((data["timestamp"], available/GIB if available is not None else None,
                                          allocated/GIB if allocated is not None else None))
            if memory.get("total"):
                self.memory_chart.fixed_max = memory["total"]/GIB
            self.system_note.setText("Metal allocations are sampled when native Chat loads a model or finishes a reply.")
        elif not gpus:
            self.gpu_title.setText("GPU telemetry unavailable")
            self.gpu_title.setToolTip(data.get("error", "No NVIDIA device was reported"))
            for card in self.gpu_cards:
                card.set_value("—", "No current reading")
            self.hardware_history.append((time(), None, None))
        else:
            self.gpu_title.setText(", ".join(g["name"] for g in gpus))
            def aggregate(field):
                values = [g[field] for g in gpus if g.get(field) is not None]
                return sum(values) if len(values) == len(gpus) else None
            total = aggregate("memory_total")
            used = aggregate("memory_used")
            free = aggregate("memory_free")
            utilization_values = [g["utilization"] for g in gpus if g.get("utilization") is not None]
            utilization = sum(utilization_values)/len(utilization_values) if utilization_values else None
            temperatures = [g["temperature"] for g in gpus if g.get("temperature") is not None]
            temperature = max(temperatures) if temperatures else None
            self.gpu_cards[0].set_value(human_bytes(used), "of " + human_bytes(total))
            self.gpu_cards[1].set_value(human_bytes(free), "Available at this sample")
            self.gpu_cards[2].set_value(f"{utilization:.0f}%" if utilization is not None else "—", "All GPU activity, including desktop")
            power = aggregate("power")
            self.gpu_cards[3].set_value(f"{temperature:.0f}°C" if temperature is not None else "—", f"{power:.1f} W" if power is not None else "Power unavailable")
            self.hardware_history.append((data["timestamp"], used/GIB if used is not None else None, utilization))
            if total:
                self.memory_chart.fixed_max = total/GIB
        self.memory_chart.set_samples([(t, mem) for t, mem, util in self.hardware_history])
        self.util_chart.set_samples([(t, util) for t, mem, util in self.hardware_history])
        if sys.platform != "darwin":
            drivers = ", ".join(sorted({g.get("driver", "—") for g in gpus}))
            self.system_note.setText(f"System RAM available: {human_bytes(memory.get('available'))} / {human_bytes(memory.get('total'))}"
                                     + (f"\nNVIDIA driver {drivers}" if drivers else ""))
        processes = data.get("processes", [])
        if self.tabs.currentIndex() == 3:
            self.process_table.setRowCount(len(processes))
            for row, process in enumerate(processes):
                for column, value in enumerate((process["name"], process["pid"], human_bytes(process["memory"]))):
                    self.process_table.setItem(row, column, QTableWidgetItem(str(value)))
            self.process_table.resizeRowsToContents()
        self.update_memory()

    def tab_changed(self, index):
        if hasattr(self, "chat_page"):
            current = self.tabs.widget(index)
            chat_visible = current in (self.chat_page, getattr(self, "workshop", None))
            depth = detail_index(self.interface_level)
            # Chat and Workshop keep their pages and state, but are already
            # reachable through the sidebar. Only model views belong here.
            show_detail_tabs(self.tabs, (0, 0, 1, 1, 2, 3, 4, 4, 2), self.interface_level)
            self.metric_strip.setVisible(not chat_visible)
            for card in self.cards:
                card.setVisible(not chat_visible)
            self.activity.setVisible(bool(self.activity.text()) and (not chat_visible or self.action is not None))
            self.tabs.tabBar().setVisible(not chat_visible)
            self.model_heading.setVisible(not chat_visible)
            self.model_title.setVisible(current is not self.chat_page)
            for button in (self.load_button, self.unload_button, self.benchmark_button):
                button.setVisible(not chat_visible and (depth >= 1 or button is not self.benchmark_button))
            self.sync_navigation()
        if index == 3:
            self.hardware.refresh(True)
        if index == 2:
            self.update_tensor_count()

    def sync_navigation(self, *_):
        if not hasattr(self, "workshop"):
            return
        if self.swarm_chat is not None and self.content_stack.currentWidget() is self.swarm_chat:
            self.chat_button.setChecked(True)
            return
        if self.hardware_page is not None and self.content_stack.currentWidget() is self.hardware_page:
            self.hardware_button.setChecked(True)
            return
        current = self.tabs.currentWidget()
        if current is self.chat_page:
            selected = (self.tools_button if self.chat_page.response_panels.currentWidget()
                        is self.chat_page.tools_panel else self.chat_button)
        elif current is self.workshop:
            page = self.workshop.pages.currentWidget()
            selected = (self.fine_tune_button if page is self.workshop.training else
                        self.experiments_button if page is self.workshop.experiments else
                        self.workshop_button)
        else:
            selected = self.insights_button
        selected.setChecked(True)
        if selected._activity_state == 'complete':
            selected.set_activity('idle')

    def run_action(self, kind):
        if self.selected_tag().get("backend") == "api":
            return
        if self.workshop.busy or self.chat_page.busy:
            return
        if self.selected_tag().get("backend") == "local":
            if self.chat_page.client.busy or self.action or (kind != "unload" and self.chat_page.native_swarm_busy):
                return
            if kind == "load":
                self.chat_page.load()
            elif kind == "unload":
                self.chat_page.client.unload()
            elif kind == "benchmark":
                self.tabs.setCurrentWidget(self.chat_page)
                self.chat_page.benchmark()
            return
        if self.action or not self.selected_name or not self.online:
            return
        context = self.context_spin.value()
        payload = {"model": self.selected_name, "stream": False,
                   "keep_alive": 0 if kind == "unload" else "5m"}
        if kind != "unload":
            payload["options"] = {"num_ctx": context}
        if kind == "benchmark":
            payload["prompt"] = "Write a Python function that sums only positive numbers in a list. Return the code and a short explanation."
            payload["options"].update(num_predict=96, temperature=0, seed=1)
            if "thinking" in self.payload.get("capabilities", []):
                payload["think"] = False
            self.tabs.setCurrentIndex(3)
        self.action = {"kind": kind, "model": self.selected_name, "context": context,
                       "digest": self.selected_tag().get("digest"), "cache_key": self.cache_key(self.selected_tag())}
        self.banner.hide()
        self._set_activity({"load":"Loading", "unload":"Unloading", "benchmark":"Measuring"}[kind] + " " + self.selected_name + "…")
        self.progress.show()
        self.cancel_button.show()
        self.update_actions()
        self.client.request("action", "/api/generate", payload, 180000)

    def local_benchmark_finished(self, event):
        if event.get("cancelled"):
            return
        data = event["metrics"]
        metrics = {"generation_tps": data.get("tokens_per_second"), "prompt_tps": None,
                   "generated_tokens": data.get("output_tokens"), "prompt_tokens": data.get("input_tokens"),
                   "load_seconds": data.get("load_seconds"), "total_seconds": data.get("total_seconds")}
        self.benchmarks[self.cache_key(self.selected_tag())] = {
            "timestamp": time(), "context": data.get("context"), "model": event["model"],
            "metrics": metrics, "response": event,
        }
        self.update_benchmark()

    def open_local_hardware(self):
        if self.hardware_page is None:
            from local_hardware_view import LocalHardwarePage
            self.hardware_page = LocalHardwarePage(self.content_stack)
            self.content_stack.addWidget(self.hardware_page)
            self.hardware_page.set_interface_detail(self.interface_level)
            self.hardware_page.refresh_requested.connect(self.refresh_hardware_page)
        self.content_stack.setCurrentWidget(self.hardware_page)
        self.hardware_page.set_telemetry(self.hardware_data)
        self.update_hardware_runtime()
        if self.hardware_page.inventory_loaded:
            self.refresh_hardware_page()
        self.sync_navigation()
        self.activate()

    def refresh_hardware_page(self):
        self.hardware.refresh(True)
        self.client.request("runtime", "/api/ps")

    def update_hardware_runtime(self):
        if self.hardware_page is not None and self.content_stack.currentWidget() is self.hardware_page:
            self.hardware_page.set_runtime(self.chat_page.local_client.runtime, self.running_models,
                                           self.endpoint, self.runtime_fresh)

    def open_cybersecurity(self):
        self.show_swarm()
        self.swarm_chat.show_security_report()

    def open_chat(self):
        self.content_stack.setCurrentIndex(1)
        self.chat_page.show_conversation()
        self.tabs.setCurrentWidget(self.chat_page)
        if self.chat_page.response_panels.currentWidget() is self.chat_page.tools_panel:
            self.chat_page.response_panels.setCurrentIndex(1)
        self.sync_navigation()
        self.activate()

    def open_insights(self):
        if self.selected_tag().get("backend") == "api":
            self.open_chat()
            return
        self.content_stack.setCurrentIndex(1 if self.selected_name else 0)
        self.tabs.setCurrentIndex(0)
        self.sync_navigation()
        self.activate()

    def show_standalone_tools(self):
        tools = self.chat_page.tools_panel
        if self.content_stack.indexOf(tools) < 0:
            tabs = self.chat_page.response_panels
            self._tools_tab_index = tabs.indexOf(tools)
            tabs.removeTab(self._tools_tab_index)
            self.content_stack.addWidget(tools)
        tools.policy_panel.hide()
        self.content_stack.setCurrentWidget(tools)
        self.tools_button.setChecked(True)

    def open_tools(self):
        if not self.selected_name:
            self.show_standalone_tools()
            self.activate()
            return
        self.open_chat()
        self.chat_page.open_tools()

    def open_local_chat(self):
        self.content_stack.setCurrentIndex(1 if self.selected_name else 0)
        self.preferred_name = ""
        if self.chat_page.busy:
            self.tabs.setCurrentWidget(self.chat_page)
            self.activate()
            return
        local = next((m for m in self.models if m.get("backend") == "local"), None)
        if local:
            self.model_list.setCurrentItem(self.model_items[local["name"]])
            self.tabs.setCurrentWidget(self.chat_page)
        self.activate()

    def update_benchmark(self):
        if not hasattr(self, "benchmark_table"):
            return
        result = self.benchmarks.get(self.cache_key(self.selected_tag()))
        if not result:
            self.benchmark_table.setRowCount(0)
            self.benchmark_note.setText("No measurement yet. Measure speed loads the selected model with the planner's context "
                                        "and keeps it available for five minutes. Generated-token throughput excludes loading.")
            return
        metrics = result["metrics"]
        self.benchmark_note.setText("Measured " + datetime.fromtimestamp(result["timestamp"]).strftime("%H:%M:%S")
                                    + f" with a {result['context']:,}-token context and up to 96 generated tokens. This sample measures speed.")
        def rate(value):
            return f"{value:,.2f} tokens/s" if value is not None else "—"
        def seconds(value):
            return f"{value:,.3f} s" if value is not None else "—"
        fill_facts(self.benchmark_table, [
            ("Generation speed", rate(metrics["generation_tps"])),
            ("Prompt processing", rate(metrics["prompt_tps"])),
            ("Generated tokens", metrics["generated_tokens"]), ("Prompt tokens", metrics["prompt_tokens"]),
            ("Loading time", seconds(metrics["load_seconds"])), ("Total request", seconds(metrics["total_seconds"])),
        ])

    def open_weight_programming(self):
        self.content_stack.setCurrentIndex(1 if self.selected_name else 0)
        self.tabs.setCurrentWidget(self.workshop)
        self.workshop.pages.setCurrentWidget(self.workshop.weight_programming)
        self.sync_navigation()

    def open_workshop(self):
        self.open_local_chat()
        self.tabs.setCurrentWidget(self.workshop)
        self.workshop.pages.setCurrentIndex(0)
        self.sync_navigation()

    def review_memory_dataset(self, path):
        training = self.workshop.training
        if training.busy or training.queue_owned or training.validator.busy:
            self.chat_page.status.setText("Finish the current training or validation job before loading the prepared dataset.")
            return
        self.open_fine_tune()
        training.dataset.setText(path)
        training.validated_dataset = ""
        training.validate_dataset()

    def open_fine_tune(self):
        self.open_workshop()
        self.workshop.pages.setCurrentWidget(self.workshop.training)

    def open_experiments(self):
        self.open_workshop()
        self.workshop.pages.setCurrentWidget(self.workshop.experiments)

    def open_published_research(self):
        url = "https://drenlabs.github.io/#research"
        if not QDesktopServices.openUrl(QUrl(url)):
            QMessageBox.information(self, "Published research", f"Open {url} in your browser.")

    def inspect_selected_tensor(self):
        selected = self.tensor_view.currentIndex()
        if not selected.isValid() or self.selected_tag().get("backend") != "local":
            self.statusBar().showMessage("Select a local checkpoint tensor first.", 5000)
            return
        source = self.tensor_proxy.mapToSource(selected)
        tensor = self.tensor_model.rows[source.row()][0]
        self.tabs.setCurrentWidget(self.workshop)
        self.workshop.select_tensor(tensor["name"])

    def workshop_state_changed(self, busy):
        self.sync_gpu_controls()
        self.update_actions()
        if not busy:
            self.apply_catalog(self.remote_models)

    def _experiment_jobs(self):
        """Opaque liveness flags only. Waiting never shares logs or settings."""
        experiments = self.workshop.experiments
        if experiments.queue.busy:
            yield "queue"
        elif self.workshop.training.trainer.busy:
            yield "training"
        if experiments.comparison.active:
            yield "comparison"
        if experiments.builder.job.busy:
            yield "dataset"

    def sync_gpu_controls(self, *_):
        experiments = self.workshop.experiments
        training_busy = self.workshop.training.trainer.busy or experiments.gpu_busy
        reason = ("Adapter comparison is active" if experiments.comparison.active else
                  "Training queue is active" if experiments.queue.busy else "Training is active")
        assisting = bool(self.research.active_models)
        self.workshop.training.swarm_gpu_busy = self.local_swarm_active or assisting
        for page in self.swarm_pages:
            native = bool(page.selected_local_path)
            worker = self.chat_page.local_client
            notice = ""
            if (page.selected_model[0] and not page.selected_api_profile
                    and (native or loopback_endpoint(page.endpoint)) and (assisting or training_busy)):
                message = "A research assistant is using a local model" if assisting else reason
                notice = f"{message}. The local swarm can run when it finishes."
            elif native and worker.busy:
                notice = "Chat is using the local checkpoint. Wait for the operation to finish."
            elif native and worker.state == "ready":
                notice = "Chat has a checkpoint loaded. Open Model insights and choose Unload to start the swarm."
                if worker.runtime.get("revision"):
                    notice += " Unloading clears live weight edits."
            page.set_gpu_notice(notice)
        self.research.refresh_models()
        if training_busy or self.chat_page.training_active:
            self.chat_page.set_external_busy(training_busy, reason)
        self.workshop.training.update_controls()
        experiments.comparison.update_controls()
        experiments.queue_view.start_button.setEnabled(not self.workshop.training.swarm_gpu_busy)

    def export_document(self):
        return {"application": "DREN Model Insights", "version": VERSION,
                "exported_at": datetime.now().astimezone().isoformat(), "endpoint": self.endpoint,
                "model": self.selected_tag(), "inspection": self.payload,
                "runtime": {"fresh": self.runtime_fresh, "sampled_at": self.last_runtime, "models": self.running_models},
                "hardware": self.hardware_data,
                "benchmark": self.benchmarks.get(self.cache_key(self.selected_tag())),
                "chat": self.chat_page.export_document() if self.selected_tag() else None,
                "training_result": self.workshop.training.last_result}

    def export_json(self):
        if self.swarm_chat is not None and self.content_stack.currentWidget() is self.swarm_chat:
            self.swarm_chat.export.click()
            return
        if not self.payload:
            return
        filename = self.selected_name.replace(":", "-").replace("/", "-") + "-insights.json"
        path, _ = QFileDialog.getSaveFileName(self, "Export full model insights", str(Path.home()/"Documents"/filename), "JSON files (*.json)")
        if not path:
            return
        try:
            target = Path(path)
            if not target.suffix:
                target = target.with_suffix(".json")
            encoded = (json.dumps(self.export_document(), indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode("utf-8")
            output = QSaveFile(str(target))
            if not output.open(QIODevice.WriteOnly):
                raise OSError(output.errorString())
            if output.write(encoded) != len(encoded) or not output.commit():
                raise OSError(output.errorString())
            self.statusBar().showMessage("Exported full metadata to " + str(target), 10000)
        except (OSError, ValueError, UnicodeError) as error:
            QMessageBox.critical(self, "Export failed", str(error))

    def copy_tensor(self):
        selected = self.tensor_view.currentIndex()
        if selected.isValid():
            source = self.tensor_proxy.mapToSource(selected)
            tensor = self.tensor_model.rows[source.row()][0]
            QApplication.clipboard().setText(json.dumps(tensor, indent=2))
            self.statusBar().showMessage("Copied tensor metadata", 3500)

    def open_model_folder(self):
        blob = model_blob_path(self.payload)
        if blob:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(blob).parent)))

    def activate(self):
        # Navigation and launcher activation must preserve maximized/full-screen
        # state. Only remove minimization when bringing an existing window back.
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        if self.windowHandle():
            self.windowHandle().requestActivate()

    def closeEvent(self, event):
        self.workshop.experiments.queue.pause()
        if self.persist and self.workshop.training.trainer.busy and not self.closing:
            box = QMessageBox(self)
            box.setWindowTitle("Training is active")
            box.setText("A local training run is still active.")
            box.setInformativeText("Pause saves a resumable checkpoint at a step boundary. Cancel closes immediately and may discard unsaved steps.")
            keep = box.addButton("Keep open", QMessageBox.RejectRole)
            pause = box.addButton("Pause && close", QMessageBox.AcceptRole)
            pause.setEnabled(self.workshop.training.is_training)
            cancel = box.addButton("Cancel run & close", QMessageBox.DestructiveRole)
            box.setDefaultButton(keep)
            box.exec()
            if box.clickedButton() is pause and self.workshop.training.trainer.busy:
                self.close_after_training = True
                self.workshop.training.request_pause()
                event.ignore()
                return
            if box.clickedButton() is not cancel and box.clickedButton() is not pause:
                event.ignore()
                return
        self.closing = True
        self.chat_page.desktop.dispose()
        for page in self.swarm_pages:
            page.sheet.desktop.dispose()
        if self.live_panel:
            self.live_panel.close()
        if self._restart:
            import session_resume
            current = self.content_stack.currentWidget()
            if current in self.swarm_pages and self.chat_page.session_history.enabled:
                session_resume.write("active-swarm", {"team": current.session_key})
            else:
                session_resume.forget("active-swarm")
            self._restart.shutdown()
        self.research.close()
        for page in self.swarm_pages:
            page.shutdown()
        if self.model_browser is not None:
            self.model_browser.shutdown()
        self.lab_controller.close()
        self._cancel_sidebar_drag()
        self._sidebar_animation.stop()
        self._finish_sidebar_settle()
        self.timer.stop()
        if self.persist:
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("splitter", self.splitter.saveState())
            self.settings.setValue("sidebar/collapsed", self.sidebar_collapsed and not self._inspector_fold)
            self.settings.setValue("sidebar/expanded_width", self.sidebar_expanded_width)
            self.settings.setValue("endpoint", self.endpoint)
            self.settings.setValue("selected_model", self.selected_name)
            self.settings.setValue("insight_depth", self.chat_page.depth.currentIndex())
            self.settings.setValue("chat_profile", json.dumps(self.chat_page.effective_profile()))
            profiles = dict(self.chat_page.saved_profiles)
            profiles.update({key: value["profile"] for key, value in self.chat_page.model_sessions.items()})
            if self.chat_page.model_identity():
                profiles[self.chat_page.model_identity()] = self.chat_page.effective_profile()
            self.settings.setValue("chat_profiles", json.dumps(profiles))
        self.client.close()
        self.chat_page.close_clients()
        self.api_providers.account.close()
        self.workshop.close_jobs()
        self.hardware.close()
        super().closeEvent(event)

    def training_close_ready(self, busy):
        if not busy and self.close_after_training:
            self.close_after_training = False
            QTimer.singleShot(0, self.close)


def apply_theme(app):
    theme().apply()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint")
    parser.add_argument("--new-instance", action="store_true")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--chat", action="store_true", help="Open Chat & Insights for the selected model.")
    parser.add_argument("--live", action="store_true", help="Open the floating DREN Live assistant.")
    parser.add_argument("--toggle-live", action="store_true", help="Start or end the floating desktop session.")
    parser.add_argument("--connect-account", action="store_true", help="Open ChatGPT account connections.")
    parser.add_argument("--swarm", action="store_true", help="Open the Agent Swarm conversation.")
    parser.add_argument("--workshop", action="store_true", help="Open the native Model Workshop.")
    parser.add_argument("--fine-tune", action="store_true", help="Open the detailed local fine-tuning console.")
    parser.add_argument("--experiments", action="store_true", help="Open adapter comparison, dataset builder and run queue.")
    args = parser.parse_args()
    if args.toggle_live:
        args.live = True
    destination = next((name for name in ("experiments", "fine-tune", "workshop", "swarm", "connect-account", "live", "chat")
                        if getattr(args, name.replace("-", "_"))), "activate")
    if destination == "live" and args.toggle_live:
        destination = "toggle-live"
    from runtime_paths import set_taskbar_identity
    set_taskbar_identity(APP_ID)
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv[:1])
    app.setOrganizationName("DREN")
    app.setApplicationName("ModelInsightsPublic")
    app.setApplicationVersion(VERSION)
    app.setDesktopFileName(APP_ID)
    app.setWindowIcon(QIcon(str(ROOT/"assets/logo.png")))
    apply_theme(app)
    server = None
    if not args.new_instance:
        from runtime_paths import user_instance_id
        name = APP_ID + "." + user_instance_id() + ".v" + VERSION.replace(".", "_")
        client = QLocalSocket()
        client.connectToServer(name)
        if client.waitForConnected(200):
            client.write((destination + "\n").encode("ascii"))
            client.waitForBytesWritten(500)
            return 0
        QLocalServer.removeServer(name)
        server = QLocalServer(app)
        server.setSocketOptions(QLocalServer.UserAccessOption)
        if not server.listen(name):
            print("Could not register the desktop activation socket: " + server.errorString(), file=sys.stderr)
    choose_on_first_launch(live=args.live, automated=bool(args.screenshot))
    window = MainWindow(args.endpoint)
    if server is not None:
        def activate():
            socket = server.nextPendingConnection()
            if socket:
                def handle():
                    command = bytes(socket.readAll()).strip()
                    if command == b"experiments":
                        window.open_experiments()
                    elif command == b"fine-tune":
                        window.open_fine_tune()
                    elif command == b"workshop":
                        window.open_workshop()
                    elif command == b"chat":
                        window.open_chat()
                    elif command == b"live":
                        window.open_live()
                    elif command == b"toggle-live":
                        window.toggle_live()
                    elif command == b"connect-account":
                        window.open_chat()
                        window.show_account_connection()
                    elif command == b"swarm":
                        window.show_swarm()
                        window.activate()
                    else:
                        window.activate()
                    socket.disconnectFromServer()
                    socket.deleteLater()
                socket.readyRead.connect(handle)
                if socket.bytesAvailable():
                    handle()
        server.newConnection.connect(activate)
    if args.live:
        window.live_only = True
        QTimer.singleShot(0, window.open_live)
    else:
        window.show()
    if args.experiments:
        QTimer.singleShot(0, window.open_experiments)
    elif args.fine_tune:
        QTimer.singleShot(0, window.open_fine_tune)
    elif args.workshop:
        QTimer.singleShot(0, window.open_workshop)
    elif args.swarm:
        QTimer.singleShot(0, window.show_swarm)
    elif args.connect_account:
        QTimer.singleShot(0, window.open_chat)
        QTimer.singleShot(0, window.show_account_connection)
    elif args.chat:
        QTimer.singleShot(0, window.open_chat)
    elif destination == "activate" and not args.screenshot:
        QTimer.singleShot(0, window.open_last_conversation)
    if args.screenshot:
        captured = [False]
        def capture(name):
            if not captured[0]:
                captured[0] = True
                QTimer.singleShot(1200, lambda: window.grab().save(str(args.screenshot)))
        window.model_ready.connect(capture)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
