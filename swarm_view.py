# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""An embedded chat workspace for coordinating agents and following their work."""
from collections import Counter
from datetime import datetime, timezone
from html import escape
import hashlib
import json
import re
from time import monotonic

from PySide6.QtCore import QEvent, QIODevice, QSaveFile, QSignalBlocker, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtNetwork import QNetworkRequest
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHeaderView, QHBoxLayout,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QTreeWidget,
    QToolButton, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from access_confirm import confirm_full_access, access_warning
from device_tools import CONTEXT_TOOL_NAMES, named_device_request
from device_access import prepare_device
from access_catalog import AUTO_RESEARCH, local_options, registry_options
from ai_tools import TOOL_TITLES, WEB_TAB_TOOLS
from workspace_links import preview_mismatch, selected_reader, refers_to_tab, direct_preview_read, preview_question
from backend import OllamaClient, loopback_endpoint
from chat_controls import ChatModelMenu, chat_model_title
from glass_theme import GlassFrame, GlassHeader, scaled_px, surface_colors, theme
from question_card import QuestionCard
from goal_swarm import DEFAULT_AGENTS, DEFAULT_STEPS
from swarm_capacity import INT_MAX, calculate
from swarm_memory import snapshot as memory_snapshot
from swarm_capacity_view import CapacityPanel, capacity_summary
from interface_detail import detail_index
from model_controls import ModelControls
from persistent_status import PersistentStatus
from turn_activity import TurnActivity, team_tasks
from chat_activity import command_html, elapsed_label, profile_html, sleep_note, terminal_mark
from model_data import generation_rate
from motion_widgets import GlassTabBar
from popup_widgets import GlassChoiceBox, GlassDialog, GlassMenu
from search_tools import requested_web_query
from provider_settings import PROVIDERS, provider_route, requires_api_key
from session_activity import activity_store, show_session_activity
from swarm_timeline import paragraphs, render_activity
from reply_markup import reply_blocks
from swarm_browser import SwarmBrowserDock
from workspace_links import direct_tab_request, follow_workspace_link, linked_text, open_direct_web
from reply_selection import ReplySelection
from reply_context import passage_preview
from swarm_chat_widgets import GoalComposer, GoalTranscript, SwarmIconButton, swarm_icon
from swarm_access import CommandReview, OperatorCommandReview
from swarm_commands import display_argv
from swarm_engine import (
    MAX_TASK_BYTES, ROLE_INSTRUCTIONS, WORKFLOWS, ResearchOffer, SwarmCoordinator, is_terminal_method, requests_local_command,
    requires_fresh_preset_retry,
)
from swarm_images import ImageDraft, ImageReview, choose_images
from swarm_history import HISTORY_LIMIT, SwarmHistory, delegated_skip
from widgets import label, reply_speed_footer
from reply_actions import ReplyActions


def _local_capacity(model, endpoint, *, api=False, native=False):
    # The host queue guard still applies to all routes. Only local inference
    # has a device placement estimate that belongs in the interface.
    return not api and (native or (loopback_endpoint(endpoint)
                                   and not model.casefold().endswith((":cloud", "-cloud"))))


def command_progress(record, step):
    if any(row["agent"] == step["id"] and row["status"] == "pending" for row in record.get("question_history", ())):
        return "Waiting for your reply"
    image = record.get("image_review")
    if image and image["agent"] == step["id"]:
        return "Awaiting an image"
    browser = record.get("browser_request")
    if browser and browser["agent"] == step["id"]:
        if record.get("full_access"):
            return "Using browser tab"
        return "Opening a browser tab" if browser["action"] == "open_url" and not browser.get("needs_approval") else "Awaiting browser approval"
    review = record.get("command_review")
    if review and review["agent"] == step["id"]:
        return "Awaiting your approval" if review["status"] == "pending" else "Running command"
    return ""


def followup_kind(text):
    phrase = " ".join(text.casefold().split()).strip(" .!?")
    phrase = phrase.removeprefix("please ").removesuffix(" please")
    if re.fullmatch(r"(?:go )?(?:try(?: (?:it|that))?(?: again)?|retry(?: (?:it|that))?|do (?:it|that) again)(?: now)?", phrase):
        return "retry"
    if is_terminal_method(text):
        return "method"
    return ""


class SwarmChatPage(QWidget):
    sample_requested = Signal()
    session_changed = Signal()
    back_requested = Signal()
    browse_models_requested = Signal()
    recheck_model = Signal()
    find_thinking_model = Signal()

    def __init__(self, endpoint, parent=None, *, model_in_use=None, chat_underlay=None, sheet_settings=None,
                 shared_dock=None):
        super().__init__(parent)
        self.incoming_task = self.outgoing_task = self.handoff_dialog = None
        self.handoff_result = None
        self._shared_dock = shared_dock
        self.detail_index = 2
        self.security_dialog = None
        self.security_page = None
        self.security_findings = ()
        self._detail_level = "advanced"
        self.setAccessibleName("Agent Swarm")
        self.full_access_dialog = None
        self.full_access_choices = frozenset()
        self.private_model_check = None
        self.memory_available = lambda: False
        self.confirmed_model = ""
        self._confirmed_source = ""
        self._api_store = None
        self._resume_account_checked = False
        self._pending_account_grant = None
        self._local_review_preference = True
        self._api_profiles = {}
        self._credential_versions = {}
        self._quote_provider_ids = {}
        self._retry_quote_scope = None
        self._installed_identities = {}
        self.context_parameters = {}
        self._installed_choices = set()
        self._transcript_markup = ""
        self.endpoint = endpoint.rstrip("/")
        self.model_in_use = model_in_use
        self.unload_client = None
        self.engine = SwarmCoordinator(self)
        self.engine.selected_reader = lambda: selected_reader(self.browser_dock)
        self.command_review = None
        self.image_review = None
        self.vision_models = set()
        self.thinking_models = set()
        self.thinking_options = {}
        self.native_thinking_modes = {}
        self.role_items = {}
        self.model_notice = self.gpu_notice = ""
        self.can_recheck = False
        self.runs = []
        self.run_number = 0
        self.followup_boundary = 0
        self.blocked_command_draft = None
        self.shown_run = None
        self._collapsed_traces = set()
        self._expanded_receipts = set()
        self._expanded_research = set()
        self._memory_sample = None
        self.sample_clock = QTimer(self, interval=5000)
        self.sample_clock.timeout.connect(self._sample_capacity)
        self._reply_token = None
        self._reply_draft = None
        self.started = None
        self.clock = QTimer(self, interval=1000)
        self.clock.timeout.connect(self._tick)
        self.sheet = None
        if chat_underlay is not None:
            from swarm_sheet import SwarmSheet
            self.sheet = SwarmSheet(chat_underlay, self, settings=sheet_settings)
            container = QVBoxLayout(self)
            container.setContentsMargins(0, 0, 0, 0)
            container.addWidget(self.sheet)
            self.sheet.minimize_requested.connect(self.back_requested)
        self._session = SwarmHistory(self)
        self._build()
        self.goal.textChanged.connect(self._session.changed)
        self.engine.changed.connect(self._changed)
        self.engine.finished.connect(self._finished)
        self._update_controls()
        self._show_run()
        theme().zoom_changed.connect(self._refresh_zoom)

    def _refresh_zoom(self):
        self._transcript_markup = ""
        self._render_transcript(self._selected())
        if self._compact_conversation:
            self._layout_compact_conversation()

    def enable_session_history(self):
        self._session.load()

    def flush_session_history(self):
        self._session.flush()

    def set_history_enabled(self, enabled):
        self._session.set_enabled(enabled)

    def clear_session_history(self):
        self.reply_selection.clear()
        self.followup_boundary = self.run_number
        self.engine.clear_recall()
        self._session.clear()

    def session_title(self):
        return self._session.title()

    def _build(self):
        body = QVBoxLayout(self.sheet.surface if self.sheet else self)
        body.setContentsMargins(16, 10, 16, 12)
        body.setSpacing(8)
        header_surface = self.sheet.header if self.sheet else GlassHeader()
        header = header_surface.row
        if self.sheet:
            self.back = SwarmIconButton("chat", "Minimize swarm and return to Chat")
            self.back.setToolTip("Back to Chat (Esc)")
            self.back.clicked.connect(self.sheet.minimize)
        else:
            self.back = QPushButton("‹  Chat")
            self.back.setAccessibleName("Back to chat")
            self.back.setToolTip("Back to chat")
            self.back.setObjectName("Quiet")
            self.back.clicked.connect(self.back_requested)
            header.addWidget(self.back)
        mark = label("")
        mark.setFixedSize(30, 30)
        mark.setPixmap(swarm_icon().pixmap(30, 30))
        mark.setAttribute(Qt.WA_TransparentForMouseEvents)
        header.addWidget(mark)
        title = self.swarm_title = label("Agent Swarm", "SectionTitle")
        title.setAttribute(Qt.WA_TransparentForMouseEvents)
        header.addWidget(title, 1)
        if self.sheet:
            header.addStretch()
        self.history = GlassChoiceBox()
        self.history.setCursor(Qt.PointingHandCursor)
        self.history.setAccessibleName("Run history")
        self.history.setToolTip("Recent goals in this session")
        self.history.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.history.setMinimumContentsLength(4)
        self.history.setMaximumWidth(240)
        self.history.currentIndexChanged.connect(self._show_run)
        header.addWidget(self.history)
        if self.sheet:
            self.workspace_button = SwarmIconButton("workspace", "Files and browser")
            header.addWidget(self.workspace_button)
            header.addWidget(self.back)
        body.addWidget(header_surface)

        self.stages = QStackedWidget()
        body.addWidget(self.stages, 1)
        self.setup = QWidget()
        self.stages.addWidget(self.setup)
        setup_layout = QVBoxLayout(self.setup)
        setup_layout.addStretch(2)
        card = GlassFrame()
        card.setObjectName("Panel")
        card.setMaximumWidth(420)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        pick = QVBoxLayout(card)
        pick.setContentsMargins(24, 20, 24, 22)
        pick.setSpacing(10)
        pick_heading = QHBoxLayout()
        pick_heading.addWidget(label("Choose a model", "ModelTitle"), 1)
        self.browse = QPushButton("Add model")
        self.browse.setObjectName("Quiet")
        self.browse.clicked.connect(self.browse_models_requested)
        pick_heading.addWidget(self.browse)
        pick.addLayout(pick_heading)
        self.setup_hint = label("", "Muted", True)
        pick.addWidget(self.setup_hint)
        self.pick_thinking_model = QPushButton("Choose a thinking model…")
        self.pick_thinking_model.setObjectName("Quiet")
        self.pick_thinking_model.clicked.connect(self._choose_thinking_model)
        pick.addWidget(self.pick_thinking_model, 0, Qt.AlignLeft)
        self.model = GlassChoiceBox()
        self.model.setAccessibleName("Swarm model")
        self.model.setPlaceholderText("No installed models")
        self.model.setMinimumContentsLength(12)
        self.model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        pick.addWidget(self.model)
        choose = QHBoxLayout()
        self.resume = QPushButton("View conversation")
        self.resume.setObjectName("Quiet")
        self.resume.clicked.connect(self._resume_conversation)
        choose.addWidget(self.resume)
        choose.addStretch(1)
        self.confirm_model = QPushButton("Continue")
        self.confirm_model.setObjectName("Primary")
        self.confirm_model.clicked.connect(self._confirm_model)
        choose.addWidget(self.confirm_model)
        pick.addLayout(choose)
        centered = QHBoxLayout()
        centered.addStretch(1)
        centered.addWidget(card, 100)
        centered.addStretch(1)
        setup_layout.addLayout(centered)
        setup_layout.addStretch(3)

        self.conversation = QWidget()
        self.stages.addWidget(self.conversation)
        self.stages.setCurrentWidget(self.conversation)
        chat = QVBoxLayout(self.conversation)
        chat.setContentsMargins(0, 0, 0, 0)
        chat.setSpacing(6)
        self.reading = QStackedWidget()
        self.transcript = GoalTranscript()
        self.branch_to_chat = None
        self._reply_sources = []
        self.reply_actions = ReplyActions(self, self.transcript, self._reply_options, self._image_error)
        self.transcript.setObjectName("Transcript")
        self.transcript.setAccessibleName("Swarm conversation and live agent activity")
        self.transcript.setOpenLinks(False)
        self.transcript.setOpenExternalLinks(False)
        self.transcript.anchorClicked.connect(self._inspect_link)
        self.transcript.document().setDocumentMargin(12)
        self.reading.addWidget(self.transcript)
        if self.sheet:
            chat.addWidget(self.reading, 1)
            self._build_workspace()
        else:
            self.browser_dock = SwarmBrowserDock(self.engine, self.reading)
            chat.addWidget(self.browser_dock, 1)

        self.show_settings = SwarmIconButton("tune", "Goal settings")
        self.show_settings.setCheckable(True)
        self.show_settings.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.show_settings.setAccessibleName("Goal settings")
        self.show_settings.toggled.connect(self._toggle_run_settings)
        self.settings_box = GlassFrame()
        self.settings_box.setObjectName("Panel")
        settings = QGridLayout(self.settings_box)
        settings.setContentsMargins(12, 8, 12, 10)
        settings.setHorizontalSpacing(12)
        settings.setVerticalSpacing(2)
        self.pattern = GlassChoiceBox()
        self.pattern.addItem("Goal loop", "adaptive")
        self.pattern.addItem("Sequential", "sequential")
        self.pattern.addItem("Concurrent", "concurrent")
        self.context_policy = GlassChoiceBox()
        self.context_policy.addItem("Shared by default", False)
        self.context_policy.addItem("Isolate all workers", True)
        self.context_policy.setToolTip("Shared agents can see team notes. The delegating agent can isolate an assignment. "
                                       "Choose isolation to give every worker a fresh context.")
        self.previous_work = GlassChoiceBox()
        self.previous_work.addItem("Full conversation", "recent")
        self.previous_work.addItem("Use related goals", "related")
        self.previous_work.addItem("Current goal only", "off")
        self.previous_work.setToolTip(
            "Include this branch’s conversation with the same model and connection. "
            "When it no longer fits, keep recent messages and relevant excerpts. "
            "Current goal only starts fresh. Related goals searches recent answers on a local model.")
        self.agent_limit = QSpinBox()
        self.agent_limit.setRange(1, INT_MAX)
        self.agent_limit.setValue(DEFAULT_AGENTS)
        self.agent_limit.setToolTip("Maximum total agents in this run, including the lead.")
        self.step_limit = QSpinBox()
        self.step_limit.setRange(1, INT_MAX)
        self.step_limit.setValue(DEFAULT_STEPS)
        self.step_limit.setToolTip("Maximum model decisions across all agents in the run.")
        self.settings_columns = 0
        self.settings_fields = []
        self.adaptive_controls = []
        for title, control in (("Workflow", self.pattern), ("Previous work", self.previous_work),
                               ("Worker context", self.context_policy), ("Max agents", self.agent_limit),
                               ("Max turns", self.step_limit)):
            caption = label(title, "SmallMuted")
            caption.setBuddy(control)
            control.setAccessibleName(title)
            self.settings_fields.append((caption, control))
            if control not in (self.pattern, self.previous_work):
                self.adaptive_controls.extend((caption, control))

        self.thinking_panel = QWidget()
        self.reading.addWidget(self.thinking_panel)
        thoughts = QVBoxLayout(self.thinking_panel)
        thoughts.setContentsMargins(8, 4, 8, 4)
        thoughts_header = QHBoxLayout()
        thoughts_header.addWidget(label("Model thinking", "SectionTitle"), 1)
        self.thinking_role = GlassChoiceBox()
        self.thinking_role.setAccessibleName("Agent thinking to read")
        self.thinking_role.setMinimumContentsLength(8)
        self.thinking_role.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.thinking_role.currentIndexChanged.connect(self._show_thinking)
        thoughts_header.addWidget(self.thinking_role)
        thoughts.addLayout(thoughts_header)
        self.thinking_status = label("", "Muted", True)
        self.thinking_status.setTextFormat(Qt.PlainText)
        thoughts.addWidget(self.thinking_status)
        self.thinking_text = QPlainTextEdit()
        self.thinking_text.setAccessibleName("Model-emitted agent thinking")
        self.thinking_text.setReadOnly(True)
        self.thinking_text.setTabChangesFocus(True)
        self.thinking_text.setObjectName("SwarmOutput")
        thoughts.addWidget(self.thinking_text, 1)
        self.model_thinking = QCheckBox("Request thinking for the next run")
        self.model_thinking.setChecked(True)
        self.model_thinking.setToolTip("Ask the selected model to include its thinking.")
        self.model_thinking.toggled.connect(self._show_thinking)
        thoughts.addWidget(self.model_thinking)
        self.thinking_choose_model = QPushButton("Choose a thinking model…")
        self.thinking_choose_model.clicked.connect(self._choose_thinking_model)
        thoughts.addWidget(self.thinking_choose_model, 0, Qt.AlignLeft)
        self.thinking_space = QWidget()
        thoughts.addWidget(self.thinking_space, 1)

        self.inspector = QWidget()
        self.reading.addWidget(self.inspector)
        results = QVBoxLayout(self.inspector)
        results.setContentsMargins(0, 0, 0, 0)
        self.run_error = label("", "Muted", True)
        panes = self.agent_panes = QSplitter(Qt.Horizontal)
        panes.setChildrenCollapsible(False)
        self.roles = QTreeWidget()
        self.roles.setAccessibleName("Agent roles and progress")
        self.roles.setHeaderLabels(["Agent", "Progress"])
        self.roles.setRootIsDecorated(False)
        self.roles.setIndentation(15)
        self.roles.setUniformRowHeights(True)
        self.roles.setStyleSheet("QTreeWidget::item { padding: 6px 4px; }")
        self.roles.header().setSectionsClickable(False)
        self.roles.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.roles.setMinimumWidth(130)
        self.roles.currentItemChanged.connect(self._show_output)
        panes.addWidget(self.roles)
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(8, 0, 0, 0)
        output_header = QHBoxLayout()
        self.output_title = label("Agent output", "SectionTitle")
        output_header.addWidget(self.output_title, 1)
        self.assignment = QPushButton("Assignment")
        self.assignment.setCheckable(True)
        self.assignment.setAutoDefault(False)
        self.assignment.setAccessibleName("Show selected agent’s assignment")
        self.assignment.toggled.connect(self._show_output)
        output_header.addWidget(self.assignment)
        column.addLayout(output_header)
        self.agent_detail = label("", "SmallMuted", True)
        self.agent_detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        column.addWidget(self.agent_detail)
        self.output = QPlainTextEdit()
        self.output.setAccessibleName("Selected agent output")
        self.output.setReadOnly(True)
        self.output.setObjectName("SwarmOutput")
        self.output.setTabChangesFocus(True)
        column.addWidget(self.output, 1)
        panes.addWidget(right)
        panes.setSizes([210, 530])
        panes.setStretchFactor(1, 1)
        results.addWidget(panes, 1)

        self.view_pages = (self.transcript, self.inspector, self.thinking_panel)
        self.view_tabs = GlassTabBar()
        self.view_tabs.setAccessibleName("Swarm views")
        for title in ("Conversation", "Agents", "Thinking"):
            self.view_tabs.addTab(title)
        self.view_tabs.currentChanged.connect(self._view_changed)
        self.view_tabs.tabBarClicked.connect(lambda _: self.show_settings.setChecked(False))
        self._compact_conversation = False
        if self.sheet:
            self._floating_navigation = QHBoxLayout()
            self._floating_navigation.setSpacing(4)
            self._floating_navigation.addStretch()
            chat.insertLayout(0, self._floating_navigation)
            header.insertWidget(1, self.view_tabs)
            header.insertWidget(header.indexOf(self.workspace_button), self.show_settings)
            self.show_settings.setToolButtonStyle(Qt.ToolButtonIconOnly)
        else:
            navigation = QHBoxLayout()
            navigation.setContentsMargins(0, 0, 0, 0)
            navigation.setSpacing(4)
            navigation.addWidget(self.view_tabs)
            navigation.addStretch()
            navigation.addWidget(self.show_settings)
            chat.insertLayout(0, navigation)
        self.settings_page = QScrollArea()
        self.settings_page.setFrameShape(QScrollArea.NoFrame)
        self.settings_page.setWidgetResizable(True)
        settings_content = QWidget()
        settings_page_layout = QVBoxLayout(settings_content)
        settings_page_layout.setContentsMargins(0, 0, 0, 0)
        self.settings_heading = label("Next goal settings", "SectionTitle")
        settings_page_layout.addWidget(self.settings_heading)
        self.settings_help = label("The team shares a single turn budget. An agent can take several turns to finish a task.", "Muted", True)
        self.settings_help.hide()
        settings_page_layout.addWidget(self.settings_help)
        settings_page_layout.addWidget(self.settings_box)
        self.capacity_panel = CapacityPanel()
        self.capacity_panel.changed.connect(self.refresh_capacity)
        settings_page_layout.addWidget(self.capacity_panel)
        settings_page_layout.addStretch()
        self.settings_page.setWidget(settings_content)
        self.reading.addWidget(self.settings_page)

        activity = QHBoxLayout()
        self.latest_run = QPushButton("Live run")
        self.latest_run.setObjectName("Quiet")
        self.latest_run.setToolTip("Return to the active goal")
        self.latest_run.clicked.connect(self._open_question)
        activity.addWidget(self.latest_run)
        activity.addStretch()
        self.view_question = QPushButton("View question")
        self.view_question.clicked.connect(self._open_question)
        self.view_question.hide()
        activity.addWidget(self.view_question)
        self.unload = QPushButton("Unload model")
        self.unload.setObjectName("Quiet")
        self.unload.clicked.connect(self._unload)
        self.retry = QPushButton("Retry run")
        self.retry.clicked.connect(self._retry)
        self.copy = QPushButton("Copy output")
        self.copy.clicked.connect(self._copy)
        self.export = QPushButton("Export run…")
        self.export.clicked.connect(self._export)
        actions = QHBoxLayout()
        actions.addStretch()
        for control in (self.unload, self.copy, self.export):
            actions.addWidget(control)
        results.addLayout(actions)
        activity.addWidget(self.retry)

        chat.addLayout(activity)
        chat.addWidget(self.run_error)
        self.hint = label("", "Muted", True)
        chat.addWidget(self.hint)
        self.notice = label("", "Muted", True)
        self.notice.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.notice.hide()
        chat.addWidget(self.notice)
        self.review_slot = QVBoxLayout()
        self.review_slot.setContentsMargins(0, 0, 0, 0)
        chat.addLayout(self.review_slot)
        self.question_card = QuestionCard()
        self.question_card.answered.connect(self._answer_choice)
        self.question_card.custom_answer.connect(self._answer_choice)
        chat.addWidget(self.question_card)
        self.handoff_button = QPushButton()
        self.handoff_button.setObjectName("Quiet")
        self.handoff_button.hide()
        chat.addWidget(self.handoff_button)
        engine = self.engine
        self.turn_activity = TurnActivity(engine.waits, lambda: team_tasks(engine),
                                          lambda role: engine._steps.get(role, {}).get("role", role))
        chat.addWidget(self.turn_activity)
        engine.tools.runner.busy_changed.connect(self.turn_activity.refresh)
        engine.progress.connect(self.turn_activity.progress)
        self.persistent_status = PersistentStatus()
        chat.addWidget(self.persistent_status, 0, Qt.AlignHCenter)
        composer = self.composer_group = GlassFrame()
        composer.setObjectName("ComposerGroup")
        compose = QVBoxLayout(composer)
        compose.setContentsMargins(12, 7, 12, 9)
        compose.setSpacing(3)
        self.report_chip = QPushButton()
        self.report_chip.setObjectName("Quiet")
        self.report_chip.setToolTip("Remove report from this goal")
        self.report_chip.clicked.connect(self._remove_report)
        self.report_chip.hide()
        compose.addWidget(self.report_chip, 0, Qt.AlignLeft)
        self.goal = GoalComposer()
        self.goal.setObjectName("Composer")
        self.goal.setAccessibleName("Goal")
        self.goal.setPlaceholderText("Give your agents a new goal…")
        self.goal.setToolTip("Press Enter to send or Shift+Enter for a new line")
        self.goal.setAccessibleDescription("Enter sends the goal. Shift and Enter adds a new line.")
        self.goal.setTabChangesFocus(True)
        self.goal.setMinimumHeight(40)
        self.goal.setMaximumHeight(66)
        self.goal.textChanged.connect(self._update_controls)
        self._selection_scope = None
        self.reply_selection = ReplySelection(self.transcript, self.goal, available=lambda:
                                              not self.engine.busy and not self.security_findings)
        self.reply_selection.changed.connect(self._selection_changed)
        self.transcript.setContextMenuPolicy(Qt.CustomContextMenu)
        self.transcript.customContextMenuRequested.connect(self._selection_menu)
        compose.addWidget(self.reply_selection)
        compose.addWidget(self.goal)
        self.image_draft = ImageDraft(composer)
        self.image_draft.changed.connect(self._update_controls)
        self.image_draft.error.connect(self._image_error)
        compose.addWidget(self.image_draft)
        send_row = self.send_row = QHBoxLayout()
        send_row.setSpacing(6)
        self.attach_button = SwarmIconButton("plus", "Attachments and tools", parent=composer)
        self.attach_button.setPopupMode(QToolButton.InstantPopup)
        self.attach_menu = GlassMenu(self.attach_button, anchored=True)
        self.attach_menu.setToolTipsVisible(True)
        self.attach_image = self.attach_menu.addAction(
            "Attach images…", lambda: choose_images(self, self.image_draft.add, several=True))
        self.attach_menu.addAction("Open files…", self.browser_dock.choose_files)
        from plugin_panel import show_plugins
        self.plugins_action = self.attach_menu.addAction("Plugins", lambda: show_plugins(self, swarm=True))
        self.browser_dock.file_selection_requested.connect(self._quote_selection)
        self.engine.tools.tab_handler = self._propose_tab
        self.engine.tools.access_current = self._run_access_current
        # Resuming is another model request, even without tools or Full access.
        self.engine.wait_scope = lambda: (self._session.key, self._quote_scope())
        self.engine.tools.device_handler = self._prepare_device
        if not self._shared_dock:
            self.browser_dock.browser_authorized = self._browser_authorized
        self.skill_action = self.attach_menu.addAction("Add skill…", self._import_skill)
        self.report_action = self.attach_menu.addAction("Security report…", self.show_security_report)
        self.browser_action = self.attach_menu.addAction("Browser")
        if self.sheet:
            self.browser_action.triggered.connect(lambda: self.browser_dock.set_browser_visible(True))
        else:
            self.browser_action.setCheckable(True)
            self.browser_action.triggered.connect(self.browser_dock.set_browser_visible)
            self.browser_dock.visibility_changed.connect(self.browser_action.setChecked)
        self.browser_action.setToolTip("Show the local browser shared with this swarm")
        self.attach_menu.addAction("Session commands…", lambda: show_session_activity(self))
        self.stop_action = self.attach_menu.addAction("Stop swarm", self.engine.stop)
        self.attach_button.setMenu(self.attach_menu)
        send_row.addWidget(self.attach_button)
        self.change_model = self.model_controls = ModelControls(composer)
        self.change_model.setAccessibleName("Choose swarm model")
        self.model_menu = ChatModelMenu(self.change_model)
        self.account_menu = None
        self.change_model.picker_requested.connect(self._show_model_menu)
        send_row.addWidget(self.change_model)
        self._model_controls_route = None
        self.command_access = SwarmIconButton("shield", "Permissions", menu=True, parent=composer)
        access_menu = GlassMenu(self.command_access, anchored=True)
        access_menu.setAccessibleName("Swarm permissions")
        access_menu.setToolTipsVisible(True)
        self.full_access_action = access_menu.addAction("Full access")
        self.full_access_action.setCheckable(True)
        self.full_access_action.toggled.connect(self._full_access_changed)
        self.configure_full_action = access_menu.addAction("Configure Full access…", self._configure_full_access)
        self.configure_full_action.setVisible(False)
        self.review_and_send = access_menu.addAction("Allow requests and send", self._enable_review_and_send)
        self.review_and_send.setVisible(False)
        self.command_requests = access_menu.addAction("Allow command requests")
        self.command_requests.setCheckable(True)
        self.command_requests.setChecked(True)
        self.hardware_checks_action = access_menu.addAction("Allow hardware checks for next run")
        self.hardware_checks_action.setCheckable(True)
        access_menu.addSeparator()
        self.image_requests_action = access_menu.addAction("Review image requests")
        self.image_requests_action.setCheckable(True)
        self.command_access.setMenu(access_menu)
        send_row.addWidget(self.command_access)
        send_row.addStretch(1)
        self.run = SwarmIconButton("send", "Send goal", circular_action=True, parent=composer)
        self.run.setToolTip("Send goal (Enter)")
        self.run.clicked.connect(self._start)
        self.stop = SwarmIconButton("stop", "Stop swarm", circular_action=True, parent=composer)
        self.stop.clicked.connect(self.engine.stop)
        send_row.addWidget(self.run)
        send_row.addWidget(self.stop)
        compose.addLayout(send_row)
        chat.addWidget(composer)
        self.goal.send_requested.connect(self._send_or_choose)
        self.command_requests.toggled.connect(self._update_controls)
        self.hardware_checks_action.toggled.connect(self._update_controls)
        self.image_requests_action.toggled.connect(self._update_controls)
        self.model.currentIndexChanged.connect(self._update_controls)
        self.pattern.currentIndexChanged.connect(self._pattern_changed)
        self._agent_target, self._turn_target = self.agent_limit.value(), self.step_limit.value()
        self.agent_limit.valueChanged.connect(self._agent_budget_changed)
        self.step_limit.valueChanged.connect(self._turn_budget_changed)
        self.context_policy.currentIndexChanged.connect(self._update_controls)
        self.previous_work.currentIndexChanged.connect(self._update_controls)
        if self.sheet:
            self.stages.installEventFilter(self)

    def set_compact_conversation(self, enabled):
        """Move the real view controls with the conversation when it leaves its sheet."""
        if not self.sheet or self._compact_conversation == enabled:
            return
        self._compact_conversation = enabled
        if enabled:
            self._floating_navigation.insertWidget(0, self.view_tabs)
            self._floating_navigation.addWidget(self.show_settings)
        else:
            header = self.sheet.header.row
            header.insertWidget(1, self.view_tabs)
            header.insertWidget(header.indexOf(self.workspace_button), self.show_settings)
        inset = 8 if enabled else 0
        self.conversation.layout().setContentsMargins(inset, 0, inset, inset)
        self._layout_compact_conversation()
        self._update_controls()

    def _layout_compact_conversation(self):
        width = self.stages.width()
        narrow = self._compact_conversation and width < scaled_px(570, theme().zoom_percent)
        self.send_row.setSpacing(2 if narrow else 6)
        side = 6 if narrow else 12
        self.composer_group.layout().setContentsMargins(side, 7, side, 9)
        self._layout_run_settings()
        self._layout_model_controls()

    def eventFilter(self, watched, event):
        if watched is getattr(self, "stages", None):
            if event.type() == QEvent.Resize:
                if self._compact_conversation:
                    self._layout_compact_conversation()
                else:
                    self._layout_run_settings()
                    self._layout_model_controls()
            elif event.type() == QEvent.Show and self._compact_conversation:
                if self.engine.busy:
                    self._tick()
                    self.clock.start()
                elif self.model_notice and not self.can_recheck:
                    self.recheck_model.emit()
            elif event.type() == QEvent.Hide and self._compact_conversation:
                self.clock.stop()
        return super().eventFilter(watched, event)

    def set_interface_detail(self, level):
        self.detail_index = detail_index(level)
        self._detail_level = level
        if self.security_page is not None:
            self.security_page.set_interface_detail(level)
        simple = self.detail_index < 2
        for (caption, control), text in zip(self.settings_fields, (
                "How the team works", "Earlier goals", "What teammates can see", "Most agents", "Most turns")):
            caption.setText(text if simple else control.accessibleName())
        with QSignalBlocker(self.pattern):
            for i, text in enumerate(("Let the team decide", "Take turns", "Work in parallel") if simple else
                                     ("Goal loop", "Sequential", "Concurrent")):
                self.pattern.setItemText(i, text)
        self.settings_help.setVisible(self.detail_index == 1)
        self.export.setVisible(self.detail_index >= 2)
        self._update_controls()

    def _build_workspace(self):
        sheet = self.sheet
        layout = QVBoxLayout(sheet.workspace)
        layout.setContentsMargins(5, 5, 5, 5)
        if self._shared_dock:
            self.browser_dock = dock = self._shared_dock
            self.engine.browser_requested.connect(self._browser_request)
            self.engine.changed.connect(self._browser_state)
        else:
            self.browser_dock = dock = SwarmBrowserDock(self.engine)
            dock.request_host = self
            layout.addWidget(dock)
        dock.visibility_changed.connect(self._workspace_visible)
        dock.focus_button.clicked.connect(self._toggle_workspace)
        self.engine.browser_requested.connect(self._reveal_compact_browser)
        sheet.focus_changed.connect(self._workspace_focus)
        sheet.restored.connect(self.focus_current_stage)
        sheet.surface.width_changed.connect(self._update_controls)
        dock.tab_revealed.connect(self._show_workspace_tab)

        def extra(menu):
            if sheet.full_swarm and sheet.can_split and not sheet.focused:
                menu.addAction("Restore split view", lambda: sheet.dock(sheet.right))
            elif sheet.split:
                menu.addAction("Move swarm to left" if sheet.right else "Move swarm to right",
                               lambda: sheet.dock(not sheet.right))
            if self.history.isHidden() and self.history.count() > 1:
                recent = menu.addMenu("Recent goals")
                for index in range(self.history.count()):
                    item = recent.addAction(self.history.itemText(index).replace("&", "&&"))
                    item.setCheckable(True)
                    item.setChecked(index == self.history.currentIndex())
                    item.triggered.connect(lambda checked=False, i=index: self.history.setCurrentIndex(i))

        self.tabs_menu = dock.attach_tabs_menu(self.workspace_button, extra, focused=lambda: sheet.focused)

    def _browser_request(self, request):
        if self.browser_dock.engine is self.engine:
            self.browser_dock._handle_request(request)
        elif self.sheet.desktop and self.sheet.desktop.mode != "workspace":
            self.browser_dock._handle_request(request, floating_swarm=self)
        else:
            self.engine.resolve_browser(request["id"], {"status": "error", "error": "Return to Swarm to use the browser."})

    def _browser_state(self, state):
        if self.browser_dock.request_engine is self.engine:
            self.browser_dock._engine_state(state)

    def _workspace_visible(self, visible):
        if self.browser_dock.engine is self.engine:
            self.sheet.show_workspace(visible)

    def _toggle_workspace(self):
        if self.browser_dock.engine is self.engine:
            self.sheet.set_focused(not self.sheet.focused)

    def _show_workspace_tab(self):
        if self.browser_dock.engine is not self.engine:
            return
        if self.sheet.full_swarm and self.sheet.can_split and not self.sheet.focused:
            self.sheet.dock(self.sheet.right)
        elif not self.sheet.split:
            self.sheet.set_focused(True)

    def _reveal_compact_browser(self, request):
        if self.isVisible() and not self.sheet.split:
            self.sheet.set_focused(True)

    def _workspace_focus(self, focused):
        sheet, dock = self.sheet, self.browser_dock
        self.back.set_glyph("minimize" if sheet.work_open else "chat")
        hint = "Minimize swarm to icon" if sheet.work_open else "Back to Chat"
        self.back.setToolTip(hint + " (Esc)")
        self.back.setAccessibleName(hint)
        dock.focus_button.set_glyph("workspace" if focused else "expand")
        action = "Restore Agent Swarm" if focused else "Focus workspace"
        dock.focus_button.setAccessibleName(action)
        dock.focus_button.setToolTip(action)
        if focused:
            dock.tabs.tabBar().setFocus()
        elif sheet.surface.isVisible():
            self.focus_current_stage()

    def focus_current_stage(self):
        if self.sheet and self.sheet.focused:
            self.sheet.bubble.setFocus()
            return
        if self.stages.currentWidget() is self.setup:
            (self.model if self.model.count() else self.browse).setFocus()
        elif not self.engine.busy or self._reply_token:
            self.goal.setFocus()
        elif self.sheet:
            self.back.setFocus()

    def _full_access_changed(self, checked):
        if not checked:
            if "images" in self.full_access_choices:
                self.image_requests_action.setChecked(False)
            self.full_access_choices = frozenset()
            self._session.revoke()
            self.hardware_checks_action.setChecked(False)
            self._update_controls()
            return
        # The selection becomes effective only after the user's decision.
        with QSignalBlocker(self.full_access_action):
            self.full_access_action.setChecked(False)
        self._configure_full_access()

    def _connected_account(self):
        api = self.selected_api_profile
        return bool(self.engine.account_tools is not None and api and api["provider"] == "chatgpt"
                    and api.get("account_ref") and self._api_store and api in self._api_store.profiles())

    def _full_access_options(self, account):
        if account:
            from codex_account_chat import account_access_options
            return account_access_options(browser=self.browser_dock.available)
        adaptive = self.pattern.currentData() == "adaptive"
        return local_options(browser=self.browser_dock.available, skills=adaptive,
                             allow_memory=self.memory_available(), operator=True,
                             images=adaptive and not self._confirmed_source and self.confirmed_model in self.vision_models)

    def _set_access_choices(self, choices, account):
        self.full_access_choices = frozenset(choices)
        if not account:
            self.command_requests.setChecked(True)
        with QSignalBlocker(self.full_access_action):
            self.full_access_action.setChecked(True)
        self.hardware_checks_action.setChecked("host_run_command" in self.full_access_choices)
        self.image_requests_action.setChecked("images" in self.full_access_choices)
        self._update_controls()

    def _grant_access(self, choices, account):
        from session_identity import swarm_binding
        binding = swarm_binding(self) if self._session.enabled else None
        if self._session.enabled and account and not binding:
            self._reset_full_access()
            self._image_error("Reconnect the selected ChatGPT account before enabling Full access.")
            return
        self._set_access_choices(choices, account)
        if self._session.enabled:
            self._session.remember(self._resume_model_id(self.selected_model),
                                   binding=binding, tools=self.full_access_choices)

    def _configure_full_access(self):
        if self.full_access_dialog is not None:
            self.full_access_dialog.raise_()
            return
        account = self._connected_account()
        if not self.full_access_action.isEnabled() or self.engine.busy or not (account or self._private_model()):
            return
        self._pending_account_grant = None
        destination = self._destination()
        options = self._full_access_options(account)
        editing = self.full_access_action.isChecked()
        if account:
            from codex_account_chat import ACCOUNT_ACCESS_DETAIL
            detail = ACCOUNT_ACCESS_DETAIL
            defaults = {"checks", "operator", "run_command", "open_file", "open_url"}
        else:
            detail = ("All agents can use the selected tools. Enabled commands can "
                      "read and change files as your user without asking again. For public research "
                      "the model can request a website, Mwmbl search or studies from Crossref.")
            defaults = {"host_run_command", "operator", "run_command", "search_web", "browser", "open_file"}

        defaults.update(("read_file_tab", AUTO_RESEARCH))
        if account:
            defaults.update(("read_web_tab", "navigate_web_tab"))

        def grant(keys):
            if (self.full_access_dialog is not dialog or self.engine.busy or destination != self._destination()
                    or not self.full_access_action.isEnabled()
                    or not (self._connected_account() if account else self._private_model())):
                return
            self.full_access_dialog = None
            choices = frozenset(keys).intersection(dict(options))
            if account and self._session.enabled:
                live = getattr(self._api_store, "account", None)
                if live and live.state in ("idle", "checking"):
                    self._reset_full_access()
                    route = self._resume_model_id(self.selected_model)
                    self._session.remember(route)
                    self._pending_account_grant = (route, choices)
                    if live.state == "idle":
                        live.check()
                    return
            self._grant_access(choices, account)
        def finished():
            if self.full_access_dialog is dialog:
                self.full_access_dialog = None
        if self.image_requests_action.isChecked():
            defaults.add("images")
        dialog = confirm_full_access(self, detail, grant, options=options, editing=editing,
                                     selected=self.full_access_choices if editing else defaults)
        self.full_access_dialog = dialog
        dialog.finished.connect(finished)

    def _reset_full_access(self, *_):
        self._pending_account_grant = None
        dialog, self.full_access_dialog = self.full_access_dialog, None
        if dialog is not None:
            dialog.reject()
        self.full_access_action.setChecked(False)
        if self._session.restore_pending:
            self._session.revoke()

    def _send_or_choose(self):
        if (not self.confirmed_model and not self.engine.busy and self.goal.toPlainText().strip()
                and not direct_tab_request(self.goal.toPlainText())
                and self.stages.currentWidget() is self.conversation):
            self._show_model_menu()
        else:
            self.run.click()

    def _show_model_menu(self):
        if self.engine.busy:
            return
        menu = self.model_menu
        menu.clear()
        groups = {"ChatGPT": [], "On this device": [], "Ollama": [], "Connections": []}
        for index in range(self.model.count()):
            key = self.model.itemData(index)
            profile = self._api_profiles.get(key[1])
            if profile:
                group = "ChatGPT" if profile["provider"] == "chatgpt" else "Connections"
            else:
                group = "On this device" if key[1] else "Ollama"
            groups[group].append((index, key))
        for group, items in groups.items():
            if not items:
                continue
            menu.add_group(group)
            for index, key in items:
                action = menu.add_model(self.model.itemText(index), lambda choice=key: self._pick_model(choice),
                                        checked=key == (self.confirmed_model, self._confirmed_source))
                action.setToolTip(self.model.itemData(index, Qt.ToolTipRole))
            if group == "ChatGPT" and self.account_menu is not None:
                menu.addMenu(self.account_menu)
        if self.model.count():
            menu.addSeparator()
        menu.add_command("Add model", self.browse_models_requested.emit, icon="plus")
        menu.open_at(self.change_model)

    def _pick_model(self, choice):
        if self.engine.busy:
            return False
        # Resolve by identity because the catalog can refresh while the menu is open.
        index = next((i for i in range(self.model.count()) if self.model.itemData(i) == choice), -1)
        if index < 0:
            return False
        self.model.setCurrentIndex(index)
        if self.selected_model != choice:
            return False
        # Probing an unfamiliar model can take time. Send remains gated on readiness.
        self._apply_model()
        return True

    def _choose_model(self):
        if not self.engine.busy:
            self.stages.setCurrentWidget(self.setup)
            if self.model.currentIndex() < 0 and self.model.count():
                self.model.setCurrentIndex(0)
            self._update_controls()
            self.focus_current_stage()

    def _confirm_model(self):
        if not self.confirm_model.isEnabled():
            return
        if self.can_recheck and not self.selected_api_profile:
            self.recheck_model.emit()
            return
        self._apply_model()

    def _apply_model(self, *, restoring=False):
        changed = self.selected_model != (self.confirmed_model, self._confirmed_source)
        if changed:
            self.reply_selection.clear()
            self.blocked_command_draft = None
            if self.selected_api_profile:
                if self.confirmed_model and not self._confirmed_source.startswith("api:"):
                    self._local_review_preference = self.command_requests.isChecked()
                self.command_requests.setChecked(False)
            elif self._confirmed_source.startswith("api:"):
                self.command_requests.setChecked(self._local_review_preference)
            self.hardware_checks_action.setChecked(False)
            if not restoring:
                self._reset_full_access()
            if self.confirmed_model or self.runs:
                self.followup_boundary = self.run_number
            if self.previous_work.currentData() == "related":
                self.previous_work.setCurrentIndex(0)
            self.image_requests_action.setChecked(False)
        self.confirmed_model, self._confirmed_source = self.selected_model
        if not restoring and (changed or self._session.restore_pending) and self.confirmed_model:
            self._session.remember(self._resume_model_id(self.selected_model))
        self._resume_conversation()

    def _resume_conversation(self):
        self.stages.setCurrentWidget(self.conversation)
        # Dismissing the detailed thinking picker must not commit its preview.
        selected = self.confirmed_model, self._confirmed_source
        if self.selected_model != selected:
            index = next((i for i in range(self.model.count()) if self.model.itemData(i) == selected), -1)
            self.model.setCurrentIndex(index)
        self._show_run()
        self.focus_current_stage()

    def show_view(self, widget):
        self.view_tabs.setCurrentIndex(self.view_pages.index(widget))
        self.show_settings.setChecked(False)

    def _toggle_run_settings(self, checked):
        self.reading.setCurrentWidget(self.settings_page if checked else self.view_pages[self.view_tabs.currentIndex()])
        if checked:
            self._sample_capacity()
        self._update_controls()

    def _sample_capacity(self):
        self.sample_requested.emit()
        self.refresh_capacity()

    def _agent_budget_changed(self, value):
        self._agent_target = value
        self._update_controls()

    def _turn_budget_changed(self, value):
        self._turn_target = value
        self._update_controls()

    def refresh_capacity(self):
        model, _ = self.selected_model
        path = self.selected_local_path
        remote = bool(self.selected_api_profile or (not path and not loopback_endpoint(self.endpoint)))
        reader = self.engine.memory_reader
        mode = self.capacity_panel.mode
        self._memory_sample = (reader(model, path, mode, remote) if reader else
                               memory_snapshot({}, local_path=path, remote=remote))
        self._capacity_details()

    def _capacity_details(self):
        panel = self.capacity_panel
        adaptive = self.pattern.currentData() == "adaptive"
        local = _local_capacity(self.selected_model[0], self.endpoint, api=bool(self.selected_api_profile),
                                native=bool(self.selected_local_path))
        panel.setVisible(adaptive and bool(self.confirmed_model) and local)
        if not adaptive or self._memory_sample is None:
            return
        busy, path, api = self.engine.busy, self.selected_local_path, self.selected_api_profile
        remote = bool(api or (not path and not loopback_endpoint(self.endpoint)))
        plan = calculate(self._memory_sample, mode=panel.mode, remote=remote, native=bool(path),
                         requested=self.agent_limit.value() if busy else self._agent_target)
        if not busy:
            # Transient memory pressure can lower the usable limit. Restore
            # only what was requested when capacity returns.
            with QSignalBlocker(self.agent_limit), QSignalBlocker(self.step_limit):
                self.agent_limit.setMaximum(max(1, plan.agents))
                self.step_limit.setMaximum(plan.turns)
                if self.agent_limit.value() != min(self._agent_target, self.agent_limit.maximum()):
                    self.agent_limit.setValue(self._agent_target)
                if self.step_limit.value() != min(self._turn_target, self.step_limit.maximum()):
                    self.step_limit.setValue(self._turn_target)
        if not local:
            panel.current = None
            return
        interactive = (self.command_requests.isChecked() or self.full_access_action.isChecked()
                       or self.image_requests_action.isChecked())
        parallel = plan.parallel
        panel.display(self._memory_sample, plan, active=busy, requested=self.agent_limit.value(),
                      turns=self.step_limit.value(), parallel=min(1, parallel) if interactive else parallel,
                      live=self.runs[0].get("capacity") if busy and self.runs else None,
                      native=bool(path), interactive=interactive)

    def _view_changed(self, index):
        self.show_settings.setChecked(False)
        self.reading.setCurrentWidget(self.view_pages[index])
        self._show_thinking()
        self._update_question_link()

    def _update_question_link(self):
        question = self.runs[0].get("pending_question") if self.engine.busy and self.runs else None
        self.latest_run.setVisible(self.engine.busy and self.history.currentIndex() > 0 and not question)
        self.view_question.setVisible(bool(question and (self.history.currentIndex() != 0
                                           or self.reading.currentWidget() is not self.transcript)))

    def _open_question(self):
        self.history.setCurrentIndex(0)
        self.show_view(self.transcript)
        self.transcript.verticalScrollBar().setValue(self.transcript.verticalScrollBar().maximum())
        (self.question_card.editor if self._reply_token else self.goal).setFocus()

    def _answer_choice(self, answer):
        try:
            if self._reply_token and self.engine.answer_question(self._reply_token, answer):
                self._session.changed()
        except ValueError as exc:
            self.notice.setText(str(exc))
            self.notice.show()

    def _sync_reply_composer(self):
        live = self.runs[0].get("pending_question") if self.engine.busy and self.runs else None
        question = live if self.history.currentIndex() == 0 else None
        token = question["token"] if question else None
        if token != self._reply_token and live and self._reply_token == live["token"]:
            self._reply_draft = (self._reply_token, self.goal.toPlainText(), self.question_card.editor.text())
        if question:
            self.question_card.set_question(question["question"], question.get("options", []), key=token)
        else:
            self.question_card.clear()
        if token != self._reply_token:
            draft = self._reply_draft
            if token and draft and token == draft[0]:
                self.question_card.editor.setText(draft[2])
            self._reply_token = token
            with QSignalBlocker(self.goal):
                self.goal.setPlainText(draft[1] if token and draft and token == draft[0] else "")
                self.goal.moveCursor(QTextCursor.End)
            role = question["role"] if question else None
            self.goal.setPlaceholderText(f"Reply to {role}…" if role else "Give your agents a new goal…")
            self.goal.setAccessibleName(f"Reply to {role}" if role else "Goal")
            self.goal.setAccessibleDescription("Enter sends your reply. Shift and Enter adds a new line."
                                              if role else "Enter sends the goal. Shift and Enter adds a new line.")
            if role and self.reading.currentWidget() is self.transcript and self.goal.isVisible():
                if not self.transcript.textCursor().hasSelection():
                    self.question_card.editor.setFocus()
        if not live or (self._reply_draft and self._reply_draft[0] != live["token"]):
            self._reply_draft = None
        self._update_question_link()
        return question

    def _choose_thinking_model(self):
        if self.engine.busy:
            return
        self._choose_model()
        if not self.select_known_thinking_model():
            self.find_thinking_model.emit()

    def select_known_thinking_model(self):
        for i in range(self.model.count()):
            name, path = self.model.itemData(i)
            if self._thinking_mode(name, path):
                self.model.setCurrentIndex(i)
                return True
        return False

    def _selection_changed(self):
        self._selection_scope = self._quote_scope() if self.reply_selection.text() else None
        self._update_controls()

    def _quote_scope(self):
        model, source = self.selected_model
        if profile := self.selected_api_profile:
            # Recheck the process-local credential marker at dispatch, even if
            # a store notification has not yet refreshed the visible picker.
            version = getattr(self._api_store, "credential_version", None)
            marker = version(profile["id"]) if callable(version) else self._credential_versions.get(source)
            return self._destination(), self._quote_provider_ids.get(source), marker
        return self._destination(), self._installed_identities.get(model) if not source else None

    def _quote_retry_valid(self, record):
        return not record.get("selected_excerpt") or self._retry_quote_scope == self._quote_scope()

    def _selection_menu(self, point):
        if self.transcript.textCursor().hasSelection():
            menu = GlassMenu(self.transcript)
            self.reply_selection.add_to_menu(menu)
            menu.addAction("Copy selected text", self.transcript.copy)
        else:
            menu = self.transcript.createStandardContextMenu(point)
        self._transcript_menu = menu
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.transcript.viewport().mapToGlobal(point))

    def _quote_selection(self, text):
        if self.browser_dock.engine is not self.engine:
            return
        from workspace_links import append_excerpt
        if self.engine.busy or self.security_findings or self.goal.isReadOnly():
            self.browser_dock._warning("Swarm is busy", "Start a new goal before adding a selection.")
            return
        try:
            append_excerpt(self.goal, text, limit=MAX_TASK_BYTES)
        except ValueError as error:
            self.browser_dock._warning("Selection too long", str(error))
            return
        if self.sheet and self.sheet.focused:
            self.sheet.set_focused(False)
        self.goal.setFocus()

    def _browser_authorized(self, request):
        """Return None for ordinary review, False for a revoked Full access grant."""
        engine = self.engine
        account = engine._account_names is not None
        if not account and not engine._full_access:
            return None
        if (not engine.busy or request.get("id") != (engine._review or {}).get("id")
                or not engine._browser_available or not self.full_access_action.isChecked() or not self._saved_access_current()
                or (self.confirmed_model, self._confirmed_source) != self.selected_model
                or not self.runs or not self._matches_run_model(self.runs[0])):
            return False
        if account:
            required = {"open_url"} if request["action"] == "open_url" else {"read_web_tab"}
            if request["action"] in ("point_tab", "click_tab", "scroll_tab"):
                required.add("navigate_web_tab")
            return bool(required <= engine._account_names and required <= self.full_access_choices
                        and self._connected_account() and self.selected_api_profile == engine._api_profile)
        return bool("browser" in self.full_access_choices and self._private_model())

    def _prepare_device(self, name, arguments, entry):
        engine = self.engine
        destination = self._destination()

        def current():
            return (engine.busy and engine.tools.pending is entry and engine._full_access
                    and name in engine.tools.names and self._private_model()
                    and (self.confirmed_model, self._confirmed_source) == self.selected_model
                    and self.runs and self._matches_run_model(self.runs[0])
                    and self.full_access_action.isChecked() and name in self.full_access_choices
                    and destination == self._destination() and self._saved_access_current()
                    and (name not in CONTEXT_TOOL_NAMES or self.memory_available()))
        return prepare_device(self, name, arguments, engine._task, current, memory=self.memory_available()), current

    def _propose_tab(self, name, arguments, pending, done):
        from workspace_links import review_tab_request
        choice = "browser" if name in WEB_TAB_TOOLS else name
        destination = self._destination()
        def current():
            return (self.engine.busy and self.engine.tools.pending is pending and self._private_model()
                    and self.engine._full_access and name in self.engine.tools.names
                    and (self.confirmed_model, self._confirmed_source) == self.selected_model
                    and self.runs and self._matches_run_model(self.runs[0])
                    and self.full_access_action.isChecked() and choice in self.full_access_choices
                    and destination == self._destination() and self._saved_access_current())
        if not current():
            raise ValueError("The selected model or tab permission changed.")
        return review_tab_request(self.browser_dock, name, arguments, current, done, automatic=True,
                                  owner=self.engine, role=pending["agent"],
                                  navigation="navigate_web_tab" in self.engine.tools.names)

    def _inspect_link(self, url):
        if url.scheme() == "capacity":
            if self.capacity_panel.isHidden():
                return
            self.show_settings.setChecked(True)
            self.capacity_panel.explain.setChecked(True)
            self.settings_page.ensureWidgetVisible(self.capacity_panel)
            return
        if url.scheme() == "research":
            number = url.path()
            if number.isdecimal() and len(number) <= 12 and any(str(row["run_number"]) == number for row in self.runs):
                self._expanded_research.symmetric_difference_update({int(number)})
                self._render_transcript(self._selected())
            return
        if follow_workspace_link(self.browser_dock, url):
            return
        if url.scheme() == "trace":
            record = self._selected()
            number, separator, role = url.path().partition("/")
            if not record or not separator or number != str(record["run_number"]):
                return
            anchor = f"thought-{number}-{role}"
            if anchor not in self.transcript.thought_blocks:
                return
            key = (record["run_number"], role)
            self._collapsed_traces.symmetric_difference_update({key})
            self._render_transcript(record, disclosure=anchor)
        elif url.scheme() == "receipt":
            match = re.fullmatch(r"(\d{1,12})/(t?\d{1,9})", url.path())
            if not match:
                return
            number, index = int(match[1]), match[2]
            if index.isdigit():
                index = int(index)
            anchor = f"receipt-{number}-{index}"
            if anchor in self.transcript.command_blocks:
                self._expanded_receipts.symmetric_difference_update({(number, index)})
                self._render_transcript(self._selected(), disclosure=anchor)
        elif url.scheme() == "thinking":
            self.show_view(self.thinking_panel)
            index = self.thinking_role.findData(url.path())
            if index >= 0:
                self.thinking_role.setCurrentIndex(index)
        elif url.scheme() == "swarm":
            role = url.path()
            if "/" in role:
                number, role = role.split("/", 1)
                for index, run in enumerate(self.runs):
                    if str(run["run_number"]) == number and any(step["id"] == role for step in run["steps"]):
                        self.history.setCurrentIndex(index)
                        break
                else:
                    return
            item = self.role_items.get(role)
            if item is not None:
                self.show_view(self.inspector)
                self.roles.setCurrentItem(item)
                self.roles.scrollToItem(item)

    @property
    def selected_model(self):
        return self.model.currentData() or ("", "")

    @property
    def selected_local_path(self):
        source = self.selected_model[1]
        return "" if source.startswith("api:") else source

    @property
    def confirmed_local_path(self):
        return "" if self._confirmed_source.startswith("api:") else self._confirmed_source

    @property
    def selected_api_profile(self):
        return self._api_profiles.get(self.selected_model[1])

    def select_api_provider(self, profile_id):
        source = "api:" + profile_id
        profile = self._api_profiles.get(source)
        return bool(profile and self._pick_model((profile["model"], source)))

    def set_api_providers(self, store):
        profiles = {"api:" + p["id"]: p for p in store.profiles()}
        old = self._api_profiles.get(self._confirmed_source)
        updated = profiles.get(self._confirmed_source)
        version = getattr(store, "credential_version", None)
        versions = {key: version(p["id"]) for key, p in profiles.items()} if callable(version) else {}
        # Keep opaque identities in this view. Replacing an unrelated account
        # must not discard the draft for the current connection.
        self._quote_provider_ids = {
            key: self._quote_provider_ids[key] if (store is self._api_store and key in self._quote_provider_ids
                    and self._api_profiles[key].get("account_ref") == profile.get("account_ref")) else object()
            for key, profile in profiles.items()}
        if old and (store is not self._api_store or
                    self._credential_versions.get(self._confirmed_source) is not versions.get(self._confirmed_source)):
            self.reply_selection.clear()
            self.followup_boundary = self.run_number
            self._reset_full_access()
            if self.engine.busy:
                self.engine.stop()
        if store is not self._api_store:
            changed_signal = getattr(getattr(store, "account", None), "changed", None)
            if changed_signal is not None:
                changed_signal.connect(self._account_state_changed)
        self._api_store = store
        self._credential_versions = versions
        if old and (not updated or any(old[k] != updated[k] for k in ("provider", "base_url", "model"))
                    or old.get("account_ref") != updated.get("account_ref") or provider_route(old) != provider_route(updated)):
            self.reply_selection.clear()
            self._reset_full_access()
            if self.engine.busy:
                self.engine.stop()
            self.confirmed_model = self._confirmed_source = ""
            self.followup_boundary = self.run_number
            self.previous_work.setCurrentIndex(0)
            self.stages.setCurrentWidget(self.conversation)
            self.model.setCurrentIndex(-1)
        changed = profiles != self._api_profiles
        if changed:
            self.model_menu.close()
        self._api_profiles = profiles
        self._refresh_models(update_labels=changed)
        self._restore_session_model()

    def _matches_run_model(self, run):
        profile = self.selected_api_profile
        if profile:
            return (run.get("backend") == "api" and run.get("provider_id") == profile["id"]
                    and run.get("provider") == profile["provider"] and run["model"] == profile["model"]
                    and run["endpoint"] == profile["base_url"] and run.get("provider_route", []) == provider_route(profile))
        return (run.get("backend") != "api" and (run["model"], run.get("local_path", "")) == self.selected_model
                and run["endpoint"] == ("" if self.selected_local_path else self.endpoint))

    def _thinking_mode(self, model, path):
        if path:
            return self.native_thinking_modes.get(path, "")
        values = self.thinking_options.get(model, {}).get("values", ())
        if values and all(value is True for value in values):
            return "required"
        if any(isinstance(value, str) for value in values):
            return "named"
        return "toggle" if model in self.thinking_models else ""

    def set_models(self, names, preferred="", *, thinking_models=(), vision_models=(), local_models=(),
                   native_thinking_modes=None, thinking_options=None):
        # MainWindow supplies an Ollama tag -> (name, digest) mapping. A
        # re-pulled tag may have a different model behind the same display name.
        identities = dict(names) if isinstance(names, dict) else {}
        name = self.confirmed_model
        if (name and not self._confirmed_source and name in self._installed_identities
                and identities.get(name) != self._installed_identities[name]):
            self.reply_selection.clear()
            self.followup_boundary = self.run_number
            self._reset_full_access()
            if self.engine.busy:
                self.engine.stop()
        self._installed_identities = identities
        self.native_thinking_modes = {str(path): mode for path, mode in (native_thinking_modes or {}).items()
                                      if mode in ("toggle", "required")}
        self.thinking_models = set(thinking_models)
        self.thinking_options = {}
        for name, metadata in (thinking_options or {}).items():
            values = metadata.get("values") if isinstance(metadata, dict) else None
            if not isinstance(values, list) or not values:
                continue
            values = [v for v in values if type(v) is bool or isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,32}", v)]
            if values and all(value is False for value in values):
                self.thinking_models.discard(name)
            elif values:
                self.thinking_models.add(name)
                self.thinking_options[name] = {"values": values, "default": metadata.get("default")}
        self.vision_models = set(vision_models)
        self._installed_choices = {(name, "") for name in names if name}
        self._installed_choices.update((name, path) for name, path in local_models if name and path)
        self._refresh_models(preferred)
        self._restore_session_model()

    def _refresh_models(self, preferred="", *, update_labels=False):
        choices = self._installed_choices | {(p["model"], key) for key, p in self._api_profiles.items()}
        choices = sorted(choices, key=lambda item: (item[0].casefold(), not item[1], item))
        if not update_labels and choices == [self.model.itemData(i) for i in range(self.model.count())]:
            self._update_controls()
            return
        if self.confirmed_model and (self.confirmed_model, self._confirmed_source) not in choices:
            self.confirmed_model = self._confirmed_source = ""
            self.followup_boundary = self.run_number
        previous = self.selected_model
        fallback = -1
        if self.stages.currentWidget() is self.setup:
            fallback = next((i for i, choice in enumerate(choices) if choice[0] == preferred), 0)
        # Keep routing keys intact. A local checkpoint and an Ollama tag can
        # share the same short display name even when their keys differ.
        titles = {(name, path): chat_model_title({"name": name, "path": path,
                                                 "api_profile": self._api_profiles.get(path, {})})
                  for name, path in choices}
        local_counts = Counter(titles[key] for key in self._installed_choices if key[1])
        installed_names = {titles[key] for key in self._installed_choices}
        with QSignalBlocker(self.model):
            self.model.clear()
            for name, path in choices:
                api = self._api_profiles.get(path)
                title = titles[name, path]
                if api:
                    if title in installed_names:
                        title += " (API)"
                elif path and local_counts[title] > 1:
                    title = f"{title} ({path})"
                elif not path and local_counts[title]:
                    title = f"{title} (Ollama)"
                self.model.addItem(title, (name, path))
                self.model.setItemData(self.model.count() - 1, api["base_url"] if api else path or f"{name} on Ollama", Qt.ToolTipRole)
            if choices:
                self.model.setCurrentIndex(choices.index(previous) if previous in choices else fallback)
        self._update_controls()

    def _import_skill(self):
        from swarm_skills import import_skill
        path, _ = QFileDialog.getOpenFileName(self, "Add skill to DREN", "", "Markdown skills (*.md)")
        if not path:
            return
        try:
            name = import_skill(path)
        except ValueError as exc:
            self._image_error(str(exc))
            return
        self.notice.setText(f"Added {name} to DREN.")
        self.notice.show()

    def show_security_report(self):
        if self.security_dialog is None:
            from cybersecurity_view import CybersecurityPage
            dialog = self.security_dialog = GlassDialog(self)
            dialog.setWindowTitle("Security report")
            dialog.resize(760, 540)
            layout = dialog.backdrop_layout()
            layout.setContentsMargins(16, 16, 16, 16)
            page = self.security_page = CybersecurityPage(dialog)
            layout.addWidget(page)
            page.set_interface_detail(self._detail_level)
            page.review_requested.connect(self._review_finding)
            page.share_requested.connect(self._share_findings)
        self.security_dialog.show()
        self.security_dialog.raise_()
        self.security_dialog.activateWindow()

    def _review_finding(self, finding):
        self._prepare_report_draft(
            "Review this static analysis finding. Read the evidence, explain the likely impact, "
            "and suggest a remediation and a way to verify the fix.", (finding,))

    def _share_findings(self, findings):
        if not findings:
            return
        draft = self.goal.toPlainText().strip() or (
            "Review the shared findings. Group them by severity and rule, explain the evidence, "
            "and recommend fixes and verification steps.")
        self._prepare_report_draft(draft, tuple(findings))

    def _prepare_report_draft(self, draft, findings):
        if self.engine.busy:
            QMessageBox.information(self.security_dialog, "Agent Swarm", "Finish this goal before preparing another.")
            return
        previous = self.goal.toPlainText().strip()
        if self.image_draft.images or self.security_findings or (previous and previous != draft):
            if QMessageBox.question(self.security_dialog, "Replace swarm draft?",
                    "Replace the current draft or attachments with this review?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        if not self.set_goal_draft(draft):
            QMessageBox.information(self.security_dialog, "Agent Swarm", "Shorten the draft before attaching results.")
            return
        self.security_findings = findings
        if findings:
            count = len(findings)
            text = f"{count:,} finding" + ("s" if count != 1 else "")
            self.report_chip.setText(f"{text}   ×")
            self.report_chip.setToolTip("Only the selected findings are available for this goal.")
            self.report_chip.setAccessibleName(f"Remove {text} from the goal")
            self.report_chip.show()
            self._update_controls()
        self.security_dialog.hide()
        self.focus_current_stage()

    def _remove_report(self):
        self.security_findings = ()
        self.report_chip.hide()
        self._update_controls()

    def set_goal_draft(self, text):
        if self.engine.busy or not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > MAX_TASK_BYTES:
            return False
        self.pattern.setCurrentIndex(self.pattern.findData("adaptive"))
        self.previous_work.setCurrentIndex(0)
        self.followup_boundary = self.run_number
        self.blocked_command_draft = None
        self.hardware_checks_action.setChecked(False)
        self._reset_full_access()
        self.image_requests_action.setChecked(False)
        self.image_draft.clear()
        self._remove_report()
        self.reply_selection.clear()
        self.goal.setPlainText(text)
        self.show_view(self.transcript)
        self.focus_current_stage()
        return True

    def set_endpoint(self, endpoint):
        endpoint = endpoint.rstrip("/")
        if self.endpoint != endpoint:
            if not self._confirmed_source:
                self.reply_selection.clear()
            self.model_menu.close()
            self.hardware_checks_action.setChecked(False)
            self._reset_full_access()
            self.followup_boundary = self.run_number
            self.blocked_command_draft = None
            self._close_unload()
            self.notice.clear()
            self.endpoint = endpoint
            if self.engine.busy and self.engine.snapshot().get("backend") == "ollama":
                self.engine.stop()
            if not self._confirmed_source:
                self.previous_work.setCurrentIndex(0)
                self.confirmed_model = ""
                self.stages.setCurrentWidget(self.conversation)
                self.model.setCurrentIndex(-1)
            self.set_models([], local_models=[(name, path) for name, path in self._installed_choices if path],
                            native_thinking_modes=self.native_thinking_modes)
            self._update_controls()

    def _pattern_changed(self):
        self._update_controls()
        if not self.runs:
            self._show_run()

    def set_model_check(self, message="", retry=False):
        if (message, retry) != (self.model_notice, self.can_recheck):
            self.model_notice, self.can_recheck = message, retry
            self._update_controls()
        self._restore_session_model()

    def set_gpu_notice(self, message):
        if self.gpu_notice != message:
            self.gpu_notice = message
            self._update_controls()

    def _update_controls(self):
        busy = self.engine.busy
        report_only = bool(self.security_findings or (busy and self.runs and self.runs[0].get("security_finding_count")))
        adaptive = self.pattern.currentData() == "adaptive"
        api = self.selected_api_profile
        model, source = self.selected_model
        local_path = self.selected_local_path
        self.command_requests.setEnabled(not busy and not report_only)
        self.command_requests.setVisible(not report_only and not self.full_access_action.isChecked())
        self.command_requests.setToolTip(
            "Approve each diagnostic before sharing its output with this provider." if api else
            "Approve individual commands and see their output in the conversation.")
        self.skill_action.setVisible(not api and not report_only and self._private_model())
        self.skill_action.setEnabled(not busy)
        self.plugins_action.setEnabled(not busy and not report_only)
        self.hardware_checks_action.setVisible(not api and not report_only and not self.full_access_action.isChecked())
        self.image_requests_action.setVisible(not api and not report_only and not self.full_access_action.isChecked())
        account = self._connected_account()
        choosing = self.stages.currentWidget() is self.setup
        self.full_access_action.setVisible((not api or account) and not report_only)
        self.attach_image.setVisible(not api and not report_only)
        confirmed = bool(model and (model, source) == (self.confirmed_model, self._confirmed_source))
        local = not api and (local_path or loopback_endpoint(self.endpoint) and not model.casefold().endswith((":cloud", "-cloud")))
        eligible = bool(confirmed and local and self.command_requests.isChecked())
        if not eligible and not choosing and self.hardware_checks_action.isChecked():
            self.hardware_checks_action.setChecked(False)
        self.hardware_checks_action.setEnabled(eligible and not busy and not self.full_access_action.isChecked())
        self.hardware_checks_action.setToolTip("Change this in Configure Full access." if self.full_access_action.isChecked()
                                              else "Allow CPU architecture, OS version, free disk space and GPU memory once each.")
        permissions = [action.text() for action in (self.command_requests, self.hardware_checks_action, self.image_requests_action)
                       if action.isChecked()]
        access = "Permissions\n" + ("\n".join(permissions) if permissions else "Agent requests off")
        self.command_access.setVisible(not report_only)
        thinking_mode = self._thinking_mode(model, source)
        self.model_thinking.setVisible(bool(confirmed and thinking_mode == "toggle"))
        self.model_thinking.setEnabled(not busy)
        self._show_thinking()
        available = bool(confirmed and not choosing and (self._private_model() or account))
        # Previewing another model disables dispatch. Only committing that
        # choice, or losing the original model, should clear its live grant.
        preview = choosing and bool(self.confirmed_model)
        if (self.full_access_dialog is not None and (not available or busy) or
                self.full_access_action.isChecked() and not preview and
                (not available or not account and not self.command_requests.isChecked())):
            self._reset_full_access()
        self.full_access_action.setEnabled(available and not busy)
        self.configure_full_action.setVisible(self.full_access_action.isChecked())
        self.configure_full_action.setEnabled(available and not busy)
        scope = ("All agents can use enabled checks and commands without a prompt. "
                 "This stays on for follow-up goals and retries with this local model."
                 if available else "Choose a local model to use full access in this swarm.")
        if account:
            scope = "All agents can use selected tools. Results go directly to ChatGPT."
        elif self.full_access_action.isChecked() and "host_run_command" not in self.full_access_choices:
            scope = "Clock and hardware checks are off. Use Permissions to configure Full access."
        self.full_access_action.setToolTip(scope)
        granted = self.full_access_action.isChecked()
        if granted:
            access = access_warning(self.full_access_choices, account=account, swarm=True)
        self.command_access.set_glyph("access_warning" if granted else "shield")
        self.command_access.setAccessibleName("Full access is on" if granted else "Permissions")
        self.command_access.setAccessibleDescription(access)
        self.command_access.setToolTip(access)
        vision = adaptive and confirmed and not api and not local_path and model in self.vision_models
        if not vision and self.image_requests_action.isChecked():
            self.image_requests_action.setChecked(False)
        self.image_requests_action.setEnabled(bool(vision and not busy))
        self.image_requests_action.setToolTip("Review each image before sharing it with the requesting agent."
                                              if vision else "Choose an Ollama vision model in Goal loop.")
        self.attach_image.setEnabled(bool(vision and not busy))
        self.attach_image.setToolTip("Attach image" if vision else "Images require an Ollama vision model in Goal loop.")
        self.image_draft.setEnabled(not busy)
        images = self.image_draft.images
        if images:
            self.image_draft.recipient.setText(f"Send to {model} at {self.endpoint}" if vision else
                                               "Choose a vision model in Goal loop or remove these images.")
        self._layout_run_settings()
        settings_hint = self.pattern.currentText()
        if adaptive:
            settings_hint += f"\nUp to {self.agent_limit.value()} agents and {self.step_limit.value()} turns"
        self.show_settings.setToolTip(settings_hint)
        caption = "Done" if self.show_settings.isChecked() else "Run settings"
        self.show_settings.setAccessibleName("Close run settings" if self.show_settings.isChecked() else "Run settings")
        if self.sheet:
            self.swarm_title.setVisible(choosing)
            self.show_settings.setVisible(not choosing)
            self.view_tabs.setVisible(not choosing)
            self.show_settings.setFixedWidth(36)
            self.show_settings.set_glyph("remove" if self.show_settings.isChecked() else "tune")
            wide = self.sheet.surface.width() >= (740 if len(self.runs) > 1 else 560)
            self.workspace_button.setText("Show tabs")
            self.workspace_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if wide else Qt.ToolButtonIconOnly)
            self.workspace_button.setFixedWidth(self.workspace_button.fontMetrics().horizontalAdvance("Show tabs") + 48 if wide else 36)
            self.history.setMaximumWidth(max(78, min(220, self.sheet.surface.width() - 506)))
        else:
            # Reserve all three tabs before showing the settings caption.
            wide = self.width() >= scaled_px(500, theme().zoom_percent)
            self.show_settings.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if wide else Qt.ToolButtonIconOnly)
            self.show_settings.set_glyph("remove" if self.show_settings.isChecked() else "tune")
            self.show_settings.setText(caption)
            self.show_settings.setFixedWidth(self.show_settings.fontMetrics().horizontalAdvance(caption) + 40 if wide else 36)
        self.settings_heading.setText("Active goal settings" if busy else "Next goal settings")
        for control in self.adaptive_controls:
            control.setVisible(adaptive)
        question = self._sync_reply_composer()
        if not question:
            self.goal.setPlaceholderText("What would you like the team to do?" if self.detail_index < 2 else "Message your swarm…")
        task = self.goal.toPlainText().strip()
        if self.command_requests.isChecked() or self.blocked_command_draft != task:
            self.blocked_command_draft = None
        self.review_and_send.setVisible(bool(self.blocked_command_draft and
                                             self.review_and_send.data() == (task, self.selected_model)))
        over_limit = len(task.encode("utf-8")) > MAX_TASK_BYTES
        api_notice = ""
        if api and requires_api_key(api["provider"]) and not self._api_store.api_key(api["id"]):
            api_notice = f'Add a key for {api["name"]} in API connections.'
        ready = not api_notice if api else not self.model_notice and not self.gpu_notice and self.unload_client is None
        recheck = self.can_recheck and not api
        self.run.set_glyph("refresh" if recheck and not question else "send")
        self.run.setAccessibleName(f"Reply to {question['role']}" if question else
                                   "Retry model check" if recheck else "Send goal")
        self.run.setToolTip(self.run.accessibleName() + " (Enter)")
        self.run.setEnabled(bool(not choosing and confirmed and not busy and (api or local_path or self.endpoint) and
                                 (recheck or ready and (task or images) and not over_limit and (not images or vision))))
        if question:
            self.run.setEnabled(bool(task and not over_limit))
        elif self.reply_selection.text():
            self.run.setToolTip("Ask the selected team about this quote without running tools (Enter)")
        elif not busy and not report_only and not images and direct_tab_request(task):
            self.run.setEnabled(True)
            self.run.set_glyph("send")
            self.run.setAccessibleName("Open tab")
            self.run.setToolTip("Open in DREN without sending this to a model (Enter)")
        self.run.setVisible(not busy or bool(question))
        self.stop.setVisible(busy and not question)
        self.stop_action.setVisible(bool(busy))
        self.goal.setReadOnly(busy and not question)
        for control in (self.pattern, self.model, self.context_policy, self.agent_limit, self.step_limit):
            control.setEnabled(not busy)
        self.pattern.setEnabled(not busy and not report_only)
        isolated = adaptive and self.context_policy.currentData()
        allow_reuse = adaptive and not report_only and not isolated and self._private_model()
        self.previous_work.setEnabled(not busy and not report_only and not isolated)
        self.previous_work.model().item(1).setEnabled(bool(allow_reuse))
        if not allow_reuse and self.previous_work.currentData() == "related":
            with QSignalBlocker(self.previous_work):
                self.previous_work.setCurrentIndex(0)
        self.change_model.setVisible(not choosing)
        selected_name = self.model.currentText() if confirmed else "Choose model"
        destination = ""
        if api:
            destination = api["base_url"] or PROVIDERS[api["provider"]][0]
        elif self.endpoint and not local_path and not loopback_endpoint(self.endpoint):
            remote = QUrl(self.endpoint)
            remote.setUserInfo(None)
            remote.setQuery(None)
            remote.setFragment(None)
            destination = remote.toDisplayString()
        # Avoid rebuilding the menu on every streamed update or draft keystroke.
        active = confirmed and not choosing
        metadata = self.thinking_options.get(model, {}) if not source else {}
        route = (api if active else None, self._api_store,
                 (model, source, thinking_mode, metadata) if active and not api else None)
        if route != self._model_controls_route:
            self._model_controls_route = route
            self.capacity_panel.reset(self._destination())
            self.refresh_capacity()
            if active and not api and thinking_mode in ("toggle", "named"):
                self.model_controls.set_local(self.model_thinking, metadata)
            else:
                self.model_controls.set_route(route[0], self._api_store,
                                              reasoning_required=active and not api and thinking_mode == "required")
        self.model_controls.enable_answer_detail(active)
        if (busy or self.show_settings.isChecked()) != self.sample_clock.isActive():
            if busy or self.show_settings.isChecked():
                self.sample_clock.start()
            else:
                self.sample_clock.stop()
        if self.show_settings.isChecked():
            self._capacity_details()
        self.model_controls.setEnabled(not busy)
        self._layout_model_controls()
        model_details = destination if confirmed else ""
        if confirmed and api and api["model"] != selected_name:
            model_details = f'{api["model"]}\n{destination}'
        self.change_model.set_model_name(selected_name, False, details=model_details)
        self.confirm_model.setVisible(bool(self.model.count()))
        self.confirm_model.setEnabled(bool(choosing and not busy and self.model.count() and
                                          (not api_notice if api else recheck or not self.model_notice)))
        self.confirm_model.setText("Retry model check" if recheck else "Continue")
        self.model.setVisible(bool(self.model.count()))
        self.history.setVisible(not choosing and len(self.runs) > 1 and (not self.sheet or self.sheet.surface.width() >= 610))
        self.notice.setVisible(bool(self.notice.text()))
        setup_hint = api_notice if api else self.model_notice or self.gpu_notice
        if not setup_hint:
            if not model:
                setup_hint = "Install a text model to start a swarm chat."
            elif destination:
                setup_hint = f"Messages will be sent to {destination}."
            elif self.detail_index >= 1:
                if thinking_mode == "required":
                    setup_hint = "This model always streams thinking before each agent’s answer."
                elif thinking_mode:
                    setup_hint = "This model can stream thinking for each agent."
                else:
                    setup_hint = "This model sends answers without a separate thinking stream."
        self.setup_hint.setText(setup_hint)
        self.setup_hint.setVisible(bool(setup_hint))
        self.pick_thinking_model.setVisible(bool(choosing and model and not api and not thinking_mode
                                                and not self.model_notice))
        self.pick_thinking_model.setEnabled(not busy)
        hint = api_notice if api else self.model_notice or self.gpu_notice
        if not hint and over_limit:
            hint = ("Shorten your reply to 4,096 UTF-8 bytes to send it." if question else
                    "Shorten the goal to 4,096 UTF-8 bytes to send it.")
        elif not hint and self.blocked_command_draft is not None:
            hint = "Machine commands are off. Allow command requests in Permissions to continue."
        if not hint and adaptive and confirmed and not choosing and not busy and self.previous_work.currentData() == "related":
            hint = "This goal can reuse relevant answers from recent shared goals."
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        record = self._selected()
        restart = bool(record and record["pattern"] == "adaptive")
        if record and not restart and (record.get("web_search") or
                                       requires_fresh_preset_retry(record["task"], record.get("command_history"))):
            self.retry.setText("Restart run")
            self.retry.setToolTip("Start every role again using the permissions selected in the composer.")
        else:
            self.retry.setText("Restart goal" if restart else "Retry run")
            self.retry.setToolTip("Start the same goal with fresh agents and a new turn budget." if restart else
                                  "Resume this run from the first unfinished role.")
        retryable = record and record is self.runs[0] and record.get("can_retry") and not record.get("delegated_from")
        self.retry.setVisible(bool(retryable))
        if retryable and not self._quote_retry_valid(record):
            self.retry.setToolTip("The destination changed. Select the passage again in a new message.")
        self.retry.setEnabled(bool(retryable and ready and self._quote_retry_valid(record)
                                   and confirmed and not choosing and not busy and self._matches_run_model(record)
                                   and (not task or task == record.get("task"))
                                   and self.pattern.currentData() == record.get("pattern")
                                   and len(self.security_findings) == record.get("security_finding_count", 0)
                                   and (not record.get("goal_image_count") or images)
                                   and (not images or vision)
                                   and (not restart or all(record.get(key) == value for key, value in self._goal_options().items()))))
        self.export.setEnabled(bool(record and record.get("status") != "running"))
        self.update_unload_action()

    def _layout_model_controls(self):
        width = self.stages.width()
        # The model and effort share one eliding caption. Let the row shrink
        # it alongside permissions and Send without losing the effort label.
        self.change_model.setMaximumWidth(max(90, min(260, width - 222)))

    def _layout_run_settings(self):
        columns = 2 if self.stages.width() < scaled_px(690, theme().zoom_percent) else 3
        if self.stages.width() < scaled_px(488, theme().zoom_percent):
            columns = 1
        if columns == self.settings_columns:
            return
        self.settings_columns = columns
        grid = self.settings_box.layout()
        for column in range(3):
            grid.setColumnStretch(column, int(column < columns))
        for i, (caption, control) in enumerate(self.settings_fields):
            row, column = divmod(i, columns)
            grid.addWidget(caption, row * 2, column)
            grid.addWidget(control, row * 2 + 1, column)
        self.agent_panes.setOrientation(Qt.Vertical if columns < 3 else Qt.Horizontal)
        self.agent_panes.setSizes([150, 200] if columns < 3 else [275, 530])

    def update_unload_action(self):
        record = self._selected()
        eligible = bool(record and record.get("backend") == "ollama" and record["status"] != "running" and record["endpoint"] == self.endpoint
                        and loopback_endpoint(self.endpoint))
        self.unload.setVisible(eligible)
        if not eligible:
            self.unload.setEnabled(False)
            return
        model = record["model"]
        in_use = self.engine.busy or bool(self.model_in_use and self.model_in_use(model))
        installed = any(self.model.itemData(i) == (model, "") for i in range(self.model.count()))
        self.unload.setEnabled(not in_use and self.unload_client is None and installed)
        self.unload.setToolTip("Wait for the active model operation to finish." if in_use else
                               f"Release {model} from memory on the local Ollama server before training.")

    def _unload(self):
        self.update_unload_action()
        if not self.unload.isEnabled():
            return
        record = self._selected()
        model = record["model"]
        client = OllamaClient(record["endpoint"], self)
        client.manager.setRedirectPolicy(QNetworkRequest.ManualRedirectPolicy)
        self.unload_client = client
        client.finished.connect(lambda _, payload, error: self._unload_finished(client, model, payload, error))
        self.notice.setText(f"Unloading {model}…")
        self._update_controls()
        if not client.request("unload", "/api/generate", {"model": model, "keep_alive": 0, "stream": False}, 20000):
            self._unload_finished(client, model, None, "The request could not start.")

    def _unload_finished(self, client, model, payload, error):
        if self.unload_client is not client:
            return
        self._close_unload()
        if error:
            message = f"Could not unload {model}. {error}"
        elif not payload or payload.get("done") is not True or payload.get("done_reason") != "unload":
            message = f"Ollama did not confirm the unload request for {model}."
        else:
            message = f"Ollama accepted the unload request for {model}."
        self.notice.setText(message)
        self._update_controls()

    def _close_unload(self):
        if self.unload_client is not None:
            client, self.unload_client = self.unload_client, None
            client.close()
            client.deleteLater()

    def _selected(self):
        index = self.history.currentIndex()
        return self.runs[index] if 0 <= index < len(self.runs) else None

    def _goal_options(self):
        return {"max_agents": self.agent_limit.value(), "max_steps": self.step_limit.value(),
                "memory_mode": self.capacity_panel.mode,
                "isolate_workers": self.context_policy.currentData(),
                "reuse_previous": bool(self.previous_work.currentData() == "related" and self._private_model()
                                       and not self.context_policy.currentData() and not self.security_findings)}

    def _access_options(self):
        if self.security_findings or (self.full_access_action.isChecked() and (
                self.stages.currentWidget() is self.setup or
                self.selected_model != (self.confirmed_model, self._confirmed_source))):
            return dict(security_findings=self.security_findings, reviewed_commands=False, full_access=False,
                        allow_hardware_checks=False, browser_available=False, allow_image_requests=False,
                        web_search_allowed=False)
        options = {"reviewed_commands": self.command_requests.isChecked(),
                   "browser_available": self.browser_dock.available}
        if self.selected_api_profile:
            if self.full_access_action.isChecked() and self._connected_account():
                options.update(account_tool_names=self.full_access_choices - {AUTO_RESEARCH}, reviewed_commands=False)
                options["browser_available"] = self.browser_dock.available and bool({"open_url", "read_web_tab"} & self.full_access_choices)
            return options
        options.update(full_access=self.full_access_action.isChecked(),
                       allow_hardware_checks=self.hardware_checks_action.isChecked())
        if self.full_access_action.isChecked():
            options["automatic_full_checks"] = "host_run_command" in self.full_access_choices
            selected = self.full_access_choices.intersection(dict(registry_options(allow_memory=self.memory_available())))
            selected = selected.union(self.full_access_choices.intersection({"open_file", "read_file_tab"}))
            if self.browser_dock.available and "browser" in self.full_access_choices:
                selected = selected.union(WEB_TAB_TOOLS)
            if selected and self._private_model():
                options["registry_tools"] = selected
            options["review_custom_commands"] = "operator" in self.full_access_choices and "run_command" not in selected
            if "skills" in self.full_access_choices and self.pattern.currentData() == "adaptive" and self._private_model():
                options["skills_enabled"] = True
            options["web_search_allowed"] = "search_web" in self.full_access_choices
            options["browser_available"] = self.browser_dock.available and "browser" in self.full_access_choices
        if self.pattern.currentData() == "adaptive":
            options.update(attachments=list(self.image_draft.images),
                           vision_supported=not self._confirmed_source and self.confirmed_model in self.vision_models,
                           allow_image_requests=self.image_requests_action.isChecked())
        return options

    def _task_access(self, task):
        """Keep file and markup requests on the tool channel, away from the text-only web shortcut."""
        from swarm_browser_protocol import INTERACTION, READ_REQUEST, browser_task, user_urls
        options = self._access_options()
        focused = named_device_request(task)
        registry = "account_tool_names" if self.selected_api_profile else "registry_tools"
        if "search_papers" in options.get(registry, ()):
            options[registry] = frozenset(options[registry]).difference({"search_papers"})
        if focused and focused in options.get(registry, ()):
            options.update(browser_available=False, **{registry: frozenset({focused})})
            return options
        visible = selected_reader(self.browser_dock)
        about_tab = visible and preview_question(task) and not (
            user_urls(task) or requested_web_query(task))
        if not browser_task(task) and not about_tab:
            return options
        file_selected = self.browser_dock.tabs.currentWidget() is not None and not self.browser_dock.active_browser()
        granted = options.get(registry, ())
        if about_tab and visible in granted and not INTERACTION.search(task):
            reader = visible
        elif (file_selected and READ_REQUEST.match(task) and not re.search(r"\bbrowser\b", task, re.I)):
            reader = "read_file_tab"
        elif ("read_web_tab" in granted and re.search(r"\b(?:structure|markup|html|source|dom)\b", task, re.I)
              and not INTERACTION.search(task) and not user_urls(task)):
            reader = "read_web_tab"
        else:
            return options
        options["browser_available"] = False
        if registry in options:
            options[registry] = frozenset(granted).intersection({reader})
        return options

    def _goal_for_send(self, message):
        """Resolve only standalone continuations against the goal the user is viewing."""
        kind = followup_kind(message)
        if not kind:
            return message, {}
        source = next(self._session.regular_runs(), None)
        if (not source and kind == "retry" and self.previous_work.currentData() == "recent"
                and not self.context_policy.currentData() and not self.security_findings):
            # Restored text has no executable run or permissions. Keep "try again"
            # as the current message and let the model see the eligible local context.
            if next(self._session.conversation(), None):
                return message, {}
        if (not source or source["run_number"] <= self.followup_boundary
                or not self._matches_run_model(source) or source.get("standalone_goal")
                or self.previous_work.currentData() == "off"):
            raise ValueError("Enter the goal you want this model to work on.")
        if source.get("goal_image_count") and not self.image_draft.images:
            raise ValueError("Attach the goal’s images again to continue it, or enter a new goal.")
        if source.get("security_finding_count") and not self.security_findings:
            raise ValueError("Share the report findings again to continue this review.")
        original = source.get("original_goal", source["task"])
        method = message if kind == "method" else source.get("followup_method", "")
        task = f"{original}\n\n{method}" if method else original
        if len(task.encode("utf-8")) > MAX_TASK_BYTES:
            raise ValueError("Enter a shorter goal with the method you want to use. The combined goal exceeds 4,096 UTF-8 bytes.")
        return task, {"user_message": message, "original_goal": original, "followup_method": method,
                      "follows_run": source["run_number"]}

    def _enable_review_and_send(self):
        draft = self.goal.toPlainText().strip()
        if (self.engine.busy or not self.run.isEnabled() or not draft or self.blocked_command_draft != draft
                or self.review_and_send.data() != (draft, self.selected_model)):
            return
        self.command_requests.setChecked(True)
        self._start()

    def _command_access_allows(self, task, *, resubmit=True):
        if self.security_findings:
            if self.image_draft.images or requests_local_command(task) or requested_web_query(task):
                self._image_error("Remove the report to use commands, images or web search.")
                return False
            return True
        if self.full_access_action.isChecked() or self.command_requests.isChecked() or not requests_local_command(task):
            return True
        self.blocked_command_draft = self.goal.toPlainText().strip()
        self.review_and_send.setData((self.blocked_command_draft, self.selected_model) if resubmit else None)
        self._update_controls()
        menu = self.command_access.menu()
        menu.setActiveAction(self.review_and_send if self.review_and_send.isVisible() else self.command_requests)
        menu.popup(self.command_access.mapToGlobal(self.command_access.rect().topLeft()))
        return False

    def _image_error(self, message):
        self.notice.setText(message)
        self.notice.show()

    def _resolve_image(self, token, attachment):
        try:
            self.engine.resolve_image(token, attachment)
        except (ValueError, OSError) as exc:
            self._image_error(str(exc))

    def _update_image_review(self, snapshot):
        request = snapshot.get("image_review")
        if self.image_review and (not request or self.image_review.token != request["token"]):
            self.image_review.hide()
            self.image_review.deleteLater()
            self.image_review = None
        if request and self.image_review is None:
            self.image_review = ImageReview(request, snapshot["model"], self.conversation)
            self.image_review.decided.connect(self._resolve_image)
            self.review_slot.addWidget(self.image_review)
            self.image_review.show()

    def _update_command_review(self, snapshot):
        review = snapshot.get("command_review")
        if review and review.get("authorization") == "hardware_for_run":
            review = None
        if self.command_review and (not review or self.command_review.token != review["token"]):
            self.command_review.hide()
            self.command_review.deleteLater()
            self.command_review = None
        if not review:
            return
        if self.command_review is None:
            if review["command"] == "operator_command":
                self.command_review = OperatorCommandReview(review, snapshot["model"], self.conversation)
                self.command_review.submit.connect(self._submit_operator_command)
                self.command_review.declined.connect(lambda token: self.engine.resolve_command(token, False))
            else:
                self.command_review = CommandReview(review, self.run_number, snapshot["model"],
                                                    snapshot["endpoint"], self.conversation)
                if review.get("notes_phase") == "share":
                    self.command_review.set_notes_preview(self.engine.notes_preview(review["token"]))
                if snapshot.get("backend") == "api" and not review.get("notes_phase"):
                    destination = snapshot.get("provider_name") or snapshot.get("provider", "")
                    route = snapshot.get("endpoint") or PROVIDERS[snapshot["provider"]][0]
                    self.command_review.destination.setText(
                        f'Allow once shares this output with {destination} ({snapshot["model"]}) via {route}.')
                self.command_review.decided.connect(self.engine.resolve_command)
            self.review_slot.addWidget(self.command_review)
            self.command_review.show()
        if review["status"] == "running":
            self.command_review.set_running()

    def _submit_operator_command(self, token, argv, cwd):
        try:
            self.engine.resolve_operator_command(token, argv, cwd)
        except (OSError, ValueError) as exc:
            if self.command_review and self.command_review.token == token:
                self.command_review.show_error(str(exc))

    def _destination(self, choice=None):
        choice = choice or self.selected_model
        profile = self._api_profiles.get(choice[1])
        if profile:
            return ("api", profile["id"], profile["provider"], profile["base_url"], profile["model"], *provider_route(profile))
        return (*choice, self.endpoint)

    def _resume_model_id(self, choice):
        # No raw endpoint, path, account identifier or credentials in preferences.
        profile = self._api_profiles.get(choice[1])
        route = self._destination(choice)
        if profile:
            route += (profile.get("account_ref", ""),)
        elif choice[1]:
            route = ("checkpoint", *choice)
        return hashlib.sha256(json.dumps(route).encode()).hexdigest()

    def _account_state_changed(self):
        if self.sender() is not getattr(self._api_store, "account", None):
            return
        if self._pending_account_grant is not None:
            if self._api_store.account.state == "checking":
                return
            route, requested = self._pending_account_grant
            self._pending_account_grant = None
            if (self.full_access_action.isEnabled() and not self.engine.busy and self._connected_account()
                    and self._session.current_resume() and self._resume_model_id(self.selected_model) == route):
                choices = requested.intersection(dict(self._full_access_options(True)))
                if choices:
                    self._grant_access(choices, True)
            return
        if self._session.restore_pending:
            self._restore_session_model()
        elif self.full_access_action.isChecked() and self._confirmed_source.startswith("api:"):
            from session_identity import swarm_binding
            if not swarm_binding(self):
                self._reset_full_access()

    def _restore_session_model(self):
        """Resume a selection once its catalog and any identity check arrive. Never send a turn."""
        session = self._session
        if (not session.restore_pending or self.engine.busy or self.stages.currentWidget() is self.setup
                or self.full_access_dialog is not None):
            return
        saved = session.resume
        index = next((i for i in range(self.model.count())
                      if self._resume_model_id(self.model.itemData(i)) == saved["model"]), -1)
        if index < 0:
            return
        if not session.current_resume():
            session.restore_pending = False
            return
        choice = self.model.itemData(index)
        if not self.confirmed_model:
            with QSignalBlocker(self.model):
                self.model.setCurrentIndex(index)
            self._apply_model(restoring=True)
        if (self.selected_model != choice or (self.confirmed_model, self._confirmed_source) != choice
                or not saved.get("tools")):
            session.restore_pending = False
            return
        account = self._connected_account()
        if account:
            live = getattr(self._api_store, "account", None)
            if live and live.state in ("idle", "checking"):
                if live.state == "idle" and not self._resume_account_checked:
                    self._resume_account_checked = True
                    live.check()
                return
        elif not self.selected_api_profile and not self._private_model():
            # MainWindow checks Ollama capabilities asynchronously.
            return
        from session_identity import swarm_binding
        session.restore_pending = False
        self._update_controls()
        if (not self.full_access_action.isEnabled() or self.security_findings or
                not (account or self._private_model()) or swarm_binding(self) != saved.get("binding")):
            session.revoke()
            return
        tools = frozenset(saved["tools"]).intersection(dict(self._full_access_options(account)))
        if tools:
            self._set_access_choices(tools, account)
        if tools != set(saved["tools"]):
            session.remember(saved["model"], binding=saved["binding"], tools=tools)

    def _private_model(self):
        if self.selected_api_profile:
            return False
        if self.selected_local_path:
            return True
        model, _ = self.selected_model
        return bool(model and loopback_endpoint(self.endpoint) and not model.casefold().endswith((":cloud", "-cloud"))
                    and (self.private_model_check(model) if self.private_model_check else not self.model_notice))

    def _research_offer(self, text):
        """Offer the model an action, never a pre-approved or pre-executed search."""
        from agent_effort import approve_model_research, model_sources
        from swarm_browser_protocol import browser_task
        if (self.security_findings or self.image_draft.images
                or requested_web_query(text) and (not self.selected_api_profile or self.full_access_action.isChecked())
                or selected_reader(self.browser_dock) and (refers_to_tab(text) or direct_preview_read(text))):
            return None
        account = self._connected_account()
        grants = self.full_access_choices if self.full_access_action.isChecked() else None
        if grants is not None and not (account or self._private_model()):
            raise ValueError("The connection changed. Select the model again.")
        sources = model_sources(text, grants, separate_papers=account)
        if not sources or (browser_task(text) and "site" not in sources):
            return None
        scope = self._quote_scope()
        model, source_id = self.selected_model
        pattern = self.pattern.currentData()

        def current():
            try:
                return (self.engine.busy and self.engine._task == text and self._quote_scope() == scope
                        and self.selected_model == (model, source_id) == (self.confirmed_model, self._confirmed_source)
                        and self.pattern.currentData() == pattern and self._saved_access_current()
                        and not self.security_findings and not self.image_draft.images
                        and self.full_access_action.isChecked() == (grants is not None)
                        and (grants is None or self.full_access_choices == grants and
                             (self._connected_account() if account else self._private_model())))
            except (ValueError, KeyError, OSError, RuntimeError):
                return False

        def approve(source, query):
            return approve_model_research(self, text, source, query, model, grants, separate_papers=account)

        return ResearchOffer(text, sources, current, approve)

    def _run_access_current(self):
        if not self.engine._full_access and self.engine._account_names is None:
            return True  # Per-action reviews have independent approval tokens.
        return (self.full_access_action.isChecked() and self._saved_access_current()
                and (self.confirmed_model, self._confirmed_source) == self.selected_model)

    def _saved_access_current(self):
        # A separate window can revoke this grant without changing the text.
        binding = self._session.resume.get("binding")
        if self.full_access_action.isChecked() and binding:
            from session_identity import swarm_binding
            return self._session.current_resume() and binding == swarm_binding(self)
        return True

    def _session_access_current(self):
        if self._saved_access_current():
            return True
        self._reset_full_access()
        self._image_error("This team's model or permissions changed. Review access before sending.")
        return False

    def _start(self):
        if not self.run.isEnabled() or not self._session_access_current():
            return
        excerpt = self.reply_selection.text()
        if excerpt and self._selection_scope != self._quote_scope():
            self.reply_selection.clear()
            self._image_error("The model destination changed. Select the passage again.")
            return
        if excerpt and direct_tab_request(self.goal.toPlainText().strip()):
            self._image_error("Remove the quote to open a tab.")
            return
        if not excerpt and not self._reply_token and not self.image_draft.images and not self.security_findings:
            mismatch = preview_mismatch(self.goal.toPlainText().strip(), selected_reader(self.browser_dock))
            if mismatch:
                self._image_error(mismatch)
                return
            from tab_requests import requested_file_tab
            try:
                path = requested_file_tab(self.goal.toPlainText().strip())
            except ValueError as error:
                self._image_error(str(error))
                return
            if path is not None:
                if self.browser_dock.open_file(path) is not None:
                    self.goal.clear()
                    self.notice.clear()
                return
            def report(message):
                if message:
                    self._image_error(message)
                else:
                    self.goal.clear()
                    self.notice.clear()
            if open_direct_web(self.browser_dock, self.goal.toPlainText(), report):
                return
        if self._reply_token:
            try:
                if self.engine.answer_question(self._reply_token, self.goal.toPlainText().strip()):
                    # The composer resets with signals blocked. Persist the
                    # accepted reply even if DREN closes before the next turn.
                    self._session.changed()
            except ValueError as exc:
                self.notice.setText(str(exc))
                self.notice.show()
            return
        if self.can_recheck and not self.selected_api_profile:
            self.recheck_model.emit()
            return
        model, source = self.selected_model
        local_path = self.selected_local_path
        api = self.selected_api_profile
        pattern = self.pattern.currentData()
        message = self.goal.toPlainText().strip() or "Describe the attached images."
        self.notice.clear()
        try:
            focused = named_device_request(message)
            if (focused and not (excerpt or self.security_findings or self.image_draft.images)
                    and (self._private_model() or self._connected_account())):
                if focused in CONTEXT_TOOL_NAMES and self._private_model() and not self.memory_available():
                    self.notice.setText("Turn on local notes in Chat → Memory first.")
                    return
                if not self.full_access_action.isChecked() or focused not in self.full_access_choices:
                    self.notice.setText(f"Enable {TOOL_TITLES[focused]} in Full access.")
                    self._configure_full_access()
                    return
            if not excerpt and not self._command_access_allows(message):
                return
            task, continuation = (message, {}) if excerpt else self._goal_for_send(message)
            options = self._task_access(task)
            options.update(response_verbosity=self.model_controls.response_verbosity())
            if excerpt:
                options["selected_excerpt"] = excerpt
            elif not continuation:
                options["research_offer"] = self._research_offer(message)
            if pattern == "adaptive":
                options.update(self._goal_options())
            options["standalone_goal"] = self.previous_work.currentData() == "off"
            if (self.previous_work.currentData() == "recent" and not options.get("isolate_workers")
                    and not self.security_findings):
                options["conversation"] = self._session.conversation(repeat=bool(continuation))
            options["web_search_message"] = message
            if task != message and not self._command_access_allows(task):
                return
            if api:
                options.update(api_profile=api, api_key=self._api_store.api_key(api["id"]))
            if not local_path:
                options["model_options"] = self.model_controls.options()
            destination = api["base_url"] if api else "" if local_path else self.endpoint
            if self._private_model():
                from context_growth import enabled
                options["auto_context"] = enabled(model, local_path, destination,
                                                  None if local_path else self.context_parameters.get(model))
            mode = self._thinking_mode(model, source)
            if self.engine.start(task, model, destination, pattern,
                                 local_path=local_path or None,
                                 thinking_supported=bool(mode),
                                 native_thinking_mode=self.native_thinking_modes.get(local_path, ""),
                                 thinking_enabled=mode == "required" or self.model_thinking.isChecked(),
                                 **options):
                if continuation:
                    self.runs[0].update(continuation)
                    self._show_run()
                self.reply_selection.clear()
                self.goal.clear()
                self.image_draft.clear()
                self._remove_report()
                self.transcript.pop.play(self.run_number)
        except ValueError as exc:
            self.notice.setText(str(exc))
            self.notice.show()

    def _retry(self):
        if self.retry.isEnabled() and self._session_access_current():
            if not self.runs or not self._matches_run_model(self.runs[0]) or not self._quote_retry_valid(self.runs[0]):
                return
            self.notice.clear()
            source = self.runs[0]
            if not source.get("selected_excerpt") and not self._command_access_allows(source["task"], resubmit=False):
                return
            try:
                options = self._task_access(source["task"])
                options["standalone_goal"] = bool(source.get("standalone_goal") or self.previous_work.currentData() == "off")
                if not options["standalone_goal"] and self.previous_work.currentData() == "recent" and not self.security_findings:
                    options["conversation"] = self._session.conversation(repeat=True)
                if self.selected_api_profile:
                    options["api_key"] = self._api_store.api_key(self.selected_api_profile["id"])
                options["web_search_message"] = source.get("user_message", source["task"])
                if not source.get("selected_excerpt") and "user_message" not in source:
                    options["research_offer"] = self._research_offer(source["task"])
                mode = self._thinking_mode(*self.selected_model)
                started = self.engine.retry(thinking_enabled=mode == "required" or self.model_thinking.isChecked(), **options)
            except ValueError as exc:
                self._image_error(str(exc))
                return
            if started:
                self.image_draft.clear()
                self._remove_report()
                self.runs[0]["retry_of"] = source["run_number"]
                # The engine retries the original provider options, even if
                # the picker was edited while reading the previous reply.
                if self.selected_api_profile:
                    self.runs[0]["_turn_profile"] = source.get("_turn_profile", ())
                    self._render_transcript(self._selected())
                for key in ("original_goal", "followup_method", "user_message", "follows_run"):
                    if key in source:
                        self.runs[0][key] = source[key]
                if "user_message" in source:
                    self._render_transcript(self.runs[0])
                fresh = source["pattern"] == "adaptive" or source.get("web_search") or requires_fresh_preset_retry(
                    source["task"], source.get("command_history"))
                self.runs[0]["reused_steps"] = ([] if fresh else
                                               [step["id"] for step in source["steps"] if step["status"] == "completed"])

    def _changed(self, snapshot):
        if snapshot["status"] == "idle":
            return
        if snapshot["status"] == "running" and self.started is None:
            self.started = monotonic()
            if not self.full_access_action.isChecked():
                self.hardware_checks_action.setChecked(False)
            parent = self._selected()
            self.run_number += 1
            self._retry_quote_scope = self._quote_scope() if snapshot.get("selected_excerpt") else None
            self.runs.insert(0, {**snapshot, "run_number": self.run_number,
                                 "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            self.runs[0]["_turn_profile"] = self.model_controls.turn_profile()
            if self.selected_api_profile:
                from session_identity import swarm_binding
                self.runs[0]["_history_binding"] = swarm_binding(self)
                self.runs[0]["_persistent"] = self.engine._model_options.get("openai_effort") == "persistent"
            if self.incoming_task:
                self.runs[0]["delegated_from"] = self.incoming_task.source.team_name
            if parent and parent["run_number"] < self.run_number - 1:
                self.runs[0]["conversation_parent"] = parent["run_number"]
            for retired in self.runs[HISTORY_LIMIT:]:
                self._session.retire(retired)
            del self.runs[HISTORY_LIMIT:]
            self._session.changed()
            oldest = self.runs[-1]["run_number"]
            self._collapsed_traces = {key for key in self._collapsed_traces if key[0] >= oldest}
            self._expanded_receipts = {key for key in self._expanded_receipts if key[0] >= oldest}
            self._expanded_research = {n for n in self._expanded_research if n >= oldest}
            title = " ".join(snapshot["task"].split())[:48] or f"Run {self.run_number}"
            with QSignalBlocker(self.history):
                self.history.insertItem(0, title)
                if self.history.count() > HISTORY_LIMIT:
                    self.history.removeItem(HISTORY_LIMIT)
                self.history.setCurrentIndex(0)
            if self.view_pages[self.view_tabs.currentIndex()] is not self.inspector:
                self.show_view(self.transcript)
            self.show_settings.setChecked(False)
            if self.stages.isVisible():
                self.clock.start()
        if not self.runs:
            return
        self.runs[0].update(snapshot)
        persistent = self.runs[0].get("_persistent") and snapshot["status"] == "running"
        if snapshot["status"] != "running":
            self.turn_activity.clear_progress()
        self.turn_activity.refresh()
        self.persistent_status.set_turn(self.started if persistent else None,
                                        waiting=bool(snapshot.get("pending_question") or self.engine.waits.active))
        history = snapshot.get("command_history")
        if history:
            activity_store().swarm((id(self), self.run_number), history)
        self._update_command_review(snapshot)
        self._update_image_review(snapshot)
        if self.started is not None:
            self.runs[0]["elapsed_seconds"] = round(monotonic() - self.started, 2)
        if self._selected() is self.runs[0]:
            self._show_run()
        else:
            self._update_question_link()

    def _finished(self, snapshot):
        self._changed(snapshot)
        handoff = self.incoming_task
        if handoff:
            handoff.finish(snapshot)
        self._session.changed()
        self.clock.stop()
        self.started = None
        if not handoff and snapshot["status"] == "completed" and self.previous_work.currentData() == "related":
            self.previous_work.setCurrentIndex(0)
        scroll = self.output.verticalScrollBar()
        reading_worker = self.reading.currentWidget() is self.inspector and (
            self.assignment.isChecked() or self.output.textCursor().hasSelection() or scroll.value() < scroll.maximum())
        if self.runs and self._selected() is self.runs[0] and self.roles.topLevelItemCount() and not reading_worker:
            index = next((i for i, step in enumerate(snapshot["steps"]) if step["status"] == "failed"), None)
            if snapshot["status"] == "completed" or (snapshot["status"] == "limited" and snapshot.get("result")):
                index = 0 if snapshot["pattern"] == "adaptive" else len(snapshot["steps"]) - 1
                self.assignment.setChecked(False)
            if index is not None:
                self.roles.setCurrentItem(self.role_items[snapshot["steps"][index]["id"]])
        self._update_controls()
        if snapshot["status"] == "completed" and snapshot.get("result"):
            self.reply_actions.turn_finished(self.goal, current=bool(self.runs and self._selected() is self.runs[0]))

    def _show_run(self):
        record = self._selected()
        if record:
            steps = record["steps"]
            duration = record.get("elapsed_seconds", 0)
            name = record.get("provider_name") or chat_model_title({"name": record["model"], "path": record.get("local_path")})
            if record["pattern"] == "adaptive":
                status = "Limit reached" if record["status"] == "limited" else record["status"].capitalize()
                summary = (f"{status} ({duration:.1f} s)\n{name}\n{len(steps)}/{record['max_agents']} agents"
                           f"\n{record['steps_used']}/{record['max_steps']} turns")
            else:
                summary = f"{record['status'].capitalize()} ({duration:.1f} s)\n{name}\n{record['pattern'].capitalize()}"
        else:
            planned_roles = WORKFLOWS.get(self.pattern.currentData(), ("lead",))
            steps = [{"id": role, "role": role.title()} for role in planned_roles]
            summary = ""
        stream_only = self._render_transcript(record)
        self.view_tabs.setTabToolTip(self.view_pages.index(self.inspector), summary)
        self.roles.setAccessibleDescription(summary)
        self.run_error.setText(record.get("error", "") if record else "")
        self.run_error.setVisible(bool(self.run_error.text()))
        with QSignalBlocker(self.roles):
            run_number = record["run_number"] if record else None
            if self.shown_run != run_number or (not record and list(self.role_items) != [s["id"] for s in steps]):
                self.role_items.clear()
                self.roles.clear()
                self.shown_run = run_number
                with QSignalBlocker(self.assignment):
                    self.assignment.setChecked(False)
            self.roles.setRootIsDecorated(any(step.get("parent") for step in steps))
            for i, step in enumerate(steps):
                item = self.role_items.get(step["id"])
                if item is None:
                    parent_item = self.role_items.get(step.get("parent"))
                    item = QTreeWidgetItem(parent_item if parent_item is not None else self.roles)
                    self.role_items[step["id"]] = item
                    item.setData(0, Qt.UserRole, i)
                    if parent_item is not None and parent_item.childCount() == 1:
                        parent_item.setExpanded(True)
                item.setText(0, step["role"])
                status = "Planned"
                if record:
                    status = "Thinking" if self._active_thinking(record, step) else step["status"].capitalize()
                    status = command_progress(record, step) or status
                if record and step.get("seconds") and step["status"] != "pending":
                    status += f" ({step['seconds']:.1f} s)"
                item.setText(1, status)
                item.setToolTip(1, status)
            if steps and self.roles.currentItem() is None:
                self.roles.setCurrentItem(self.roles.topLevelItem(0))
        self._show_output()
        if stream_only:
            self._show_thinking()
        else:
            self._update_controls()

    def _active_thinking(self, record, step):
        if self.runs and record is self.runs[0] and record["status"] == "running" and step["status"] == "running":
            return self.engine.live_thinking(step["id"])
        return ""

    def _show_thinking(self, *_):
        if self.reading.currentWidget() is not self.thinking_panel:
            return
        record = self._selected()
        steps = record["steps"] if record else []
        number = record["run_number"] if record else None
        choices = [(step["id"], step["role"]) for step in steps]
        if choices != getattr(self, "_thinking_choices", None) or number != getattr(self, "_thinking_run", None):
            previous = self.thinking_role.currentData() if number == getattr(self, "_thinking_run", None) else None
            with QSignalBlocker(self.thinking_role):
                self.thinking_role.clear()
                self.thinking_role.addItem("Follow activity", "")
                for key, role in choices:
                    self.thinking_role.addItem(role, key)
                self.thinking_role.setCurrentIndex(max(0, self.thinking_role.findData(previous or "")))
            self._thinking_run, self._thinking_choices = number, choices
        self.thinking_role.setVisible(bool(steps))
        model = record["model"] if record else self.confirmed_model
        available = (record["thinking_available"] if record else
                     bool(self._thinking_mode(model, self._confirmed_source)))
        requested = (record["thinking_requested"] if record else self._thinking_mode(model, self._confirmed_source) == "required"
                     or self.model_thinking.isChecked())
        chosen = self.thinking_role.currentData()
        step = next((s for s in steps if s["id"] == chosen), None)
        if not step:
            step = (next((s for s in steps if self._active_thinking(record, s)), None) or
                    next((s for s in reversed(steps) if self.engine.recorded_thinking(number, s["id"])), None) or
                    next((s for s in steps if s["status"] == "running"), None))
        trace = self.engine.recorded_thinking(number, step["id"]) if step else ""
        if trace:
            state = "Thinking" if self._active_thinking(record, step) else "Recorded thinking"
            message = f'{state} for {step["role"]} in run {number}'
        elif not available:
            api = self.selected_api_profile
            name = record.get("provider_name") if record else api["name"] if api else ""
            path = record.get("local_path") if record else self.confirmed_local_path
            display = name or chat_model_title({"name": model, "path": path}) or "This model"
            message = f"{display} does not provide a separate thinking stream in DREN."
        elif not requested:
            message = f"Thinking was turned off for run {number}." if record else "Thinking is turned off for the next run."
        elif not record:
            message = f"Send a goal to see thinking from {model}."
        elif step and step["status"] == "pending":
            message = f'{step["role"]} is queued.'
        elif step and record["status"] == "running" and step["status"] == "running":
            message = f'Waiting for {step["role"]} to send thinking…'
        else:
            message = (f'{step["role"]} returned no separate thinking for this run.' if step else
                       "No agent returned separate thinking for this run.")
        self.thinking_status.setText(message)
        self.thinking_choose_model.setVisible(not available)
        self.thinking_choose_model.setEnabled(not self.engine.busy)
        self.thinking_text.setVisible(bool(trace))
        self.thinking_space.setVisible(not trace)
        self._stream_plain_text(self.thinking_text, trace)

    @staticmethod
    def _stream_plain_text(view, text):
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        previous = view.toPlainText()
        if text == previous:
            return
        if not previous or not text.startswith(previous):
            view.setPlainText(text)
            return
        scroll = view.verticalScrollBar()
        position = scroll.value()
        cursor = view.textCursor()
        follow = not cursor.hasSelection() and position == scroll.maximum()
        # An append at the selection boundary would extend the selection.
        selected = (cursor.anchor(), cursor.position()) if cursor.hasSelection() else None
        tail = QTextCursor(view.document())
        tail.movePosition(QTextCursor.End)
        tail.insertText(text[len(previous):])
        if selected and (cursor.anchor(), cursor.position()) != selected:
            cursor.setPosition(selected[0])
            cursor.setPosition(selected[1], QTextCursor.KeepAnchor)
            view.setTextCursor(cursor)
        scroll.setValue(scroll.maximum() if follow else position)

    def _disclosure_block(self, anchor):
        if anchor in self.transcript.command_blocks:
            return self.transcript.command_blocks[anchor]
        return self.transcript.thought_blocks[anchor].previous()

    def _reply_options(self, menu, index):
        prefix = self._reply_sources[:index + 1]
        goal = prefix[-1][0]
        branch = menu.addAction("Branch in new chat", lambda: self.branch_to_chat(prefix))
        branch.setEnabled(self.branch_to_chat is not None and not self.engine.busy)
        menu.addSeparator()
        menu.addAction("Copy goal", lambda: QApplication.clipboard().setText(goal))
        edit = menu.addAction("Edit goal…", lambda: self._edit_goal(goal))
        edit.setEnabled(not self.engine.busy and not self.goal.toPlainText())

    def _edit_goal(self, goal):
        if not self.engine.busy and not self.goal.toPlainText():
            self.goal.setPlainText(goal)
            self.goal.setFocus()
            self.goal.moveCursor(QTextCursor.End)

    def _render_transcript(self, record, *, disclosure=None):
        archived = self._session.recent()
        if record is None and not archived:
            self._transcript_markup = ""
            self.transcript.set_goals_html("")
            self.reply_actions.thinking.set_labels([])
            self._reply_sources = []
            self.reply_actions.set_items({}, {})
            return
        colors = surface_colors(self.transcript)
        items, pairs = {}, []

        below = set()

        def finished_reply(key, prompt, answer, metrics):
            if not answer:
                return ""
            ordinal = len(pairs)
            pairs.append((prompt, answer))
            items[ordinal] = (key, answer)
            speed = reply_speed_footer(metrics, colors["muted"], ordinal)
            if not speed:
                below.add(ordinal)
            def layout(body, inline):
                return reply_blocks(body, inline, zoom=theme().zoom_percent,
                                    reply_index=None if speed else ordinal)
            if "**Sources**" in answer:
                from agent_research import inline_sources
                blocks = inline_sources(answer, colors["accent"], layout=layout)
                if blocks:
                    return blocks + speed
            return layout(answer, linked_text) + speed

        parts = [f"<style>p {{margin: 5px 0 11px 0;}} h4 {{margin: 14px 0 4px 0; "
                 f"color: {colors['heading']};}} small {{color: {colors['muted']};}} "
                 f"a {{color: {colors['heading']}; font-weight: 600;}}</style>"]
        thoughts, answers = {}, {}
        index = self.history.currentIndex()
        for i, row in enumerate(archived, 1):
            goal = escape(row["goal"]).replace("\n", "<br>")
            author = "Another swarm" if delegated_skip(row.get("route")) is not None else "You"
            parts.append(f"<h4 align='right'>{author}</h4><p style='white-space:pre-wrap; margin:10px 0 16px 0'>"
                         f"<a name='sent-goal-{i}'></a>{goal}</p>")
            for role, question, answer in row["questions"]:
                parts.extend((f"<h4>{escape(role)} asks</h4>", paragraphs(question),
                              "<h4 align='right'>You</h4>", f"<p align='right'>{escape(answer)}</p>"))
            if row["answer"]:
                if row["status"] == "limited":
                    parts.append("<h4>Partial answer</h4>")
                parts.append(finished_reply(f"saved-{id(row)}", row["goal"], row["answer"], {}))
            elif row["status"] != "completed":
                parts.append(f"<p><b>{escape(row['status'].capitalize())}</b></p>")
        for run in reversed(self.runs[index:]):
            goal = escape(run.get("user_message", run["task"])).replace("\n", "<br>")
            goal = passage_preview(run.get("selected_excerpt"), colors["accent"]) + goal
            author = escape(run.get("delegated_from", "You"))
            parts.append(f"<h4 align='right'>{author}</h4><p style='white-space:pre-wrap; margin:10px 0 16px 0'>"
                         f"<a name='sent-goal-{run['run_number']}'></a>{goal}</p>")
            capacity = run.get("capacity")
            if capacity and run["status"] == "running" and run.get("pattern") == "adaptive":
                status = capacity_summary(capacity)
                local = _local_capacity(run.get("model", ""), run.get("endpoint", self.endpoint),
                                        api=run.get("backend") == "api", native=run.get("backend") == "local")
                if capacity["waiting_for"] == "provider":
                    status += f" · Provider cooldown {(capacity['cooldown_ms']+999)//1000} s"
                elif local and capacity["waiting_for"] == "shared":
                    status += " · Waiting for a shared model slot"
                elif local and capacity["waiting_for"] == "memory":
                    status += " · Waiting for memory"
                if local:
                    status = f'<a href="capacity:details">{status} ›</a>'
                # A lone sleeper is already identified by the live countdown.
                if not (capacity.get("sleeping") == 1 and not (capacity["running"] or capacity["queued"])
                        and not capacity.get("waiting_for")):
                    parts.append(f'<p><small>{status}</small></p>')
            if run.get("security_finding_count"):
                total = run["security_finding_count"]
                parts.append(f"<p align='right'><small>{total:,} shared {'finding' if total == 1 else 'findings'}</small></p>")
            number = run["run_number"]
            timeline = self.engine.activity_timeline(number)
            profile = run.get("_turn_profile")
            if profile and run["status"] != "running":
                duration = elapsed_label(run["elapsed_seconds"]) if "elapsed_seconds" in run else ""
                parts.append(profile_html(profile, colors["muted"], inline=True, duration=duration))
            for step in run.get("steps", ()):
                if step.get("sleep_returns") and not step.get("sleeping"):
                    parts.append(f'<p><small><b>{escape(step["role"])}</b> &nbsp; '
                                 f'{sleep_note(step["sleep_returns"])}</small></p>')
            for index, entry in enumerate(run.get("tool_history", ())):
                # Actual live process details are already beside the composer.
                if entry["status"] == "running" and entry["name"] in ("run_command", "curl"):
                    continue
                title = escape(TOOL_TITLES.get(entry["name"], entry["name"]))
                view = timeline.tool_commands.get(index) if timeline else None
                if view:
                    opened = (number, f"t{index}") in self._expanded_receipts
                    state = "" if entry["status"] in ("completed", "shared") else " · " + escape(entry["status"])
                    parts.append(f'<p><a name="receipt-{number}-t{index}" href="receipt:{number}/t{index}" '
                                 f'style="color:{colors["muted"]};text-decoration:none">{terminal_mark(colors["muted"])} '
                                 f'{escape(entry["role"])} &nbsp; {escape(view["program"])}{state} '
                                 f'{"⌄" if opened else "›"}</a></p>')
                    if opened:
                        parts.append(command_html(view, colors["muted"], mark=False))
                    continue
                parts.append(f"<p><small><b>{escape(entry['role'])}</b> &nbsp; {title} ({escape(entry['status'])})</small></p>")
            for entry in run.get("skill_history", ()):
                action = {"create_skill": "Create skill", "read_skill": "Read skill", "list_skills": "List skills"}[entry["action"]]
                title = escape(entry["name"])
                parts.append(f"<p><small><b>{escape(entry['role'])}</b> &nbsp; {action} {title} ({escape(entry['status'])})</small></p>")
            search = run.get("web_search")
            if search and search.get("level"):
                number = run["run_number"]
                opened = number in self._expanded_research
                pages = search.get("pages_read", 0)
                status = ("Checking web pages and papers…" if search["level"] == "max" else "Checking web pages…")
                if search["status"] != "searching":
                    status = f"{pages} {'page' if pages == 1 else 'pages'} read"
                    if search["status"] == "partial":
                        status += " · Partial coverage"
                parts.append(f'<p><a href="research:{number}">{"⌄" if opened else "›"} {status}</a></p>')
                if opened:
                    parts.append(f"<p>{escape(search['query'])}</p>")
                    for source in search["sources"]:
                        kind = "Page read" if source.get("read") else "Metadata only"
                        parts.append(f"<p>{escape(source['title'])}<br><small>{kind} · {linked_text(source['url'])}</small></p>")
            elif search:
                if search["status"] == "completed":
                    sources = search["sources"]
                    parts.append("<h4>Search results from Mwmbl</h4>")
                    if sources:
                        for source in sources:
                            parts.append(f"<p>{escape(source['title'])}<br><small>{linked_text(source['url'])}</small></p>")
                    else:
                        parts.append("<p>No matching pages.</p>")
                elif search["status"] == "searching":
                    parts.append("<p><small>Searching Mwmbl…</small></p>")
            count = run.get("goal_image_count", 0)
            if count:
                parts.append(f"<p align='right'><small>{count} {'image' if count == 1 else 'images'} sent to Lead</small></p>")
            if timeline:
                current = run is self.runs[0] and run['status'] == 'running'
                live = self.engine.live_thinking if current else lambda _: ''
                body, traces = render_activity(run, timeline, live, colors,
                                               expanded_receipts=self._expanded_receipts,
                                               collapsed=self._collapsed_traces, recorded_thinking=self.engine.recorded_thinking,
                                               conversation_only=run is not record, live_answers=answers)
                parts.append(body)
                thoughts.update(traces)
            if run["status"] in ("completed", "limited") and run.get("result"):
                if run["status"] == "limited":
                    parts.append("<h4>Partial answer</h4>")
                parts.append(finished_reply(
                    f"run-{number}", run.get("user_message", run["task"]), run["result"], run))
                if run["status"] == "limited":
                    parts.append(paragraphs(run.get("error", "")))
            elif run["status"] != "running":
                parts.extend(("<p><b>", escape("Limit reached" if run["status"] == "limited" else
                                               run["status"].capitalize()), "</b></p>"))
                if run["status"] in ("failed", "limited") and run.get("error"):
                    parts.append(paragraphs(run["error"]))
        markup = "".join(parts)
        self._reply_sources = pairs
        rebuilt = markup != self._transcript_markup
        if not rebuilt and thoughts == self.transcript.thought_text and answers == self.transcript.answer_text:
            if items != self.reply_actions.items:
                self.reply_actions.set_items(items, self.transcript.reply_blocks)
            return
        scroll = self.transcript.verticalScrollBar()
        position = scroll.value()
        previous_scroll_max = scroll.maximum()
        if disclosure:
            header = self._disclosure_block(disclosure)
            header_top = self.transcript.cursorRect(QTextCursor(header)).top()
        selection = self.transcript.textCursor().hasSelection()
        same_run = record is not None and self.shown_run == record["run_number"]
        follow = not selection and position >= previous_scroll_max - 2
        restore = self.transcript.save_reading_position(rebuilt) if same_run and not follow and not disclosure else None
        if rebuilt:
            self._transcript_markup = markup
            self.transcript.set_goals_html(markup)
            self.reply_actions.thinking.set_labels(list(self.transcript.busy_labels))
            self.reply_actions.reserve_space(self.transcript.reply_blocks, below)
        self.transcript.update_streams(thoughts, answers)
        if disclosure and (disclosure in self.transcript.thought_blocks or disclosure in self.transcript.command_blocks):
            # Keep the disclosure at the same reading position even when it opens a long trace.
            header = self._disclosure_block(disclosure)
            cursor = QTextCursor(header)
            cursor.movePosition(QTextCursor.EndOfBlock)
            if disclosure in self.transcript.command_blocks:
                cursor.movePosition(QTextCursor.PreviousCharacter)
            self.transcript.setTextCursor(cursor)
            new_top = self.transcript.cursorRect(QTextCursor(header)).top()
            scroll.setValue(scroll.value() + new_top - header_top)
        elif restore:
            restore()
        else:
            scroll.setValue(scroll.maximum() if follow or not same_run else position)
        if rebuilt or items != self.reply_actions.items:
            self.reply_actions.set_items(items, self.transcript.reply_blocks)
        # Updating model controls, permissions and menus for every new token
        # is unnecessary when only the active workers' text changed.
        return bool(not rebuilt and same_run and record['status'] == 'running' and record['pattern'] != 'adaptive')

    def _show_output(self):
        record = self._selected()
        item = self.roles.currentItem()
        index = item.data(0, Qt.UserRole) if item is not None else -1
        title, content = "Agent output", ""
        detail = ""
        self.assignment.setVisible(bool(record and record["pattern"] == "adaptive" and index >= 0))
        placeholder = "Run a goal to see each agent’s work here."
        if not record and item is not None:
            title = item.text(0)
            content = ROLE_INSTRUCTIONS.get(title.lower(), "Send a goal to start the lead. Workers appear here as the lead delegates.")
        if record and 0 <= index < len(record.get("steps", [])):
            step = record["steps"][index]
            adaptive = record["pattern"] == "adaptive"
            final_index = 0 if adaptive else len(record["steps"]) - 1
            final = index == final_index and bool(record.get("result")) and record["status"] in ("completed", "limited")
            title = step["role"]
            if final:
                title = "Partial answer" if record["status"] == "limited" else "Final answer"
            if step.get("hit_token_limit"):
                title += " (token limit reached)"
            content = (record.get("result") if final else step.get("output")) or ""
            if not self.assignment.isChecked() and (thought := self._active_thinking(record, step)):
                title, content = step["role"] + " is thinking", thought
            if step.get("error") and not final:
                content = (content + "\n\n" + step["error"]).strip()
            if not self.assignment.isChecked():
                for entry in record.get("command_history", ()):
                    if entry["agent"] == step["id"]:
                        command = display_argv(entry["argv"])
                        if entry.get("authorization") == "hardware_for_run":
                            command += "\nAllowed for this run"
                        outcome = entry.get("output") or entry.get("error") or ""
                        content = f'{content}\n\n{command}\n{entry["status"]}\n{outcome}'.strip()
            if adaptive:
                parts = []
                if step.get("parent"):
                    parent = next(agent["role"] for agent in record["steps"] if agent["id"] == step["parent"])
                    parts.append(f"From {parent}")
                parts.append("Isolated context" if step["context_mode"] == "isolated" else "Shared context")
                turns = step["turns"]
                parts.append(f"{turns} turn" if turns == 1 else f"{turns} turns")
                if step.get("prior_goals"):
                    parts.append("Previous goals " + ", ".join(str(n) for n in step["prior_goals"]))
                detail = ", ".join(parts)
                if self.assignment.isChecked():
                    title, content = step["role"], step["assignment"]
            if content == step.get("output") and not self.assignment.isChecked():
                rate = generation_rate(step)
                if rate is not None:
                    detail = (detail + ", " if detail else "") + f"{rate:,.1f} tokens/s"
            if progress := command_progress(record, step):
                placeholder = progress
            elif step["status"] == "running":
                placeholder = "Generating…"
            elif step["status"] == "waiting":
                placeholder = "Waiting for delegated work."
            elif step["status"] == "pending":
                placeholder = "Waiting to start."
            else:
                placeholder = record.get("error") or "No output recorded."
        self.output_title.setText(title)
        self.agent_detail.setText(detail)
        self.agent_detail.setVisible(bool(detail))
        self.output.setPlaceholderText(placeholder)
        self._stream_plain_text(self.output, content)
        self.copy.setEnabled(bool(record and content))

    def _copy(self):
        QApplication.clipboard().setText(self.output.toPlainText())
        self.notice.setText("Output copied.")
        self.notice.show()

    def _export(self):
        record = self._selected()
        if not record or record["status"] == "running":
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export swarm run", "dren-swarm-run.json", "JSON (*.json)")
        if not path:
            return
        file = QSaveFile(path)
        trace = {key: value for key, value in record.items()
                 if key not in ("can_retry", "selected_excerpt") and not key.startswith("_")}
        if record["pattern"] == "adaptive":
            version = 2
        else:
            version = 1
            dependencies = WORKFLOWS[record["pattern"]]
            trace["steps"] = [{**step, "depends_on": dependencies[step["id"]]} for step in record["steps"]]
        data = (json.dumps({"schema_version": version, **trace}, indent=2, ensure_ascii=False) + "\n").encode()
        if not file.open(QIODevice.WriteOnly) or file.write(data) != len(data) or not file.commit():
            self.notice.setText("Export failed. " + file.errorString())
            self.notice.show()
            return
        self.notice.setText("Run exported.")
        self.notice.show()

    def _tick(self):
        if self.engine.busy and self.started is not None:
            self._changed(self.engine.snapshot())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "export"):
            self._update_controls()

    def showEvent(self, event):
        super().showEvent(event)
        if self.engine.busy:
            self._tick()
            self.clock.start()

    def hideEvent(self, event):
        if not self._compact_conversation or not self.stages.isVisible():
            self.clock.stop()
        if self.security_dialog is not None:
            self.security_dialog.hide()
        super().hideEvent(event)

    def shutdown(self):
        self.sample_clock.stop()
        self.reply_actions.stop()
        self.flush_session_history()
        # Teardown drops in-memory access only. A user revocation persists immediately.
        self._session.enabled = self._session.restore_pending = False
        if self.security_page is not None:
            self.security_page.shutdown()
            self.security_dialog.close()
        self.security_findings = ()
        self._reset_full_access()
        self.clock.stop()
        self.engine.close()
        if not self._shared_dock:
            self.browser_dock.shutdown()
        self._close_unload()
