# SPDX-License-Identifier: GPL-3.0-only
"""Native file previews alongside browser tabs."""
from dataclasses import dataclass
from html import escape
from importlib.util import find_spec
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
    QTabBar, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from glass_theme import GlassFrame, theme
from workspace_chrome import WorkspaceEntry, WorkspaceTabBar, workspace_icon, workspace_style
from popup_widgets import GlassMenu
from swarm_chat_widgets import SwarmIconButton
from swarm_browser_protocol import POINTER_ACTIONS, public_url, validate_browser_action
from browser_pointer import interact


@dataclass(eq=False)
class _BrowserTurn:
    owner: object
    token: object
    role: object
    current: Callable[[], bool]
    stop: Callable[[], None]

    def matches(self, owner, token):
        # Chat tokens are pending dictionaries. Compare identity, never content.
        return self.owner is owner and (self.token is token or (
            type(token) is int and self.token == token))

    def live(self):
        try:
            return bool(self.current())
        except RuntimeError:  # Qt deleted the owning window.
            return False


class SwarmBrowserDock(QSplitter):
    visibility_changed = Signal(bool)
    tab_revealed = Signal()
    chat_text_selected = Signal(dict)
    chat_read_cancelled = Signal()
    file_selection_requested = Signal(str)
    chat_image_selected = Signal(dict, QImage)
    chat_navigation_finished = Signal(object, bool)
    MAX_TABS = 12

    def __init__(self, engine, reading=None, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.engine = engine
        self._floating_swarm = None
        self._chat_allowed = self._chat_vision = False
        self.available = find_spec("PySide6.QtWebEngineWidgets") is not None
        self.setChildrenCollapsible(False)
        self.setHandleWidth(6)
        self._embedded = reading is None
        self.request_host = None
        if not self._embedded:
            self.addWidget(reading)
        self.panel = QWidget() if self._embedded else GlassFrame()
        self.panel.setAccessibleName("Chat workspace" if engine is None else "Swarm workspace")
        self.addWidget(self.panel)
        self.panel.hide()
        self._profile = None
        self._target_page = self._pending_click = None
        self._request = None
        self.browser_authorized = None
        self._automatic = False
        self._agent = self._agent_targets = None
        self._agent_openings = set()
        self._revoked = []
        self._watch = QTimer(self, interval=120)
        self._watch.timeout.connect(self._check_agent)
        self._chat_done = None
        self._chat_current = None
        self._chat_navigations = set()
        self._opening = self._clicking = None
        self._consented = None
        self._read_cursor = None
        # Only WebEngine panes are eligible to share, in last-used order.
        self._browsers = []

        layout = QVBoxLayout(self.panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("WorkTabs")
        self.tabs.setTabBar(WorkspaceTabBar(self.tabs))
        self.tabs.setIconSize(QSize(15, 15))
        self.tabs.setAccessibleName("Workspace tabs")
        self.tabs.setDocumentMode(True)
        self.tabs.setMovable(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.setElideMode(Qt.ElideRight)
        self.tabs.setUsesScrollButtons(True)
        self.entry = WorkspaceEntry(self.tabs)
        self.tabs.currentChanged.connect(self._selected_tab)
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(3)
        self.request_control = QPushButton("Request Control")
        self.request_control.setAccessibleName("Request Control")
        self.request_control.setToolTip("Stop the current agent turn and take over this browser")
        self.request_control.setCursor(Qt.PointingHandCursor)
        self.request_control.setFixedHeight(30)
        self.request_control.setStyleSheet("QPushButton { min-height: 0; padding: 0 9px; }")
        self.request_control.pressed.connect(self.take_control)
        self.request_control.hide()
        toolbar.addWidget(self.request_control)
        self.focus_button = None
        if self._embedded:
            self.new_tab_button = SwarmIconButton("plus", "New tab")
            self.new_tab_button.setToolTip("New tab (Ctrl+T). Hold for files and browser options.")
            menu = GlassMenu(self.new_tab_button, anchored=True)
            menu.addAction(workspace_icon("folder"), "Open files…", self.choose_files)
            self.new_browser_action = menu.addAction(workspace_icon("web"), "New browser tab", self.open_start)
            self.new_browser_action.setEnabled(self.available)
            self.new_tab_button.setMenu(menu)
            self.new_tab_button.setPopupMode(QToolButton.DelayedPopup)
            self.new_tab_button.clicked.connect(self.open_start)
            self.focus_button = SwarmIconButton("expand", "Focus workspace")
            self.hide_button = SwarmIconButton("remove", "Hide workspace")
            for button in (self.new_tab_button, self.focus_button, self.hide_button):
                button.setFixedSize(30, 30)
                toolbar.addWidget(button)
        else:
            self.new_tab_button = QToolButton()
            self.new_tab_button.setText("+")
            self.new_tab_button.setAccessibleName("New browser tab")
            self.new_tab_button.setToolTip("New browser tab")
            self.new_tab_button.clicked.connect(lambda: self._new_tab())
            self.hide_button = QToolButton()
            self.hide_button.setText("×")
            self.hide_button.setAccessibleName("Hide browser")
            self.hide_button.setToolTip("Hide browser")
            toolbar.addWidget(self.new_tab_button)
            toolbar.addWidget(self.hide_button)
        self.hide_button.clicked.connect(lambda: self.set_browser_visible(False))
        corner = QWidget()
        corner.setLayout(toolbar)
        if self._embedded:
            toolbar.setContentsMargins(0, 4, 0, 4)
        self.tabs.setCornerWidget(corner)
        self.tab_index = QToolButton()
        self.tab_index.setAutoRaise(True)
        self.tab_index.setAccessibleName("Open tabs")
        self.tab_index.setToolTip("Open tabs")
        self.tab_index.setFixedSize(32, 32)
        self.tab_index.setStyleSheet("QToolButton { padding: 8px 6px; min-height: 0; border: none; background: transparent; } QToolButton::menu-indicator {image: none;}")
        self.tab_index.setPopupMode(QToolButton.InstantPopup)
        tab_menu = GlassMenu(self.tab_index, anchored=True)
        tab_menu.aboutToShow.connect(self._list_tabs)
        self.tab_index.setMenu(tab_menu)
        self.tabs.setCornerWidget(self.tab_index, Qt.TopLeftCorner)
        for key, action in (("Ctrl+T", self.open_start), ("Ctrl+L", self._focus_address),
                            ("Ctrl+W", lambda: self._close_tab(self.tabs.currentIndex()))):
            shortcut = QShortcut(QKeySequence(key), self.tabs)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)
        theme().material_applied.connect(self._apply_appearance)
        self._apply_appearance()
        layout.addWidget(self.tabs, 1)

        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.message.setWordWrap(True)
        self.message.hide()
        layout.addWidget(self.message)
        self.long_message = QPlainTextEdit()
        self.long_message.setAccessibleName("Browser request")
        self.long_message.setReadOnly(True)
        self.long_message.setFixedHeight(116)
        self.long_message.hide()
        layout.addWidget(self.long_message)
        actions = QHBoxLayout()
        actions.addStretch(1)
        self.decline = QPushButton("Decline")
        self.decline.clicked.connect(lambda: self._resolve("denied"))
        self.share = QPushButton("Share text" if self._embedded else "Share tab text")
        self.share.clicked.connect(self._share_selected)
        self.share_screenshot = QPushButton("Share screenshot")
        self.share_screenshot.setToolTip("Send the visible portion of the selected web page")
        self.share_screenshot.clicked.connect(lambda: self._share_selected(screenshot=True))
        self.approve_open = QPushButton("Open tab")
        self.approve_open.clicked.connect(self._open_requested)
        self.approve_click = QPushButton("Allow click")
        self.approve_click.clicked.connect(self._approve_pointer_click)
        for button in (self.decline, self.share, self.share_screenshot, self.approve_open, self.approve_click):
            if self._embedded:
                button.setStyleSheet("QPushButton { padding: 6px 7px; }")
            button.hide()
            actions.addWidget(button)
        layout.addLayout(actions)
        if engine is not None:
            self.engine.browser_requested.connect(self._handle_request)
            self.engine.changed.connect(self._engine_state)
        else:
            self.share.setText("Use page in chat")
            self.share_screenshot.setText("Attach screenshot")

    def set_conversation(self, page=None):
        """Share the tabs, never a review or selection grant, across conversations."""
        engine = page.engine if page else None
        if engine is self.engine:
            return
        self._release_agent()
        if self._request:
            self._resolve("denied")
        self._chat_navigations.clear()
        self._target_page = self._read_cursor = None
        self._cancel_chat_read()
        self._clear()
        self.engine = engine
        self.request_host = page
        self.browser_authorized = page._browser_authorized if page else None
        self.share.setText("Share text" if page else "Use page in chat")
        self.share_screenshot.setText("Share screenshot" if page else "Attach screenshot")
        self.panel.setAccessibleName("Swarm workspace" if page else "Chat workspace")

    @property
    def request_engine(self):
        # The right-hand pane can stay mounted in Chat while a floating Swarm
        # uses it. Bind callbacks to the requester, not the visible composer.
        return self._floating_swarm.engine if self._floating_swarm else self.engine

    def _authorization(self):
        if self._floating_swarm:
            return self._floating_swarm._browser_authorized
        return self.browser_authorized

    def active_browser(self):
        pane = self.tabs.currentWidget()
        return pane if not self.panel.isHidden() and pane in self._browsers else None

    def _release_agent(self):
        self._agent = self._agent_targets = None
        self._agent_openings.clear()
        self.request_control.hide()
        self._fit_agent_controls()
        if not self._revoked:
            self._watch.stop()

    def _fit_agent_controls(self):
        # Preserve the title and takeover action even on a narrow split. The
        # keyboard shortcuts still work while the icons are tucked away.
        free = self.tabs.width() - self.request_control.sizeHint().width()
        active = self._agent is not None
        self.new_tab_button.setVisible(not active or free >= 280)
        if self.focus_button:
            self.focus_button.setVisible(not active or free >= 280)
        self.tab_index.setVisible(not active or free >= 205)

    def _check_agent(self):
        self._revoked = [turn for turn in self._revoked if turn.live()]
        if not self._agent or not self._agent.live():
            self._release_agent()

    def agent_current(self, owner, token, role=None):
        turn = self._agent
        return bool(turn and turn.matches(owner, token) and turn.role == role and turn.live())

    def watch_agent(self, owner, token, current, stop, *, role=None):
        """Bind an already authorized action to one live turn. Does not select a tab."""
        self._check_agent()
        if token is None or not current() or any(turn.matches(owner, token) for turn in self._revoked):
            return False
        if self._request and (self._chat_done or self.request_engine is not owner
                              or self._request.get("run") != token or self._request.get("agent") != role):
            return False
        if self._agent:
            if not self._agent.matches(owner, token):
                return False
            if self._agent.role == role:
                self._agent.current, self._agent.stop = current, stop
                return True
        self._agent_targets = None
        self._agent = _BrowserTurn(owner, token, role, current, stop)
        self._fit_agent_controls()
        self.request_control.show()
        self._watch.start()
        return True

    def take_control(self):
        """Revoke before stopping. Queued clicks and late results cannot resume this turn."""
        turn = self._agent
        if not turn or not turn.live():
            self._release_agent()
            return
        openings = self._agent_openings.copy()
        self._revoked.append(turn)
        self._release_agent()
        pending = self._request
        self._target_page = self._consented = self._pending_click = None
        for pane in self._browsers:
            pane.reset_pointer()
        if self._opening is not None:
            openings.add(self._opening)
        self._opening = None
        turn.stop()
        if pending and self._request is pending:
            self._resolve("denied")
        for pane in openings:
            if pane in self._browsers:
                pane.view.stop()
        pane = self.active_browser()
        if pane:
            pane.view.setFocus()

    def agent_read(self, pane, done, *, structure=False):
        """Return rendered DOM controls to the current tool caller only."""
        turn = self._agent
        if not turn or not turn.live() or self._request or not pane or pane is not self.active_browser():
            done(None)
            return
        self._agent_targets = None
        def finish(text):
            if self._agent is not turn or not turn.live() or pane is not self.active_browser():
                done(None)
                return
            if text is not None and not structure:
                self._agent_targets = (pane, pane.page_targets)
            done(text)
        pane.read_for_agent(finish, structure=structure, controls=not structure)

    def agent_action(self, name, arguments, current, done):
        """Apply only an action authorized by the caller against its latest numbered DOM read."""
        turn, targets = self._agent, self._agent_targets
        if (not turn or not turn.live() or self._request or not current() or not targets
                or name not in POINTER_ACTIONS or not isinstance(arguments, dict) or "action" in arguments):
            done(False)
            return
        pane, controls = targets
        if pane is not self.active_browser() or controls is not pane.page_targets or not pane.view.isVisible():
            done(False)
            return
        try:
            action = validate_browser_action({"action": name, **arguments}, [])
        except ValueError:
            done(False)
            return
        def valid():
            return self._agent is turn and turn.live() and current()
        def finish(result):
            if self._agent is turn and name != "point_tab":
                self._agent_targets = None
            done(result if valid() and result["status"] == "completed" else False)
        self._target_page = (pane, None, None, controls)
        self._chat_done, self._chat_current = finish, valid
        self._request = dict(action, role="Agent", id="pointer")
        self._automatic = True
        self._use_pointer(self._request)

    def _cancel_chat_read(self):
        # Chromium can discard an asynchronous capture on navigation or hide.
        # Drop the matching composer wait so it cannot retain browser control.
        if self._consented is not None and self.request_engine is None:
            self._consented = None
            self.chat_read_cancelled.emit()

    def set_chat_sharing(self, available, *, vision=False):
        if self.request_engine is not None:
            return
        self._chat_allowed, self._chat_vision = available, vision
        if not available:
            self._cancel_chat_read()
        current = self.active_browser()
        for tab in self._browsers:
            tab.set_sharing_available(available and tab is current, vision=vision and tab is current)
        self._update_share()

    def set_browser_visible(self, visible):
        self._set_open(visible)
        if visible:
            if self._browsers:
                self.tabs.setCurrentWidget(self._browsers[-1])
            else:
                self._new_tab()
        elif self._request:
            self._resolve("denied")

    def open_workspace_url(self, address, *, reviewed=False):
        """Open in a new pane without replacing the current file or a pending agent navigation."""
        if not self.available:
            self._warning("Browser unavailable", "This installation needs Qt WebEngine to open websites.")
            return False
        if reviewed and (self._request or not self.window().isVisible()):
            return False
        self._set_open(True)
        self.tab_revealed.emit()
        # A reviewed proposal uses the same origin boundary as an agent navigation,
        # but never owns the other agent's pending browser receipt.
        pane = self._new_tab(address, restrict_origin=reviewed)
        if pane and reviewed and self._agent:
            self._agent_openings.add(pane)
        return pane is not None

    def open_chat_tab(self, address):
        """Start a visible navigation for a direct user request, without sharing the page."""
        if self.request_engine is not None or not self.available or not self.parentWidget().isVisible():
            return False
        self._set_open(True)
        self.tab_revealed.emit()
        return self.isVisible() and self._new_tab(address, agent_open=True) is not None

    def chat_action(self, action, role, current, done, *, targets=None, automatic=False):
        """Run one Chat action using the same page checks and review row as Swarm."""
        if self.request_engine is not None or self._request or not current() or not self.parentWidget().isVisible():
            done({"status": "error", "error": "The browser is no longer available."})
            return
        try:
            action = validate_browser_action(action, [])
        except ValueError as exc:
            done({"status": "error", "error": str(exc)})
            return
        pane = self.active_browser()
        if action["action"] in POINTER_ACTIONS:
            if pane is None or targets is None or targets is not pane.page_targets:
                done({"status": "error", "error": "The tab changed. Share the current page again."})
                return
            self._target_page = (pane, None, None, targets)
        elif action["action"] != "open_url":
            done({"status": "error", "error": "Use the visible tab to share a page."})
            return
        self._chat_done, self._chat_current = done, current
        self._handle_request({**action, "role": role, "id": "chat"}, automatic=automatic)

    def cancel_chat_action(self):
        if self._chat_done is not None:
            self._resolve("denied")

    def stop_chat_navigation(self):
        for pane in tuple(self._chat_navigations):
            self._chat_navigations.discard(pane)
            if pane in self._browsers and pane._loading:
                pane.view.stop()

    def hideEvent(self, event):
        self._read_cursor = None
        self._cancel_chat_read()
        self.cancel_chat_action()
        if self._consented and self._read_pending():
            # The hidden pane invalidates its Chromium callback, so the
            # coordinator needs a terminal result before another selection.
            self._resolve("denied")
        super().hideEvent(event)

    def show_workspace(self):
        """Restore the last selection when reopening a hidden workspace."""
        if self.tabs.count():
            self._set_open(True)
            self.tab_revealed.emit()

    def open_start(self):
        """Open a keyboard-ready tab without spinning up a browser process."""
        if self.tabs.count() >= self.MAX_TABS:
            self.show_workspace()
            self._browser_error("Close a tab to open another.")
            return None
        self._set_open(True)
        pane = self._new_tab()
        if pane is not None:
            self.tab_revealed.emit()
            (pane.address if self.available else pane.view.files).setFocus()
        return pane

    def _focus_address(self):
        pane = self.active_browser()
        if pane is None:
            pane = self.open_start()
        if pane is not None and self.available:
            pane.address.setFocus()
            pane.address.selectAll()

    def attach_tabs_menu(self, button, extra=None, *, focused=lambda: False):
        """The same live tab switcher is reachable from either conversation."""
        menu = GlassMenu(button, anchored=True)
        menu.setToolTipsVisible(True)
        button.setAccessibleName("Show tabs")
        button.setToolTip("Show tabs. Hold for files and browser options.")
        button.setMenu(menu)
        button.setPopupMode(QToolButton.DelayedPopup)

        def new_tab(full=False):
            pane = self.open_start()
            if pane is not None and full and not focused():
                self.focus_button.click()
                pane.address.setFocus()

        def populate():
            menu.clear()
            room = self.available and self.tabs.count() < self.MAX_TABS
            menu.addAction(workspace_icon("web"), "New browser tab", lambda: new_tab()).setEnabled(room)
            if self.focus_button and not focused():
                menu.addAction("New tab in full view", lambda: new_tab(True)).setEnabled(room)
            menu.addAction(workspace_icon("folder"), "Open files…", self.choose_files)
            if self.tabs.count():
                menu.addSeparator()
                self._add_tab_actions(menu, compact=True)
            if not self.panel.isHidden():
                menu.addSeparator()
                if self.focus_button:
                    toggle = "Enter split view" if focused() else "Enter full view"
                    menu.addAction(toggle, self.focus_button.click)
                menu.addAction("Hide tabs", self.hide_button.click)
            elif self.tabs.count():
                menu.addSeparator()
                menu.addAction("Show open tabs", self.show_workspace)
            if extra is not None:
                extra(menu)

        def show_tabs():
            if not self.tabs.count():
                populate()
                self.open_start()
                return
            if self.panel.isHidden():
                self.show_workspace()
                if self.tabs.count() == 1:
                    return
            menu.popup(button.mapToGlobal(button.rect().bottomLeft()))

        menu.aboutToShow.connect(populate)
        button.clicked.connect(show_tabs)
        return menu

    def _pick_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self.window(), "Open files in workspace")
        return paths

    def choose_files(self):
        self._open_files(self._pick_files())

    def _files_from_start(self, paths=None):
        # Replace only the unedited launcher the user chose. A draft address
        # remains a distinct tab, and cancelling the picker changes nothing.
        launcher = self.active_browser()
        if paths is None:
            paths = self._pick_files()
        replace = (launcher in self._browsers and launcher.page is None and not launcher.address.text())
        self._open_files(paths, replace=launcher if replace else None)

    def open_file(self, path):
        """Open a local preview chosen by the user, independently of agent requests."""
        return self._open_files([path])

    def _open_files(self, paths, *, replace=None):
        if not paths:
            return None
        from swarm_file_view import SwarmFileView

        errors = []
        pane = None
        for name in paths:
            try:
                path = Path(name).expanduser().resolve(strict=True)
                for i in range(self.tabs.count()):
                    tab = self.tabs.widget(i)
                    if isinstance(tab, SwarmFileView) and tab.path == path:
                        pane = tab
                        self.tabs.setCurrentWidget(pane)
                        break
                else:
                    if replace is None and self.tabs.count() >= self.MAX_TABS:
                        raise ValueError("Close a tab to open another.")
                    pane = SwarmFileView(path)
                    pane.selection_requested.connect(self._file_selection)
                    self._add_tab(pane, path.name)
                    self.tabs.setTabToolTip(self.tabs.indexOf(pane), f"<p>{escape(str(path))}</p>")
                    if replace is not None:
                        self.tabs.tabBar().moveTab(self.tabs.indexOf(pane), self.tabs.indexOf(replace))
                if replace is not None:
                    self._close_tab(self.tabs.indexOf(replace))
                    replace = None
            except (OSError, ValueError, RuntimeError) as error:
                detail = getattr(error, "strerror", None) or str(error)
                errors.append(f"Could not open “{Path(name).name}”. {detail}")
        if pane is not None:
            self.show_workspace()
        if errors:
            if len(errors) > 5:
                errors = errors[:5] + [f"… and {len(errors) - 5} more"]
            self._warning("Could not open files", "\n".join(errors))
        return pane

    def _file_selection(self, text):
        if self.sender() is self.tabs.currentWidget() and self.isVisible():
            self.file_selection_requested.emit(text)

    def _warning(self, title, details):
        # Keep local paths and errors separate from agent approval prompts.
        warning = QMessageBox(self.window())
        warning.setAttribute(Qt.WA_DeleteOnClose)
        warning.setWindowTitle(title)
        warning.setIcon(QMessageBox.Warning)
        warning.setTextFormat(Qt.PlainText)
        warning.setText(details)
        warning.open()

    def _set_open(self, visible):
        if visible == (not self.panel.isHidden()):
            return
        if not visible:
            self.entry.finish()
        self.panel.setVisible(visible)
        if self.request_engine is None:
            if not visible:
                self._read_cursor = None
                self._cancel_chat_read()
            self.set_chat_sharing(self._chat_allowed, vision=self._chat_vision)
        if visible and not self._embedded:
            self._arrange(True)
        self.visibility_changed.emit(visible)
        if visible:
            self.entry.request(whole=True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._agent:
            self._fit_agent_controls()
        if not self._embedded and not self.panel.isHidden():
            self._arrange()

    def _arrange(self, reset=False):
        direction = Qt.Horizontal if self.width() >= 820 else Qt.Vertical
        if reset or direction != self.orientation():
            self.setOrientation(direction)
            extent = self.width() if direction == Qt.Horizontal else self.height()
            self.setSizes([extent // 2, extent - extent // 2])

    def _browser_profile(self):
        if self._profile is None:
            from PySide6.QtWebEngineCore import QWebEngineProfile
            self._profile = QWebEngineProfile(self.panel)
            self._profile.downloadRequested.connect(lambda item: item.cancel())
        return self._profile

    def _new_tab(self, address="", *, agent_open=False, restrict_origin=False):
        if self.tabs.count() >= self.MAX_TABS:
            self._browser_error("Close a tab to open another.")
            return None
        try:
            from local_browser import LocalBrowserPane
            pane = LocalBrowserPane(tabbed=True, profile_factory=self._browser_profile)
        except (ImportError, RuntimeError) as error:
            self._browser_error(f"The local browser could not start. {error}")
            return None
        pane.user_link_requested.connect(self._new_tab)
        pane.view.files_requested.connect(self._files_from_start)
        pane.view.files_dropped.connect(self._files_from_start)
        if not self.available:
            pane.address.hide()
        pane.address.textEdited.connect(self.entry.finish)
        pane.renderer_starting.connect(self.entry.settle_active)
        pane.renderer_stopped.connect(lambda: self._interrupt_tab(pane, "The browser stopped."))
        pane.title_changed.connect(lambda title: self._title(pane, title))
        pane.state_changed.connect(self._update_share)
        pane.page_shared.connect(lambda data: self._page_shared(pane, data))
        pane.screenshot_shared.connect(lambda data, image: self._screenshot_shared(pane, data, image))
        pane.extraction_failed.connect(lambda error: self._extraction_failed(pane, error))
        pane.loading_changed.connect(lambda info: self._loaded(pane, info))
        if address and not pane.navigate(address, restrict_opening_origin=agent_open or restrict_origin):
            self._browser_error(pane.notice.text())
            pane.deleteLater()
            return None
        # Only a subsequent explicit navigation replaces an agent's request.
        # Server redirects within the permitted origin still belong to it.
        pane.navigation_started.connect(lambda: self._interrupt_tab(pane, "The address changed."))
        pane.document_changed.connect(lambda: self._interrupt_tab(pane, "The page changed.", document_only=True))
        self._browsers.append(pane)
        self._add_tab(pane, "New tab")
        if agent_open and (self.request_engine is not None or self._chat_done is not None):
            self._opening = pane
        if agent_open and self.request_engine is None:
            self._chat_navigations.add(pane)
        if not address:
            pane.address.setFocus()
        return pane

    def _browser_error(self, message):
        if not self.decline.isHidden():
            self._warning("Could not open tab", message)
        else:
            self._message(message)

    def _add_tab(self, pane, caption):
        kind = "web" if pane in self._browsers else "file"
        pane.setProperty("workspaceTitle", caption)
        idx = self.tabs.addTab(pane, workspace_icon(kind), caption.replace("&", "&&"))
        dismiss = QToolButton()
        dismiss.setIcon(workspace_icon("close"))
        dismiss.setIconSize(QSize(15, 15))
        dismiss.setAccessibleName(f"Close {caption}")
        dismiss.setToolTip("Close tab")
        dismiss.setFixedSize(18, 18)
        dismiss.setStyleSheet("QToolButton { padding: 0; min-height: 0; border: none; border-radius: 8px; "
                              "background: transparent; } QToolButton:hover, QToolButton:focus { "
                              "background: rgba(246, 241, 250, 38); }")
        dismiss.clicked.connect(lambda: self._close_tab(self.tabs.indexOf(pane)))
        self.tabs.tabBar().setTabButton(idx, QTabBar.RightSide, dismiss)
        self.tabs.setCurrentWidget(pane)
        self._update_capacity()
        if not self.panel.isHidden():
            self.entry.request()

    def _apply_appearance(self):
        self.tabs.setStyleSheet(workspace_style())
        self.tab_index.setIcon(workspace_icon("tabs"))
        for index in range(self.tabs.count()):
            kind = "web" if self.tabs.widget(index) in self._browsers else "file"
            self.tabs.setTabIcon(index, workspace_icon(kind))
            dismiss = self.tabs.tabBar().tabButton(index, QTabBar.RightSide)
            if dismiss is not None:
                dismiss.setIcon(workspace_icon("close"))

    def _list_tabs(self):
        menu = self.tab_index.menu()
        menu.clear()
        self._add_tab_actions(menu)

    def _add_tab_actions(self, menu, *, compact=False):
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            title = tab.property("workspaceTitle") or self.tabs.tabText(i)
            if compact:
                title = menu.fontMetrics().elidedText(title, Qt.ElideMiddle, 254)
            action = menu.addAction(self.tabs.tabIcon(i), title.replace("&", "&&"))
            action.setToolTip(self.tabs.tabToolTip(i))
            action.setCheckable(True)
            action.setChecked(i == self.tabs.currentIndex())
            action.triggered.connect(lambda checked=False, pane=tab: self._reveal_tab(pane))

    def _reveal_tab(self, pane):
        # A tab may close or be reordered while its menu is open.
        if any(self.tabs.widget(i) is pane for i in range(self.tabs.count())):
            self.tabs.setCurrentWidget(pane)
            self.show_workspace()

    def _update_capacity(self):
        add_browser = self.new_browser_action if self._embedded else self.new_tab_button
        add_browser.setEnabled(self.available and self.tabs.count() < self.MAX_TABS)
        count = self.tabs.count()
        self.tab_index.setToolTip(f"{count} open tab" if count == 1 else f"{count} open tabs")

    def _title(self, pane, title):
        idx = self.tabs.indexOf(pane)
        if idx >= 0:
            caption = (title or (pane.view.url().host() if pane.page is not None else "") or "New tab")[:160]
            pane.setProperty("workspaceTitle", caption)
            self.tabs.setTabText(idx, caption[:45].replace("&", "&&"))
            self.tabs.setTabToolTip(idx, f"<p>{escape(caption)}</p>")
            button = self.tabs.tabBar().tabButton(idx, QTabBar.RightSide)
            if button is not None:
                button.setAccessibleName(f"Close {caption} tab")

    def _close_tab(self, idx):
        pane = self.tabs.widget(idx)
        if pane is None:
            return
        self._agent_openings.discard(pane)
        self._finish_chat_navigation(pane, False)
        self.entry.finish()
        if pane is self._opening:
            self._resolve("error", error="The browser tab was closed before it loaded.")
        elif pane is self._clicking:
            self._resolve("error", error="The tab closed before the click could be confirmed.")
        if pane in self._browsers:
            pane.set_sharing_available(False)
            self._browsers.remove(pane)
            if pane.page is not None:
                pane.view.stop()
        self.tabs.removeTab(idx)
        pane.deleteLater()
        self._update_capacity()
        if not self._request:
            self._message("")
        if self.tabs.count() == 0:
            self.set_browser_visible(False)

    def _selected_tab(self, index):
        self._read_cursor = None
        pane = self.tabs.widget(index)
        if self._agent_targets and self._agent_targets[0] is not pane:
            self._agent_targets = None
        if self._target_page and self._target_page[0] is not pane:
            self._target_page = None
            if self._request and self._request["action"] in POINTER_ACTIONS:
                self._resolve("denied")
        browser = pane in self._browsers
        if browser:
            self._browsers.remove(pane)
            self._browsers.append(pane)
        if self._consented and pane is not self._consented[1]:
            self._consented = None
            if self._automatic and self._read_pending():
                self._resolve("error", error="The selected tab changed while reading.")
                return
        if self.request_engine is None:
            if self._request and self._opening is not None and pane is not self._opening:
                self._resolve("error", error="The selected browser tab changed while opening.")
            if self._request:
                return
            self.set_chat_sharing(self._chat_allowed, vision=self._chat_vision)
            self._message("")
            return
        if self._opening is not None and self._opening is not pane:
            self._resolve("error", error="The selected browser tab changed while opening.")
        for tab in self._browsers:
            selected = self._read_pending() and tab is pane
            tab.set_sharing_available(selected, vision=bool(selected and self._request.get("vision_supported")))
        self._update_share()
        if self._read_pending():
            if self._automatic:
                return
            request = self._request
            with_vision = bool(request.get("vision_supported"))
            content = "text or a screenshot of the visible page" if with_vision else "text"
            target = f"{request['role']} using {request['destination']}"
            if browser:
                self._message(f"Share this browser tab’s {content} with {target}?")
            else:
                self._message(f"Select a browser tab to share with {target}. File previews stay private.")
            self.decline.show()
            self.share.setVisible(browser)
            self.share_screenshot.setVisible(browser and with_vision)
        elif self._request is None:
            self._message("")

    def _message(self, text):
        self.message.setText(text)
        # QLabel cannot wrap an unbroken URL segment. Keep the whole prompt
        # readable and selectable even at the narrowest split width.
        scroll = self.message.minimumSizeHint().width() > 300 or self.message.heightForWidth(300) > 110
        self.long_message.setPlainText(text if scroll else "")
        self.long_message.setVisible(scroll and bool(text))
        self.message.setVisible(not scroll and bool(text))

    def _read_pending(self):
        return self._request is not None and self._request["action"] == "read_tab"

    def _update_share(self):
        pane = self.tabs.currentWidget()
        if self.request_engine is None:
            if self._request:
                self.share.hide()
                self.share_screenshot.hide()
                return
            browser = self.active_browser()
            has_page = browser is not None and browser.page is not None
            self.share.setVisible(has_page)
            self.share.setEnabled(bool(browser and browser.share_button.isEnabled()))
            self.share.setToolTip(browser.share_button.toolTip() if browser else "")
            self.share_screenshot.setVisible(has_page and self._chat_allowed and self._chat_vision)
            self.share_screenshot.setEnabled(bool(browser and browser.screenshot_action.isEnabled()))
            return
        eligible = self._read_pending() and pane in self._browsers
        self.share.setEnabled(eligible and pane.share_button.isEnabled())
        self.share_screenshot.setEnabled(eligible and pane.screenshot_action.isEnabled())

    def _request_current(self):
        if self._chat_current is not None:
            return self._chat_current()
        authorize = self._authorization()
        return not self._automatic or (authorize is not None and authorize(self._request) is True)

    def _target_matches(self, pane, request):
        if not self._request_current():
            return False
        if not self._target_page or pane is None or pane is not self.active_browser():
            return False
        target, run, agent, controls = self._target_page
        return (pane is target and pane.page_targets is controls and pane.view.isVisible()
                and request.get("run") == run and request.get("agent") == agent and pane._ready)

    def _use_pointer(self, request):
        pane = self.active_browser()
        if not self._target_matches(pane, request):
            self._resolve("error", error="Request the visible tab text again before using the pointer.")
            return
        name = request["action"]
        if name == "scroll_tab":
            direction = request["direction"]
            command = {"scroll": 1 if direction in ("down", "bottom") else -1,
                       "edge": direction in ("top", "bottom")}
        else:
            index = request.get("target")
            if type(index) is not int or not 1 <= index <= len(pane.page_targets):
                self._resolve("error", error="That target is not on the shared page.")
                return
            command = {"id": index}
            if name == "click_tab":
                target = pane.page_targets[index - 1]
                if target["kind"] not in ("button", "a", "summary"):
                    self._resolve("error", error="This element is not clickable.")
                    return
                # Reserve the review row before locating the target. Changing
                # the viewport can move centered and sticky page elements.
                if not self._automatic:
                    self._message(f'{request["role"]} wants to click “{target["label"]}”.')
                    self.decline.show()
                    self.approve_click.setEnabled(False)
                    self.approve_click.show()
                    self.panel.layout().activate()
        address = public_url(pane.view.url().toString())

        attempts = 0
        def verify_edge():
            if self._request is not request:
                return
            if not self._target_matches(pane, request):
                self._resolve("denied")
                return
            interact(pane, {**command, "verifyEdge": True, "retry": attempts < 3}, found)

        def found(result):
            nonlocal attempts
            if self._request is not request:
                return
            if not result or not self._target_matches(pane, request):
                self._resolve("error", error="The page changed. Request the visible tab again.")
                return
            if name == "scroll_tab" and command["edge"]:
                if result.get("settling"):
                    attempts += 1
                    if attempts == 1:
                        pane.agent_pointer.point(result["x"], result["y"], hold=False)
                    QTimer.singleShot(150, self, verify_edge)
                    return
                if not result.get("reached"):
                    self._target_page = None
                    self._resolve("error", error=f"The page moved before I could verify the {direction}.")
                    return
            elif name == "scroll_tab" and not result.get("moved"):
                self._target_page = None
                edge = "top" if request["direction"] == "up" else "bottom"
                self._resolve("error", error=f"Couldn’t scroll further toward the {edge} of the visible page.")
                return
            clicking = name == "click_tab"
            if name != "scroll_tab":
                # Chromium presents the new viewport after Qt has laid out
                # the review row. Don't aim using the old page coordinates.
                scale = pane.view.zoomFactor()
                if (abs(result["w"] * scale - pane.view.width()) > 2 or
                        abs(result["h"] * scale - pane.view.height()) > 2):
                    attempts += 1
                    if attempts >= 20:
                        self._resolve("error", error="The browser layout is changing. Share the page again.")
                    else:
                        QTimer.singleShot(20, self, lambda: interact(pane, command, found)
                                          if self._request is request and pane in self._browsers else None)
                    return
            if name == "point_tab" and not pane.agent_pointer.hover(result["x"], result["y"]):
                self._resolve("error", error="The page is no longer visible. Read the tab again.")
                return
            if name != "scroll_tab" or not command["edge"]:
                pane.agent_pointer.point(result["x"], result["y"], hold=clicking)
            if clicking:
                self._pending_click = pane, {"click": True, "id": index, "x": result["x"], "y": result["y"]}, address
                if self._automatic:
                    # Show the agent's intended target before committing. Keep
                    # the existing hit-test and ownership checks at activation.
                    QTimer.singleShot(350, self, lambda: self._approve_pointer_click()
                                      if self._request is request else None)
                else:
                    self.approve_click.setEnabled(True)
            else:
                if name == "scroll_tab":
                    self._target_page = None
                self._resolve("completed", url=address)
        interact(pane, command, found)

    def _approve_pointer_click(self):
        request = self._request
        if not self._pending_click or not request or not (self._automatic or self.approve_click.isVisible()):
            return
        pane, command, address = self._pending_click
        if not self._target_matches(pane, request):
            self._resolve("error", error="The tab changed before approval.")
            return
        self._pending_click = self._target_page = None
        # Closing this tab can discard the JavaScript callback entirely.
        self._clicking = pane
        self.approve_click.setEnabled(False)
        self.decline.setEnabled(False)
        pane.agent_pointer.timeout.start()

        def clicked(result):
            if self._request is request:
                if result:
                    self._resolve("completed", url=address)
                else:
                    self._resolve("error", error="The target changed. Check the page before trying again.")
        interact(pane, command, clicked)

    def _handle_request(self, request, *, automatic=False, floating_swarm=None):
        engine = floating_swarm.engine if floating_swarm else self.engine
        if engine and (self._request or self._chat_done or
                       (self._agent and self._agent.live() and self._agent.owner is not engine)):
            engine.resolve_browser(request["id"], {"status": "error", "error": "The tab is busy."})
            return
        self._clear()
        self._floating_swarm = floating_swarm
        self._request = dict(request)
        # Authorization comes from the current UI grant, never model arguments.
        authorize = self._authorization()
        if self.request_engine is not None and authorize is not None:
            automatic = authorize(self._request)
            if automatic is False:
                self._resolve("denied")
                return
        self._automatic = automatic is True
        if self._automatic and engine and request.get("run") is not None:
            run = request["run"]
            if not self.watch_agent(engine, run, lambda: engine.busy and engine._run_number == run,
                                    engine.stop, role=request.get("agent")):
                self._resolve("denied")
                return
        host = self.parentWidget() if self._chat_done or floating_swarm else (self.request_host or self)
        if not host.isVisible():
            self._resolve("error", error="Return to the conversation to use its browser.")
            return
        if request["action"] in POINTER_ACTIONS:
            self._use_pointer(self._request)
            return
        self._target_page = None
        self._set_open(True)
        self.tab_revealed.emit()
        if not self.isVisible():
            self._resolve("error", error="The browser workspace is hidden.")
            return
        if request["action"] == "open_url":
            from_qurl = QUrl(request["url"])
            if (not from_qurl.isValid() or from_qurl.scheme() not in ("https", "http")
                    or not from_qurl.host() or from_qurl.userInfo()):
                self._resolve("error", error="The swarm browser requires an HTTP or HTTPS web address.")
                return
            if request.get("needs_approval") and not self._automatic:
                self._message(f"Open this address for {request['role']}?\n{request['url']}")
                self.decline.show()
                self.approve_open.show()
            else:
                self._open_requested()
            return
        if request["action"] != "read_tab":
            self._resolve("error", error="Unknown browser action.")
            return
        if self._automatic:
            pane = self.active_browser()
            if pane is None or not pane.view.isVisible() or not pane._ready:
                self._resolve("error", error="No loaded browser tab is visible.")
                return
            self._selected_tab(self.tabs.currentIndex())
            if (not self._request_current() or pane is not self.active_browser()
                    or not pane.share_button.isEnabled()):
                self._resolve("denied")
                return
            self._consented = self._request["id"], pane, "text"
            pane.share_page(pointer=bool(request.get("for_scroll")))
            return
        self.set_browser_visible(True)
        if self.tabs.currentWidget() not in self._browsers:
            self._resolve("error", error=self.message.text() or "The browser could not open a tab.")
            return
        self._selected_tab(self.tabs.currentIndex())

    def _open_requested(self):
        if self._request is None or self._request["action"] != "open_url" or not self.isVisible():
            return
        if not self._request_current():
            self._resolve("denied")
            return
        self.approve_open.hide()
        self.decline.hide()
        self._message("")
        if self._new_tab(self._request["url"], agent_open=True) is None:
            self._resolve("error", error=self.message.text() or "The browser could not open a tab.")

    def _interrupt_tab(self, pane, reason, *, document_only=False):
        # Navigation or process exit can discard a pending script callback.
        # A background tab must not cancel another tab's request.
        if not document_only:
            self._agent_openings.discard(pane)
            self._finish_chat_navigation(pane, False)
        target = self._target_page is not None and self._target_page[0] is pane
        sharing = self._consented is not None and self._consented[1] is pane
        if target:
            self._target_page = None
        if sharing:
            self._cancel_chat_read()
            self._consented = None
        # A redirect or an approved click may itself navigate. In that case
        # only unconfirmed targets and reads of the old document are stale.
        interrupted = not document_only and (pane is self._opening or pane is self._clicking)
        if target or sharing or interrupted:
            self._resolve("error", error=f"{reason} The browser action could not be confirmed.")

    def _finish_chat_navigation(self, pane, success):
        if pane not in self._chat_navigations:
            return
        self._chat_navigations.remove(pane)
        if success and pane is self.active_browser() and pane.view.isVisible():
            # Show the pointer without inspecting the document or moving the mouse.
            zoom = pane.view.zoomFactor()
            pane.agent_pointer.point(pane.view.width() * .78 / zoom, pane.view.height() * .26 / zoom)
        self.chat_navigation_finished.emit(pane, success)

    def _loaded(self, pane, info):
        if info.status() != info.LoadStatus.LoadStartedStatus:
            self._agent_openings.discard(pane)
            self._finish_chat_navigation(pane, info.status() == info.LoadStatus.LoadSucceededStatus)
        if self._request is None or pane is not self._opening:
            return
        if info.status() == info.LoadStatus.LoadSucceededStatus:
            from local_browser import _origin, _share_url
            url = pane.view.url()
            if _origin(url) != _origin(QUrl(self._request["url"])):
                self._resolve("error", error="The destination changed before the requested tab loaded.")
            else:
                # Opening confirms a user-supplied address. Only a later share
                # can disclose a page's title, redirects or content to a model.
                self._resolve("completed", url=_share_url(QUrl(self._request["url"])))
        elif info.status() in (info.LoadStatus.LoadStoppedStatus, info.LoadStatus.LoadFailedStatus):
            self._resolve("error", error="The requested page did not finish loading.")

    def _share_selected(self, *, screenshot=False, pointer=False):
        pane = self.tabs.currentWidget()
        button = self.share_screenshot if screenshot else self.share
        if ((self._read_pending() or self.request_engine is None) and pane in self._browsers and button.isEnabled()
                and button.isVisible() and pane.view.isVisible()):
            self._consented = ((self._request or {}).get("id"), pane, "screenshot" if screenshot else "text")
            if screenshot:
                pane.share_screenshot()
            else:
                pane.share_page(pointer=pointer or bool((self._request or {}).get("for_scroll")))

    def _can_deliver(self, pane, kind):
        pending = self._read_pending() or (self.request_engine is None and self._chat_allowed
                                          and (kind == "text" or self._chat_vision))
        return (pending and pane in self._browsers
                and self._consented == ((self._request or {}).get("id"), pane, kind)
                and pane is self.tabs.currentWidget() and pane.view.isVisible())

    def _page_shared(self, pane, data):
        if self._can_deliver(pane, "text"):
            if self.request_engine is None:
                self._consented = None
                self.chat_text_selected.emit(data)
            else:
                self._target_page = pane, self._request.get("run"), self._request.get("agent"), pane.page_targets
                self._resolve("completed", **data)

    def _screenshot_shared(self, pane, data, image):
        if not self._can_deliver(pane, "screenshot"):
            return
        if self.request_engine is None:
            self._consented = None
            self.chat_image_selected.emit(data, image)
            return
        if not self._request.get("vision_supported"):
            return
        from chat_images import image_from_data
        try:
            viewport = image_from_data(image, "Browser viewport")
        except (ValueError, OSError) as error:
            self._resolve("error", error=str(error))
            return
        self._resolve("completed", **data, image=viewport)

    def _extraction_failed(self, pane, error):
        if self._can_deliver(pane, "text") or self._can_deliver(pane, "screenshot"):
            if self.request_engine is None:
                self._cancel_chat_read()
                self._message(error)
            else:
                self._resolve("error", error=error)

    def _engine_state(self, state):
        if self._request and not self._chat_done and (state.get("browser_request") or {}).get("id") != self._request["id"]:
            self._clear()

    def _clear(self):
        self._automatic = False
        if self._pending_click:
            self._pending_click[0].agent_pointer.reset()
            self._pending_click = None
        self.approve_click.setEnabled(True)
        self.approve_click.hide()
        self.decline.setEnabled(True)
        self._request = self._opening = self._clicking = self._consented = None
        self._floating_swarm = None
        self._message("")
        self.decline.hide()
        self.share.hide()
        self.share_screenshot.hide()
        self.approve_open.hide()
        for pane in self._browsers:
            pane.set_sharing_available(False)
        if not self.tabs.count():
            self._set_open(False)

    def _resolve(self, status, **fields):
        if self._request is None:
            return
        if status == "completed" and not self._request_current():
            status, fields = "denied", {}
        request_id = self._request["id"]
        done = self._chat_done
        engine = self.request_engine
        self._chat_done = self._chat_current = None
        if done:
            self._target_page = None
        self._clear()
        if done:
            self.set_chat_sharing(self._chat_allowed, vision=self._chat_vision)
            done({"status": status, **fields})
        else:
            if self.engine is None:
                self.set_chat_sharing(self._chat_allowed, vision=self._chat_vision)
            engine.resolve_browser(request_id, {"status": status, **fields})

    def shutdown(self):
        # Invalidate local callbacks first. The coordinator cancels any open
        # request as part of its own shutdown, without starting a new turn.
        self._chat_done = self._chat_current = None
        self._chat_navigations.clear()
        self._revoked.clear()
        self._release_agent()
        self._clear()
        while self.tabs.count():
            self._close_tab(self.tabs.count() - 1)
        self._set_open(False)
