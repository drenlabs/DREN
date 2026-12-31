# SPDX-License-Identifier: GPL-3.0-only
"""Conversation-scoped tools for connected ChatGPT conversations."""
import json
import unicodedata
from uuid import uuid4

from PySide6.QtCore import QObject, QThreadPool, Signal
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout

from access_confirm import AccountAccessButton, confirm_full_access
from access_catalog import AUTO_RESEARCH
from ai_tools import agent_command_context, MAX_RESULT_BYTES, TOOL_TITLES, normalize_tool_runs
from chat_diagnostics import ChatDiagnostics, EXPLICIT_OTHER, requested_diagnostic
from codex_account_chat import (ACCOUNT_ACCESS_DETAIL, ACCOUNT_CHECKS, TAB_TITLES, TAB_TOOLS,
                                account_access_options, account_checks, account_tool_options)
from glass_theme import GlassFrame
from local_tool_protocol import MACHINE_CHECK
from popup_widgets import GlassMenu
from search_tools import requested_web_query
from swarm_access import OperatorCommandReview
from swarm_commands import display_argv
from swarm_host_command import OperatorCommandTask, prepare_operator_command
from widgets import label


# Only the current user's complete message is eligible for automatic execution.
FIXED_DIAGNOSTICS = frozenset(ACCOUNT_CHECKS) | {"current_user"}
MODES = {"off": "Commands off", "ask": "Review commands", "full": "Full access"}
MODE_HELP = {
    "off": "Local commands are off for this ChatGPT conversation.",
    "ask": "Review each local command. You choose which results to send to ChatGPT.",
    "full": "Results from enabled tools go directly to ChatGPT.",
}


def visible_text(text):
    # Terminal controls and bidirectional overrides must be visible in the exact share preview.
    return "".join(f"\\u{ord(char):04x}" if char not in "\n\t" and
                   unicodedata.category(char) in {"Cc", "Cf", "Zl", "Zp"} else char for char in text)


def account_result(name, run):
    """Return only tool output. Local change requests stay in DREN."""
    data = {"error": run["error"]} if run.get("error") else run["result"]
    if data.get("status") in ("requires_review", "requires_permission", "requires_live_weights"):
        data = {"status": data["status"], "message": "Review the proposal in DREN."}
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class AccountChatCommands(QObject):
    changed = Signal()
    mode_changed = Signal()
    operator_finished = Signal(str, object)

    def __init__(self, page, layout):
        super().__init__(page)
        self.page, self.layout = page, layout
        self.fixed = ChatDiagnostics(page, layout)
        self.fixed.completed.connect(self._fixed_result)
        self.fixed.changed.connect(self.changed)
        self.operator_finished.connect(self._operator_result)
        self.profile = self.card = self.task = None
        self.provider_token = None
        self.tool_name = ""
        self.tool_run = None
        self.page.tool_runner.result.connect(self._tool_result)
        self.question = self.output = ""
        self.button = AccountAccessButton()
        self.button.setObjectName("Quiet")
        self.button.setAccessibleName("Local command access")
        menu = GlassMenu(self.button)
        self.button.setMenu(menu)
        group = QActionGroup(menu)
        self.actions = {}
        for mode, title in MODES.items():
            action = menu.addAction(title)
            action.setCheckable(True)
            group.addAction(action)
            action.triggered.connect(lambda checked=False, key=mode: self.set_mode(key))
            self.actions[mode] = action
        menu.addSeparator()
        self.configure = menu.addAction("Configure Full access…", lambda: self.set_mode("full"))
        self.choose = menu.addAction("Run a command…", self.open_operator)
        self.allowed_tools = frozenset()
        self.consent_dialog = None
        self.granted_profile = None
        self._grant_scope = None
        self.mode = "off"
        self.set_mode("off")

    @property
    def busy(self):
        return self.profile is not None

    def set_mode(self, mode):
        if self.busy:
            return
        if mode == "full":
            self.actions[self.mode].setChecked(True)
            if self.consent_dialog:
                self.consent_dialog.raise_()
                return
            profile = self._selected_profile()
            if not profile:
                return
            profile = dict(profile)
            scope = self._scope(profile)

            options = account_access_options(browser=self.page.workspace_dock.available)
            editing = self.mode == "full"
            defaults = {"checks", "operator", "run_command", AUTO_RESEARCH, *TAB_TOOLS}.intersection(dict(options))

            def confirmed(keys):
                if (self.consent_dialog is dialog and self._selected_profile() == profile
                        and self._scope(profile) == scope
                        and not self.page.busy and not self.page.external_busy):
                    self.allowed_tools = frozenset(keys).intersection(dict(options))
                    self.granted_profile = profile
                    self._grant_scope = scope
                    self._apply_mode("full")

            dialog = confirm_full_access(self.button, ACCOUNT_ACCESS_DETAIL, confirmed, options=options, editing=editing,
                                         selected=self.allowed_tools if editing else defaults)
            self.consent_dialog = dialog
            dialog.finished.connect(lambda *_: self._forget_dialog(dialog))
            return
        if self.consent_dialog:
            self.consent_dialog.reject()
        self._apply_mode(mode)

    def _forget_dialog(self, dialog):
        if self.consent_dialog is dialog:
            self.consent_dialog = None

    def _apply_mode(self, mode):
        if mode != "full":
            self.granted_profile = None
            self._grant_scope = None
            self.allowed_tools = frozenset()
        self.mode = mode
        self.actions[mode].setChecked(True)
        self.button.setText(MODES[mode])
        self.button.show_access(mode == "full", self.allowed_tools, "Local command access",
                                MODE_HELP[mode], account=True)
        self.configure.setVisible(mode == "full")
        self.choose.setEnabled(mode == "ask" or mode == "full" and "operator" in self.allowed_tools)
        self.mode_changed.emit()

    @property
    def unattended_checks(self):
        return self.mode == "full" and "checks" in self.allowed_tools

    @property
    def checks_enabled(self):
        return self.mode == "ask" or self.unattended_checks

    def _selected_profile(self):
        profile = self.page.tag.get("api_profile", {})
        if (self.page.tag.get("backend") != "api" or profile.get("provider") != "chatgpt"
                or not profile.get("account_ref") or not self.page.provider_store):
            return None
        return profile if profile in self.page.provider_store.profiles() else None

    def _scope(self, profile):
        store = self.page.provider_store
        version = getattr(store, "credential_version", None)
        return (self.page.active_session_id, store, version(profile["id"]) if callable(version) else None)

    def refresh_grant(self):
        if self.mode == "full" and (not self.granted_profile or self.granted_profile != self._selected_profile()
                                    or self._grant_scope != self._scope(self.granted_profile)):
            self._apply_mode("off")

    def park_access(self):
        self.refresh_grant()
        if self.mode == "full":
            return self._grant_scope, dict(self.granted_profile), self.allowed_tools

    def resume_access(self, grant):
        scope, profile, keys = grant
        if (self.busy or self.page.busy or self.page.external_busy or profile != self._selected_profile()
                or scope != self._scope(profile)):
            return
        options = account_access_options(browser=self.page.workspace_dock.available)
        self.allowed_tools = keys.intersection(dict(options))
        self.granted_profile = profile
        self._grant_scope = scope
        self._apply_mode("full")

    def turn_tools(self, prompt, documents):
        """Freeze this message's grant independently of the local chat harness."""
        self.refresh_grant()
        if self.mode != "full":
            return frozenset()
        names = self.allowed_tools.intersection(dict(account_tool_options()))
        if documents:
            return names.intersection({"search_documents"})
        names = names.difference({"search_documents"})
        if not requested_web_query(prompt):
            names = names.difference({"search_web"})
        return names

    def request_tool(self, token, name, arguments):
        self.refresh_grant()
        page = self.page
        pending = page.pending or {}
        if (not token or self.mode != "full" or self.busy or page.external_busy
                or page.client is not page.api_client or not page.api_client.busy
                or name not in pending.get("account_tool_names", ()) or name not in self.allowed_tools
                or name not in dict(account_tool_options()) or not isinstance(arguments, dict)
                or (name == "search_web" and arguments.get("query") != requested_web_query(
                    pending.get("question_prompt", pending["prompt"])))):
            page.api_client.answer_account_command(token, "", False)
            return
        self.profile, self.provider_token = dict(self.granted_profile), token
        self.tool_name = name
        if name in TAB_TOOLS:
            self._review_tab(token, name, arguments)
            return
        self.question = TOOL_TITLES[name]
        # Use Chat's existing runner so proposals enter the same lab review UI.
        # A search needs only its opt-in and query, never selected local data.
        try:
            if name == "run_command":
                context = agent_command_context(page)
            elif name in ("search_web", "search_papers"):
                context = {"enabled_search_tools": [name]}
            else:
                context = {**page.tool_context(), "memory_enabled": False, "enabled_search_tools": []}
            if not page.tool_runner.start(name, arguments, context):
                raise ValueError("The tool runner is busy.")
        except (ValueError, RecursionError, OSError) as error:
            self._finish_local(str(error), "Tool unavailable")
            return
        page.status.setText("Running " + self.question + "…")
        self.changed.emit()

    def _review_tab(self, token, name, arguments):
        from workspace_links import review_tab_request

        page = self.page
        pending, turn, session = page.pending, page.api_client.account_turn, page.active_session_id
        self.question = TAB_TITLES[name]

        def current():
            return (token == self.provider_token and self.mode == "full" and name in self.allowed_tools
                    and self.profile == self.granted_profile == self._selected_profile()
                    and page.pending is pending and name in pending.get("account_tool_names", ())
                    and page.active_session_id == session and not page.external_busy
                    and page.client is page.api_client and page.api_client.busy
                    and turn is not None and page.api_client.account_turn is turn and turn.active and not turn.cancelling)

        def done(opened):
            if self.provider_token != token:
                return
            if isinstance(opened, dict) and current():
                # Send content only to the requesting turn. Persist a receipt without the text.
                self.tool_run = {"name": name, "arguments": {}, "result": {"status": opened["status"]}, "seconds": 0}
                self._deliver(account_result(name, {"result": opened}))
            elif opened is True and current():
                self.tool_run = {"name": name, "arguments": {}, "result": {"status": "opened"}, "seconds": 0}
                self._deliver("Opened a local tab.")
            else:
                self.close()
                page.api_client.answer_account_command(token, "", False)

        try:
            card = review_tab_request(page.workspace_dock, name, arguments, current, done, automatic=True, owner=page,
                                      navigation={"read_web_tab", "navigate_web_tab"} <= pending["account_tool_names"])
        except ValueError:
            done(False)
            return
        if self.provider_token == token:
            self.card = card
            self.changed.emit()

    def _tool_result(self, run):
        if not self.tool_name or run["name"] != self.tool_name or not self.provider_token:
            return
        if not run.get("error") and run["result"].get("status") == "requires_live_weights":
            token = self.provider_token
            self.page.route_weight_tool(run, lambda result: self._preview_tool(result)
                                        if token == self.provider_token else None)
        else:
            self._preview_tool(run)

    def _preview_tool(self, run):
        self.refresh_grant()
        if (not self.page.pending or self.profile != self._selected_profile() or self.mode != "full"
                or self.tool_name not in self.allowed_tools or self.page.external_busy):
            self._finish_local("The selected ChatGPT connection changed.", "Cancelled")
            return
        try:
            self.tool_run = normalize_tool_runs([*self.page.pending["tool_runs"], run])[-1]
        except ValueError as error:
            self._finish_local(str(error), "Tool unavailable")
            return
        self.page.tools_panel.record_run(run)
        self._deliver(account_result(self.tool_name, run))

    def _begin(self):
        self.refresh_grant()
        if self.page.busy or self.page.external_busy or self.mode not in ("ask", "full"):
            return False
        profile = self._selected_profile()
        if not profile:
            self.page.status.setText("Select your connected ChatGPT account to run a command.")
            return False
        self.profile = dict(profile)
        return True

    def model_request(self, token, diagnostic):
        self.refresh_grant()
        page = self.page
        profile = self._selected_profile()
        command = account_checks().get(diagnostic)
        if (not command or not token
                or not self.checks_enabled or self.busy or not profile
                or page.external_busy or page.client is not page.api_client or not page.api_client.busy
                or not page.pending or not page.pending.get("account_command_access")):
            page.api_client.answer_account_command(token, "", False)
            return
        self.profile, self.provider_token = dict(profile), token
        self.question = command.label
        try:
            self.fixed.request(diagnostic, self.question, "ChatGPT", "", page.harness.workspace_path, run_locally=self.unattended_checks,
                               preview_output=not self.unattended_checks, scope_current=lambda: self.profile == self._selected_profile())
        except ValueError as exc:
            self._finish_local(str(exc), "Command failed")
        if self.fixed.review is not None:
            self.fixed.review.title.setText(("Measuring " if self.unattended_checks else "ChatGPT requests ") + self.question.lower())
            self._add_stop(self.fixed.review)

    def _add_stop(self, card):
        stop = QPushButton("Stop reply")
        stop.clicked.connect(self.page.stop)
        card.layout().addWidget(stop)

    def handle(self, prompt):
        self.refresh_grant()
        diagnostic = requested_diagnostic(prompt)
        if not diagnostic and MACHINE_CHECK.fullmatch(prompt.strip()):
            diagnostic = "os_version"
        if diagnostic not in FIXED_DIAGNOSTICS and not EXPLICIT_OTHER.match(prompt.strip()):
            return False
        if self.mode == "off":
            self.page.status.setText("Choose Review commands or Full access in the command menu.")
            self.button.setFocus()
            return True
        if diagnostic in FIXED_DIAGNOSTICS and not self.checks_enabled:
            self.page.status.setText("Device checks are off. Open Configure Full access to enable them.")
            return True
        if diagnostic in ("git_version", "python_version") and diagnostic in account_checks():
            # The account model calls the named check and receives its
            # result inside this conversation, including the preceding turns.
            if not self.page.document_panel.selected_documents() and not self.page.draft_sources:
                return False
        if diagnostic not in FIXED_DIAGNOSTICS:
            if self.mode == "full" and "run_command" in self.allowed_tools:
                return False
            self.open_operator(prompt)
            return True
        if self._begin():
            self.question = prompt
            try:
                self.fixed.request(diagnostic, prompt, "ChatGPT", "", self.page.harness.workspace_path,
                                   run_locally=self.unattended_checks, preview_output=not self.unattended_checks,
                                   scope_current=lambda: self.profile == self._selected_profile())
            except ValueError as exc:
                self._finish_local(str(exc), "Command failed")
            else:
                self.page.prompt.clear()
        return True

    def open_operator(self, prompt=""):
        if self.mode == "full" and "operator" not in self.allowed_tools:
            self.page.status.setText("Custom commands are off. Open Configure Full access to enable them.")
            return
        if not self._begin():
            return
        self.question = prompt if isinstance(prompt, str) else ""
        card = OperatorCommandReview({"role": "You", "token": uuid4().hex}, "ChatGPT")
        card.setAccessibleName("Review local chat command")
        card.title.setText("Run a local command")
        card.audience.setText("Runs as your account. Output goes directly to ChatGPT." if self.mode == "full" else
                              "Runs as your account. Review the output here before sharing it with ChatGPT.")
        if self.page.harness.workspace_path:
            card.directory.setText(self.page.harness.workspace_path)
        card.submit.connect(self._submit_operator)
        card.declined.connect(lambda token: self.cancel() if self.card is card and token == card.token else None)
        self._show_card(card)
        card.preset.setFocus()

    def _submit_operator(self, token, argv, cwd):
        if not self.card or self.card.token != token or self.task:
            return
        if self.profile != self._selected_profile():
            self._finish_local("The selected ChatGPT connection changed.", "Cancelled")
            return
        try:
            request = prepare_operator_command(token, argv, cwd)
        except (ValueError, OSError) as exc:
            self.card.show_error(str(exc))
            return
        self.question = display_argv(request["argv"]) + "\nWorking directory: " + cwd
        self.task = OperatorCommandTask(request, self.operator_finished)
        self.card.set_running()
        stop = QPushButton("Stop")
        stop.clicked.connect(self.cancel)
        self.card.layout().addWidget(stop)
        QThreadPool.globalInstance().start(self.task)

    def _operator_result(self, token, result):
        if not self.task or not self.card or self.card.token != token:
            return
        self.task = None
        code = result.get("returncode")
        status = str(result.get("status", "failed")).replace("_", " ")
        text = "Exit " + str(code) if code is not None else status
        if code is not None and status != "completed":
            text += f" ({status})"
        if result.get("output_truncated"):
            text += "\nShowing the last part of output"
        output = result.get("output") or result.get("message") or ""
        self._deliver(text + ("\n" + output if output else ""), permission="operator")

    def _fixed_result(self, prompt, result, status):
        if status == "Terminal":
            self._deliver(result, permission="checks")
        else:
            self._finish_local(result, status)

    def _show_card(self, card):
        if self.card:
            self.card.hide()
            self.card.deleteLater()
        self.card = card
        self.layout.addWidget(card)
        card.show()
        self.changed.emit()

    def _deliver(self, result, *, permission=None):
        result = visible_text(result)
        if self.tool_name and len(result) > MAX_RESULT_BYTES:
            self._finish_local("The result is too large to share. Ask for a smaller sample.", "Local tool")
            return
        self.output = result
        self.question = visible_text(self.question)
        if not self.profile or self.profile != self._selected_profile():
            self._finish_local("The selected ChatGPT connection changed.", "Cancelled")
            return
        if self.mode == "full":
            if (self.profile != self.granted_profile or (permission or self.tool_name) not in self.allowed_tools
                    or self.provider_token and (not self.page.pending or not self.page.api_client.busy)):
                self._finish_local("Tool access changed.", "Cancelled")
                return
            self._share()
            return
        if self.mode != "ask" or self.tool_name:
            self._finish_local("Tool access changed.", "Cancelled")
            return
        card = GlassFrame()
        card.setObjectName("Panel")
        body = QVBoxLayout(card)
        title = f"Share {self.question} with ChatGPT?" if self.provider_token else "Share this command result with ChatGPT?"
        body.addWidget(label(title, "SectionTitle", True))
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setAccessibleName("Exact message to share with ChatGPT")
        message = self._message()
        lines = sum(max(1, (len(line) + 79) // 80) for line in message.splitlines())
        self.preview.setFixedHeight(min(164, 32 + self.preview.fontMetrics().lineSpacing() * lines))
        self.preview.setPlainText(message)
        body.addWidget(self.preview)
        actions = QHBoxLayout()
        if self.provider_token:
            stop = QPushButton("Stop reply")
            stop.setObjectName("Quiet")
            stop.clicked.connect(self.page.stop)
            actions.addWidget(stop)
        actions.addStretch()
        self.keep = QPushButton("Keep on device")
        self.share = QPushButton("Send to ChatGPT")
        self.keep.clicked.connect(lambda: self._finish_local(result, "Local tool" if self.tool_name else "Local command")
                                  if self.card is card else None)
        self.share.clicked.connect(lambda: self._share() if self.card is card else None)
        for button in (self.keep, self.share):
            actions.addWidget(button)
        body.addLayout(actions)
        self._show_card(card)
        self.keep.setFocus()

    def _message(self):
        if self.provider_token:
            return self.output
        return f"Explain this local command result.\n\n{self.question}\n\n{self.output}"

    def _share(self):
        if (not self.profile or self.profile != self._selected_profile() or self.page.external_busy
                or (self.tool_name and self.tool_name not in self.allowed_tools)):
            self._finish_local(self.output, "Local tool" if self.tool_name else "Local command")
            return
        message = self._message()
        token = self.provider_token
        tool_run = self.tool_run
        self.close()
        if token:
            if self.page.pending and tool_run:
                self.page.pending["tool_runs"].append(tool_run)
                self.page.render_transcript()
            elif self.page.pending and self.fixed.last_run:
                run = self.fixed.last_run
                # Keep the command receipt consistent with the returned text.
                self.page.pending["tool_runs"].append({**run, "result": {**run["result"], "output": message}})
                self.page.render_transcript()
            self.page.api_client.answer_account_command(token, message, True)
        else:
            self.page.start(message, command_receipt=True)

    def _finish_local(self, result, label_text):
        question = self.question or "Run a local command"
        token = self.provider_token
        self.close()
        if token:
            self.page.turns.append({"user": question, "assistant": result, "label": label_text, "history": False})
            self.page.render_transcript()
            self.page.api_client.answer_account_command(token, "", False)
        else:
            self.page._diagnostic_result(question, result, label_text, local_only=True)

    def cancel(self):
        if self.fixed.busy:
            self.fixed.cancel()
        elif self.output:
            self._finish_local(self.output, "Local command")
        elif self.busy:
            self._finish_local("You stopped this command.", "Cancelled")

    def close(self):
        self.fixed.close()
        if self.tool_name and self.tool_name not in TAB_TOOLS:
            self.page.tool_runner.cancel()
        self.tool_name = ""
        self.tool_run = None
        if self.task:
            self.task.cancelled.set()
            self.task = None
        if self.card:
            self.card.hide()
            self.card.deleteLater()
        self.card = self.profile = self.provider_token = None
        self.question = self.output = ""
        self.changed.emit()
