# SPDX-License-Identifier: GPL-3.0-only
"""Role-bound tool results for connected ChatGPT swarms."""

from PySide6.QtCore import QObject, QThreadPool, Signal

from device_access import prepare_device, hosted_result
from package_tools import package_failed
from device_tools import DEVICE_NAMES
from account_chat_commands import account_result, visible_text
from ai_tools import agent_command_context
from ai_tools_view import ToolRunner
from chat_diagnostics import ChatDiagnostics
from codex_account_chat import TAB_TOOLS, account_checks, account_result_fits, account_tool_options
from search_tools import requested_web_query
from swarm_access import OperatorCommandReview
from swarm_host_command import OperatorCommandTask, prepare_operator_command
from workspace_links import review_tab_request


class SwarmAccountTools(QObject):
    operator_finished = Signal(str, object)

    def __init__(self, page, chat):
        super().__init__(page)
        self.page, self.chat = page, chat
        self.runner = ToolRunner(chat.tool_registry, self)
        self.runner.result.connect(self._result)
        self.fixed = ChatDiagnostics(self, page.review_slot)
        self.fixed.completed.connect(self._measured)
        self.runner.busy_changed.connect(page.turn_activity.refresh)
        self.fixed.changed.connect(page.turn_activity.refresh)
        self.operator_finished.connect(self._operator_result)
        self.client = self.token = self.card = self.entry = self.operator = None
        self.pending_weight = False
        self.profile = {}
        self.names = frozenset()
        self.output = ""

    def bind(self, client, role, profile, names, task):
        """Install only the current role's dynamic tools. A later role starts clean."""
        self.clear()
        if (not isinstance(profile, dict) or profile.get("provider") != "chatgpt"
                or not profile.get("account_ref") or not names or not isinstance(task, str)
                or not isinstance(names, (set, frozenset, list, tuple))
                or any(not isinstance(name, str) for name in names)):
            return {}
        self.client, self.role, self.profile = client, role, dict(profile)
        self.names = frozenset(names).intersection({"checks", "operator", *dict(account_tool_options())})
        if not self.names or not self._current():
            self.clear()
            return {}
        # The grant can still be active when its sole tool needs a different
        # request. Report the verified mode without exposing a callable tool.
        self.query = requested_web_query(task)
        if not self.query:
            self.names = self.names.difference({"search_web"})
        if not self.names:
            self.clear()
            return {"account_access_mode": "full"}
        client.account_command_requested.connect(self._diagnostic)
        client.account_tool_requested.connect(self._tool)
        return {"account_access_mode": "full", "account_tool_names": self.names.difference({"checks"}),
                "account_command_access": "checks" in self.names}

    def _current(self):
        page, client = self.page, self.client
        try:
            version = getattr(page._api_store, "credential_version", None)
            return bool(client and page.engine.busy and page.engine._clients.get(self.role) is client
                        and client.profile == self.profile == page.selected_api_profile
                        and page.engine._account_names and self.names <= page.engine._account_names
                        and page.full_access_action.isChecked() and self.names <= page.full_access_choices
                        and (page.confirmed_model, page._confirmed_source) == page.selected_model
                        and page._api_store and self.profile in page._api_store.profiles()
                        and (not callable(version) or version(self.profile["id"])
                             is page._credential_versions.get(page._confirmed_source))
                        and page._session_access_current())
        except (RuntimeError, OSError, ValueError, KeyError, TypeError):
            return False

    def _begin(self, token, name, valid):
        client = self.sender()
        if client is not self.client or not client:
            return False
        if (not token or self.token or not valid or name not in self.names
                or not self._current() or not client.busy):
            client.answer_account_command(token, "", False)
            return False
        self.token = token
        title = self.page.engine._steps[self.role]["role"]
        tool = "host_run_command" if name in ("checks", "operator") else name
        self.entry = {"agent": self.role, "role": title, "name": tool, "status": "running"}
        self.page.engine.tools.history.append(self.entry)
        self.page.engine._publish()
        return self.token == token

    def _diagnostic(self, token, diagnostic):
        check = account_checks().get(diagnostic)
        if not self._begin(token, "checks", check is not None):
            return
        try:
            self.fixed.request(diagnostic, check.label, "ChatGPT", "", self.chat.harness.workspace_path,
                               run_locally=True, preview_output=False, scope_current=self._current)
        except (ValueError, OSError):
            self._answer(token, False)

    def _measured(self, prompt, output, status):
        if self.token and status == "Terminal":
            self.page.engine.tools.record_command(self.entry, self.fixed.last_run)
            self._deliver(output)
        elif self.token:
            self._answer(self.token, False)

    def _tool(self, token, name, arguments):
        valid = (isinstance(arguments, dict) and name != "checks"
                 and (name != "operator" or not arguments)
                 and (name != "search_web" or (self.query and arguments.get("query") == self.query)))
        if not self._begin(token, name, valid):
            return
        if name in TAB_TOOLS:
            def current():
                return self.token == token and self._current() and self.client.busy

            def done(opened):
                if self.token == token and opened and current():
                    self._deliver(account_result(name, {"result": opened}) if isinstance(opened, dict)
                                  else "Opened a local tab.")
                else:
                    self._answer(token, False)

            try:
                self.card = review_tab_request(self.page.browser_dock, name, arguments, current, done,
                                               automatic=True, owner=self.page.engine, role=self.role,
                                               navigation={"read_web_tab", "navigate_web_tab"} <= self.names)
            except ValueError:
                done(False)
            return
        if name == "operator":
            card = OperatorCommandReview({"token": token, "role": self.entry["role"]}, "ChatGPT")
            card.audience.setText("Choose a command. Its output goes directly to ChatGPT.")
            card.submit.connect(self._submit)
            card.declined.connect(lambda key: self._answer(key, False))
            self._show(card)
            card.preset.setFocus()
            return
        try:
            if name in DEVICE_NAMES:
                def current():
                    return self.token == token and self._current() and self.client.busy and name in self.names
                context = prepare_device(self.page, name, arguments, self.page.engine._task,
                                         current, memory=True)
            elif name == "run_command":
                context = agent_command_context(self.chat)
            elif name in ("search_web", "search_papers"):
                context = {"enabled_search_tools": [name]}
            else:
                context = {**self.chat.tool_context(), "memory_enabled": False, "enabled_search_tools": []}
            if not self.runner.start(name, arguments, context):
                raise ValueError("The DREN tool runner is busy.")
        except (ValueError, RecursionError, OSError) as error:
            if self.token == token:
                self._deliver(str(error), failed=True)

    def _result(self, run):
        token = self.token
        if not token or not self._current():
            self._answer(token, False)
            return
        result = run.get("result", {})
        if not run.get("error") and result.get("status") == "requires_live_weights":
            self.pending_weight = True

            def reviewed(outcome):
                if self.token == token:
                    self.pending_weight = False
                    self._display_result(outcome)

            self.chat.route_weight_tool(run, reviewed)
            return
        if not run.get("error") and result.get("status") == "requires_review":
            self.page.engine.tools.review_requested.emit(run)
            # Keep the application snapshot and local paths inside the review UI.
            run = {"result": {"status": "requires_review", "message": "Review the proposal in DREN."}}
        if self.entry["name"] in DEVICE_NAMES:
            run = hosted_result(self.page, run)
            if self.token != token:
                return
            if not self._current():
                self._answer(token, False)
                return
        self._display_result(run)

    def _display_result(self, run):
        self.page.engine.tools.record_command(self.entry, run)
        result = run.get("result", {})
        status = result.get("status")
        failed = (bool(run.get("error")) or package_failed(self.entry["name"], result)
                  or status in ("failed", "error", "denied", "cancelled")
                  or (self.entry["name"] in ("run_command", "host_run_command") and status != "completed"))
        self._deliver(account_result(self.entry["name"], run), failed=failed)

    def _submit(self, token, argv, cwd):
        if self.token != token or self.operator or self.sender() is not self.card:
            return
        if not self._current():
            self._answer(token, False)
            return
        try:
            request = prepare_operator_command(token, argv, cwd)
        except (OSError, ValueError) as error:
            self.card.show_error(str(error))
            return
        self.operator = OperatorCommandTask(request, self.operator_finished)
        self.card.set_running()
        self.page.turn_activity.refresh()
        QThreadPool.globalInstance().start(self.operator)

    def _operator_result(self, token, result):
        if self.token == token and self.operator:
            self.page.engine.tools.record_command(self.entry, {"name": "host_run_command", "result": result})
            self.operator = None
            self._display_result({"result": {key: result[key] for key in
                                  ("status", "output", "message", "returncode", "output_truncated") if key in result}})

    def _show(self, card):
        if self.card:
            self.card.hide()
            self.card.deleteLater()
        self.card = card
        if card:
            self.page.review_slot.addWidget(card)
            card.show()

    def _deliver(self, text, *, failed=False):
        if self.token:
            self.output = visible_text(text)
            self._answer(self.token, True, failed=failed)

    def _answer(self, token, share, *, failed=False):
        if not token or self.token != token:
            return
        client, output = self.client, self.output
        current = self._current()
        allowed = bool(share and current and account_result_fits(output))
        if not current:
            self.names = frozenset()
        self.entry["status"] = ("failed" if failed else "shared") if allowed else "kept local"
        self._reset()
        self.page.engine._publish()
        if self.page.engine._clients.get(self.role) is client and client.busy:
            allowed = allowed and self._current()
            client.answer_account_command(token, output if allowed else "", allowed, success=not failed)

    def _reset(self):
        self.token = self.entry = None
        self.output = ""
        self.fixed.close()
        self.runner.cancel()
        if self.pending_weight:
            self.pending_weight = False
            editor = getattr(self.chat, "weight_editor", None)
            if editor:
                editor.cancel_tool_request()
        if self.operator:
            self.operator.cancelled.set()
            self.operator = None
        self._show(None)

    def clear(self):
        if self.entry:
            self.entry["status"] = "cancelled"
        self._reset()
        self.client = None
        self.profile = {}
        self.names = frozenset()
