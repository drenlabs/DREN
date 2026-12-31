# SPDX-License-Identifier: GPL-3.0-only
"""Explicit, single-hop, text-only requests between open DREN teams."""
from urllib.parse import urlsplit

from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QDialog, QHBoxLayout, QPlainTextEdit, QPushButton

from backend import loopback_endpoint
from popup_widgets import GlassChoiceBox, GlassDialog
from swarm_engine import MAX_TASK_BYTES
from widgets import label


def route(page):
    """Bind the visible recipient to the exact model, endpoint and credential generation."""
    model, source = page.selected_model
    if not model or (model, source) != (page.confirmed_model, page._confirmed_source):
        return None
    api = page.selected_api_profile
    if source.startswith("api:") and not api:
        return None
    if api:
        return model, source, dict(api), page._credential_versions.get(source)
    return model, source, None if source else page.endpoint


def destination(page):
    api = page.selected_api_profile
    if api:
        return f"{api['name']} ({urlsplit(api['base_url']).hostname or api['provider']})"
    if page.selected_local_path:
        return "a local checkpoint"
    if loopback_endpoint(page.endpoint):
        return "local Ollama"
    return urlsplit(page.endpoint).hostname or "Ollama"


class Handoff:
    """No actor can initiate another handoff. Only the dialog can submit one."""
    def __init__(self, source, target):
        self.source, self.target = source, target
        self.draft = target.goal.toPlainText()

    def start(self, task):
        sender, page = self.source, self.target
        if (page is sender or page.engine.busy or any(p.incoming_task or p.outgoing_task
                                                     for p in (sender, page))):
            raise ValueError("This swarm is already working. Choose another swarm.")
        if not task.strip() or len(task.strip().encode()) > MAX_TASK_BYTES:
            raise ValueError(f"Enter a task of up to {MAX_TASK_BYTES:,} UTF-8 bytes.")
        api = page.selected_api_profile
        if not route(page) or (not api and (page.model_notice or page.gpu_notice or page.unload_client is not None)):
            raise ValueError("Choose a ready model in the receiving swarm.")
        model, source = page.selected_model
        path = page.selected_local_path
        endpoint = api["base_url"] if api else "" if path else page.endpoint
        mode = page._thinking_mode(model, source)
        # Use the recipient's compute limits and model settings only. In particular
        # never pass _task_access(), attachments, prior turns or a research query.
        options = dict(max_agents=page.agent_limit.value(), max_steps=page.step_limit.value(),
                       isolate_workers=page.context_policy.currentData(), memory_mode=page.capacity_panel.mode,
                       local_path=path or None, thinking_supported=bool(mode),
                       native_thinking_mode=page.native_thinking_modes.get(path, ""),
                       thinking_enabled=mode == "required" or page.model_thinking.isChecked(),
                       standalone_goal=True, web_search_allowed=False, full_access=False,
                       browser_available=False, reviewed_commands=False, registry_tools=())
        if api:
            options.update(api_profile=api, api_key=page._api_store.api_key(api["id"]))
        if not path:
            options["model_options"] = page.model_controls.options()
        sender.outgoing_task = page.incoming_task = self
        started = False
        try:
            started = page.engine.start(task, model, endpoint, "adaptive", **options)
            if not started:
                raise ValueError("This swarm is unavailable. Choose another swarm.")
        finally:
            if not started:
                sender.outgoing_task = page.incoming_task = None
        if sender.outgoing_task is self:
            sender.handoff_button.setText(f"{page.team_name} is working   ›")
            sender.handoff_button.show()

    def finish(self, snapshot):
        sender, page = self.source, self.target
        if page.incoming_task is not self or sender.outgoing_task is not self:
            return
        page.incoming_task = sender.outgoing_task = None
        if page.goal.toPlainText() != self.draft:
            page.goal.setPlainText(self.draft)
            page.goal.moveCursor(QTextCursor.End)
        status = snapshot["status"]
        answer = snapshot.get("result") if status == "completed" else ""
        caption = "replied" if answer else {"cancelled": "stopped", "limited": "reached its limit"}.get(
            status, "couldn’t finish")
        title = f"{page.team_name} {caption}"
        sender.handoff_result = (title, answer or "")
        sender.handoff_button.setText(title + "   ›")
        sender.handoff_button.show()


class HandoffDialog(GlassDialog):
    def __init__(self, owner, source):
        super().__init__(source.stages)
        self.owner, self.source = owner, source
        self.finished.connect(self._closed)
        self.setFixedWidth(min(420, source.stages.screen().availableGeometry().width() - 24))
        body = self.backdrop_layout()
        body.setContentsMargins(20, 18, 20, 18)
        body.setSpacing(10)
        result = source.handoff_result
        title = result[0] if result else "Send task to swarm"
        self.setWindowTitle(title)
        body.addWidget(label(title, "SectionTitle"))
        self.targets = GlassChoiceBox()
        self.targets.setAccessibleName("Receiving swarm")
        self.choices = []
        self.task = QPlainTextEdit()
        self.task.setObjectName("SwarmOutput")
        self.task.setTabChangesFocus(True)
        self.task.setAccessibleName("Returned answer" if result else "Task to send")
        self.task.setMinimumHeight(128)
        self.notice = label("", "Muted", wrap=True)
        self.footer = QHBoxLayout()
        self.cancel = QPushButton("Done" if result else "Cancel")
        self.cancel.clicked.connect(self.accept if result else self.reject)
        self.send = QPushButton("Insert in draft" if result else "Send task")
        self.send.setObjectName("Primary")
        self.send.setAutoDefault(False)
        if result:
            self.task.setPlainText(result[1])
            self.task.setReadOnly(True)
            self.task.setVisible(bool(result[1]))
            self.send.setVisible(bool(result[1]))
            self.send.setEnabled(not source.engine.busy)
            self.send.clicked.connect(self._insert)
            self.notice.setText("The receiving swarm keeps the task in its conversation.")
        else:
            for page in owner.swarm_pages:
                if page is source:
                    continue
                token = route(page)
                self.choices.append((page, token))
                self.targets.addItem(page.team_name + "   " + (token[0] if token else "Choose a model"))
            self.targets.setSizeAdjustPolicy(GlassChoiceBox.AdjustToMinimumContentsLengthWithIcon)
            self.targets.setMinimumContentsLength(6)
            self.targets.currentIndexChanged.connect(self._check)
            self.task.setPlaceholderText("What should this swarm do?")
            self.task.textChanged.connect(self._check)
            body.addWidget(self.targets)
            record = next((r for r in source.runs if r.get("status") == "completed" and r.get("result")), None)
            if record and self.choices:
                self.include = QPushButton("Add last answer")
                self.include.setObjectName("Quiet")
                self.include.clicked.connect(lambda: self.task.appendPlainText(record["result"]))
                self.footer.addWidget(self.include)
            if not self.choices:
                self.targets.hide()
                self.task.hide()
                self.notice.setText("Open another swarm and choose its model, then return here to send a task.")
                self.send.setText("New swarm")
                self.send.clicked.connect(self._create_team)
            else:
                self.send.clicked.connect(self._send)
                self._check()
        body.addWidget(self.task)
        body.addWidget(self.notice)
        self.footer.addStretch()
        self.footer.addWidget(self.cancel)
        self.footer.addWidget(self.send)
        body.addLayout(self.footer)
        self.task.setFocus()

    def _create_team(self):
        self.accept()
        self.owner.new_swarm()

    def _check(self):
        self.send.setEnabled(False)
        index = self.targets.currentIndex()
        if self.source.incoming_task:
            text = "Finish the incoming task before sending another."
        elif index < 0:
            text = "Create a second swarm with New swarm and choose its model first."
        else:
            page, token = self.choices[index]
            if page not in self.owner.swarm_pages or token != route(page):
                text = "The destination changed. Reopen this dialog."
            elif token is None:
                text = f"Choose a model in {page.team_name} first."
            elif page.engine.busy or page.incoming_task or page.outgoing_task:
                text = f"{page.team_name} is busy."
            elif len(self.task.toPlainText().strip().encode()) > MAX_TASK_BYTES:
                text = f"Shorten the task to {MAX_TASK_BYTES:,} UTF-8 bytes."
            else:
                text = (f"{page.team_name} receives only this text via {destination(page)}. "
                        "It works without tools or prior messages and sends its answer back here.")
                self.send.setEnabled(bool(self.task.toPlainText().strip()))
        self.notice.setText(text)

    def _send(self):
        self._check()
        if not self.send.isEnabled() or self.source not in self.owner.swarm_pages:
            return
        target, _ = self.choices[self.targets.currentIndex()]
        try:
            Handoff(self.source, target).start(self.task.toPlainText().strip())
        except (OSError, ValueError) as exc:
            self.notice.setText(str(exc))
            return
        self.accept()

    def _insert(self):
        page = self.source
        if page.engine.busy or page.goal.isReadOnly():
            self.notice.setText("Wait for this swarm to finish before inserting the answer.")
            return
        page.goal.appendPlainText(self.task.toPlainText())
        page.goal.moveCursor(QTextCursor.End)
        self.accept()
        page.goal.setFocus()

    def _closed(self, code):
        self.source.handoff_dialog = None
        if code == QDialog.DialogCode.Accepted and self.source.handoff_result and self.task.isReadOnly():
            self.source.handoff_result = None
            self.source.handoff_button.hide()
        self.deleteLater()
