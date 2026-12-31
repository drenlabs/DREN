# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Workspace controls, explicit operation review, and interruptible tool activity."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import threading
import time
import uuid

from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, QThreadPool, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPlainTextEdit,
                              QPushButton, QVBoxLayout, QWidget)
from access_confirm import AccessChoice, confirm_full_access
from glass_theme import GlassFrame
from popup_widgets import GlassChoiceBox
from session_activity import activity_store
from swarm_access import OperatorCommandReview
from swarm_commands import display_argv
from swarm_host_command import OperatorCommandTask, prepare_operator_command
from widgets import label


class _ActionSignals(QObject):
    output = Signal(int, str)
    done = Signal(int, object)


class _ActionTask(QRunnable):
    def __init__(self, token, request, cancelled, signals):
        super().__init__()
        self.setAutoDelete(False)
        from turn_activity import ProcessPreview
        self.token, self.request, self.cancelled, self.signals = token, request, cancelled, signals
        self.preview = ProcessPreview(lambda text: self.signals.output.emit(self.token, text))
    def run(self):
        from harness_process import execute_approved_action
        started = time.monotonic()
        try:
            result = execute_approved_action(self.request, self.cancelled,
                                             on_output=self.preview)
            value = {'result':result, 'seconds':time.monotonic()-started}
        except Exception as error:
            value = {'result':{}, 'error':str(error)[:2000] or type(error).__name__, 'seconds':time.monotonic()-started}
        try:
            self.signals.done.emit(self.token, value)
        except RuntimeError:
            pass


class LocalOperator(QObject):
    """A one-shot command chosen by the person at the keyboard, never by a model."""
    finished = Signal(str, object)
    changed = Signal()

    def __init__(self, page, layout):
        super().__init__(page)
        self.page, self.layout = page, layout
        self.card = self.task = self.scope = None
        self.finished.connect(self._result)
        page.harness.operator_requested.connect(self.open)
        page.harness.changed.connect(self._refresh)

    @property
    def busy(self):
        return self.card is not None

    def _scope(self):
        harness = self.page.harness
        if (harness.full_access and "operator" in harness.allowed_tools and not harness.closed
                and self.page.uses_local_inference() and not self.page.external_session):
            return harness.host_session, self.page.model_identity(), self.page.active_session_id
        return None

    def _refresh(self):
        if self.busy and self._scope() != self.scope:
            self.cancel()

    def open(self, prompt=""):
        if self.page.busy or self.page.external_busy or self.page.swarm_blocks_generation:
            return
        self.scope = self._scope()
        if self.scope is None:
            return
        self.prompt = prompt
        card = self.card = OperatorCommandReview({"role": "You", "token": uuid.uuid4().hex}, "Chat")
        card.setAccessibleName("Review local chat command")
        card.title.setText("Run a local command")
        card.audience.setText("Runs as your account. Results appear here and stay out of the model’s context.")
        if self.page.harness.host_directory:
            card.directory.setText(self.page.harness.host_directory)
        card.submit.connect(self._submit)
        card.declined.connect(lambda token: self.cancel() if self.card is card and token == card.token else None)
        self.layout.addWidget(card)
        card.show()
        self.changed.emit()
        card.preset.setFocus()

    def _submit(self, token, argv, cwd):
        if self.task or self.card is None or self.card.token != token:
            return
        if self._scope() != self.scope or self.page.external_busy or self.page.swarm_blocks_generation:
            self.cancel()
            return
        try:
            request = prepare_operator_command(token, argv, cwd)
        except (ValueError, OSError) as error:
            self.card.show_error(str(error))
            return
        if self.prompt and self.page.prompt.toPlainText().strip() == self.prompt:
            self.page.prompt.clear()
        self.task = OperatorCommandTask(request, self.finished)
        self.card.set_running()
        stop = QPushButton("Stop")
        stop.clicked.connect(self.cancel)
        self.card.layout().addWidget(stop)
        QThreadPool.globalInstance().start(self.task)

    def _result(self, token, result):
        if not self.task or self.card is None or self.card.token != token:
            return
        request = self.task.request
        self.task = None
        valid = self.scope == self._scope()
        self.close()
        if not valid:
            return
        code = result.get("returncode")
        output = result.get("output") or result.get("message") or ""
        activity_store().record(("chat-local", token), "You in Chat", request["argv"], request["cwd"],
                                result.get("status"), code, output)
        status = str(result.get("status", "failed")).replace("_", " ")
        summary = f"Exit {code}" if code is not None else status
        if code is not None and status != "completed":
            summary += f" ({status})"
        if result.get("output_truncated"):
            summary += "\nShowing the last part of output"
        prompt = display_argv(request["argv"]) + "\nWorking directory: " + request["cwd"]
        self.page._diagnostic_result(prompt, summary + ("\n" + output if output else ""), "Terminal", local_only=True)

    def cancel(self):
        if self.task:
            self.task.cancelled.set()
            self._result(self.card.token, {"status": "cancelled"})
        else:
            self.close()
            self.page.prompt.setFocus()

    def close(self):
        if self.task:
            self.task.cancelled.set()
        if self.card:
            self.card.hide()
            self.card.deleteLater()
            self.card = self.task = self.scope = None
            self.changed.emit()


class HarnessPanel(QWidget):
    action_started = Signal()
    changed = Signal()
    busy_changed = Signal(bool)
    stop_requested = Signal()
    operator_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.workspace_path, self.workspace_id = '', ''
        self.host_directory = ''
        self.host_session = ''
        self._mode_index = 0
        self.consent_dialog = None
        self.consent_detail = lambda: "Built-in device checks can run without asking again in this chat. Other host commands require review."
        self.access_options = lambda: ([("host_run_command", "Built-in device checks")], {"host_run_command"})
        self.allowed_tools = frozenset()
        self.pending = None
        self.task = None
        self._tasks = {}
        self._events = set()
        self.token = 0
        self.cancelled = threading.Event()
        self.locked = False
        self.closed = False
        self.signals = _ActionSignals(self)
        self.signals.output.connect(self._output)
        self.signals.done.connect(self._done)
        self.destroyed.connect(lambda *_, events=self._events: [event.set() for event in tuple(events)])
        body = QVBoxLayout(self)
        body.setContentsMargins(0,0,0,0)
        body.setSpacing(8)
        row = QHBoxLayout()
        self.mode = AccessChoice()
        self.mode.addItem('Chat', False)
        self.mode.addItem('Agent', True)
        self.mode.addItem('Full access', 'full')
        self.changed.connect(self._show_access)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        row.addWidget(self.mode)
        row.addStretch()
        self.permissions = GlassChoiceBox()
        self.permissions.addItem('Read only', 'read_only')
        self.permissions.addItem('Ask before changes', 'ask')
        self.permissions.setCurrentIndex(self.permissions.findData('ask'))
        self.permissions.setAccessibleName('Workspace permissions')
        self.permissions.setToolTip('Review changes and commands in this workspace. Commands run without network access.')
        self.permissions.currentIndexChanged.connect(self._policy_changed)
        row.addWidget(self.permissions)
        body.addLayout(row)
        activity = QHBoxLayout()
        self.activity = label('', 'SmallMuted', True)
        activity.addWidget(self.activity,1)
        self.details_button = QPushButton('Activity')
        self.details_button.setObjectName('Quiet')
        self.details_button.setCheckable(True)
        self.details_button.toggled.connect(self._show_details)
        self.details_button.hide()
        activity.addWidget(self.details_button)
        self.stop_button = QPushButton('Stop')
        self.stop_button.clicked.connect(self.stop_requested)
        self.stop_button.hide()
        activity.addWidget(self.stop_button)
        body.addLayout(activity)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumBlockCount(1000)
        self.details.setMaximumHeight(150)
        self.details.setAccessibleName('Agent tool activity and command output')
        self.details.hide()
        body.addWidget(self.details)
        self.review = GlassFrame()
        self.review.setObjectName('Panel')
        layout = QVBoxLayout(self.review)
        layout.setContentsMargins(12,10,12,10)
        self.review_title = label('', 'SectionTitle', True)
        layout.addWidget(self.review_title)
        self.review_scope = label('', 'SmallMuted', True)
        layout.addWidget(self.review_scope)
        self.review_details = QPlainTextEdit()
        self.review_details.setReadOnly(True)
        self.review_details.setMinimumHeight(100)
        self.review_details.setMaximumHeight(130)
        self.review_details.setAccessibleName('Exact command or proposed file diff')
        layout.addWidget(self.review_details)
        actions = QHBoxLayout()
        self.deny_button = QPushButton('Deny')
        self.deny_button.clicked.connect(lambda: self.deny())
        self.approve_button = QPushButton('Approve once')
        self.approve_button.setObjectName('Primary')
        self.approve_button.clicked.connect(self.approve)
        actions.addStretch();actions.addWidget(self.deny_button);actions.addWidget(self.approve_button)
        layout.addLayout(actions)
        self.review.hide()
        body.addWidget(self.review)
        self._mode_changed()

    @property
    def busy(self):
        return self.pending is not None or self.task is not None

    def _show_access(self):
        self.mode.show_access(self.full_access, self.allowed_tools, "Chat access",
                              "Choose Chat, Agent or Full access for this conversation.")

    @property
    def full_access(self):
        return self.mode.currentData() == 'full' and bool(self.host_session)

    @property
    def enabled(self):
        return self.full_access or bool(self.mode.currentData() and self.workspace_path)

    def _show_details(self, checked):
        self.details.setVisible(checked)

    def _directory(self):
        if self.full_access:
            return self.host_directory or self.workspace_path or str(Path.home().resolve())
        return self.workspace_path

    def _mode_changed(self, *_):
        choice = self.mode.currentData()
        if choice in ("settings", "operator") or (choice == "full" and not self.host_session):
            with QSignalBlocker(self.mode):
                self.mode.setCurrentIndex(self._mode_index)
            if choice == "operator":
                self.operator_requested.emit()
            else:
                self.configure_access()
            return
        self._mode_index = self.mode.currentIndex()
        if choice != "full":
            self.host_session = ""
            self.host_directory = ""
            self.allowed_tools = frozenset()
            self._dismiss_dialog()
            for key in ("settings", "operator"):
                index = self.mode.findData(key)
                if index >= 0:
                    self.mode.removeItem(index)
        self.permissions.setVisible(self.mode.currentData() is True)
        if choice is True and not self.workspace_path:
            # Only expose a dedicated folder to Agent's unprompted read tools.
            # A host grant and an explicitly supplied project remain independent.
            folder = Path.home() / 'DREN Workspace'
            try:
                folder.mkdir(mode=0o700, exist_ok=True)
                if folder.is_symlink() or not folder.is_dir():
                    raise ValueError('Expected a local directory.')
                self.workspace_path = str(folder.resolve(strict=True))
                self.workspace_id = uuid.uuid4().hex
            except (OSError, ValueError) as exc:
                self.mode.setCurrentIndex(0)
                self.activity.setText(f'Cannot open {folder}. {exc}')
                return
        self._policy_changed()

    def configure_access(self):
        if self.consent_dialog:
            self.consent_dialog.raise_()
            return
        if self.busy or self.locked or self.closed:
            return
        options, defaults = self.access_options()
        editing = self.full_access

        def confirmed(keys):
            if self.consent_dialog is not dialog or self.busy or self.locked or self.closed:
                return
            self._apply_full_access(keys, options)

        dialog = confirm_full_access(self.mode, self.consent_detail(), confirmed, options=options,
                                     selected=self.allowed_tools if editing else defaults, editing=editing)
        self.consent_dialog = dialog
        dialog.finished.connect(lambda *_: self._forget_dialog(dialog))

    def _apply_full_access(self, keys, options):
        editing = self.full_access
        self.allowed_tools = frozenset(keys).intersection(key for key, _ in options)
        # A restored grant never revalidates pending actions from an earlier visit.
        self.host_session = uuid.uuid4().hex
        operator = self.mode.findData("operator")
        if "operator" in self.allowed_tools and operator < 0:
            self.mode.addItem("Run a command…", "operator")
        elif "operator" not in self.allowed_tools and operator >= 0:
            self.mode.removeItem(operator)
        if editing:
            self.changed.emit()
        else:
            self.mode.addItem("Configure access…", "settings")
            self.mode.setCurrentIndex(self.mode.findData("full"))

    def resume_access(self, keys, directory):
        if self.closed or self.busy or self.locked:
            return
        options, _ = self.access_options()
        self.host_directory = directory
        self._apply_full_access(keys, options)

    def _forget_dialog(self, dialog):
        if self.consent_dialog is dialog:
            self.consent_dialog = None

    def _dismiss_dialog(self):
        if self.consent_dialog:
            dialog, self.consent_dialog = self.consent_dialog, None
            dialog.reject()

    def reset_full_access(self):
        self._dismiss_dialog()
        if self.full_access:
            self.mode.setCurrentIndex(0)

    def _policy_changed(self, *_):
        if not self.busy:
            if self.full_access:
                self.activity.setText('Full access is enabled for this chat.')
            elif self.mode.currentData():
                self.permissions.setToolTip(self.workspace_path)
                if self.permissions.currentData() == 'read_only':
                    self.activity.setText('File reads stay inside this workspace.')
                else:
                    self.activity.setText('Review file changes and commands in this workspace.')
            else:
                self.activity.setText('For commands, choose Full access or use Ask before changes in Agent mode.')
        self.set_busy(self.locked)
        self.changed.emit()

    def set_workspace(self, path):
        if self.busy or self.locked:
            return False
        selected = Path(path).expanduser().resolve(strict=True)
        if not selected.is_dir():
            raise ValueError('Choose a directory.')
        if self.full_access:
            self.host_directory = str(selected)
            self.host_session = uuid.uuid4().hex
        else:
            self.workspace_path = str(selected)
            self.workspace_id = uuid.uuid4().hex
            if not self.mode.currentData():
                self.mode.setCurrentIndex(1)
                return True
        self._policy_changed()
        return True

    def context(self):
        session = self.host_session if self.full_access else self.workspace_id
        return {'workspace_path': self._directory() if self.enabled else '',
                'workspace_id': session if self.enabled else '',
                'workspace_policy': 'full' if self.full_access else self.permissions.currentData()}

    def tools(self, registry):
        if not self.enabled:
            return []
        if self.full_access:
            return registry.definitions(['host_run_command']) if 'host_run_command' in self.allowed_tools else []
        from workspace_tools import WORKSPACE_TOOL_NAMES
        names = [name for name in WORKSPACE_TOOL_NAMES if name != 'host_run_command']
        if self.permissions.currentData() == 'read_only':
            names = [name for name in names if name not in ('workspace_write_file','workspace_run_command')]
        return registry.definitions(names)

    def set_busy(self, busy):
        self.locked = bool(busy)
        available = not self.locked and not self.busy
        self.mode.setEnabled(available)
        self.permissions.setEnabled(self.mode.currentData() is True and available)

    def begin_tool(self, name, arguments):
        self.details_button.show()
        self.activity.setText('Running ' + name.replace('_',' ') + '…')
        self.details.appendPlainText('\n' + name + '\n' + json.dumps(arguments,ensure_ascii=False))

    def record_run(self, run):
        result = run.get('result',{})
        status = 'Failed' if run.get('error') else result.get('status','Complete')
        if status == 'handed_off' and run.get('name') == 'host_run_command':
            self.activity.setText('Command handed off. Check the result in your system terminal.')
        else:
            self.activity.setText(run.get('name','Tool').replace('_',' ') + ' (' + str(status).replace('_',' ') + ')')
        self.details_button.show()
        self.details.appendPlainText(json.dumps({'error':run['error']} if run.get('error') else result,ensure_ascii=False,indent=2)[:24000])

    def _matches_scope(self, run, request):
        scope = self.context()
        if (not self.enabled or request.get('workspace_id') != scope['workspace_id']
                or request.get('workspace_path') != scope['workspace_path']):
            return False
        if self.full_access:
            return ('host_run_command' in self.allowed_tools and request.get('kind') == 'host_command' and run.get('name') == 'host_run_command'
                    and request.get('workspace_policy') == 'full' and type(request.get('administrator')) is bool)
        scoped_tools = {'command': 'workspace_run_command', 'write_file': 'workspace_write_file'}
        return (scope['workspace_policy'] == 'ask' and request.get('kind') in scoped_tools
                and run.get('name') == scoped_tools[request['kind']])

    def request_permission(self, run, callback):
        request = (run.get('result') or {}).get('request')
        if not isinstance(request,dict):
            return False
        if self.closed or self.busy:
            callback({**run,'result':{},'error':'Another workspace action is awaiting completion.'})
            return True
        if not self._matches_scope(run, request):
            callback({**run,'result':{},'error':'This action is disabled or its access selection is stale.'})
            return True
        reviewed_run = copy.deepcopy(run)
        request = reviewed_run['result']['request']
        self.pending = {'run': reviewed_run, 'request': request, 'callback': callback}
        kind = request['kind']
        self.approve_button.setText('Approve once')
        if kind == 'host_command':
            if request['administrator']:
                self.review_title.setText('Continue with administrator access?')
                self.review_scope.setText('Your system handles authentication and the result. Enter any required password in its prompt.')
                self.approve_button.setText('Open system prompt')
            else:
                self.review_title.setText('Run this command on your computer?')
                self.review_scope.setText('Runs as your account with filesystem and network access. Output goes to your selected chat model.')
            # ASCII JSON keeps argument boundaries, newlines and direction controls visible.
            lines = ['Program and arguments', json.dumps(request['argv'], ensure_ascii=True),
                     'Working directory', json.dumps(request['cwd'], ensure_ascii=True)]
            if not request['administrator']:
                lines.append(f"Timeout after {request['timeout_seconds']} s")
            self.review_details.setPlainText('\n'.join(lines))
        else:
            self.review_title.setText('Run this command?' if kind == 'command' else 'Apply this file change?')
            self.review_scope.setText(self.workspace_path + ('\nWorkspace writes allowed, network blocked.' if kind == 'command' else ''))
            self.review_details.setPlainText(request.get('diff') or json.dumps({k:v for k,v in request.items() if k not in ('workspace_identity','workspace_id')},indent=2,ensure_ascii=False))
        self.details_button.setChecked(False)
        self.review.show()
        self.activity.setText('Waiting for your approval.')
        self.busy_changed.emit(True)
        self.set_busy(self.locked)
        return True

    def approve(self):
        if self.closed or not self.pending or self.task:
            return False
        pending = self.pending
        if not self._matches_scope(pending['run'], pending['request']):
            self.deny('Workspace permission changed. Request the action again.')
            return False
        self.token += 1
        self.cancelled = threading.Event()
        task = _ActionTask(self.token,copy.deepcopy(pending['request']),self.cancelled,self.signals)
        self._tasks[self.token] = task
        self._events.add(self.cancelled)
        self.task = task
        self.review.hide()
        handoff = pending['request'].get('administrator') is True
        self.activity.setText('Opening system prompt…' if handoff else 'Running approved action…')
        self.stop_button.setVisible(not handoff)
        self.stop_button.setEnabled(not handoff)
        self.details_button.setChecked(not handoff)
        self.action_started.emit()
        QThreadPool.globalInstance().start(task)
        return True

    def deny(self, reason='The user denied this action.'):
        if self.task or not self.pending:
            return
        pending,self.pending = self.pending,None
        self.review.hide()
        self.busy_changed.emit(False)
        self.set_busy(self.locked)
        pending['callback']({**pending['run'],'result':{'status':'denied'},'error':reason})

    def _output(self, token, text):
        if token == self.token and not self.cancelled.is_set():
            self.details.moveCursor(QTextCursor.End)
            self.details.insertPlainText(text)

    def _done(self, token, value):
        task = self._tasks.pop(token,None)
        if task:
            self._events.discard(task.cancelled)
        if token != self.token:
            return
        pending,self.pending,self.task = self.pending,None,None
        self.stop_button.hide()
        self.busy_changed.emit(False)
        self.set_busy(self.locked)
        if self.cancelled.is_set() or self.closed:
            self.activity.setText('Stopped.')
            return
        if pending:
            run = {**pending['run'],**value}
            pending['callback'](run)

    def cancel(self):
        self.cancelled.set()
        self.pending = None
        self.review.hide()
        self.activity.setText('Stopping…' if self.task else 'Stopped.')
        self.stop_button.setEnabled(False)
        self.busy_changed.emit(self.busy)
        self.set_busy(self.locked)

    def close_actions(self):
        self.closed = True
        self._dismiss_dialog()
        for event in tuple(self._events):
            event.set()
        self.cancel()
