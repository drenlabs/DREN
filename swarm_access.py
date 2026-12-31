# SPDX-License-Identifier: GPL-3.0-only
"""Operator controls for individual machine diagnostics in a swarm conversation."""
import os
from pathlib import Path
import subprocess
import sys

from PySide6.QtCore import QProcess, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
                               QPlainTextEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from glass_theme import GlassFrame
from runtime_paths import external_process_context
from swarm_commands import available_commands, display_argv, windows_system_directory
from widgets import label


def open_operator_terminal():
    """Open an independent interactive terminal in the user's home directory."""
    home = str(Path.home())
    if sys.platform == "win32":
        system = windows_system_directory()
        if system is None:
            raise OSError("Windows could not locate the system terminal.")
        with external_process_context():
            subprocess.Popen([str(system / "cmd.exe"), "/D"], cwd=home,
                             creationflags=subprocess.CREATE_NEW_CONSOLE, close_fds=True)
        return
    if sys.platform == "darwin":
        with external_process_context():
            subprocess.Popen(["/usr/bin/open", "-a", "Terminal", home], close_fds=True)
        return
    if sys.platform.startswith("linux"):
        for program in ("konsole", "gnome-terminal", "xfce4-terminal", "x-terminal-emulator", "xterm"):
            executable = "/usr/bin/" + program
            if os.access(executable, os.X_OK):
                started, _ = QProcess.startDetached(executable, [], home)
                if started:
                    return
    raise OSError("DREN could not open a system terminal on this desktop.")


class CommandReview(GlassFrame):
    decided = Signal(str, bool)

    def __init__(self, review, run_number, model, endpoint, parent=None):
        super().__init__(parent)
        self.setObjectName("Panel")
        self.token = review["token"]
        self.setAccessibleName("Review swarm command")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)
        title = f'{review["role"]} requests {review["label"]} in run {run_number}'
        if review.get("command") == "personal_context":
            title = f'Allow {review["role"]} to read your saved personal notes?'
        phase = review.get("notes_phase")
        if phase == "lookup":
            title = "Preview your saved notes on this device?"
        elif phase == "share":
            title = f'Share these notes with {review["role"]}?'
        self.title = label(title, "SectionTitle", True)
        layout.addWidget(self.title)
        self.command = label(display_argv(review["argv"]), "", True)
        self.command.setAccessibleName("Exact command")
        self.command.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.command.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        layout.addWidget(self.command)
        actions = QHBoxLayout()
        destination = f"{model} at {endpoint}" if endpoint else f"{model} on this machine"
        audience = f"Output goes to {destination}."
        if review.get("command") == "personal_context":
            audience = f'{review["role"]} reads the notes using {destination}. The team can see its answer.'
        if phase == "lookup":
            audience = f'Preview up to three owner-saved notes before choosing whether to share them with {review["notes_destination"]}.'
        elif phase == "share":
            audience = f'{review["role"]} uses {review["notes_destination"]}. Other agents in this run can use its answer.'
            self.command.hide()
        self.destination = label(audience, "SmallMuted", True)
        self.destination.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        actions.addWidget(self.destination, 1)
        self.deny = QPushButton("Keep local" if phase == "share" else "Deny")
        self.deny.setToolTip("Decline this diagnostic for the rest of this goal.")
        self.allow = QPushButton({"lookup": "Preview locally", "share": "Share once"}.get(phase, "Allow once"))
        for button, approve in ((self.deny, False), (self.allow, True)):
            button.setAutoDefault(False)
            button.clicked.connect(lambda checked=False, approval=approve: self.decide(approval))
            actions.addWidget(button)
        layout.addLayout(actions)

    def set_notes_preview(self, text):
        preview = QPlainTextEdit(self)
        preview.setAccessibleName("Notes to share")
        preview.setReadOnly(True)
        preview.setTabChangesFocus(True)
        preview.setMaximumHeight(96)
        preview.setPlainText(text)
        self.layout().insertWidget(1, preview)

    def decide(self, approved):
        self.deny.setEnabled(False)
        self.allow.setEnabled(False)
        self.decided.emit(self.token, approved)

    def set_running(self):
        self.title.setText("Running approved command")
        self.deny.hide()
        self.allow.hide()


class OperatorCommandReview(GlassFrame):
    """One host action, entered by the operator and bound to the requesting role."""
    submit = Signal(str, object, str)
    declined = Signal(str)

    def __init__(self, request, model, parent=None):
        super().__init__(parent)
        self.token = request["token"]
        self.setObjectName("Panel")
        self.setAccessibleName("Review swarm host command")
        body = QVBoxLayout(self)
        body.setContentsMargins(12, 8, 12, 8)
        self.title = label(f'{request["role"]} requests a command', "SectionTitle", True)
        body.addWidget(self.title)
        self.audience = label(f"Runs as your account. The result goes to {request['role']} using {model}.", "SmallMuted", True)
        self.audience.setTextFormat(Qt.PlainText)
        body.addWidget(self.audience)

        self.inputs = QWidget()
        form = QFormLayout(self.inputs)
        form.setContentsMargins(0, 0, 0, 0)
        self.preset = QComboBox()
        self.preset.setAccessibleName("Command to run")
        self.preset.addItem("Choose a command…")
        for key, spec in available_commands().items():
            if key in {"os_version", "cpu_arch", "disk_free", "gpu_memory"}:
                self.preset.addItem(spec.label, list(spec.argv))
        self.preset.addItem("Custom program…", "custom")
        form.addRow("Command", self.preset)

        self.custom = QWidget()
        custom_layout = QVBoxLayout(self.custom)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        program_row = QHBoxLayout()
        self.program = QLineEdit()
        self.program.setAccessibleName("Executable path")
        self.program.setPlaceholderText("Path to executable")
        program_row.addWidget(self.program, 1)
        browse = QPushButton("Browse…")
        browse.setAccessibleName("Choose executable")
        browse.clicked.connect(self._choose_program)
        program_row.addWidget(browse)
        custom_layout.addLayout(program_row)
        self.arguments = QPlainTextEdit()
        self.arguments.setAccessibleName("Program arguments, one per line")
        self.arguments.setPlaceholderText("Arguments, one per line")
        self.arguments.setMaximumHeight(64)
        self.arguments.setTabChangesFocus(True)
        custom_layout.addWidget(self.arguments)
        form.addRow(self.custom)

        self.preview = label("", "SmallMuted", True)
        self.preview.setTextFormat(Qt.PlainText)
        self.preview.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow(self.preview)
        folder_row = QHBoxLayout()
        self.directory = QLineEdit(str(Path.home()))
        self.directory.setAccessibleName("Working directory")
        folder_row.addWidget(self.directory, 1)
        folder_button = QPushButton("Browse…")
        folder_button.setAccessibleName("Choose working directory")
        folder_button.clicked.connect(self._choose_directory)
        folder_row.addWidget(folder_button)
        form.addRow("Run in", folder_row)
        body.addWidget(self.inputs)

        self.error = label("", "SmallMuted", True)
        self.error.setTextFormat(Qt.PlainText)
        self.error.hide()
        body.addWidget(self.error)
        actions = QHBoxLayout()
        actions.addStretch()
        self.deny = QPushButton("Deny")
        self.deny.clicked.connect(lambda: self.declined.emit(self.token))
        actions.addWidget(self.deny)
        self.approve = QPushButton("Run once")
        self.approve.setObjectName("Primary")
        self.approve.clicked.connect(self._submit)
        actions.addWidget(self.approve)
        body.addLayout(actions)
        self.preset.currentIndexChanged.connect(self._update)
        self.program.textChanged.connect(self._update)
        self.directory.textChanged.connect(self._update)
        self._update()

    def _choose_program(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose executable", self.program.text() or str(Path.home()))
        if path:
            self.program.setText(path)

    def _choose_directory(self):
        path = QFileDialog.getExistingDirectory(self, "Choose working directory", self.directory.text())
        if path:
            self.directory.setText(path)

    def _argv(self):
        choice = self.preset.currentData()
        if choice == "custom":
            args = self.arguments.toPlainText()
            return [self.program.text(), *(args.split("\n") if args else ())]
        return choice or []

    def _update(self, *_):
        choice = self.preset.currentData()
        self.custom.setVisible(choice == "custom")
        self.preview.setVisible(isinstance(choice, list))
        self.preview.setText(display_argv(choice) if isinstance(choice, list) else "")
        self.approve.setEnabled(bool(choice and self.directory.text() and (choice != "custom" or self.program.text())))
        self.error.hide()

    def _submit(self):
        if self.approve.isEnabled():
            self.submit.emit(self.token, self._argv(), self.directory.text())

    def show_error(self, message):
        self.error.setText(message)
        self.error.show()

    def set_running(self):
        self.title.setText("Running approved command")
        self.inputs.setDisabled(True)
        self.deny.hide()
        self.approve.hide()
        self.error.hide()
