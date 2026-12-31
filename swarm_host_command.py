# SPDX-License-Identifier: GPL-3.0-only
"""One operator-entered host command for a single pending swarm request."""
from pathlib import Path
from threading import Event

from PySide6.QtCore import QRunnable

from harness_process import execute_approved_action
from workspace_tools import execute_workspace_tool


OPERATOR_COMMAND = "operator_command"


def prepare_operator_command(token, argv, cwd):
    if not isinstance(cwd, str) or not Path(cwd).expanduser().is_absolute():
        raise ValueError("Choose an absolute working directory for this command.")
    context = {"workspace_id": token, "workspace_policy": "full", "workspace_path": cwd}
    request = execute_workspace_tool("host_run_command", {"argv": argv, "cwd": ".", "timeout_seconds": 30}, context)["request"]
    if request["administrator"]:
        raise ValueError("Swarm commands run as your signed-in account. Choose a command that can run without administrator access.")
    return request


class OperatorCommandTask(QRunnable):
    def __init__(self, request, finished):
        super().__init__()
        self.request = request
        self.finished = finished
        from turn_activity import ProcessPreview
        self.cancelled = Event()
        self.preview = ProcessPreview()

    def run(self):
        try:
            result = execute_approved_action(self.request, self.cancelled, on_output=self.preview)
        except Exception as error:
            result = {"status": "failed", "message": str(error) or type(error).__name__}
        if not self.cancelled.is_set():
            try:
                self.finished.emit(self.request["workspace_id"], result)
            except RuntimeError:
                # The app may have destroyed the receiver during shutdown.
                pass
