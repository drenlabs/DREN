# SPDX-License-Identifier: GPL-3.0-only
"""Per-call reviews for local devices and explicitly shared notes."""
import json
from pathlib import Path
from uuid import uuid4

from context_tools import CONTEXT_TOOL_NAMES, review_context_put
from device_tools import DEVICE_NAMES, admin_arguments, named_device_request, note_request_schema
from package_tools import validate_package_request


def _review(parent, title, detail, accept, *, preview=""):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton
    from popup_widgets import GlassDialog
    box = GlassDialog(parent)
    box.setWindowTitle(title)
    box.setWindowModality(Qt.WindowModal)
    layout = box.backdrop_layout()
    layout.setContentsMargins(22, 20, 22, 20)
    layout.setSpacing(14)
    for text, style in ((title, "SectionTitle"), (detail, "")):
        label = QLabel()
        label.setTextFormat(Qt.PlainText)
        label.setText(text)
        label.setWordWrap(True)
        label.setObjectName(style)
        layout.addWidget(label)
    if preview:
        field = QPlainTextEdit()
        field.setReadOnly(True)
        field.setAccessibleName("Review exact contents")
        field.setPlainText(preview)
        field.setFixedHeight(66 if len(preview) < 92 and "\n" not in preview else 202)
        layout.addWidget(field)
    buttons = QHBoxLayout()
    buttons.addStretch(1)
    cancel = QPushButton("Cancel")
    cancel.setDefault(True)
    cancel.clicked.connect(box.reject)
    confirm = QPushButton(accept)
    confirm.setObjectName("Primary")
    confirm.setAutoDefault(False)
    confirm.clicked.connect(box.accept)
    for button in (cancel, confirm):
        buttons.addWidget(button)
    layout.addLayout(buttons)
    cancel.setFocus()
    box.setFixedWidth(min(520, box.screen().availableGeometry().width()-24))
    try:
        return box.exec() == QDialog.Accepted
    finally:
        box.deleteLater()


def prepare_device(parent, name, arguments, request, current, *, memory=False):
    """Issue a single-use worker context. A nested event loop may revoke access."""
    if name not in DEVICE_NAMES or not isinstance(arguments, dict) or not current():
        raise ValueError("This tool is no longer enabled for the current conversation.")
    ctx = {"device_grant":name, "user_request":request}
    if name in CONTEXT_TOOL_NAMES:
        if not memory:
            raise ValueError("Enable memory access for this conversation.")
        ctx["memory_enabled"] = True
        if arguments.get("action") == "put":
            # Transports without structured output can attempt an unsolicited
            # write even after a successful lookup. Enforce the original intent.
            schema = note_request_schema(named_device_request(request), request)
            if schema and "put" not in schema["properties"]["action"]["enum"]:
                raise ValueError("The requested note lookup does not allow saving.")
            review = review_context_put(parent, name, arguments)
            if not review:
                raise ValueError("Save declined. No note was changed.")
            ctx.update(review)
    elif name == "install_package":
        action, package = validate_package_request(arguments, request)
        ctx["package_grant"] = True
        if action == "install":
            if not _review(parent, f"Install {package}?",
                           "PackageKit will install this package and its required dependencies on this "
                           "computer from configured trusted repositories. If prompted, authenticate with "
                           "your operating system. Keep your password out of chat.", "Install"):
                raise ValueError("Installation declined. No package was installed.")
            ctx["package_approved"] = package
    elif name == "request_admin":
        from swarm_commands import display_argv
        argv = admin_arguments(request)
        if arguments or not _review(parent, "Open a private system terminal?",
                "Review the administrator command below. Your system will ask for confirmation and, if needed, "
                "a password in its own window. DREN receives only the handoff status.",
                "Open terminal", preview=display_argv(argv)):
            raise ValueError("No administrator command was started.")
        ctx.update(admin_approved=argv, workspace_policy="full", workspace_id=uuid4().hex,
                   workspace_path=str(Path.home()))
    if not current():
        raise ValueError("The conversation or its permissions changed. Nothing was started.")
    return ctx


def hosted_result(parent, run):
    """The hosted connection never gets a saved note without an exact preview."""
    name = run["name"]
    if run.get("error"):
        return {**run, "arguments":{}, "result":{}, "error":"Tool unavailable or declined."}
    if ((name in CONTEXT_TOOL_NAMES and run["arguments"].get("action") != "put")
            or name == "security_report"):
        if not _review(parent, "Share this result with ChatGPT?",
                       "Only the text below will be sent as the tool result for this request.",
                       "Share once", preview=json.dumps(run["result"], ensure_ascii=False, indent=2)):
            return {**run, "arguments":{}, "result":{}, "error":"The user kept this result local."}
    return run


def device_receipt(run):
    """Keep raw notes, URLs, report text and proposed commands out of activity logs."""
    return {**run, "arguments":{}, "result":{"status":run["result"].get("status",
            "failed" if run.get("error") else "completed")}}
