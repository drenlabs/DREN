# SPDX-License-Identifier: GPL-3.0-only
"""Read-only local command receipts for the lifetime of the DREN process."""
from collections import OrderedDict
from datetime import datetime, timezone
import re
from uuid import uuid4

from PySide6.QtCore import QObject, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QHeaderView, QLabel, QPlainTextEdit,
                               QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from swarm_commands import available_commands, display_argv

_HIDDEN = "Hidden for privacy"
_SECRET = re.compile(r"(?i)(?:password|passwd|secret|credential|private[_ -]?key|api[_ -]?key|access[_ -]?token|"
                     r"(?:^|[^a-z])token\s*[:=]|bearer\s|authorization\b|cookie\b|://[^/\s]+@|sk-[a-z0-9_-]{12,}|"
                     r"(?:gh[pousr]_|github_pat_|AKIA|ASIA|xox[baprs]-|hf_)[a-z0-9_-]{8,}|"
                     r"eyJ[a-z0-9_-]{8,}\.|[a-f\d]{32,}|[a-z0-9_+/=-]{46,}|"
                     r"(?:^|[/\\])(?:\.env(?:\.|$)|\.ssh|\.aws|\.gnupg|id_rsa)(?:[/\\.]|$))")
_COMMON_PROGRAMS = frozenset(("bash","sh","zsh","cmd","powershell","pwsh","python","python3","node",
    "git","ls","dir","cat","echo","env","printenv","make","cmake","cargo","pytest","rg","curl","wget",
    "uname","date","pwd","df","nvidia-smi","id","whoami","reg","fsutil","lsblk","lscpu","free","du","which",
    "npm","uv","pip","ruff","gcc","g++","find","sort","head","tail","touch","chmod","rm","mkdir","cp","mv","tar"))
_STATUSES = {"requires_permission": "Pending", "pending": "Pending", "queued": "Queued", "running": "Running",
    "completed": "Completed", "failed": "Failed", "denied": "Declined", "declined": "Declined",
    "cancelled": "Cancelled", "superseded": "Superseded", "timed_out": "Timed out",
    "output_limit": "Output limit", "handed_off": "Handed off"}
_DIAGNOSTIC_STATUS = {"Terminal": "completed", "Command declined": "denied", "Command failed": "failed",
                      "Cancelled": "cancelled"}


def safe_text(value, limit=256):
    if not isinstance(value, str) or not value:
        return ""
    if len(value) > limit or _SECRET.search(value) or any(not c.isprintable() and c not in "\t\n" for c in value):
        return _HIDDEN
    return value


_PUBLIC_ARGUMENTS = {
    "git": {("status",), ("status", "--short"), ("diff", "--stat"), ("--version",)},
    "uname": {("-a",), ("-sr",), ("-m",)}, "id": {("-un",)}, "df": {("-Pk", "/")},
    "python": {("--version",)}, "python3": {("--version",)}, "node": {("--version",)},
    "ls": {("-l",), ("-a",), ("-la",)}, "pytest": {("-q",)}, "cargo": {("test",)},
}


_PRIVATE_FIELDS = re.compile(
    r"(?i)(?:--?(?:token|auth(?:entication)?|user(?:name)?|pass(?:word|phrase)?|password-stdin|"
    r"api[-_]?key|key|header|cookie|session|prompt|input|stdin|data(?:-[a-z]+)?|json|form|"
    r"config|certificate|cert|identity(?:-file)?|private[-_]?key)(?:$|[= :])|"
    r"-----BEGIN |(?:^|\s)[A-Za-z_][A-Za-z_0-9]*=|https?://[^\s]*[?#]|"
    r"\b(?:prompt|stdin|authorization|connection[_ ]string|cookie)\s*[:=]|"
    r"\b(?:set-cookie|x-api-key|x-auth-token)\b|(?:^|[/\\])(?:\.netrc|\.npmrc|\.pypirc|"
    r"\.kube|\.config[/\\]gcloud|\.docker[/\\]config\.json|id_ed25519)(?:[/\\.]|$)|"
    r"\.(?:pem|pfx|p12|key)(?:$|\s))")
_PRIVATE_PROGRAMS = {"env","printenv","set","ssh","sshpass","sudo","su","gpg","gpg2","pass","keyring",
                     "secret-tool","security","keychain","login","ollama","codex","opencode","claude"}


def _expanded(args, output):
    if not args:
        return None
    name = _program(args)
    private_option = any(a in {"-H","-u","-p","-K","-d","-F","-b","-c","-e","-k","-i","-"} or
                         (a.startswith(("-H", "-u")) and len(a) > 2) for a in args[1:])
    if (not name or len(args) > 64 or sum(map(len, args)) > 4096 or name in _PRIVATE_PROGRAMS
            or private_option or any(safe_text(a, 2048) == _HIDDEN or _PRIVATE_FIELDS.search(a)
                                     or "\n" in a or "\t" in a for a in args)):
        return None
    if not isinstance(output, str):
        output = ""
    if safe_text(output, 32768) == _HIDDEN or _PRIVATE_FIELDS.search(output):
        output = _HIDDEN
    elif len(output) > 4096:
        output = output[:4096] + "\n[Output shortened]"
    return dict(command=display_argv(args), output=output)


def _program(argv):
    if not isinstance(argv, (list, tuple)) or not argv or not isinstance(argv[0], str):
        return ""
    name = re.split(r"[/\\]", argv[0])[-1].lower()
    return name.removesuffix(".exe")


def command_view(run):
    """Local disclosure for a real process receipt, never an executable link.

    A suggestion, permission request or missing process result isn't proof
    that a command ran. Only keep a display string and outcome, never stdout.
    """
    if not run or run.get("name") not in ("host_run_command", "workspace_run_command", "run_command", "curl"):
        return None
    result = run.get("result") or {}
    args = run.get("arguments") or {}
    argv = run.get("_command_argv") or result.get("argv") or args.get("argv")
    code = result.get("returncode")
    http = result.get("status") if run.get("name") == "curl" else None
    if (not isinstance(argv, (tuple, list)) or not argv or not all(isinstance(a, str) for a in argv)
            or not argv[0] or (type(code) is not int and type(http) is not int
                               and result.get("status") not in ("completed", "timed_out", "output_limit"))):
        return None
    return {**command_preview(argv),
            "exit": f"HTTP {http}" if type(http) is int else f"Exit {code}" if type(code) is int else ""}


def command_preview(argv):
    """Apply exactly the receipt privacy rules to a command that just started."""
    name = _program(argv)
    masked = (name in _PRIVATE_PROGRAMS or any(
        safe_text(arg, 4096) == _HIDDEN or _PRIVATE_FIELDS.search(arg) or "\n" in arg or "\t" in arg
        or arg in {"-H", "-u", "-p", "-K", "-F", "-b", "-d"} or arg.startswith(("-H", "-u")) for arg in argv))
    label = name if name in _COMMON_PROGRAMS else "command"
    return {"program": label, "text": _HIDDEN if masked else display_argv(argv)}


def preview_line(text):
    """Mask a whole line before clipping so the visible tail cannot bypass filtering."""
    if not text or _PRIVATE_FIELDS.search(text) or safe_text(text, 2048) == _HIDDEN:
        return ""
    return text.replace("\t", "  ").strip()[:480]


class SessionActivity(QObject):
    changed = Signal()

    def __init__(self, parent=None, capacity=300):
        super().__init__(parent)
        self.capacity = capacity
        self.capture_details = False
        self.rows = OrderedDict()
        self._swarm_lengths = OrderedDict()
        self.diagnostics = {key: tuple(spec.argv) for key, spec in
                            available_commands(include_pwd=True, include_clock=True, include_versions=True).items()
                            if key != "personal_context"}

    def set_capture_details(self, enabled):
        enabled = bool(enabled)
        if self.capture_details == enabled:
            return
        self.capture_details = enabled
        if not enabled:
            for row in self.rows.values():
                row["capture"] = False
                row.pop("expanded", None)
        self.changed.emit()

    def record(self, key, actor, argv, cwd, status, exit_code=None, output="", diagnostic=None):
        args = tuple(argv) if isinstance(argv, (list, tuple)) and all(isinstance(a, str) for a in argv) else ()
        name = _program(args)
        cwd = safe_text(cwd)
        if _PRIVATE_FIELDS.search(cwd) or "\n" in cwd or "\t" in cwd:
            cwd = _HIDDEN
        # User-entered executable paths can impersonate a fixed diagnostic.
        # Only a receipt from the fixed runner may retain its diagnostic output.
        trusted = diagnostic in self.diagnostics and args == self.diagnostics[diagnostic]
        if diagnostic == "personal_context":
            command, detail, cwd = "Saved notes", "", ""
        elif trusted:
            command = display_argv(args)
            detail = safe_text(output, 2048)
            if _PRIVATE_FIELDS.search(detail):
                detail = _HIDDEN
        else:
            command = name if name in _COMMON_PROGRAMS else ("Other program" if args else "Local command")
            if args[1:] in _PUBLIC_ARGUMENTS.get(name, ()):
                command = display_argv([name, *args[1:]])
            elif len(args) > 1:
                command += f" with {len(args) - 1} argument" + ("s" if len(args) > 2 else "")
            detail = _HIDDEN if output else ""
        timestamp = self.rows[key]["time"] if key in self.rows else datetime.now(timezone.utc).isoformat(timespec="seconds")
        row = dict(time=timestamp, actor=safe_text(actor, 80), command=command, cwd=cwd,
                   status=_STATUSES.get(status, "Unknown"), exit=exit_code if type(exit_code) is int else None,
                   output=detail)
        # Repeated swarm snapshots can contain old commands. A later opt-in
        # must never reconstruct cleared receipts or backfill earlier commands.
        row["capture"] = self.rows[key]["capture"] if key in self.rows else self.capture_details
        if row["capture"] and self.capture_details and diagnostic != "personal_context" and not trusted:
            expanded = _expanded(args, output)
            if expanded:
                row["expanded"] = expanded
        if self.rows.get(key) == row:
            return
        self.rows[key] = row
        while len(self.rows) > self.capacity:
            self.rows.popitem(last=False)
        self.changed.emit()

    def chat(self, run, actor, fallback_cwd=""):
        if not isinstance(run, dict) or run.get("name") not in ("host_run_command", "workspace_run_command"):
            return
        result, args = run.get("result"), run.get("arguments")
        result = result if isinstance(result, dict) else {}
        args = args if isinstance(args, dict) else {}
        status = result.get("status") or ("failed" if run.get("error") else "unknown")
        if status == "requires_permission":
            return
        self.record(uuid4().hex, actor, result.get("argv", args.get("argv")),
                    result.get("cwd") or args.get("cwd") or fallback_cwd, status,
                    result.get("returncode"), result.get("output") or result.get("message") or run.get("error"))

    def swarm(self, run_key, history):
        previous_length = self._swarm_lengths.get(run_key, 0)
        self._swarm_lengths[run_key] = max(previous_length, len(history))
        self._swarm_lengths.move_to_end(run_key)
        while len(self._swarm_lengths) > 32:
            self._swarm_lengths.popitem(last=False)
        for index, entry in enumerate(history):
            if index < previous_length and (run_key, index) not in self.rows:
                continue
            if not isinstance(entry, dict):
                continue
            self.record((run_key, index), f"Swarm {entry.get('role') or entry.get('agent') or 'Agent'}",
                        entry.get("argv"), entry.get("cwd"), entry.get("status"), entry.get("returncode"),
                        entry.get("output") or entry.get("error"), diagnostic=entry.get("command"))

    def observe_diagnostic(self, source, actor):
        # Signals expose the exact reviewed argv before completion. Never retain the user's prompt.
        current = {}
        def changed():
            review = source.review
            if review is None or getattr(source, "tool_callback", None):
                return
            diagnostic = next((key for key, argv in self.diagnostics.items() if display_argv(argv) == review.command.text()), None)
            if diagnostic:
                current.update(key=review.token, diagnostic=diagnostic)
                self.record(review.token, actor, self.diagnostics[diagnostic], "", "running" if source.runner else "pending",
                            diagnostic=diagnostic)
        def finished(_prompt, result, label):
            # Local Hardware can use this review area without running a terminal command.
            if not current:
                return
            diagnostic = current.get("diagnostic")
            key = current.get("key") or uuid4().hex
            self.record(key, actor, self.diagnostics.get(diagnostic, ()), "", _DIAGNOSTIC_STATUS.get(label, "unknown"),
                        output=result, diagnostic=diagnostic)
            current.clear()
        source.changed.connect(changed)
        source.completed.connect(finished)


_store = None


def activity_store():
    global _store
    if _store is None:
        _store = SessionActivity()
    return _store


class SessionActivityView(QWidget):
    def __init__(self, parent=None, *, store=None):
        super().__init__(parent)
        self.store = store if store is not None else activity_store()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.capture = QCheckBox("Capture command details for this session")
        self.capture.toggled.connect(self.store.set_capture_details)
        layout.addWidget(self.capture)
        limits = QLabel("Includes available arguments and output for new commands. Turning this off clears captured "
                        "details. Filters can miss private text. Up to 300 receipts stay in memory.")
        limits.setWordWrap(True)
        limits.setObjectName("SmallMuted")
        layout.addWidget(limits)
        split = QSplitter(Qt.Vertical)
        layout.addWidget(split)
        self.list = QTreeWidget()
        self.list.setHeaderLabels(["Time", "Actor", "Command", "Status"])
        self.list.setAccessibleName("Session commands")
        self.list.setRootIsDecorated(False)
        self.list.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.list.header().setStretchLastSection(False)
        self.list.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.list.header().setSectionResizeMode(2, QHeaderView.Stretch)
        split.addWidget(self.list)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setAccessibleName("Command receipt")
        split.addWidget(self.detail)
        split.setStretchFactor(0, 2)
        self._keys = []
        self.list.itemSelectionChanged.connect(self._selected)
        self.store.changed.connect(self._refresh)
        self._refresh()

    def _refresh(self):
        with QSignalBlocker(self.capture):
            self.capture.setChecked(self.store.capture_details)
        old = self.list.indexOfTopLevelItem(self.list.currentItem()) if self.list.currentItem() else -1
        selected = self._keys[old] if old >= 0 else None
        self._keys = list(reversed(self.store.rows))
        with QSignalBlocker(self.list):
            self.list.clear()
            for key in self._keys:
                entry = self.store.rows[key]
                dt = datetime.fromisoformat(entry["time"]).astimezone()
                item = QTreeWidgetItem([dt.strftime("%H:%M:%S"), entry["actor"], entry["command"], entry["status"]])
                item.setToolTip(0, dt.isoformat(timespec="seconds"))
                self.list.addTopLevelItem(item)
            if self._keys:
                index = self._keys.index(selected) if selected in self._keys else 0
                self.list.setCurrentItem(self.list.topLevelItem(index))
        self._selected()

    def _selected(self):
        item = self.list.currentItem()
        if item is None:
            self.detail.setPlainText("Commands from Chat and Agent Swarm will appear here during this session.")
            return
        entry = self.store.rows[self._keys[self.list.indexOfTopLevelItem(item)]]
        expanded = entry.get("expanded") or entry
        lines = [expanded["command"], entry["status"]]
        if expanded["command"] == "Local command" and entry["actor"].startswith("Swarm"):
            lines.append("The swarm has not supplied a program or arguments.")
        if entry["cwd"]:
            lines.append("Working directory  " + entry["cwd"])
        if entry["exit"] is not None:
            lines.append("Exit code  " + str(entry["exit"]))
        if expanded["output"]:
            lines.extend(("", expanded["output"]))
        self.detail.setPlainText("\n".join(lines))


def show_session_activity(parent):
    dialog = QDialog(parent)
    dialog.setWindowTitle("Session commands")
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.resize(720, 420)
    QVBoxLayout(dialog).addWidget(SessionActivityView(dialog))
    dialog.open()
