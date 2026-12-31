# SPDX-License-Identifier: GPL-3.0-only
"""Explicit, single-use local measurements requested in the ordinary Chat composer."""
from difflib import SequenceMatcher
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QPushButton

from hardware_inventory import system_specs
from memory_jobs import LocalJob
from swarm_access import CommandReview
from swarm_commands import SwarmCommandRunner, available_commands

GREETING = (r"(?:he+l+o+|hi+|he+y+|yo+|howdy|good (?:morning|afternoon|evening))"
             r"(?: (?:there|dren|everyone|folks|team|bro|fella))?")

# Match direct positive requests. Quoted examples, descriptions and negation
# must never cause the saved-notes review to appear on their own.
_PERSONAL_REQUEST = re.compile(
    rf"(?:{GREETING}[\s,.!?]+)?"
    r"(?:(?:please|can you|could you)\s+)?"
    r"(?:use (?:(?:my|the) (?:machine|computer|terminal)|(?:terminal |shell )?commands?)"
    r"(?:\s+(?:and|to)\s+|\s*[,;:.]\s*))?"
    r"(?:(?:find|look up|read|retrieve|show|tell|check|summarize|search for) (?:me )?"
    r"(?:(?:some |a |one )?(?:(?:personal )?(?:facts?|details?|info|(?P<info_word>info[a-z]{4,10}))|personal context) about (?:me|myself)"
    r"|(?:my|the owner's) (?:saved )?personal (?:notes|context)|my saved (?:notes|preferences))"
    r"(?: (?:on|from) (?:my|this|the) (?:machine|computer|pc|(?P<laptop>lap[a-z]{2,5})))?"
    r"|what do my saved notes say about me)[.!?]*", re.IGNORECASE)
_TERMINAL_METHOD = re.compile(r"(?:please )?(?:(?:use|run|open) (?:a |the |my )?|try (?:it )?with )"
                              r"(?:(?:terminal|shell|command line)(?: commands?)?|commands?)[.!?]*", re.IGNORECASE)


def requests_personal_context(task):
    paragraphs = task.strip().split("\n\n") if isinstance(task, str) else []
    if not paragraphs or len(paragraphs) > 2 or (len(paragraphs) == 2 and not is_terminal_method(paragraphs[1])):
        return False
    request = _PERSONAL_REQUEST.fullmatch(paragraphs[0].strip())
    if not request:
        return False
    # Accept a mistyped noun only inside a complete first-person lookup request.
    word, device = request["info_word"], request["laptop"]
    return ((not word or SequenceMatcher(None, word.casefold(), "information").ratio() >= .90)
            and (not device or SequenceMatcher(None, device.casefold(), "laptop").ratio() >= .75))


def is_terminal_method(text):
    return isinstance(text, str) and _TERMINAL_METHOD.fullmatch(text.strip()) is not None


# A specs summary uses Local Hardware, never a model-proposed shell command.
SYSTEM_SPECS = re.compile(
    r"(?:(?:please|can you|could you) )?(?:(?:check|show|get|inspect|list|report|tell|give)(?: me)? |"
    r"what (?:are|is) )?(?:(?:(?:my|this|the) )?(?:system|computer|machine|pc|laptop|hardware) |my )"
    r"(?:specs?|speca|specifications?)[.?!]*", re.I)


# Only a complete user message can match. Never interpret arguments, pipelines,
# pasted transcripts, an assistant response or part of a longer instruction.
COMMANDS = {
    "date": "local_time", "my time": "local_time", "the time": "local_time",
    "system time": "local_time", "local time": "local_time", "current time": "local_time",
    "the current time": "local_time", "the local time": "local_time",
    "pwd": "current_directory", "print working directory": "current_directory",
    "uname -m": "cpu_arch", "cpu architecture": "cpu_arch",
    "uname -sr": "os_version", "operating system version": "os_version",
    "whoami": "current_user", "id -un": "current_user",
    "df -pk /": "disk_free", "free disk space": "disk_free",
    "gpu memory": "gpu_memory", "free gpu memory": "gpu_memory",
    "git --version": "git_version", "git version": "git_version",
    "python --version": "python_version", "python3 --version": "python_version", "python version": "python_version",
}
REQUEST = re.compile(
    r"(?:(?:please |can you |could you )?(?:run|execute|check|show|measure) "
    r"(?:(?:the |a )?(?:terminal |shell )?command )?)?"
    r"(?P<command>[\w /-]+?)(?: (?:in (?:the |my )?terminal|on (?:my|this) (?:machine|computer)))?[.?!]?",
    re.IGNORECASE,
)


EXPLICIT_OTHER = re.compile(
    r"(?i)(?:please )?(?:run|execute) (?:the )?(?:(?:shell|terminal) command\b|"
    r"`?(?:ls|dir|cd|cat|echo|mkdir|touch|git|python3?|bash|sh|powershell|cmd)(?:`|\s|$))"
)

ACCESS_FOLLOWUP = re.compile(r"(?:u|you) can(?: (?:do (?:it|that)|run (?:it|commands)))?[.!?]*", re.I)
ACTION_FOLLOWUP = re.compile(r"(?:yes|go ahead|do it|please do|try it)[.!?]*", re.I)
TOOL_ACTION = re.compile(
    r"(?:(?:can|could|would) you |please )?(?:run|execute|create|make|write|read|list|find|search|open|"
    r"check|inspect|show|edit|rename|move|copy|delete)\b", re.I)
CAPABILITY_DENIAL = re.compile(
    r"\b(?:(?:I|we) (?:can(?:not|['’]t)|(?:am|are) unable to|don['’]t have (?:the )?(?:ability|access|permission))"
    r"[\s\S]{0,90}?\b(?:run|execut\w*|creat\w*|writ\w*|edit|access|interact|modify|terminal|machine|computer|file|directly)"
    r"|I can only (?:guide|provide|offer|suggest)|unable to (?:execute|run) commands)\b", re.I)

def is_search_answer(prompt, turns):
    """A short answer to a successful search question can continue as text only."""
    if not turns or not ACTION_FOLLOWUP.fullmatch(prompt.strip()):
        return False
    last = turns[-1]
    reply = last.get("assistant", "")
    runs = last.get("tool_runs", ())
    return bool(last.get("history") and not last.get("error") and last.get("label") not in ("Token limit", "Web search")
                and reply.rstrip().endswith("?")
                and not CAPABILITY_DENIAL.search(reply) and len(runs) == 1
                and runs[0].get("name") == "search_web" and not runs[0].get("error")
                and runs[0].get("result", {}).get("results"))


def is_access_followup(prompt, turns):
    capability = ACCESS_FOLLOWUP.fullmatch(prompt.strip())
    if not capability and not ACTION_FOLLOWUP.fullmatch(prompt.strip()):
        return False
    if not turns:
        return bool(capability)
    last = turns[-1]
    reply = last.get("assistant", "")
    if (last.get("error") or CAPABILITY_DENIAL.search(reply)
            or last.get("label") in ("Terminal", "Command declined", "Command failed", "Cancelled", "Chat access")):
        return True
    runs = last.get("tool_runs")
    if not runs:
        return False
    # A reply to a calculator follow-up question belongs in the conversation.
    # Keep access corrections, failed tools and mixed or privileged runs gated.
    if (not capability and last.get("history", True) and reply.rstrip().endswith("?")
            and all(run.get("name") == "calculate" and not run.get("error")
                    and type(run.get("result", {}).get("value")) in (int, float) for run in runs)):
        return False
    return True


def prior_action(turns, history_enabled):
    """Use only the immediately preceding user turn, including failed generation."""
    if not turns or not history_enabled:
        return ""
    turn = turns[-1]
    if (turn.get("tool_runs") or turn.get("attachments") or turn.get("sources")
            or turn.get("label") in ("Terminal", "Command declined", "Command failed", "Cancelled", "Chat access")
            or not (turn.get("error") or CAPABILITY_DENIAL.search(turn.get("assistant", "")))):
        return ""
    text = turn.get("user", "").strip()
    if (not TOOL_ACTION.match(text) or len(text) > 2048 or "\n" in text or "```" in text
            or re.search(r"\b(?:for example|an example|sample (?:code|command)|explain|hypothetical|pretend|how to)\b", text, re.I)):
        return ""
    if re.fullmatch(r"(?:please )?(?:run|execute|use) (?:a |some |the )?(?:terminal |shell )?commands?[.!?]*", text, re.I):
        return ""
    return text


def requested_diagnostic(prompt):
    text = prompt.strip().casefold()
    if "\n" in text or len(text) > 160:
        return None
    # Permit a backtick pair around a simple command, as commonly pasted from Markdown.
    text = re.sub(r"`([a-z][a-z0-9 /-]*)`", r"\1", text)
    text = re.sub(r"^(?:ok(?:ay)?[, ]+)", "", text)
    if re.fullmatch(r"(?:what time is it(?: here| now)?|what(?: is|['’]s) (?:the |my )(?:current |local |system )?time)[?!\.]*", text):
        return "local_time"
    match = REQUEST.fullmatch(text)
    return COMMANDS.get(match["command"]) if match else None


class ChatDiagnostics(QObject):
    changed = Signal()
    completed = Signal(str, str, str)  # user request, result, transcript label

    def __init__(self, page, layout):
        super().__init__(page)
        self.layout = layout
        self.review = None
        self.runner = None
        self.prompt = ""
        self.last_run = None
        self.tool_callback = None
        self.inventory = LocalJob(self)

    @property
    def busy(self):
        return self.review is not None

    def request_specs(self, prompt, *, automatic, scope_current):
        """Use the same review area as terminal checks, without constructing an argv."""
        self.prompt = prompt
        self.last_run = None
        token = uuid4().hex
        info = {"token": token, "role": "Chat", "label": "Local Hardware", "argv": ()}
        self.review = card = CommandReview(info, 0, "", "")
        card.setAccessibleName("Review hardware check")
        card.title.setText("Check system specifications?")
        card.command.hide()
        card.destination.setText("Add the operating system, CPU, RAM, graphics and storage to this local chat.")
        card.deny.setToolTip("Skip this hardware check.")

        def finished(report, error):
            if not scope_current():
                self._finish("The selected connection or access changed.", "Cancelled")
            elif error:
                self._finish("Could not read system specifications. Try refreshing Local Hardware.", "Check failed")
            else:
                self._finish(report, "Local Hardware")

        def decide(key, approved):
            if key != token or self.review is not card or self.inventory.busy:
                return
            if not approved or not scope_current():
                self._finish("Hardware check cancelled.", "Cancelled")
                return
            card.title.setText("Reading system specifications…")
            card.allow.hide()
            card.deny.hide()
            stop = QPushButton("Stop")
            stop.clicked.connect(self.cancel)
            card.layout().addWidget(stop)
            stop.setFocus()
            self.inventory.start(system_specs, finished)

        card.decided.connect(decide)
        self.layout.addWidget(card)
        card.show()
        if automatic:
            decide(token, True)
        else:
            card.deny.setFocus()
        self.changed.emit()

    def request(self, command_id, prompt, model, endpoint, project, *, run_clock=False, run_locally=False, preview_output=False, scope_current=None, tool_callback=None):
        command = available_commands(include_pwd=True, include_clock=True, include_versions=True).get(command_id)
        if command is None:
            raise ValueError("This diagnostic is unavailable on this system.")
        cwd = str(Path(project or Path.home()).absolute()) if command_id == "current_directory" else None
        token = uuid4().hex
        self.prompt = prompt
        self.tool_callback = tool_callback
        self.last_run = None
        info = {"token": token, "role": "Chat", "label": command.label, "argv": command.argv}
        self.review = card = CommandReview(info, 0, model, endpoint)
        card.setAccessibleName("Review local chat command")
        card.title.setText(command.label if run_locally else "Run this local command?")
        destination = f"{model} at {endpoint}" if endpoint else f"{model} on this machine"
        card.destination.setText((f"Working directory: {cwd}. " if cwd else "")
                                 + ("You can review the output before sharing it with ChatGPT." if preview_output else
                                    "The result goes directly to ChatGPT." if model == "ChatGPT" and not endpoint else
                                    f"The result joins this chat with {destination}."))
        card.deny.setToolTip("Decline this command.")
        def decide(key, approved):
            if self.review is not card or key != token:
                return
            if approved and scope_current and not scope_current():
                self._finish("The selected connection changed.", "Cancelled")
                return
            self._decide(key, approved, command_id, command.argv, cwd)
        card.decided.connect(decide)
        self.layout.addWidget(card)
        card.show()
        if run_locally or (run_clock and command_id == "local_time"):
            decide(token, True)
        else:
            card.deny.setFocus()
        self.changed.emit()

    def _decide(self, token, approved, command_id, argv, cwd):
        if not self.review or self.review.token != token or self.runner:
            return
        if not approved:
            self._finish("You declined this command.", "Command declined")
            return
        self.review.set_running()
        stop = QPushButton("Stop", self.review)
        stop.setAccessibleName("Stop local command")
        stop.clicked.connect(self.cancel)
        self.review.layout().addWidget(stop)
        stop.setFocus()
        self.runner = runner = SwarmCommandRunner(self)
        started = monotonic()
        runner.finished.connect(lambda _id, output, error: self._finished(runner, argv, cwd, started, output, error))
        try:
            if not runner.start(command_id, expected_argv=argv, working_directory=cwd):
                self._finish("The command could not start.", "Command failed")
        except (OSError, ValueError) as exc:
            self._finish(str(exc), "Command failed")

    def _finished(self, runner, argv, cwd, started, output, error):
        if runner is self.runner:
            arguments = {"argv": list(argv)}
            if cwd:
                arguments["cwd"] = cwd
            self.last_run = {"name": "host_run_command", "arguments": arguments, "seconds": monotonic() - started,
                             "result": {"output": output, "returncode": runner.returncode, "status": "failed" if error else "completed"}}
            self._finish(error or output or "Command completed with no output.", "Command failed" if error else "Terminal")

    def _finish(self, result, label):
        prompt, callback = self.prompt, self.tool_callback
        self.close()
        if callback:
            callback(self.last_run, "" if label == "Terminal" else result)
        else:
            self.completed.emit(prompt, result, label)
        self.changed.emit()

    def cancel(self):
        if self.busy:
            message = "Hardware check cancelled." if self.inventory.busy else "You stopped this command."
            self._finish(message, "Cancelled")

    def close(self):
        self.inventory.cancel()
        self.tool_callback = None
        runner, self.runner = self.runner, None
        if runner:
            runner.close()
            runner.deleteLater()
        if self.review:
            self.review.hide()
            self.review.deleteLater()
            self.review = None
        self.prompt = ""
