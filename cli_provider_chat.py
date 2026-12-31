# SPDX-License-Identifier: GPL-3.0-only
"""One cancellable inference-only CLI turn, using the provider's own credentials."""
import codecs
import json
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTemporaryDir, QTimer, Signal

from cli_provider_specs import CLI_PROVIDERS, cli_program
from runtime_paths import start_external_process, worker_environment


INPUT_LIMIT = 512 * 1024
OUTPUT_LIMIT = 4 * 1024 * 1024


def invocation(provider, model, messages, budget, json_reply):
    if not isinstance(model, str) or not model or model.startswith("-") or not model.isprintable() or any(c.isspace() for c in model):
        raise ValueError("Enter a model ID or alias for the CLI.")
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("End the CLI conversation with a user message.")
    if provider == "cli_ollama":
        args = ["run", "--nowordwrap", "--hidethinking"]
        if json_reply:
            args.extend(["--format", "json"])
        args.append(model)
    elif provider == "cli_opencode":
        if "/" not in model.strip("/"):
            raise ValueError("Enter an OpenCode model in provider/model format.")
        args = ["run", "--standalone", "--archived", "--agent", "dren-inference", "--model", model, "--format", "json"]
    elif provider == "cli_claude":
        args = ["--print", "--output-format", "json", "--restricted", "--tools", "", "--strict-mcp-config",
                "--disable-slash-commands", "--no-session-persistence", "--model", model]
    elif provider == "cli_llm":
        args = ["prompt", "--no-log", "--model", model]
    else:
        raise ValueError("Choose a supported CLI.")
    # These CLIs share a plain-text stdin interface. The message list retains role and turn
    # boundaries even when a message contains quotes, newlines, or role-like text.
    instruction = "Reply to the last user message in the conversation below."
    if budget is not None:
        instruction += f" Aim for at most {budget} tokens."
    if json_reply:
        instruction += " Return only a valid JSON object."
    stdin = (instruction + "\n" + json.dumps(messages, ensure_ascii=False) + "\n").encode("utf-8")
    if len(stdin) > INPUT_LIMIT:
        raise ValueError("The CLI conversation exceeds 512 KiB. Shorten its history.")
    return args, stdin


class CliTurn(QObject):
    delta = Signal(str)
    finished = Signal(str, dict, bool)
    failed = Signal(str)

    def __init__(self, provider, model, messages, limit, json_reply, parent=None):
        super().__init__(parent)
        self.provider = provider
        self.name = CLI_PROVIDERS[provider][0]
        self.program = cli_program(provider)
        if not self.program:
            raise ValueError(f"{self.name} is unavailable. Install the executable on DREN’s PATH and reopen DREN.")
        self.args, self.stdin = invocation(provider, model, messages, limit, json_reply)
        self.directory = QTemporaryDir()
        if not self.directory.isValid():
            raise ValueError("Could not create a working directory for the CLI.")
        self.line_buffer = ""
        self.step_finished = False
        self.usage = {}
        self.hit_limit = False
        if provider == "cli_opencode":
            # OpenCode v2 removes tools on the last step. Explicit denials also apply
            # if a provider attempts to issue a tool call anyway.
            agent = {"mode":"primary", "steps":1, "system":"Reply to the conversation supplied by DREN.",
                     "permissions":[{"action":"*", "resource":"*", "effect":"deny"}]}
            config = {"model": model, "agents":{"dren-inference":agent,"title":{"model":model}}}
            try:
                (Path(self.directory.path())/"opencode.json").write_text(json.dumps(config), encoding="utf-8")
            except OSError as error:
                raise ValueError("Could not prepare the OpenCode connection.") from error
        self.process = QProcess(self)
        self.process.setWorkingDirectory(self.directory.path())
        env = QProcessEnvironment()
        values = worker_environment()
        if provider == "cli_ollama":
            values.update(OLLAMA_HOST="http://127.0.0.1:11434", OLLAMA_NOHISTORY="1")
        values["PWD"] = self.directory.path()
        values["NO_COLOR"] = "1"
        for k, v in values.items():
            env.insert(k, v)
        self.process.setProcessEnvironment(env)
        self.process.started.connect(self._write)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self._drain_error)
        self.process.errorOccurred.connect(self._error)
        self.process.finished.connect(self._finish)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(180000)
        self.timer.timeout.connect(self._timeout)
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.parts = []
        self.bytes_seen = 0
        self.cancelled = False
        self.closed = False
        self.error = ""
        self.started_at = None
        self.first_text_at = None

    def start(self):
        if callable(getattr(self, "trace_request", None)):
            self.trace_request({"method": "cli/stdin", "messages": [
                {"role": "input", "content": self.stdin.decode("utf-8")}]})
        self.started_at = monotonic()
        self.timer.start()
        try:
            start_external_process(self.process, self.program, self.args)
        except OSError:
            self._complete_error(f"{self.name} could not start.")

    def _write(self):
        if not self.closed:
            self.process.write(self.stdin)
            self.process.closeWriteChannel()
            self.stdin = b""

    def _read(self):
        raw = bytes(self.process.readAllStandardOutput())
        if self.closed or self.cancelled or self.error or not raw:
            return
        self.bytes_seen += len(raw)
        if self.bytes_seen > OUTPUT_LIMIT:
            self.error = f"{self.name} exceeded the response size limit."
            self.process.kill()
            return
        self.timer.start()
        self._decode(self.decoder.decode(raw))

    def _decode(self, text, final=False):
        if self.provider != "cli_opencode":
            self._append(text)
            return
        lines = (self.line_buffer + text).split("\n")
        self.line_buffer = "" if final else lines.pop()
        try:
            for line in filter(str.strip, lines):
                event = json.loads(line)
                kind = event["type"]
                if kind == "text":
                    part = event["part"]
                    if part["type"] != "text" or not isinstance(part["text"], str):
                        raise ValueError()
                    self._append(part["text"])
                elif kind == "step_finish":
                    part = event["part"]
                    self.step_finished = part.get("reason") in ("stop", "length", "end_turn", "max_tokens")
                    self.hit_limit = part.get("reason") in ("length", "max_tokens")
                    tokens = part.get("tokens") or {}
                    self.usage = {"input_tokens":tokens.get("input"), "output_tokens":tokens.get("output")}
                elif kind in ("error", "tool_use", "tool_call"):
                    raise ValueError()
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            self.error = "OpenCode returned an error or an unexpected event during text generation."
            self.process.kill()


    def _drain_error(self):
        # CLI diagnostics can quote private prompts, settings or credentials.
        self.process.readAllStandardError()

    def _append(self, text):
        if text:
            self.parts.append(text)
            if self.provider != "cli_claude":
                self.first_text_at = self.first_text_at or monotonic()
                self.delta.emit(text)

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._complete_error(f"{self.name} could not start. Check its installation and executable permissions.")

    def _complete_error(self, message):
        if not self.closed:
            self.closed = True
            self.timer.stop()
            self.failed.emit(message)

    def _timeout(self):
        self.error = f"{self.name} returned no output for three minutes."
        self.process.kill()

    def _finish(self, code, status):
        if self.closed:
            return
        self._read()
        if not self.cancelled and not self.error:
            self._decode(self.decoder.decode(b"", final=True), final=True)
        if not self.cancelled and self.provider == "cli_opencode" and not self.step_finished and not code and not self.error:
            self.error = "OpenCode ended before completing its text response."
        if not self.cancelled and (self.error or code or status != QProcess.NormalExit):
            self._complete_error(self.error or f"{self.name} exited with code {code}. Check its model ID, sign-in and CLI version.")
            return
        text = "".join(self.parts)
        usage = self.usage
        if self.provider == "cli_claude":
            if self.cancelled:
                text = ""
            else:
                try:
                    frame = json.loads(text)
                    if frame["type"] != "result" or frame.get("is_error") or not isinstance(frame["result"], str):
                        raise ValueError()
                    text = frame["result"]
                    usage = frame.get("usage") or {}
                    if not isinstance(usage, dict):
                        raise ValueError()
                except (ValueError, KeyError, TypeError, RecursionError):
                    self._complete_error("Claude Code CLI returned an unsuccessful or unreadable result. Check its sign-in and model.")
                    return
                self.first_text_at = monotonic()
                self.delta.emit(text)
        if not self.cancelled and not text.strip():
            self._complete_error(f"{self.name} finished without a text response.")
            return
        self.closed = True
        self.timer.stop()
        metrics = {"backend": self.provider, "input_tokens": usage.get("input_tokens"),
                   "output_tokens": usage.get("output_tokens"), "total_seconds": monotonic() - self.started_at,
                   "time_to_first_token": self.first_text_at - self.started_at if self.first_text_at else None,
                   "hit_token_limit": self.hit_limit}
        self.finished.emit(text.rstrip("\r\n"), metrics, self.cancelled)

    def cancel(self):
        if not self.closed:
            self.cancelled = True
            self.process.kill()

    def shutdown(self):
        self.closed = True
        self.timer.stop()
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()
            self.process.waitForFinished(1500)
