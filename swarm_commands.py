# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Fixed, machine-local diagnostics for individually reviewed swarm requests."""
from dataclasses import dataclass
import codecs
import json
import re
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import MappingProxyType

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from ollama_chat import unique_json_fields
from runtime_paths import memory_command, start_external_process, worker_script


TIMEOUT_MS = 10_000
MAX_OUTPUT_BYTES = 4096
GPU_ARGS = ("--query-gpu=name,memory.total,memory.free", "--format=csv")


def display_argv(argv):
    if sys.platform == "win32":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


@dataclass(frozen=True)
class SwarmCommand:
    label: str
    argv: tuple[str, ...]

    @property
    def preview(self):
        return display_argv(self.argv)


def windows_system_directory():
    # The Windows API supplies the trusted directory, independent of PATH or WINDIR.
    if sys.platform != "win32":
        return None
    import ctypes
    buf = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetSystemDirectoryW(buf, len(buf))
    return Path(buf.value) if 0 < length < len(buf) else None


def available_commands(*, include_pwd=False, include_clock=False, include_versions=False):
    if sys.platform == "win32":
        system = windows_system_directory()
        if system is None:
            return MappingProxyType({})
        directories = (system,)
        specs = (
            ("os_version", "Windows build", "reg.exe",
             ("query", r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion", "/v", "CurrentBuildNumber")),
            ("cpu_arch", "CPU architecture", "reg.exe",
             ("query", r"HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
              "/v", "PROCESSOR_ARCHITECTURE")),
            ("current_user", "Current user", "whoami.exe", ()),
            ("disk_free", "System disk space", "fsutil.exe", ("volume", "diskfree", system.anchor)),
            ("gpu_memory", "NVIDIA GPU memory", "nvidia-smi.exe", GPU_ARGS),
        )
    else:
        directories = (Path("/usr/bin"), Path("/bin"))
        specs = (
            ("os_version", "Operating system and kernel", "uname", ("-sr",)),
            ("cpu_arch", "CPU architecture", "uname", ("-m",)),
            ("current_user", "Current user", "id", ("-un",)),
            ("disk_free", "System disk space", "df", ("-Pk", "/")),
            ("gpu_memory", "NVIDIA GPU memory", "nvidia-smi", GPU_ARGS),
        )
    if include_clock and sys.platform != "win32":
        specs += (("local_time", "Local date and time", "date", ()),)
    if include_pwd and sys.platform != "win32":
        specs += (("current_directory", "Current working directory", "pwd", ()),)
    if include_versions and sys.platform != "win32":
        specs += (("git_version", "Git version", "git", ("--version",)),)
    commands = {}
    for key, label, binary, args in specs:
        for directory in directories:
            executable = directory / binary
            if executable.is_file() and os.access(executable, os.X_OK):
                commands[key] = SwarmCommand(label, (str(executable), *args))
                break
    if include_versions:
        python = Path(sys.executable)
        if sys.platform == "win32" and python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        if not getattr(sys, "frozen", False) and python.is_absolute() and python.is_file():
            commands["python_version"] = SwarmCommand("DREN Python version", (str(python), "--version"))
        if sys.platform == "win32":
            git = Path(system.anchor) / "Program Files" / "Git" / "cmd" / "git.exe"
            if git.is_file():
                commands["git_version"] = SwarmCommand("Git version", (str(git), "--version"))
    if include_pwd and sys.platform == "win32":
        # The interpreter running DREN is a known executable even when a console Python is off PATH.
        console = Path(sys.executable).with_name("python.exe")
        if console.is_absolute() and console.is_file():
            commands["current_directory"] = SwarmCommand(
                "Current working directory", (str(console), "-I", "-B", "-c", "import os; print(os.getcwd())"))
    if include_clock and sys.platform == "win32":
        console = Path(sys.executable).with_name("python.exe")
        if console.is_absolute() and console.is_file():
            commands["local_time"] = SwarmCommand("Local date and time", (str(console), "-I", "-S", "-c",
                "from datetime import datetime; print(datetime.now().astimezone().isoformat(timespec='seconds'))"))
    helper = worker_script("swarm_personal_context.py")
    try:
        python, _, backend = memory_command()
    except ValueError:
        return MappingProxyType(commands)
    if sys.platform == "win32" and Path(python).name.lower() == "pythonw.exe":
        console_python = Path(python).with_name("python.exe")
        if console_python.is_file():
            python = str(console_python)
    # Bind the configured backend and interpreter to the exact argv shown at review.
    if helper.is_file() and Path(python).is_file():
        commands["personal_context"] = SwarmCommand(
            "Share my saved personal notes", (python, "-I", "-B", "-X", "utf8", str(helper), "--parent-pipe", backend))
    return MappingProxyType(commands)


# The normal swarm request is a typed ID. Some model templates return its
# equivalent as a function call or a fenced JSON object.
def diagnostic_reply(text, native_calls, catalog):
    stripped = text.strip()
    if native_calls:
        if not catalog or len(native_calls) != 1 or stripped:
            raise ValueError("Expected a single available diagnostic tool call.")
        function = native_calls[0].get("function")
        if not isinstance(function, dict):
            raise ValueError("Invalid diagnostic tool call.")
    else:
        fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", stripped, re.I)
        if fence:
            stripped = fence[1].strip()
        frame = re.fullmatch(r"<(dren_tool_call|tool_call)>\s*([\s\S]*?)\s*</\1>", stripped)
        if frame:
            stripped = frame[2]
        if not stripped.startswith("{"):
            return text
        try:
            value = json.loads(stripped, object_pairs_hook=unique_json_fields)
        except (ValueError, RecursionError):
            raise ValueError("Expected a complete JSON action.") from None
        if not isinstance(value, dict) or not (frame or "name" in value):
            return stripped
        if set(value) != {"name", "arguments"}:
            raise ValueError("Expected exactly one diagnostic name and its arguments.")
        function = value
    name, args = function.get("name"), function.get("arguments")
    if isinstance(name,str) and name in catalog and name not in ("operator_command","personal_context") and args == {}:
        command = name
    else:
        if (name != "host_run_command" or not isinstance(args, dict)
                or set(args) - {"argv", "cwd", "timeout_seconds"} or args.get("cwd", ".") != "."
                or type(args.get("timeout_seconds", 10)) is not int or not 1 <= args.get("timeout_seconds", 10) <= 120):
            raise ValueError("Choose a listed diagnostic without custom arguments.")
        command = None
        for key, spec in catalog.items():
            if key in ("personal_context", "operator_command") or not spec.argv:
                continue
            # A model's argv only identifies an installed check. The runner
            # independently resolves its fixed executable and arguments.
            full = list(spec.argv)
            if args.get("argv") in (full, [Path(full[0]).name, *full[1:]]):
                command = key
                break
        if not command:
            raise ValueError("The command and arguments do not match an available diagnostic.")
    return json.dumps({"action": "command", "command": command})


class SwarmCommandRunner(QObject):
    output_changed = Signal(str, str)  # bounded, cumulative output of a running diagnostic
    finished = Signal(str, str, str)  # command ID, plain output, error

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = None
        self._command_id = ""
        from turn_activity import ProcessPreview
        self.preview = ProcessPreview()
        self.returncode = None
        self._output = bytearray()
        self._error = ""
        self._closed = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(lambda: self._abort("Command timed out."))

    @property
    def busy(self):
        return self._process is not None

    def start(self, command_id, *, expected_argv=None, working_directory=None):
        if self._closed or self.busy:
            return False
        if working_directory is not None:
            path = Path(working_directory)
            if command_id != "current_directory" or not path.is_absolute() or not path.is_dir():
                raise ValueError("The selected working directory is unavailable.")
        catalog = available_commands(include_pwd=working_directory is not None, include_clock=command_id == "local_time",
                                     include_versions=command_id in ("git_version", "python_version"))
        command = catalog.get(command_id) if type(command_id) is str else None
        if command is None:
            raise ValueError("Choose an available local diagnostic.")
        if expected_argv is not None and (not isinstance(expected_argv, (tuple, list))
                                          or tuple(expected_argv) != command.argv):
            raise ValueError("The command changed after review. Request it again.")
        from turn_activity import ProcessPreview
        self.preview = ProcessPreview()
        binary, *args = command.argv
        self._preview_decoder = codecs.getincrementaldecoder(self._output_encoding())("replace")
        process = QProcess(self)
        self._process, self._command_id = process, command_id
        self.returncode = None
        self._output.clear()
        self._error = ""
        # Avoid caller-specific loaders, config, search paths and console input.
        directory = Path(binary).parent
        env = QProcessEnvironment()
        if sys.platform == "win32":
            system = windows_system_directory()
            if system is not None:
                env.insert("SystemRoot", str(system.parent))
                env.insert("PATH", str(system))
        else:
            env.insert("PATH", "/usr/bin:/bin")
            env.insert("LC_ALL", "C")
        if command_id == "personal_context":
            # The JSON-stdin backend resolves its own standard, per-user store.
            env.insert("USERPROFILE" if sys.platform == "win32" else "HOME", str(Path.home()))
        else:
            process.setStandardInputFile(QProcess.nullDevice())
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(working_directory or directory))
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(lambda: self._read(process))
        process.finished.connect(lambda code, status: self._finish(process, code, status))
        process.errorOccurred.connect(lambda error: self._process_error(process, error))
        def started():
            if self._process is process and self._error:
                self._kill(process)
            elif self._process is process and command_id != "personal_context":
                self.preview.started(command.argv)
        process.started.connect(started)
        self._timer.start(TIMEOUT_MS)
        try:
            start_external_process(process, binary, args)
        except OSError as error:
            self._abort(str(error))
            if process.state() == QProcess.NotRunning:
                self._finish(process, -1, QProcess.CrashExit)
        return True

    def _read(self, process):
        if process is not self._process or self._error:
            return
        space = MAX_OUTPUT_BYTES - len(self._output)
        data = bytes(process.read(space + 1))
        self._output.extend(data[:space])
        if data and not self._closed and self._command_id != "personal_context":
            self.preview(self._preview_decoder.decode(data[:space]))
            self.output_changed.emit(self._command_id, self._decoded_output())
        if len(data) > space:
            self._abort("Command exceeded the output limit.")

    def _abort(self, message):
        if self._process is not None and not self._error:
            self._error = message
            if self._process.state() != QProcess.NotRunning:
                self._kill(self._process)

    def _kill(self, process):
        if self._command_id == "personal_context":
            # EOF makes the helper cancel its in-flight JSON-stdin backend, too.
            process.closeWriteChannel()
        else:
            process.kill()

    def _process_error(self, process, error):
        if process is not self._process:
            return
        if error == QProcess.FailedToStart:
            self._error = self._error or "Could not start the diagnostic: " + process.errorString()
            self._finish(process, -1, QProcess.CrashExit)

    def _finish(self, process, code, status):
        if process is not self._process:
            return
        self._read(process)
        self._timer.stop()
        self._process = None
        self.returncode = code if status == QProcess.NormalExit else None
        process.deleteLater()
        error = self._error
        if not error and (status != QProcess.NormalExit or code != 0):
            error = f"Diagnostic exited with code {code}."
        if not self._closed:
            self.finished.emit(self._command_id, self._decoded_output(), error)

    @staticmethod
    def _output_encoding():
        # Windows console utilities write in the OEM code page when redirected.
        return "oem" if sys.platform == "win32" else "utf-8"

    def _decoded_output(self):
        encoding = "utf-8" if self._command_id == "personal_context" else self._output_encoding()
        return self._output.decode(encoding, errors="replace").strip()

    def cancel(self):
        self._abort("Command cancelled.")

    def close(self):
        self._closed = True
        self._timer.stop()
        process = self._process
        if process is not None:
            self.cancel()
            process.waitForFinished(1000)
