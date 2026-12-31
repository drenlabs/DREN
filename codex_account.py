# SPDX-License-Identifier: GPL-3.0-only
"""Managed ChatGPT device login for DREN's optional Codex-backed connection."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from PySide6.QtCore import QIODevice, QObject, QProcess, QProcessEnvironment, QTimer, Signal

from runtime_paths import state_dir


_MAX_LINE = 4 * 1024 * 1024
_LOGIN_FAILURE = "Codex could not complete device sign-in. Enable device code login in ChatGPT security settings or ask your workspace administrator."
_MISSING = "Install or update the OpenAI Codex CLI to use ChatGPT account sign-in."
_STOPPED = "The Codex connection was closed."
_VERSIONS = {}
CODEX_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent")
CODEX_SERVICE_TIERS = ("default", "priority", "ultrafast")


def _desktop_executable():
    for path in (Path("/usr/lib/chatgpt/resources/codex"),
                 Path("/Applications/ChatGPT.app/Contents/Resources/codex")):
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return ""


def _version_key(program):
    try:
        stat = os.stat(program)
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def _cli_version(output):
    match = re.fullmatch(rb"codex-cli (\d{1,8})\.(\d{1,8})\.(\d{1,8})(?:[-+]\S+)?", output.strip())
    return tuple(map(int, match.groups())) if match else ()


def _default_executable():
    for program in ("codex.exe", "codex") if os.name == "nt" else ("codex",):
        path = shutil.which(program)
        if path and Path(path).suffix.lower() not in (".cmd", ".bat", ".ps1"):
            return path
    if os.name == "nt":
        # The supported npm installation can expose a cmd shim instead of an
        # executable on PATH. Launch its vendored binary directly, without cmd.
        shim = shutil.which("codex.cmd")
        if shim:
            package = Path(shim).parent / "node_modules" / "@openai" / "codex"
            arch = "arm64" if os.environ.get("PROCESSOR_ARCHITECTURE", "").upper() == "ARM64" else "x64"
            triple = ("aarch64" if arch == "arm64" else "x86_64") + "-pc-windows-msvc"
            for root in (package, package / "node_modules" / "@openai" / f"codex-win32-{arch}"):
                native = root / "vendor" / triple / "codex" / "codex.exe"
                if native.is_file():
                    return str(native)
    else:
        for path in (Path.home() / ".local/bin/codex", Path("/opt/homebrew/bin/codex"), Path("/usr/local/bin/codex")):
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
    return ""


def _private_dir(path):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink() or not path.is_dir():
        raise OSError("Unusable Codex directory")
    if os.name == "posix":
        if path.stat().st_uid != os.getuid():
            raise OSError("Unexpected owner of Codex directory")
        path.chmod(0o700)


def _environment(home, user_dir):
    # Only the native runtime, network/proxy and locale settings are needed.
    # A caller's API keys, Codex provider overrides and normal ChatGPT session
    # must not silently authenticate this connection.
    env = QProcessEnvironment()
    for key in ("PATH", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "TMPDIR", "TMP", "TEMP",
                "LANG", "LC_ALL", "LC_CTYPE", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
                "https_proxy", "http_proxy", "all_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR",
                "CODEX_CA_CERTIFICATE"):
        if key in os.environ:
            env.insert(key, os.environ[key])
    env.insert("CODEX_HOME", str(home))
    env.insert("HOME", str(user_dir))
    env.insert("USERPROFILE", str(user_dir))
    for key, name in (("APPDATA", "Roaming"), ("LOCALAPPDATA", "Local"), ("XDG_CONFIG_HOME", "config"),
                      ("XDG_DATA_HOME", "data"), ("XDG_STATE_HOME", "state"), ("XDG_CACHE_HOME", "cache")):
        env.insert(key, str(user_dir / name))
    return env


class CodexRpc(QObject):
    """Bounded newline JSON client for an isolated, stdio-only official app-server."""
    ready = Signal()
    failed = Signal(str)
    notification = Signal(str, dict)
    tool_requested = Signal(object, dict)

    def __init__(self, parent=None, *, home=None, executable=None):
        super().__init__(parent)
        self.home = Path(home) if home is not None else state_dir() / "codex-account"
        self.cwd = str(self.home.with_name(self.home.name + "-work").absolute())
        self.executable = executable
        self.is_ready = False
        self.diagnostics_enabled = False
        self._process = None
        self._probes = set()
        self._buffer = bytearray()
        self._id = 0
        self._pending = {}
        self._startup = QTimer(self)
        self._startup.setSingleShot(True)
        self._startup.timeout.connect(lambda: self._fail("Codex did not initialize in time."))

    def start(self):
        if self.is_ready:
            self.ready.emit()
            return
        if self._process is not None:
            return
        desktop = "" if self.executable else _desktop_executable()
        program = self.executable or _default_executable() or desktop
        if not program:
            self.failed.emit(_MISSING)
            return
        user_dir = self.home.with_name(self.home.name + "-user")
        try:
            for folder in (self.home, user_dir, Path(self.cwd)):
                _private_dir(folder)
        except OSError:
            self.failed.emit("DREN could not open its private Codex account directory.")
            return
        process = self._process = QProcess(self)
        process.setStandardErrorFile(QProcess.nullDevice())
        process.setProcessEnvironment(_environment(self.home, user_dir))
        process.setWorkingDirectory(self.cwd)
        process.started.connect(lambda: self._initialize(process))
        process.readyReadStandardOutput.connect(lambda: self._read(process))
        process.finished.connect(lambda *_: self._lost(process))
        process.errorOccurred.connect(lambda error: self._lost(process, error))
        self._startup.start(20000)
        options = ['cli_auth_credentials_store="file"', 'forced_login_method="chatgpt"', 'model_provider="openai"',
                   'sandbox_mode="read-only"', 'approval_policy="never"', 'web_search="disabled"',
                   'shell_environment_policy.inherit="none"', 'features.shell_tool=false', 'features.unified_exec=false',
                   'features.view_image=false', 'features.apps=false', 'features.plugins=false', 'features.remote_plugin=false',
                   'features.multi_agent=false', 'include_environment_context=false', 'tools.update_plan.enabled=false',
                   'features.image_generation=false', 'features.computer_use=false', 'features.code_mode=false',
                   'features.skill_mcp_dependency_install=false', 'features.skip_host_skill_discovery=true',
                   'mcp_servers={}', 'project_doc_max_bytes=0']
        args = ["app-server", "--listen", "stdio://"]
        for option in options:
            args.extend(("-c", option))
        process.setArguments(args)
        if desktop and _version_key(program) != _version_key(desktop):
            self._compare_clients(process, str(program), desktop)
        else:
            process.setProgram(str(program))
            process.start()

    def _compare_clients(self, server, cli, desktop):
        # Model availability can depend on the client version. Probe once per
        # installed binary without blocking Qt or using the desktop's login.
        keys = {path: _version_key(path) for path in (cli, desktop)}
        pending = {path for path, key in keys.items() if key not in _VERSIONS}

        def launch():
            if self._process is not server or pending:
                return
            a, b = (_VERSIONS.get(keys[path], ()) for path in (cli, desktop))
            server.setProgram(desktop if b > a else cli)
            server.start()

        def finished(probe, path):
            if probe not in self._probes:
                return
            self._probes.remove(probe)
            pending.remove(path)
            if probe.error() != QProcess.FailedToStart and probe.exitCode() == 0 and keys[path] is not None:
                version = _cli_version(bytes(probe.read(128)))
                if version:
                    _VERSIONS[keys[path]] = version
            probe.deleteLater()
            launch()

        if not pending:
            launch()
            return
        for path in tuple(pending):
            probe = QProcess(self)
            self._probes.add(probe)
            probe.setProcessEnvironment(server.processEnvironment())
            probe.setWorkingDirectory(self.cwd)
            probe.setStandardErrorFile(QProcess.nullDevice())
            probe.finished.connect(lambda *_, p=probe, name=path: finished(p, name))
            probe.errorOccurred.connect(lambda err, p=probe, name=path:
                                        finished(p, name) if err == QProcess.FailedToStart else None)
            QTimer.singleShot(1500, probe, probe.kill)
            probe.start(path, ["--version"], QIODevice.ReadOnly)

    def _initialize(self, process):
        if process is not self._process:
            return
        def done(result, error):
            if process is not self._process:
                return
            if error or not isinstance(result, dict):
                self._fail(error or "Codex did not accept the DREN client.")
                return
            self.notify("initialized")
            self._startup.stop()
            self.is_ready = True
            self.ready.emit()
        self.request("initialize", {"clientInfo": {"name": "dren", "title": "DREN", "version": "1"},
                                    "capabilities": {"experimentalApi": True} if self.diagnostics_enabled else {}}, done)

    def _lost(self, process, error=None):
        if process is self._process:
            self._read(process)
            if process is self._process:
                self._fail(_MISSING if error == QProcess.FailedToStart else "The Codex service stopped. Connect again.")

    def _write(self, value):
        process = self._process
        if process is None or process.state() != QProcess.Running:
            return False
        data = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
        return len(data) <= _MAX_LINE and process.write(data) == len(data)

    def request(self, method, params, callback):
        self._id += 1
        seq = self._id
        if not self._write({"id": seq, "method": method, "params": params}):
            callback(None, "Codex could not receive the request.")
            return None
        timeout = QTimer(self)
        timeout.setSingleShot(True)
        timeout.timeout.connect(lambda: self._resolve(seq, None, "Codex did not respond in time."))
        self._pending[seq] = (callback, timeout)
        timeout.start(45000)
        return seq

    def notify(self, method, params=None):
        msg = {"method": method}
        if params is not None:
            msg["params"] = params
        return self._write(msg)

    def _resolve(self, seq, result, error):
        pending = self._pending.pop(seq, None)
        if pending:
            callback, timer = pending
            timer.stop()
            timer.deleteLater()
            callback(result, error)

    def _read(self, process):
        while process is self._process and process.bytesAvailable() > 0:
            chunk = bytes(process.read(65536))
            if not chunk:
                break
            self._buffer.extend(chunk)
            while process is self._process:
                end = self._buffer.find(b"\n")
                if end < 0:
                    if len(self._buffer) > _MAX_LINE:
                        self._fail("Codex returned too much data.")
                    break
                if end > _MAX_LINE:
                    self._fail("Codex returned too much data.")
                    return
                line = bytes(self._buffer[:end])
                del self._buffer[:end + 1]
                try:
                    message = json.loads(line)
                except (UnicodeError, ValueError, RecursionError):
                    self._fail("Codex returned an unreadable message.")
                    return
                if not isinstance(message, dict):
                    self._fail("Codex returned an invalid message.")
                    return
                self._receive(message)

    def _receive(self, msg):
        seq = msg.get("id")
        method = msg.get("method")
        if isinstance(method, str):
            if seq is not None:
                valid_id = type(seq) is int or (isinstance(seq, str) and 0 < len(seq) <= 160)
                if (self.diagnostics_enabled and method == "item/tool/call" and valid_id
                        and isinstance(msg.get("params"), dict)):
                    self.tool_requested.emit(seq, msg["params"])
                    return
                self._write({"id": seq, "error": {"code": -32601, "message": "DREN does not handle this server request."}})
            elif isinstance(msg.get("params"), dict):
                self.notification.emit(method, msg["params"])
        elif type(seq) is int and seq in self._pending:
            if "error" in msg:
                error = msg["error"]
                code = error.get("code") if isinstance(error, dict) else None
                # Upstream diagnostics can contain tokens, user codes or URLs.
                self._resolve(seq, None, "Codex does not support this request. Update the CLI." if code == -32601
                              else "Codex could not complete the request.")
            else:
                self._resolve(seq, msg.get("result"), "")

    def answer_tool(self, seq, text, success):
        return self._write({"id": seq, "result": {"success": success, "contentItems": [{"type": "inputText", "text": text}]}})

    def _fail(self, reason):
        self.stop()
        self.failed.emit(reason)

    def stop(self):
        self._startup.stop()
        self.is_ready = False
        for probe in tuple(self._probes):
            self._probes.remove(probe)
            if probe.state() != QProcess.NotRunning:
                probe.kill()
                probe.waitForFinished(300)
            probe.deleteLater()
        process, self._process = self._process, None
        self._buffer.clear()
        if process:
            if process.state() != QProcess.NotRunning:
                process.finished.connect(process.deleteLater)
                process.kill()
                # Destruction can follow immediately when the desktop closes.
                process.waitForFinished(600)
            else:
                process.deleteLater()
        for seq in tuple(self._pending):
            self._resolve(seq, None, _STOPPED)


def valid_account_model_id(value):
    return (isinstance(value, str) and 0 < len(value) <= 200 and value.isprintable()
            and not any(character.isspace() for character in value))


def _model_options(model):
    """Preserve catalog order and distinguish an empty list from an older server."""
    options = {}
    if "supportedReasoningEfforts" in model:
        levels = model["supportedReasoningEfforts"]
        efforts = []
        for item in levels if isinstance(levels, list) else ():
            value = item.get("reasoningEffort") if isinstance(item, dict) else None
            if value in CODEX_EFFORTS and value not in efforts:
                efforts.append(value)
        options["efforts"] = efforts
    default = model.get("defaultReasoningEffort")
    if default in options.get("efforts", CODEX_EFFORTS):
        options["default_effort"] = default

    # Only legacy servers use additionalSpeedTiers ("fast"). Newer catalogs
    # publish the actual serviceTierForTurn IDs in serviceTiers.
    key = "serviceTiers" if "serviceTiers" in model else "additionalSpeedTiers"
    if key in model:
        levels = model[key]
        tiers = []
        for item in levels if isinstance(levels, list) else ():
            if key == "serviceTiers":
                value = item.get("id") if isinstance(item, dict) else None
            else:
                value = "priority" if item == "fast" else item
            if value in CODEX_SERVICE_TIERS and value not in tiers:
                tiers.append(value)
        options["service_tiers"] = tiers
    tier = model.get("defaultServiceTier")
    if tier == "default" or tier in options.get("service_tiers", CODEX_SERVICE_TIERS):
        options["default_service_tier"] = tier
    return options


def _public_code(result):
    if not isinstance(result, dict) or result.get("type") != "chatgptDeviceCode":
        return False
    url = result.get("verificationUrl")
    if not isinstance(url, str) or len(url) > 256 or not url.isascii():
        return False
    if url not in ("https://auth.openai.com/codex/device", "https://auth.openai.com/codex/device/"):
        return False
    return (isinstance(result.get("loginId"), str) and 0 < len(result["loginId"]) <= 160
            and isinstance(result.get("userCode"), str)
            and re.fullmatch(r"[A-Za-z0-9-]{4,32}", result["userCode"]) is not None)


class CodexAccount(QObject):
    changed = Signal()
    connected = Signal()
    signed_out = Signal()
    models_ready = Signal(list)
    model_error = Signal(str)

    def __init__(self, parent=None, *, home=None, executable=None):
        super().__init__(parent)
        self.rpc = CodexRpc(self, home=home, executable=executable)
        self.rpc.notification.connect(self._notice)
        self.rpc.failed.connect(self._failure)
        self.rpc.ready.connect(self._ready)
        self._login_timeout = QTimer(self)
        self._login_timeout.setSingleShot(True)
        self._login_timeout.timeout.connect(self._expire)
        self._serial = 0
        self._operation = ""
        self._login_id = ""
        self._read_after_login = False
        self._model_request = 0
        self.state = "idle"
        self.verification_url = self.user_code = self.error = self.email = self.plan = ""

    def _state(self, state, error=""):
        self.state, self.error = state, error
        if state != "waiting":
            self.verification_url = self.user_code = ""
        if state != "connected":
            self.email = self.plan = ""
        self.changed.emit()

    def _begin(self, operation, state):
        if self.state in ("starting", "waiting", "signing_out"):
            return
        self._serial += 1
        self._operation = operation
        self._state(state)
        self.rpc.start()

    def start_login(self):
        self._begin("login", "starting")

    def check(self):
        self._begin("read", "checking")

    def logout(self):
        self._begin("logout", "signing_out")

    def _ready(self):
        op, self._operation = self._operation, ""
        if op in ("login", "read"):
            # Check existing auth before issuing a user code. Never treat an
            # API-key account as a logged-in ChatGPT plan.
            self._read_account(start_if_empty=op == "login")
        elif op == "logout":
            self._call("account/logout", {}, self._signed_out)

    def _call(self, method, params, callback):
        generation = self._serial
        def guarded(result, error):
            if generation == self._serial:
                callback(result, error)
        return self.rpc.request(method, params, guarded)

    def _read_account(self, start_if_empty=False):
        def received(result, error):
            if error or not isinstance(result, dict) or "account" not in result:
                self._failure(error or "Codex could not verify the account.")
                return
            account = result.get("account")
            if isinstance(account, dict) and account.get("type") == "chatgpt":
                was_connected = self.state == "connected"
                self.email = account["email"][:300] if isinstance(account.get("email"), str) else ""
                self.plan = account["planType"][:80] if isinstance(account.get("planType"), str) else ""
                self._read_after_login = False
                self._state("connected")
                if not was_connected:
                    self.connected.emit()
            elif account is not None and (not isinstance(account, dict) or not isinstance(account.get("type"), str)):
                self._failure("Codex returned an invalid account status.")
            elif self._read_after_login:
                self._failure("Codex could not confirm the connected ChatGPT account. Try connecting again.")
                self.signed_out.emit()
            elif start_if_empty:
                self._call("account/login/start", {"type": "chatgptDeviceCode"}, self._login_started)
            else:
                self._state("idle")
                self.signed_out.emit()
        self._call("account/read", {"refreshToken": False}, received)

    def _login_started(self, result, error):
        if error or not _public_code(result):
            self.rpc.stop()
            self._failure(_LOGIN_FAILURE if error else "Update Codex to use its official device sign-in page.")
            return
        self._login_id = result["loginId"]
        self.user_code, self.verification_url = result["userCode"], result["verificationUrl"]
        self._login_timeout.start(10 * 60 * 1000)
        self._state("waiting")

    def _notice(self, method, params):
        if method == "account/login/completed" and self._login_id and params.get("loginId") == self._login_id:
            self._login_timeout.stop()
            self._login_id = ""
            if params.get("success") is True:
                self._read_after_login = True
                self._state("checking")
                self._read_account()
            else:
                self._failure(_LOGIN_FAILURE)
        elif method == "account/updated" and self.state == "connected" and "authMode" in params:
            if params["authMode"] == "chatgpt":
                # Even with the same auth mode, the workspace or plan may have changed.
                self.check()
            else:
                self._serial += 1
                self._state("idle")
                self.signed_out.emit()

    def _failure(self, message):
        self._serial += 1
        self._login_id = self._operation = ""
        self._read_after_login = False
        self._login_timeout.stop()
        self._state("error", message)

    def _signed_out(self, result, error):
        if error or not isinstance(result, dict):
            self._failure(error or "Codex could not confirm sign-out.")
        else:
            self._state("idle")
            self.signed_out.emit()

    def _abandon(self, *, closing=False):
        self._serial += 1
        login_id, self._login_id = self._login_id, ""
        self._login_timeout.stop()
        self._operation = ""
        self._read_after_login = False
        if login_id and self.rpc.is_ready:
            # Let the service cancel its poll normally. An older cancel reply
            # cannot shut down a newer attempt on this connection.
            serial = self._serial
            def cancelled(result, error):
                if serial == self._serial and error:
                    self.rpc.stop()
            self.rpc.request("account/login/cancel", {"loginId": login_id}, cancelled)
            if not closing:
                return
        self.rpc.stop()

    def cancel(self):
        if self.state in ("starting", "waiting", "checking"):
            self._abandon()
            self._state("idle")

    def _expire(self):
        self._abandon()
        self._state("error", "The sign-in code expired. Connect again to request another code.")

    def close(self):
        self._abandon(closing=True)
        self._state("idle")

    def load_models(self):
        if self.state != "connected" or not self.rpc.is_ready:
            self.model_error.emit("Connect your ChatGPT account to list Codex models.")
            return
        self._model_request += 1
        sequence = self._model_request
        rows = []
        seen = set()
        def page(cursor=None):
            def receive(result, error):
                if sequence != self._model_request or self.state != "connected":
                    return
                items = result.get("data") if isinstance(result, dict) else None
                if error or not isinstance(items, list):
                    self.model_error.emit(error or "Codex returned an invalid model list.")
                    return
                for model in items:
                    if not isinstance(model, dict) or model.get("hidden"):
                        continue
                    identifier = model.get("model")
                    if not valid_account_model_id(identifier) or identifier in seen:
                        continue
                    name = model.get("displayName")
                    rows.append({"id": identifier, "name": name[:200] if isinstance(name, str) and name else identifier,
                                 "default": model.get("isDefault") is True, **_model_options(model)})
                    seen.add(identifier)
                after = result.get("nextCursor")
                if after and (not isinstance(after, str) or after in cursors or len(cursors) >= 10):
                    self.model_error.emit("Codex returned an invalid model catalog cursor.")
                elif after:
                    cursors.add(after)
                    page(after)
                elif rows:
                    self.models_ready.emit(rows)
                else:
                    self.model_error.emit("Codex returned no models for this connection.")
            self._call("model/list", {"limit": 100, "includeHidden": False, "cursor": cursor}, receive)
        cursors = set()
        page()
