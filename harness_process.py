# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Execution boundary for reviewed Chat actions. Host execution is explicitly selected.

Scoped Linux commands use bubblewrap user/mount/PID/network namespaces, a cleared
environment, read-only system files and a single writable workspace mount.
https://github.com/containers/bubblewrap/blob/main/README.md
"""
from __future__ import annotations

import codecs
import copy
import json
import os
from pathlib import Path
import queue
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from workspace_tools import (MAX_PERMISSION_BYTES, MAX_SCAN_ENTRIES, MAX_WRITE_BYTES, cancelled as is_cancelled,
    confined_path, is_link, is_protected, read_text_file, relative_parts, selected_workspace,
    selected_host_workspace, validate_command, workspace_identity)

MAX_OUTPUT_BYTES = 256 * 1024
RESULT_OUTPUT_BYTES = 16 * 1024
DESCRIPTION = "Linux isolation allows writes in the selected workspace and blocks network access. It hides the host home, common credential paths and Git metadata."
_capability_cache = None
_capability_time = 0.0
_capability_lock = threading.Lock()
_write_lock = threading.Lock()


def _base_sandbox(binary):
    args = [binary, "--unshare-user", "--unshare-all", "--disable-userns", "--assert-userns-disabled",
            "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--hostname", "dren-workspace",
            "--ro-bind", "/usr", "/usr"]
    for name in ("bin", "sbin", "lib", "lib64"):
        source = Path("/")/name
        if source.is_symlink():
            args += ["--symlink", os.readlink(source), "/"+name]
        elif source.is_dir():
            args += ["--ro-bind", str(source), str(source)]
    args += ["--proc", "/proc", "--dev", "/dev", "--size", str(256*1024**2), "--tmpfs", "/tmp",
             "--dir", "/home", "--size", str(256*1024**2), "--tmpfs", "/home/dren", "--dir", "/etc"]
    if Path("/etc/ld.so.cache").is_file():
        args += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    args += ["--clearenv"]
    for key, value in {"HOME": "/home/dren", "USER": "dren", "LOGNAME": "dren", "PATH": "/usr/bin:/bin",
                       "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TMPDIR": "/tmp",
                       "PYTHONDONTWRITEBYTECODE": "1", "GIT_CONFIG_NOSYSTEM": "1",
                       "GIT_CONFIG_GLOBAL": "/dev/null"}.items():
        args += ["--setenv", key, value]
    return args


def _clean_environment():
    return {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}


def sandbox_capabilities(refresh=False):
    global _capability_cache, _capability_time
    with _capability_lock:
        if not refresh and _capability_cache is not None and time.monotonic()-_capability_time < 30:
            return copy.deepcopy(_capability_cache)
        result = {"available": False, "mode": "unavailable", "description": DESCRIPTION, "reason": ""}
        if not sys.platform.startswith("linux"):
            result["reason"] = "Commands are disabled: this platform has no configured isolated command backend. File tools remain available."
        else:
            binary = next((str(path) for path in (Path("/usr/bin/bwrap"), Path("/bin/bwrap")) if path.is_file()), None)
            if not binary:
                result["reason"] = "Commands are disabled: bubblewrap is not installed. There is no host execution fallback."
            else:
                info = Path(binary).stat()
                if info.st_uid != 0 or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    result["reason"] = "Commands are disabled: the bubblewrap binary is not protected as a system executable."
                else:
                    try:
                        probe = subprocess.run(_base_sandbox(binary)+["--", "/usr/bin/true"], stdin=subprocess.DEVNULL,
                                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5,
                                               env=_clean_environment(), cwd="/", close_fds=True)
                        if probe.returncode:
                            detail = probe.stdout[:1000].decode("utf-8", "replace").strip()
                            result["reason"] = "Commands are disabled: isolated sandbox initialization failed. " + detail
                        else:
                            result.update(available=True, mode="bubblewrap", binary=binary,
                                          reason="", network=False, host_home=False, workspace_writable=True)
                    except (OSError, subprocess.SubprocessError) as error:
                        result["reason"] = "Commands are disabled: sandbox initialization failed. " + str(error)[:500]
        _capability_cache, _capability_time = result, time.monotonic()
        return copy.deepcopy(result)


def _validate_request(request):
    if not isinstance(request, dict) or len(json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")) > MAX_PERMISSION_BYTES:
        raise ValueError("Invalid or oversized approved workspace request.")
    host = request.get("kind") == "host_command"
    root, _ = selected_host_workspace(request) if host else selected_workspace(request)
    if request.get("workspace_identity") != workspace_identity(root):
        raise ValueError("The selected workspace was replaced. Review a fresh request.")
    common = {"kind", "workspace_path", "workspace_id", "workspace_identity"}
    allowed = ({"path", "content", "expected_sha256", "expected_stamp", "content_sha256", "diff"}
               if request.get("kind") == "write_file" else
               {"argv", "cwd", "timeout_seconds", "sandbox", "sandbox_description"} if request.get("kind") == "command" else
               {"workspace_policy", "argv", "cwd", "cwd_identity", "timeout_seconds", "administrator"} if host else None)
    if allowed is None or set(request)-common-allowed or host and set(request) != common | allowed:
        raise ValueError("Unsupported approved workspace action.")
    return root


def _parent_descriptor(root, relative, expected, stop):
    if os.name != "posix":
        return None
    import fcntl
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    current = os.open(root, flags)
    try:
        info = os.fstat(current)
        if (info.st_dev, info.st_ino) != (expected["device"], expected["inode"]):
            raise ValueError("The workspace changed before the file operation.")
        for part in relative_parts(relative)[:-1]:
            child = os.open(part, flags, dir_fd=current)
            os.close(current)
            current = child
        deadline = time.monotonic()+5
        while True:
            try:
                fcntl.flock(current, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return current
            except BlockingIOError:
                if is_cancelled(stop):
                    raise InterruptedError("File change cancelled while waiting for another editor.")
                if time.monotonic() >= deadline:
                    raise ValueError("Another DREN editor is writing this directory. Retry after it finishes.")
                time.sleep(.03)
    except BaseException:
        os.close(current)
        raise


def _write_approved(request, root, stop):
    from workspace_tools import execute_workspace_tool, replacement_bytes
    with _write_lock:
        if is_cancelled(stop):
            return {"status": "cancelled", "message": "File change cancelled before writing."}
        # Recreate the review from current source, including exact previous bytes.
        prepared = execute_workspace_tool("workspace_write_file", {
            "path": request.get("path"), "content": request.get("content"),
            "expected_sha256": request.get("expected_sha256")}, request)["request"]
        if prepared != request:
            raise ValueError("The file or reviewed contents changed. Read and review the file again.")
        payload = replacement_bytes(request["content"], request["expected_stamp"])
        target = confined_path(root, request["path"], missing_leaf=True)
        parent = target.parent
        parent_stamp = workspace_identity(parent)
        parent_fd = _parent_descriptor(root, request["path"], request["workspace_identity"], stop)
        temporary = None
        try:
            if parent_fd is None:
                fd, temporary = tempfile.mkstemp(prefix=".dren-edit-", dir=parent)
            else:
                temporary = ".dren-edit-"+uuid.uuid4().hex
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent_fd)
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                if request["expected_stamp"] is not None:
                    mode = stat.S_IMODE(target.stat().st_mode) & 0o777
                    if hasattr(os, "fchmod"):
                        os.fchmod(handle.fileno(), mode)
                handle.flush()
                os.fsync(handle.fileno())
            if request["expected_stamp"] is not None and not hasattr(os, "fchmod"):
                os.chmod(temporary, stat.S_IMODE(target.stat().st_mode) & 0o777)
            # Optimistic concurrency is checked again immediately before atomic replacement.
            if workspace_identity(root) != request["workspace_identity"] or workspace_identity(parent) != parent_stamp:
                raise ValueError("The workspace directory changed during this operation.")
            confined_path(root, request["path"], missing_leaf=True)
            if request["expected_sha256"] == "new":
                if target.exists():
                    raise ValueError("A file appeared at this path. Review it before replacing it.")
            else:
                _, digest, stamp = read_text_file(root, request["path"], MAX_WRITE_BYTES)
                if digest != request["expected_sha256"] or stamp != request["expected_stamp"]:
                    raise ValueError("The file changed during this operation; it was not overwritten.")
            if is_cancelled(stop):
                return {"status": "cancelled", "message": "File change cancelled before replacement."}
            if request["expected_sha256"] == "new":
                # link() is atomic and refuses to replace a concurrently created file.
                if parent_fd is None:
                    os.link(temporary, target)
                    os.unlink(temporary)
                else:
                    os.link(temporary, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
                    os.unlink(temporary, dir_fd=parent_fd)
            elif parent_fd is None:
                os.replace(temporary, target)
            else:
                os.replace(temporary, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            temporary = None
            if parent_fd is not None:
                try:
                    os.fsync(parent_fd)
                except OSError:
                    pass  # The file itself was already flushed before its atomic replacement.
            return {"status": "completed", "kind": "write_file", "path": request["path"],
                    "sha256": request["content_sha256"], "bytes": len(payload),
                    "message": "Reviewed file change applied."}
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary, dir_fd=parent_fd) if parent_fd is not None else os.unlink(temporary)
                except FileNotFoundError:
                    pass
            if parent_fd is not None:
                os.close(parent_fd)


def _protected_mounts(root, stop):
    """Mask protected paths; refuse special files and external hard-link aliases."""
    masks, pending, scanned = [], [root], 0
    root_device = root.stat().st_dev
    while pending:
        if is_cancelled(stop):
            raise InterruptedError("Command cancelled before sandbox startup.")
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                scanned += 1
                if scanned > MAX_SCAN_ENTRIES:
                    raise ValueError("This workspace is too large for a bounded isolation check. Select a smaller project folder.")
                info = entry.stat(follow_symlinks=False)
                relative = Path(entry.path).relative_to(root).as_posix()
                if is_protected(entry.name):
                    if is_link(info):
                        raise ValueError("A protected workspace path is a symlink. Commands are disabled for this workspace.")
                    masks.append((relative, stat.S_ISDIR(info.st_mode)))
                    continue
                if is_link(info):
                    continue  # Destinations outside the mount cannot reach the host.
                if info.st_dev != root_device or os.path.ismount(entry.path):
                    raise ValueError("Commands cannot expose nested mounts inside the workspace.")
                if stat.S_ISDIR(info.st_mode):
                    pending.append(Path(entry.path))
                elif not stat.S_ISREG(info.st_mode):
                    raise ValueError("Commands are disabled for workspaces containing sockets, devices or named pipes.")
                elif info.st_nlink != 1:
                    raise ValueError("Commands are disabled for files with hard-link aliases outside their own path.")
    return masks


def _stop_process(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=.4)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=3)


def _run_approved(request, root, stop, on_output):
    argv = validate_command(request.get("argv"), request.get("timeout_seconds"))
    if request.get("sandbox") != "bubblewrap":
        raise ValueError("Only the isolated bubblewrap command backend is supported.")
    directory = confined_path(root, request.get("cwd", "."), allow_root=True)
    if not directory.is_dir():
        raise ValueError("The command working directory is no longer available.")
    capability = sandbox_capabilities(refresh=True)
    if not capability["available"]:
        raise ValueError(capability["reason"])
    masks = _protected_mounts(root, stop)
    if is_cancelled(stop):
        return {"status": "cancelled", "message": "Command cancelled before startup."}
    started = time.monotonic()
    process = None
    output = bytearray()
    total, status = 0, "completed"
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        opened = os.fstat(root_fd)
        if {"path": str(root), "device": opened.st_dev, "inode": opened.st_ino} != request["workspace_identity"]:
            raise ValueError("The workspace changed before sandbox startup.")
        with tempfile.TemporaryDirectory(prefix="dren-sandbox-") as temporary:
            empty = Path(temporary)/"empty"
            empty.write_bytes(b"")
            args = _base_sandbox(capability["binary"])+["--bind-fd", str(root_fd), "/workspace"]
            for relative, is_directory in masks:
                destination = "/workspace/"+relative
                args += (["--tmpfs", destination, "--remount-ro", destination] if is_directory
                         else ["--ro-bind", str(empty), destination])
            args += ["--chdir", "/workspace" + ("/"+directory.relative_to(root).as_posix() if directory != root else ""), "--", *argv]
            process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       env=_clean_environment(), cwd="/", shell=False, close_fds=True,
                                       pass_fds=(root_fd,), start_new_session=True)
            if callable(getattr(on_output, "started", None)):
                on_output.started(argv)
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            os.set_blocking(process.stdout.fileno(), False)
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                eof = False
                while not eof:
                    if is_cancelled(stop):
                        status = "cancelled"
                        _stop_process(process)
                        break
                    if time.monotonic()-started >= request["timeout_seconds"]:
                        status = "timed_out"
                        _stop_process(process)
                        break
                    ready = selector.select(.05)
                    for key, _ in ready:
                        chunk = os.read(key.fileobj.fileno(), 8192)
                        if not chunk:
                            eof = True
                            break
                        remaining = max(0, MAX_OUTPUT_BYTES-total)
                        total += len(chunk)
                        accepted = chunk[:remaining]
                        output.extend(accepted)
                        if len(output) > RESULT_OUTPUT_BYTES:
                            del output[:-RESULT_OUTPUT_BYTES]
                        text = decoder.decode(accepted)
                        if text and on_output:
                            on_output(text)
                        if total > MAX_OUTPUT_BYTES:
                            status = "output_limit"
                            _stop_process(process)
                            eof = True
                            break
                    if process.poll() is not None and not ready:
                        break
            tail = decoder.decode(b"", final=True)
            if tail and on_output:
                on_output(tail)
            if process.poll() is None:
                # A process may close stdout and continue running; still honor its deadline.
                while process.poll() is None:
                    if is_cancelled(stop) or time.monotonic()-started >= request["timeout_seconds"]:
                        status = "cancelled" if is_cancelled(stop) else "timed_out"
                        _stop_process(process)
                        break
                    time.sleep(.02)
            code = process.wait(timeout=3)
            if status == "completed" and code != 0:
                status = "failed"
            result = {"status": status, "kind": "command", "argv": argv, "cwd": request.get("cwd", "."),
                    "returncode": code, "output": bytes(output).decode("utf-8", "replace"),
                    "output_bytes": total, "output_truncated": total > RESULT_OUTPUT_BYTES,
                    "seconds": round(time.monotonic()-started, 3), "sandbox": "bubblewrap", "network": False}
            return _bounded_command_result(result)
    finally:
        if process is not None:
            _stop_process(process)
            if process.stdout is not None:
                process.stdout.close()
        os.close(root_fd)


def _bounded_command_result(result):
    # Control characters expand during JSON encoding. Keep the final
    # result within the chat trace limit, independently of raw bytes.
    while len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > 20*1024:
        if result["output"]:
            result["output"] = result["output"][max(1, len(result["output"])//2):]
            result["output_truncated"] = True
        elif "argv" in result:
            result.pop("argv")
            result["argv_omitted"] = True  # Exact arguments remain in the reviewed tool call.
        else:
            raise ValueError("The command result exceeds its display limit.")
    return result


def _host_environment(*, agent=False):
    env = dict(os.environ)
    if agent:
        # Avoid accidentally copying provider credentials into captured process output.
        # This is a normal user process, not a filesystem or network sandbox.
        private = ("_API_KEY", "_TOKEN", "_PASSWORD", "_SECRET", "_SECRET_KEY", "_PRIVATE_KEY")
        env = {k: v for k, v in env.items() if not k.upper().endswith(private)
               and k.upper() not in ("API_KEY", "ACCESS_TOKEN", "PASSWORD", "SECRET", "SSH_AUTH_SOCK")}
    for key in ("SUDO_ASKPASS", "SSH_ASKPASS", "GIT_ASKPASS"):
        env.pop(key, None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["SSH_ASKPASS_REQUIRE"] = "never"
    return env


def _host_helper(request, mode):
    python = Path(sys.executable)
    if os.name == "nt" and python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    stamp = request["cwd_identity"]
    payload = [request["cwd"], stamp["device"], stamp["inode"], request["argv"]]
    return [str(python), "-I", "-S", str(Path(__file__).with_name("host_terminal.py")), mode,
            json.dumps(payload, ensure_ascii=True)]


def _open_host_terminal(request):
    from runtime_paths import external_process_context
    args = _host_helper(request, "--terminal")
    options = {}
    if sys.platform == "win32":
        options["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    elif sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise ValueError("An active desktop session is required for the administrator terminal.")
        # Use system terminal emulators and their direct argv execution form.
        terminals = (("/usr/bin/konsole", "--separate", "-e"), ("/usr/bin/gnome-terminal", "--"),
                     ("/usr/bin/xfce4-terminal", "--disable-server", "-x"),
                     ("/usr/bin/x-terminal-emulator", "-e"), ("/usr/bin/xterm", "-e"))
        prefix = next((cmd for cmd in terminals if os.access(cmd[0], os.X_OK)), None)
        if not prefix:
            raise ValueError("A supported system terminal is required for administrator requests.")
        args = [*prefix, *args]
        options.update(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       start_new_session=True)
    else:
        raise ValueError("Administrator requests require a Linux or Windows system terminal.")
    with external_process_context():
        process = subprocess.Popen(args, cwd=request["cwd"], close_fds=True, **options)
    # Wait outside the GUI thread without retaining a handle or channel into
    # the operator's terminal. Some terminal launchers exit as soon as it opens.
    try:
        code = process.wait(timeout=.25)
    except subprocess.TimeoutExpired:
        threading.Thread(target=process.wait, daemon=True).start()
    else:
        if code:
            raise ValueError(f"The system terminal could not start (exit {code}).")
    return {"status": "handed_off", "kind": "host_command", "administrator": True,
            "message": "Administrator request sent to the system terminal for your confirmation. Command output and exit status stay in that terminal."}


def _windows_job(process):
    """Assign a waiting Windows helper and return a handle for subtree cleanup."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.AssignProcessToJobObject(handle, int(process._handle)):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel.CloseHandle(handle)
        raise error
    return kernel, handle


def _stop_host(process, job):
    if job is not None:
        kernel, handle = job
        kernel.TerminateJobObject(handle, 1)
    elif os.name != "nt":
        # An exited parent can still have a child holding the output pipe.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:  # Assignment failed while the helper was waiting.
        process.kill()
    process.wait(timeout=3)


def _host_output(stream, messages, finished):
    """Read pipes on POSIX and Windows, with bounded backpressure and cleanup."""
    try:
        while not finished.is_set():
            chunk = stream.read(8192)
            while not finished.is_set():
                try:
                    messages.put(chunk, timeout=.05)
                    break
                except queue.Full:
                    continue
            if not chunk:
                return
    except (OSError, ValueError):
        if not finished.is_set():
            # EOF is also signaled independently by the worker terminating.
            return


def _run_host(request, stop, on_output, *, agent=False):
    from runtime_paths import external_process_context
    from workspace_tools import execute_workspace_tool
    arguments = {key: request[key] for key in ("argv", "cwd", "timeout_seconds", "administrator")}
    approved = execute_workspace_tool("host_run_command", arguments, request)["request"]
    if approved != request:
        raise ValueError("The approved computer command or working directory changed. Review a fresh request.")
    if is_cancelled(stop):
        return {"status": "cancelled", "message": "Command cancelled before startup."}
    if request["administrator"]:
        return _open_host_terminal(request)
    if os.name == "nt":
        import ctypes
        elevated = bool(ctypes.windll.shell32.IsUserAnAdmin())
    else:
        elevated = os.geteuid() == 0
    if elevated:
        raise ValueError("Open DREN as a standard user to run a Chat command. Use a separate system terminal for administrator access.")

    windows = sys.platform == "win32"
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if windows else {"start_new_session": True}
    started = time.monotonic()
    with external_process_context():
        process = subprocess.Popen(_host_helper(request, "--run"), cwd=request["cwd"], env=_host_environment(agent=agent),
                                   stdin=subprocess.PIPE if windows else subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, bufsize=0, close_fds=True, **options)
    job = reader = None
    finished = threading.Event()
    messages = queue.Queue(maxsize=4)
    output = bytearray()
    total, status = 0, "completed"
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    try:
        if windows:
            job = _windows_job(process)
            process.stdin.write(b"Y")
            process.stdin.close()
        if callable(getattr(on_output, "started", None)):
            on_output.started(request["argv"])
        reader = threading.Thread(target=_host_output, args=(process.stdout, messages, finished), daemon=True)
        reader.start()
        eof = False
        while not eof or process.poll() is None:
            if is_cancelled(stop) or time.monotonic()-started >= request["timeout_seconds"]:
                status = "cancelled" if is_cancelled(stop) else "timed_out"
                break
            try:
                chunk = messages.get(timeout=.05)
            except queue.Empty:
                if not reader.is_alive():
                    eof = True
                continue
            if not chunk:
                eof = True
                continue
            accepted = chunk[:max(0, MAX_OUTPUT_BYTES-total)]
            total += len(chunk)
            output.extend(accepted)
            del output[:max(0, len(output)-RESULT_OUTPUT_BYTES)]
            text = decoder.decode(accepted)
            if text and on_output:
                on_output(text)
            if total > MAX_OUTPUT_BYTES:
                status = "output_limit"
                break
        tail = decoder.decode(b"", final=True)
        if tail and on_output:
            on_output(tail)
    finally:
        finished.set()
        try:
            _stop_host(process, job)
        finally:
            if job:
                job[0].CloseHandle(job[1])
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            process.stdout.close()
            if reader:
                reader.join(timeout=.3)
    if status == "completed" and process.returncode:
        status = "failed"
    return _bounded_command_result({"status": status, "kind": "host_command", "administrator": False,
            "argv": request["argv"], "cwd": request["cwd"], "returncode": process.returncode,
            "output": bytes(output).decode("utf-8", "replace"), "output_bytes": total,
            "output_truncated": total > RESULT_OUTPUT_BYTES, "seconds": round(time.monotonic()-started, 3)})


def execute_approved_action(request, cancelled, on_output=None, *, agent=False):
    """Called by the GUI permission controller only after explicit approval.

    The controller must also bind workspace_id to its still-selected workspace.
    Live output receives text chunks; result output is a bounded tail.
    """
    request = copy.deepcopy(request)
    root = _validate_request(request)
    if is_cancelled(cancelled):
        return {"status": "cancelled", "message": "Action cancelled before execution."}
    try:
        if request["kind"] == "host_command":
            if agent and request.get("administrator"):
                raise ValueError("Run commands cannot elevate privileges.")
            return _run_host(request, cancelled, on_output, agent=agent)
        if request["kind"] == "write_file":
            return _write_approved(request, root, cancelled)
        return _run_approved(request, root, cancelled, on_output)
    except InterruptedError as error:
        return {"status": "cancelled", "message": str(error)}
