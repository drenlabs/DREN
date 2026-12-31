# SPDX-License-Identifier: GPL-3.0-only
"""Private stdlib-only helper. The terminal session never connects to the chat."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _windows_binary(argv):
    name = argv[0]
    # Windows searches the calling application's directory for executables. Resolve
    # an explicit working-directory path here, and never let CreateProcess invoke
    # a batch file through an implicit command interpreter.
    candidate = shutil.which(name)
    if not candidate or Path(candidate).suffix.lower() not in (".exe", ".com"):
        raise ValueError("Choose a Windows executable. For shell built-ins or scripts, request the interpreter and its arguments explicitly.")
    return os.path.abspath(candidate)


def run_current(argv):
    if sys.platform == "win32":
        # The parent attaches this trusted helper to a Windows job before
        # authorizing the child to start. Child processes inherit that job.
        if sys.stdin.buffer.read(1) != b"Y":
            return 1
        return subprocess.call(argv, executable=_windows_binary(argv), stdin=subprocess.DEVNULL)
    if sys.platform.startswith("linux"):
        # Prevent this noninteractive request from acquiring setuid capabilities.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
    os.execvp(argv[0], argv)


def elevated_terminal(argv):
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("Open the administrator request in an interactive system terminal.")
    print("DREN administrator request")
    print("Directory:", json.dumps(os.getcwd(), ensure_ascii=True))
    print("Exact arguments:", json.dumps(argv, ensure_ascii=True))
    print("This terminal belongs to you. DREN cannot read its input or output.")
    if input("Type RUN to start this command, or press Enter to cancel: ") != "RUN":
        return 1
    if sys.platform == "win32":
        from ctypes import wintypes
        launch = ctypes.windll.shell32.ShellExecuteW
        launch.argtypes = (wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                           wintypes.LPCWSTR, ctypes.c_int)
        launch.restype = ctypes.c_void_p
        result = launch(None, "runas", _windows_binary(argv), subprocess.list2cmdline(argv[1:]), os.getcwd(), 1)
        if not result or result <= 32:
            raise OSError("Windows declined or could not start the administrator request.")
        return 0
    if not os.access("/usr/bin/sudo", os.X_OK):
        raise ValueError("The sudo command is unavailable in this terminal.")
    return subprocess.call(["/usr/bin/sudo", "--", *argv])


def main(argv):
    if len(argv) != 3 or argv[1] not in ("--run", "--terminal"):
        return 2
    terminal = argv[1] == "--terminal"
    try:
        cwd, device, inode, command = json.loads(argv[2])
        here = os.stat(".")
        if os.path.normcase(os.getcwd()) != os.path.normcase(cwd) or (here.st_dev, here.st_ino) != (device, inode):
            raise ValueError("The reviewed working directory changed before startup.")
        if not terminal:
            return run_current(command)
        return elevated_terminal(command)
    except (ValueError, OSError, KeyboardInterrupt, EOFError) as error:
        print(str(error), file=sys.stderr)
        return 1
    finally:
        if terminal and sys.stdin.isatty() and sys.stdout.isatty():
            try:
                input("Press Enter to close this terminal. ")
            except (KeyboardInterrupt, EOFError):
                pass


if __name__ == "__main__":
    sys.exit(main(sys.argv))
