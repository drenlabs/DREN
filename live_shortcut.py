# SPDX-License-Identifier: GPL-3.0-only
"""Optional KDE command shortcut for starting and ending DREN Live.

KGlobalAccel launches the stable desktop launcher even when DREN isn't open.
Only explicit enable/disable calls can change the shortcut.
"""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


SHORTCUT = "Ctrl+Shift+Space"
_KEY = 0x04000000 | 0x02000000 | 0x20  # Qt Control | Shift | Space
_COMPONENT = "org.local.dren.public.live.desktop"
_ACTION = [_COMPONENT, "_launch", "DREN Live", "Toggle DREN Live"]
_DEFAULT, _PRESENT, _NO_AUTOLOAD = 8, 2, 4


@dataclass(frozen=True)
class ShortcutState:
    enabled: bool
    message: str
    shortcut: str = ""


def _connect():
    if "KDE" not in os.environ.get("XDG_CURRENT_DESKTOP", "").upper().split(":"):
        raise RuntimeError("Global Live shortcuts require KDE Plasma.")
    try:
        from gi.repository import Gio, GLib
        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        raise RuntimeError("KDE shortcuts need PyGObject and a desktop session.") from exc

    def call(method, signature, *args):
        try:
            return bus.call_sync(
                "org.kde.kglobalaccel", "/kglobalaccel", "org.kde.KGlobalAccel",
                method, GLib.Variant(signature, args), None, Gio.DBusCallFlags.NO_AUTO_START,
                1600, None,
            ).unpack()
        except GLib.Error as exc:
            raise RuntimeError(f"KDE shortcut service unavailable. {exc.message}") from exc

    return call


def _entry(launcher):
    # Quoted desktop Exec syntax has two unescaping passes. Do not use a shell.
    if not launcher.is_absolute() or not str(launcher).isprintable():
        raise ValueError("Choose an absolute path to the installed DREN launcher.")
    escaped = "".join(("\\" if char in '"$\\`' else "") + char for char in str(launcher))
    escaped = escaped.replace("\\", "\\\\").replace("%", "%%")
    return (f"[Desktop Entry]\nType=Application\nName=DREN Live\n"
            f'Exec="{escaped}" --toggle-live\nIcon=org.local.dren.modelinsights.public\n'
            "Terminal=false\nStartupNotify=false\nX-KDE-StartupNotify=false\n"
            f"X-KDE-GlobalAccel-CommandShortcut=true\nX-KDE-Shortcuts={SHORTCUT}\n").encode()


def _keysets(result):
    # Qt serializes each QKeySequence as four integers with trailing zeroes.
    return {tuple(k for k in sequence if k) for sequence, in result if any(sequence)}


def _assigned(call):
    return _keysets(call("shortcutKeys", "(as)", _ACTION)[0])


def _owns_key(call):
    matches = call("globalShortcutsByKey", "((ai)(i))", ([_KEY],), (0,))[0]
    return len(matches) == 1 and matches[0][0] == _ACTION[1] and matches[0][2] == _COMPONENT


def _install_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish an executable desktop entry atomically, without overwriting a
    # competing installer or a user-created file.
    with NamedTemporaryFile(dir=path.parent) as file:
        file.write(content)
        file.flush()
        os.fchmod(file.fileno(), 0o700)
        os.link(file.name, path)


def _change(operation, launcher):
    call = _connect()
    launcher = Path(launcher) if launcher else Path.home() / ".local/bin/dren-public"
    content = _entry(launcher)
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    path = data / "kglobalaccel" / _COMPONENT
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.read_bytes() != content)):
        raise RuntimeError("The DREN Live shortcut file was customized. Review it in KDE Shortcuts.")
    exists = path.exists()
    keys = _assigned(call)
    if not exists:
        # KDE resolves application entries before standalone KGlobalAccel
        # commands. Never bind to an unrelated desktop entry of the same name.
        roots = [data, *map(Path, (os.getenv("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":"))]
        if keys or call("allActionsForComponent", "(as)", [_COMPONENT])[0] or any(
                (root / folder / _COMPONENT).exists() for root in roots for folder in ("applications", "kglobalaccel")):
            raise RuntimeError("A different KDE action already uses this shortcut name.")
    if keys and keys != {(_KEY,)}:
        raise RuntimeError("DREN Live has a custom shortcut. Manage it in KDE Shortcuts.")
    if operation == "disable":
        if exists:
            call("unregister", "(ss)", *_ACTION[:2])
            if _assigned(call):
                raise RuntimeError("KDE did not release the DREN Live shortcut.")
            path.unlink()
        return ShortcutState(False, "DREN Live shortcut disabled.")
    if exists and not os.access(path, os.X_OK):
        raise RuntimeError("The DREN Live shortcut file is not executable.")
    if keys:
        if not _owns_key(call):
            raise RuntimeError(f"Resolve the {SHORTCUT} conflict in KDE Shortcuts.")
        if not launcher.is_file() or not os.access(launcher, os.X_OK):
            raise RuntimeError("The DREN launcher is not executable.")
        return ShortcutState(True, f"{SHORTCUT} toggles DREN Live.", SHORTCUT)
    if operation == "status":
        return ShortcutState(False, "DREN Live shortcut disabled.")
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        raise RuntimeError("Install DREN before enabling the global shortcut.")
    if not call("globalShortcutAvailable", "((ai)s)", ([_KEY],), "")[0]:
        raise RuntimeError(f"{SHORTCUT} is already assigned in KDE. Your shortcut was left unchanged.")
    if not exists:
        _install_file(path, content)
    try:
        call("doRegister", "(as)", _ACTION)
        call("setShortcutKeys", "(asa(ai)u)", _ACTION, [([_KEY],)], _DEFAULT)
        call("setShortcutKeys", "(asa(ai)u)", _ACTION, [([_KEY],)], _PRESENT | _NO_AUTOLOAD)
        if _assigned(call) != {(_KEY,)} or not _owns_key(call):
            raise RuntimeError(f"KDE could not assign {SHORTCUT}.")
    except RuntimeError:
        # Drop only this registration. Leave all other shortcuts untouched.
        try:
            if exists:
                call("setShortcutKeys", "(asa(ai)u)", _ACTION, [], _PRESENT | _NO_AUTOLOAD)
            else:
                call("unregister", "(ss)", *_ACTION[:2])
        finally:
            if not exists:
                path.unlink(missing_ok=True)
        raise
    return ShortcutState(True, f"{SHORTCUT} toggles DREN Live.", SHORTCUT)


def status(launcher=None):
    """Read-only query. Never starts a service or launches DREN."""
    try:
        return _change("status", launcher)
    except (RuntimeError, OSError, ValueError) as exc:
        return ShortcutState(False, str(exc))


def enable(launcher=None):
    """Explicit request only. Raise if KDE cannot grant the requested key."""
    return _change("enable", launcher)


def disable(launcher=None):
    """Remove the matching DREN shortcut and unregister its launch action."""
    return _change("disable", launcher)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("status", "enable", "disable"))
    parser.add_argument("--launcher", type=Path)
    args = parser.parse_args()
    try:
        print(_change(args.operation, args.launcher).message)
    except (RuntimeError, OSError, ValueError) as error:
        raise SystemExit(str(error))
