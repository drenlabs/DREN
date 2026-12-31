# SPDX-License-Identifier: GPL-3.0-only
"""One explicitly requested system package. Authentication stays with PackageKit."""
import os
import re
import sys
import threading
from time import monotonic

from lab_tools import definition, string


PACKAGE_TOOL_NAMES = frozenset({"install_package"})
PACKAGE_TOOL_DEFINITIONS = (definition(
    "install_package", "Install system packages", "Workspace",
    "Check a Linux package or request its system-wide installation from a configured repository. "
    "Use action=install only when the user explicitly asks to install that exact package. "
    "DREN shows the user a review. The system handles authentication. Never ask for a password in chat.",
    {"package": string("Package", "One exact package name, without flags, paths or URLs.",
                       minLength=1, maxLength=96),
     "action": string("Action", "Check availability or request installation.",
                      enum=["check", "install"], default="check")},
    ("package",), confirm=True),)

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+.-]{0,95}")
# This gate checks an existing model proposal against the actual user turn.
# It never starts a transaction, interprets a command or reads a tool result.
_INSTALL = re.compile(
    r"(?:(?:hey|hi)[, ]+)?(?:please +)?(?:(?:can|could|will|would) +(?:you|u) +(?:please +)?)?"
    r"(?:download +(?:and|&) +)?install +(?:the +)?(?:(?:tool|package) +)?"
    r"(?P<quote>[`'\"]?)(?P<package>[a-z0-9][a-z0-9_+.-]{0,95}?)(?P=quote)"
    r"(?: +(?:package|tool))?(?: +for +me)?(?: +on +(?:this|my|the) +(?:pc|computer|laptop|machine|system))?"
    r"(?: +please)?[.!?]?", re.I | re.ASCII)


def requested_package(user_request):
    if not isinstance(user_request, str) or len(user_request) > 512 or len(user_request.splitlines()) != 1:
        return None
    match = _INSTALL.fullmatch(user_request.strip())
    # "Install the requested tool" is a worker handoff, not an exact name.
    # A quoted identifier can disambiguate a real package with such a name.
    if match and not match["quote"] and match["package"].lower() in {
        "a", "an", "the", "it", "this", "that", "them", "one", "some", "something", "anything",
        "tool", "package", "requested", "selected", "above", "same", "please",
    }:
        return None
    return match["package"] if match else None


def validate_package_request(arguments, user_request):
    """Preflight for the review UI. Rechecked when the worker executes."""
    if not isinstance(arguments, dict) or set(arguments) - {"action", "package"}:
        raise ValueError("Specify one package name and an optional action.")
    package = arguments.get("package")
    action = arguments.get("action", "check")
    if (not isinstance(package, str) or not _NAME.fullmatch(package)
            or ".." in package or package.endswith(".") or package.lower().endswith((".rpm", ".deb"))):
        raise ValueError("Use one exact repository package name without paths, URLs or options.")
    if action not in ("check", "install"):
        raise ValueError("Choose check or install.")
    if action == "install":
        if requested_package(user_request) != package:
            raise ValueError("Ask directly to install one exact package, for example “Install curl”.")
    return action, package


def _bindings():
    if sys.platform != "linux":
        return None
    try:
        import gi
        gi.require_version("PackageKitGlib", "1.0")
        from gi.repository import Gio, GLib, PackageKitGlib
        return PackageKitGlib, Gio, GLib
    except (ImportError, OSError, ValueError, RuntimeError):
        return None


def package_kit_available():
    """Local capability check. Do not contact the system service from the UI."""
    return _bindings() is not None and os.geteuid() != 0


_MESSAGES = {
    "installed": "Installation finished. PackageKit verified the package is installed.",
    "already_installed": "The package is already installed.",
    "available": "The package is available from a configured repository.",
    "not_found": "No exact package matched in the configured repositories.",
    "unavailable": "This needs a Linux desktop with PackageKit and a standard user account.",
    "denied": "The system declined authorization. Do not send a password in chat.",
    "cancelled": "Stopped waiting for PackageKit. Check the package status before retrying.",
    "failed": "PackageKit could not complete the request. Check the system software manager.",
    "unconfirmed": "Installation could not be verified. Check the system software manager before retrying.",
}


def package_failed(name, result):
    return name == "install_package" and result.get("status") not in ("available", "installed", "already_installed")


class _Stop(Exception):
    """Only these local status codes may reach the tool result."""


def _packages(result, pk, *, resolving):
    error = result.get_error_code()
    code = error.get_code() if error else None
    if (result.get_exit_code() in (pk.ExitEnum.CANCELLED, pk.ExitEnum.CANCELLED_PRIORITY)
            or code in (pk.ErrorEnum.TRANSACTION_CANCELLED, pk.ErrorEnum.CANCELLED_PRIORITY)):
        raise _Stop("cancelled")
    if code == pk.ErrorEnum.NOT_AUTHORIZED:
        raise _Stop("denied")
    if resolving and code in (pk.ErrorEnum.PACKAGE_NOT_FOUND, pk.ErrorEnum.PACKAGE_NOT_INSTALLED):
        return []
    if code is not None or result.get_exit_code() != pk.ExitEnum.SUCCESS:
        raise _Stop("failed")
    return result.get_package_array()


def _transaction(pk, cancel, event, package, install):
    """Run only in the existing tool worker. No terminal, shell or model-supplied package IDs."""
    client = pk.Client.new()
    client.set_interactive(False)

    def call(flags, item, *, resolving=False):
        if cancel.is_cancelled() or (event is not None and event.is_set()):
            raise _Stop("cancelled")
        # The GI signature requires a progress callback. Discard all raw data.
        method = client.resolve if resolving else client.install_packages
        result = method(flags, [item], cancel, lambda *_: None, None)
        return _packages(result, pk, resolving=resolving)

    # PackageKit takes bitfields, not the integer value of the individual enum.
    filters = (1 << pk.FilterEnum.ARCH) | (1 << pk.FilterEnum.NOT_SOURCE)

    def installed():
        rows = call(filters | (1 << pk.FilterEnum.INSTALLED), package, resolving=True)
        return any(row.get_name() == package and row.get_info() == pk.InfoEnum.INSTALLED for row in rows)

    if installed():
        return "already_installed"
    available = filters | (1 << pk.FilterEnum.NEWEST) | (1 << pk.FilterEnum.NOT_INSTALLED)
    rows = call(available, package, resolving=True)
    matches = {row.get_id() for row in rows
               if row.get_name() == package and row.get_info() == pk.InfoEnum.AVAILABLE}
    if not matches:
        return "not_found"
    if not install:
        return "available"
    if len(matches) != 1:
        return "failed"
    package_id = matches.pop()
    parts = package_id.split(";")
    if len(parts) != 4 or parts[0] != package or not all(parts) or parts[2] in ("src", "nosrc", "source"):
        return "failed"

    trusted = 1 << pk.TransactionFlagEnum.ONLY_TRUSTED
    plan = call(trusted | (1 << pk.TransactionFlagEnum.SIMULATE), package_id)
    planned = (getattr(pk.InfoEnum, "INSTALL", pk.InfoEnum.INSTALLING), pk.InfoEnum.INSTALLING)
    if not any(row.get_id() == package_id and row.get_info() in planned for row in plan):
        return "failed"
    if any(row.get_info() not in planned for row in plan):
        return "failed"  # A replacement or upgrade is outside this approval.
    client.set_interactive(True)
    call(trusted, package_id)
    client.set_interactive(False)
    return "installed" if installed() else "unconfirmed"


def execute_package_tool(name, arguments, context):
    if name not in PACKAGE_TOOL_NAMES or context.get("package_grant") is not True:
        raise ValueError("Enable Install system packages in Full access for this conversation.")
    action, package = validate_package_request(arguments, context.get("user_request"))
    if action == "install" and context.get("package_approved") != package:
        raise ValueError("Review this package in DREN before installing it.")

    def receipt(status):
        return {"package": package, "status": status, "message": _MESSAGES[status]}

    event = context.get("_cancel_event")
    if event is not None and event.is_set():
        return receipt("cancelled")
    bindings = _bindings()
    if not bindings or os.geteuid() == 0:
        return receipt("unavailable")
    pk, gio, glib = bindings
    cancel = gio.Cancellable.new()
    done = threading.Event()
    deadline = monotonic() + (300 if action == "install" else 60)

    def watch():
        while not done.wait(0.1):
            if monotonic() >= deadline or (event is not None and event.is_set()):
                cancel.cancel()
                return

    watcher = threading.Thread(target=watch, daemon=True, name="DREN PackageKit cancellation")
    watcher.start()
    try:
        status = _transaction(pk, cancel, event, package, action == "install")
    except _Stop as error:
        status = error.args[0]
    except (glib.Error, RuntimeError, OSError, ValueError, TypeError, AttributeError):
        # A system error can contain repository URLs, proxy details or other local data.
        status = "failed"
    finally:
        done.set()
        watcher.join()
    if cancel.is_cancelled() or (event is not None and event.is_set()):
        status = "cancelled"
    return receipt(status)
