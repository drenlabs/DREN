#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
set -eu
cd -- "$(dirname -- "$0")"
if [ "$(uname -s)" != Linux ]; then
    echo 'This installer is for Linux. Use the Windows or macOS download for other systems.' >&2
    exit 1
fi
case "${1-}" in
    ''|--live) ;;
    *) echo 'Usage: ./install-linux.sh [--live]' >&2; exit 2 ;;
esac
if [ "$#" -gt 1 ]; then echo 'Usage: ./install-linux.sh [--live]' >&2; exit 2; fi
PYTHON=${DREN_SETUP_PYTHON:-python3}
unset PYTHONHOME PYTHONPATH
"$PYTHON" -I -B -c '
import sys, sysconfig, venv
if (sys.implementation.name != "cpython" or not (3,11) <= sys.version_info[:2] < (3,15)
        or sysconfig.get_config_var("Py_GIL_DISABLED")):
    sys.exit("Use standard CPython 3.11–3.14 with venv and pip.")
'
if [ -L .venv ] || { [ -d .venv ] && [ ! -f .venv/pyvenv.cfg ]; }; then
    echo 'Please extract DREN into its own writable folder.' >&2
    exit 1
fi
if [ "${1-}" = --live ]; then
    "$PYTHON" -I -B -c '
import sys
try:
    import gi
    gi.require_version("Gst", "1.0")
    gi.require_version("GstVideo", "1.0")
    from gi.repository import Gio, GLib, Gst, GstVideo
    Gst.init(None)
    missing = [name for name in ("pipewiresrc", "videoconvert", "appsink") if not Gst.ElementFactory.find(name)]
    if missing:
        sys.exit("Install GStreamer plugins for " + ", ".join(missing) + " or rerun without --live.")
except (ImportError, ValueError):
    sys.exit("Install system PyGObject and GStreamer video bindings or rerun without --live.")
'
fi
"$PYTHON" -I -B -m venv .venv
.venv/bin/python -I -B -m pip --disable-pip-version-check --require-virtualenv install --only-binary=:all: --index-url https://pypi.org/simple -r requirements.txt
if [ "${1-}" = --live ]; then
    # Enable the host desktop bindings only after installing the pinned Qt wheels.
    "$PYTHON" -I -B -m venv --system-site-packages --without-pip .venv
    .venv/bin/python -B -s -c 'import live_desktop; live_desktop._libraries()'
fi
.venv/bin/python -B -s install.py
echo 'Open DREN (Public Beta) or run ./run-linux.sh. Keep this folder in place.'
