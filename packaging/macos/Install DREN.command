#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
set -eu
here=$(CDPATH= cd -P -- "$(/usr/bin/dirname "$0")" && pwd)
if [ "$(/usr/bin/uname -s)" != Darwin ]; then
    echo 'This installer runs on macOS.' >&2
    exit 1
fi
# Skip the Command Line Tools stub and unsupported / translated interpreters.
# A versioned Homebrew or python.org installation need not be linked as python3.
arm=$(/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null || echo 0)
try_python() {
    candidate=$1
    shift
    [ -x "$candidate" ] && [ "$candidate" != /usr/bin/python3 ] || return 0
    if "$candidate" -I -B -c '
import platform, sys, sysconfig, venv, ensurepip
ok = (sys.implementation.name == "cpython" and (3, 11) <= sys.version_info[:2] <= (3, 14)
      and sys.maxsize > 2**32 and not sysconfig.get_config_var("Py_GIL_DISABLED")
      and (sys.argv[1] != "1" or platform.machine() == "arm64"))
sys.exit(0 if ok else 1)' "$arm" 2>/dev/null; then
        exec "$candidate" -I -B "$here/DREN.app/Contents/Resources/app/packaging/macos_bundle.py" "$here/DREN.app" "$@"
    fi
}
if [ -n "${DREN_SETUP_PYTHON:-}" ]; then
    try_python "$DREN_SETUP_PYTHON" "$@"
    echo 'DREN_SETUP_PYTHON must point to a supported native Python executable.' >&2
    exit 1
fi
for candidate in /opt/homebrew/bin/python3 /usr/local/bin/python3 "$(command -v python3 || true)"; do
    try_python "$candidate" "$@"
done
for v in 3.14 3.13 3.12 3.11; do
    for candidate in "/Library/Frameworks/Python.framework/Versions/$v/bin/python$v" "/opt/homebrew/bin/python$v" "/usr/local/bin/python$v" "/opt/homebrew/opt/python@$v/bin/python$v"; do
        try_python "$candidate" "$@"
    done
done
echo 'Install standard CPython 3.11–3.14 from python.org or Homebrew, then retry. Apple silicon needs native arm64 Python.' >&2
exit 1
