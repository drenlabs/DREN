#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ ! -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    echo 'Run ./install-linux.sh first, or run app.py with an environment containing requirements.txt.' >&2
    exit 1
fi
exec "$SCRIPT_DIR/.venv/bin/python" -B -s "$SCRIPT_DIR/app.py" "$@"
