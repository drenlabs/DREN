# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Windows entry point, with a local startup log when no console exists."""
from pathlib import Path
import ctypes
import os
import runpy
import sys
import traceback

ROOT = Path(__file__).resolve().parent
APP = ROOT/'app'
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
os.chdir(APP)
if sys.platform == 'win32':
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('org.local.dren.modelinsights.public')
if sys.stdout is None or sys.stderr is None:
    log_dir = Path(os.environ.get('LOCALAPPDATA', str(Path.home())))/'DREN'/'ModelInsightsPublic'/'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log = (log_dir/'startup.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = sys.stderr = log
try:
    runpy.run_path(str(APP/'app.py'), run_name='__main__')
except SystemExit:
    raise
except Exception:
    traceback.print_exc()
    if sys.platform == 'win32':
        ctypes.windll.user32.MessageBoxW(None,
            'DREN could not start. Open DREN-debug.cmd for details, or inspect the startup log in LocalAppData\\DREN\\ModelInsightsPublic\\logs.',
            'DREN startup error', 0x10)
    raise SystemExit(1)
