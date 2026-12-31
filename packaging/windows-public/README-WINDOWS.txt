DREN for Windows x64
Public beta

Install standard 64-bit CPython 3.11 through 3.14 with pip and the Python
launcher. Download Python from https://www.python.org/downloads/windows/
if you need it. Free-threaded builds are unsupported.

1. Extract the full ZIP into a short, writable path under your user account.
2. Open DREN.cmd. The first run creates .venv here and downloads pinned
   desktop libraries from PyPI. Keep the setup window open until it finishes.
3. Reopen DREN.cmd for later launches. Keep the entire folder together.

To update, close DREN and extract the new release to a fresh folder.
Your application profile is separate from the program files.

Trouble starting
- Use DREN-debug.cmd to view startup errors.
- A startup log may be available at
  %LOCALAPPDATA%\DREN\ModelInsightsPublic\logs\startup.log
- If you moved the folder or removed that Python interpreter, install a
  supported Python, extract into a fresh folder and run DREN.cmd again.
- This preview is unsigned. If your system blocks the script, record the
  message and report it. Keep your system protections enabled.

No models, accounts or training runtimes are bundled. DREN Live desktop
sharing is unavailable on Windows in this release.
