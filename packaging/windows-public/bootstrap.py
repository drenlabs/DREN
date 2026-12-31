# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Create the per-folder Windows virtual environment, check it and run DREN."""
from pathlib import Path
import os
import subprocess
import sys
import sysconfig


ROOT = Path(__file__).resolve().parent
APP = ROOT / 'app'
REQUIREMENTS = APP / 'requirements.txt'
ENV = ROOT / '.venv'
PYTHON = ENV / 'Scripts/python.exe'
WINDOWED = ENV / 'Scripts/pythonw.exe'

# Run this probe in the target interpreter, including on the initial launch.
CHECK = """
from importlib.metadata import version
from pathlib import Path
import sys
from PySide6 import QtCore, QtWidgets, QtNetwork, QtWebEngineCore, QtPdf
from PIL import Image
if sys.prefix == sys.base_prefix:
    sys.exit('A virtual environment is required.')
for line in Path(sys.argv[1]).read_text(encoding='utf-8').splitlines():
    package = line.split('#', 1)[0].strip()
    if package:
        name, pin = package.split('==')
        if version(name) != pin:
            sys.exit('Wrong dependency version: ' + name)
"""


def check():
    return subprocess.run(
        [PYTHON, '-I', '-B', '-c', CHECK, REQUIREMENTS],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace',
    )


def prepare():
    if (sys.implementation.name != 'cpython' or not (3, 11) <= sys.version_info[:2] < (3, 15)
            or sysconfig.get_platform() != 'win-amd64' or sysconfig.get_config_var('Py_GIL_DISABLED')):
        raise RuntimeError('Use standard 64-bit Windows CPython 3.11 through 3.14.')
    if not all(path.is_file() for path in (APP / 'app.py', REQUIREMENTS, ROOT / 'launch.pyw')):
        raise RuntimeError('Extract the complete DREN ZIP before opening DREN.cmd.')
    if ENV.is_symlink() or (ENV.exists() and not (ENV / 'pyvenv.cfg').is_file()):
        raise RuntimeError('Extract the ZIP into a new, writable folder.')
    if not PYTHON.is_file():
        print('Setting up DREN in this folder...', flush=True)
        subprocess.run([sys.executable, '-I', '-B', '-m', 'venv', ENV], check=True)
    if not WINDOWED.is_file():
        raise RuntimeError('Missing pythonw.exe. Install standard Windows CPython and extract DREN again.')
    if check().returncode:
        print('Downloading the desktop libraries from PyPI. Keep this window open.', flush=True)
        env = dict(os.environ, PIP_CONFIG_FILE=os.devnull)
        subprocess.run([
            PYTHON, '-I', '-B', '-m', 'pip', '--isolated', '--disable-pip-version-check',
            '--require-virtualenv', 'install', '--index-url', 'https://pypi.org/simple',
            '--only-binary=:all:', '-r', REQUIREMENTS
        ], check=True, env=env)
        probe = check()
        if probe.returncode:
            raise RuntimeError('Python could not load the desktop libraries.\n' + probe.stdout)


def main(args):
    prepare()
    debug = args[:1] == ['--debug']
    if debug:
        return subprocess.call([PYTHON, '-I', '-B', ROOT / 'launch.pyw', *args[1:]], cwd=APP)
    subprocess.Popen([WINDOWED, '-I', '-B', ROOT / 'launch.pyw', *args], cwd=APP)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'DREN could not start. {exc}', file=sys.stderr)
        sys.exit(1)
