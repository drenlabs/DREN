# SPDX-License-Identifier: GPL-3.0-only
"""Build a Finder bundle, and install its private Python runtime on a Mac."""
import argparse
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile

BUNDLE_ID = "org.local.dren.modelinsights.public"
MIN_SYSTEM = "13.0"

# Use the destination interpreter with just the staged source and pinned wheels.
CHECK_DESKTOP = """
import sys
from PySide6 import QtWidgets, QtPdf, QtWebEngineWidgets
from PySide6.QtCore import QMicrophonePermission
from PySide6.QtMultimedia import QMediaCaptureSession, QScreenCapture, QVideoSink
from PIL import Image
sys.path.insert(0, sys.argv[1])
import app
if app.VERSION != sys.argv[2]:
    raise SystemExit('DREN version does not match its Finder bundle.')
"""


def write_bundle(bundle, source, version):
    """The release builder places its checked public source tree in Resources/app."""
    contents = bundle / "Contents"
    resources = contents / "Resources"
    resources.mkdir(parents=True, exist_ok=True)
    executable = contents / "MacOS" / "DREN"
    executable.parent.mkdir(exist_ok=True)
    shutil.copyfile(source / "packaging/macos/DREN", executable)
    executable.chmod(0o755)
    icons = bytearray()
    for tag, size in ((b"icp4", 16), (b"icp5", 32), (b"icp6", 64),
                      (b"ic07", 128), (b"ic08", 256), (b"ic09", 512)):
        png = (source / "assets" / f"icon-{size}.png").read_bytes()
        icons.extend(tag + struct.pack(">I", len(png) + 8) + png)
    (resources / "DREN.icns").write_bytes(b"icns" + struct.pack(">I", len(icons) + 8) + icons)
    info = {"CFBundleIdentifier": BUNDLE_ID, "CFBundlePackageType": "APPL",
            "CFBundleName": "DREN", "CFBundleDisplayName": "DREN Public",
            "CFBundleExecutable": "DREN", "CFBundleIconFile": "DREN.icns",
            "CFBundleShortVersionString": version, "CFBundleVersion": version,
            "LSMinimumSystemVersion": MIN_SYSTEM,
            "NSMicrophoneUsageDescription": "Transcribe spoken instructions when you enable the DREN Live microphone.",
            "NSHighResolutionCapable": True, "LSApplicationCategoryType": "public.app-category.developer-tools"}
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))


def _bundle_version(bundle):
    contents = bundle / "Contents"
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    version = info.get("CFBundleVersion", "")
    if (info.get("CFBundleIdentifier") != BUNDLE_ID or info.get("CFBundleExecutable") != "DREN"
            or not isinstance(version, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version)
            or not (contents / "MacOS/DREN").is_file()):
        raise ValueError("Select the DREN bundle from the release download.")
    return version


def install_bundle(bundle):
    version = _bundle_version(bundle)
    if not os.access(bundle / "Contents/MacOS/DREN", os.X_OK):
        raise ValueError("Extract the full DREN ZIP with executable permissions and retry.")
    apps = Path.home() / "Applications"
    target = apps / "DREN Public.app"
    apps.mkdir(parents=True, exist_ok=True)
    support = Path.home() / "Library/Application Support/DREN/ModelInsightsPublic"
    receipt = support / "desktop-python"
    if target.is_symlink():
        raise ValueError(f"Choose a different location for the existing link at {target}.")
    original = None
    if target.exists():
        original = target.lstat()
        legacy = target / "Contents/Resources/desktop-python"
        # The same kit can repair a missing external receipt after a runtime reset.
        source = target / "Contents/Resources/app/packaging/macos/DREN"
        if not (receipt.is_file() or legacy.is_file() or
                (source.is_file() and source.read_bytes() == (target / "Contents/MacOS/DREN").read_bytes())):
            raise ValueError(f"An existing application already occupies {target}.")
        _bundle_version(target)
    runtimes = support / "desktop-runtimes"
    runtimes.mkdir(parents=True, exist_ok=True)
    # venv scripts contain absolute paths, so build the runtime at its permanent location.
    runtime = Path(tempfile.mkdtemp(prefix=version + "-", dir=runtimes))
    python = runtime / "bin/python"
    # Do not discard the last working copy if even a rollback rename fails.
    staging = previous = None
    published = False
    try:
        staging = Path(tempfile.mkdtemp(prefix=".dren-install-", dir=apps))
        staged = staging / "DREN.app"
        previous = staging / "previous.app"
        shutil.copytree(bundle, staged)
        app = staged / "Contents/Resources/app"
        subprocess.run([sys.executable, "-I", "-m", "venv", str(runtime)], check=True)
        subprocess.run([str(python), "-I", "-m", "pip", "--disable-pip-version-check", "install",
                        "--only-binary=:all:", "-r", str(app / "requirements.txt")], check=True)
        subprocess.run([str(python), "-I", "-B", "-c", CHECK_DESKTOP, str(app), version], check=True)
        pending = runtime / "desktop-python"
        pending.write_text(str(python) + "\n", encoding="utf-8")
        # Another installer or Finder may have replaced the target during pip.
        changed = target.exists() if original is None else not target.exists() or not os.path.samestat(target.lstat(), original)
        if target.is_symlink() or changed:
            raise ValueError("The Applications folder changed during installation. Retry with DREN closed.")
        if original is not None:
            target.rename(previous)
        try:
            staged.rename(target)
            pending.replace(receipt)
            published = True
        except BaseException:
            if not staged.exists() and target.exists():
                target.rename(staged)
            if previous.exists():
                previous.rename(target)
            raise
    finally:
        if not published:
            shutil.rmtree(runtime, ignore_errors=True)
        if staging and (published or not previous.exists()):
            shutil.rmtree(staging, ignore_errors=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.exit(1, "Run this installer on macOS.\n")
    if int(platform.mac_ver()[0].split(".")[0]) < 13:
        parser.exit(1, f"The desktop wheels require macOS {MIN_SYSTEM} or later.\n")
    print(f"Preparing DREN with {sys.executable} ({platform.machine()}). Quit DREN before upgrading.", flush=True)
    try:
        installed = install_bundle(args.bundle.resolve())
    except (ValueError, OSError, plistlib.InvalidFileException, subprocess.CalledProcessError) as error:
        parser.exit(1, f"DREN installation failed. Check the messages above and retry.\n{error}\n")
    print(f"Installed {installed}")
    if not args.no_open:
        subprocess.run(["/usr/bin/open", str(installed)], check=True)
