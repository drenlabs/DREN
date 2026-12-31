#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Install DREN Model Insights into the current user's native desktop launcher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import uuid

from PIL import Image

ROOT = Path(__file__).resolve().parent
HOME = Path.home()
APP_ID = "org.local.dren.modelinsights.public"
APP_ROOT = Path(os.environ.get("XDG_DATA_HOME", HOME/".local/share"))/"dren-public"
VERSION = "2.68.46"
DEST = APP_ROOT/"releases"/VERSION
FILES = runpy.run_path(str(ROOT/"packaging/public_files.py"))["REQUIRED_FILES"]


def build_icons(source, assets):
    assets.mkdir(exist_ok=True)
    with Image.open(source) as animation:
        animation.seek(0)
        frame = animation.convert("RGBA")
        frame.save(assets/"logo.png")
        frame.save(assets/"logo.ico", format="ICO", sizes=[(size, size) for size in (16, 24, 32, 48, 64, 128, 256)])
        for size in (16, 24, 32, 48, 64, 128, 256, 512):
            icon = frame.copy()
            icon.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            canvas.alpha_composite(icon, ((size-icon.width)//2, (size-icon.height)//2))
            canvas.save(assets/f"icon-{size}.png")
        source_path = source.resolve()
        source_label = str(source_path.relative_to(ROOT)) if source_path.is_relative_to(ROOT) else str(source_path)
        metadata = {"source": source_label, "source_frame": 0, "source_size": list(frame.size),
                    "transform": "RGBA conversion; alpha preserved; aspect-preserving icon downscales"}
        (assets/"icon-source.json").write_text(json.dumps(metadata, indent=2)+"\n")


def atomic_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name+".installing-"+uuid.uuid4().hex)
    try:
        shutil.copy2(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def refresh_desktop(desktop):
    """Cache refreshes are optional: a failed hook must not strand an install."""
    commands = (
        ("update-desktop-database", str(desktop.parent)),
        ("gtk-update-icon-cache", "-f", "-t", str(APP_ROOT.parent/"icons/hicolor")),
        ("kbuildsycoca6", "--noincremental"),
    )
    for command in commands:
        if shutil.which(command[0]):
            try:
                subprocess.run(command, check=True, timeout=30)
            except (OSError, subprocess.SubprocessError) as error:
                print("Installed; desktop cache refresh failed (retry installation or sign in again): "
                      + str(error), file=sys.stderr)


def publish_install(staged_root, replacements, workspace):
    """Publish complete receipted trees, restoring the prior install on errors.

    Even a process interruption after a directory rename leaves a recognized,
    complete release which the next invocation can safely replace. Files outside
    the application tree are replaced atomically and never written in place.
    """
    existing_root = APP_ROOT.exists()
    staged_release = staged_root/DEST.relative_to(APP_ROOT)
    previous_release = workspace/"previous-release"
    snapshots = []
    published = []
    promoted = False
    moved_previous = False
    # Read all existing files before changing any of them. Never follow symlinks
    # in backups, so rollback restores a user's original launcher exactly.
    for index, (source, target) in enumerate(replacements):
        saved = workspace/("previous-file-"+str(index))
        exists = target.exists() or target.is_symlink()
        if exists:
            if target.is_dir() and not target.is_symlink():
                raise IsADirectoryError(str(target))
            shutil.copy2(target, saved, follow_symlinks=False)
        snapshots.append((source, target, saved if exists else None))
    if DEST.exists():
        backup = HOME/"Backups"/("dren-public-"+time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8])
        shutil.copytree(DEST, backup, symlinks=True)
    try:
        if existing_root:
            DEST.parent.mkdir(parents=True, exist_ok=True)
            if DEST.exists():
                DEST.replace(previous_release)
                moved_previous = True
            staged_release.replace(DEST)
        else:
            # The first visible root already has its installation receipt.
            staged_root.replace(APP_ROOT)
        promoted = True
        for source, target, saved in snapshots:
            atomic_copy(source, target)
            published.append((target, saved))
    except BaseException:
        for target, saved in reversed(published):
            if saved is None:
                target.unlink(missing_ok=True)
            else:
                saved.replace(target)
        if promoted:
            shutil.rmtree(DEST if existing_root else APP_ROOT)
        if moved_previous:
            previous_release.replace(DEST)
        raise


def desktop_exec(path, *arguments):
    """Quote the executable using Desktop Entry Exec's escaping rules."""
    executable = str(path).replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`").replace("$", "\\$")
    return '"' + executable + '"' + (" " + " ".join(arguments) if arguments else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-only", action="store_true")
    parser.add_argument("--icon-source", type=Path,
                        help="Logo image (defaults to the bundled DREN emblem)")
    parser.add_argument("--python", type=Path, default=Path(sys.executable),
                        help="Python used by the installed launcher (defaults to this interpreter)")
    args = parser.parse_args()
    bundled = ROOT/"assets"
    source = args.icon_source or bundled/"logo.png"
    if args.assets_only:
        build_icons(source, bundled)
        print("DREN desktop icons generated in " + str(ROOT/"assets"))
        return
    if sys.platform != "linux":
        raise SystemExit("This desktop installer is for Linux. On Windows extract the Windows ZIP and open DREN.cmd.")
    python = args.python.absolute()
    if not python.is_file():
        raise SystemExit("Python executable does not exist: " + str(python))
    if APP_ROOT.is_symlink() or (APP_ROOT.exists() and not (APP_ROOT/"installation.json").is_file()):
        raise SystemExit("An unrecognized application root already exists at " + str(APP_ROOT))
    if (APP_ROOT/"releases").is_symlink():
        raise SystemExit("Refusing to replace a linked releases directory.")
    if DEST.is_symlink() or (DEST.exists() and not (DEST/"installation.json").is_file()):
        raise SystemExit("An unrecognized installation already exists at " + str(DEST))
    if args.icon_source is None and all((bundled/f"icon-{size}.png").is_file() for size in (16, 24, 32, 48, 64, 128, 256, 512)):
        install_desktop(source, python, bundled)
        return
    with TemporaryDirectory(prefix="dren-icons-") as directory:
        icons = Path(directory)
        build_icons(source, icons)
        install_desktop(source, python, icons)


def install_desktop(icon_source, python, icons):
    # A fresh name also refreshes icons retained by a running Plasma task manager.
    icon_name = APP_ID + "-" + hashlib.sha256((icons/"logo.png").read_bytes()).hexdigest()[:12]
    launcher = HOME/".local/bin/dren-public"
    launcher_text = ('#!/bin/sh\nexec '+shlex.quote(str(python))+' -B -s '+shlex.quote(str(DEST/"app.py"))+' "$@"\n')
    desktop = APP_ROOT.parent/"applications"/(APP_ID+".desktop")
    desktop_text = ("\n".join([
        "[Desktop Entry]", "Type=Application", "Name=DREN (Public Beta)",
        "GenericName=Local AI Model Workbench",
        "Comment=Local AI chat, detailed QLoRA training, datasets, checkpoints and model insights",
        "Exec="+desktop_exec(launcher), "TryExec="+str(launcher), "Icon="+icon_name,
        "StartupWMClass="+APP_ID, "Terminal=false", "StartupNotify=true",
         "Categories=Development;", "Keywords=AI;Ollama;Qwen;GPU;VRAM;Models;Tensors;DREN;Training;LoRA;Datasets;Checkpoints;",
         "Actions=Chat;Live;FineTune;Experiments;", "",
         "[Desktop Action Chat]", "Name=Chat and context controls", "Exec="+desktop_exec(launcher, "--chat"), "",
         "[Desktop Action Live]", "Name=DREN Live", "Exec="+desktop_exec(launcher, "--live"), "",
         "[Desktop Action FineTune]", "Name=Fine-tune model", "Exec="+desktop_exec(launcher, "--fine-tune"), "",
         "[Desktop Action Experiments]", "Name=Experiments and training queue", "Exec="+desktop_exec(launcher, "--experiments"),
        "",]) )
    record = {"name": "DREN (Public Beta)", "version": VERSION, "project": str(ROOT), "installed_root": str(DEST),
              "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "desktop_file": str(desktop),
              "launcher": str(launcher), "icon_source": str(icon_source), "icon_frame": 0,
              "icon_name": icon_name, "python": str(python)}
    APP_ROOT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dren-install-", dir=APP_ROOT.parent) as temporary:
        workspace = Path(temporary)
        staged_root = workspace/"application"
        staged_release = staged_root/DEST.relative_to(APP_ROOT)
        staged_release.mkdir(parents=True)
        for name in FILES:
            source = ROOT/name
            if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(ROOT.resolve()):
                raise SystemExit(f"Missing or invalid package file {name}. Extract the entire archive and retry.")
            atomic_copy(source, staged_release/name)
        # Only the known desktop artwork may override the packaged defaults.
        for name in ("logo.png", "logo.ico", "icon-source.json", *(f"icon-{n}.png" for n in (16, 24, 32, 48, 64, 128, 256, 512))):
            source = icons/name
            if source.is_file() and not source.is_symlink():
                atomic_copy(source, staged_release/"assets"/name)
        receipt = workspace/"installation.json"
        receipt.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
        atomic_copy(receipt, staged_release/"installation.json")
        atomic_copy(receipt, staged_root/"installation.json")
        staged_launcher = workspace/"launcher"
        staged_launcher.write_text(launcher_text, encoding="utf-8")
        staged_launcher.chmod(0o755)
        staged_desktop = workspace/(APP_ID+".desktop")
        staged_desktop.write_text(desktop_text, encoding="utf-8")
        if shutil.which("desktop-file-validate"):
            subprocess.run(["desktop-file-validate", str(staged_desktop)], check=True)
        replacements = []
        for size in (16, 24, 32, 48, 64, 128, 256, 512):
            target = APP_ROOT.parent/f"icons/hicolor/{size}x{size}/apps/{icon_name}.png"
            replacements.append((icons/f"icon-{size}.png", target))
        replacements.extend(((staged_launcher, launcher), (staged_desktop, desktop),
                             (receipt, APP_ROOT/"installation.json")))
        publish_install(staged_root, replacements, workspace)
    refresh_desktop(desktop)
    print("Installed DREN (Public Beta) at " + str(launcher))


if __name__ == "__main__":
    main()
