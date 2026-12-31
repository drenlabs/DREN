#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build the public source and three desktop setup archives without vendoring runtimes."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import zipfile

from public_files import REQUIRED_FILES, APPLICATION_LICENSE
from macos_bundle import write_bundle

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.search(r'^VERSION = "([0-9.]+)"', (ROOT / 'app.py').read_text('utf-8'), re.M)[1]
TAG = 'DREN-' + VERSION
STAMP = 1798502400
SCRIPTS = ('install-linux.sh', 'run-linux.sh', 'packaging/macos/DREN', 'packaging/macos/Install DREN.command')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def members(path):
    return sorted(f for f in path.rglob('*') if f.is_file())


def stage(path):
    if len(set(REQUIRED_FILES)) != len(REQUIRED_FILES):
        raise ValueError("Duplicate release path")
    for entry in REQUIRED_FILES:
        src = ROOT / entry
        if not src.is_file() or src.resolve() != src or not src.is_relative_to(ROOT):
            raise ValueError(f"Invalid release path {entry}")
        out = path / entry
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        out.chmod(0o755 if entry in SCRIPTS else 0o644)


def archive(output, path, name):
    info = dict(version=VERSION, channel='public-beta', target=name, license=APPLICATION_LICENSE,
                files={f.relative_to(path).as_posix():dict(sha256=digest(f), size=f.stat().st_size)
                       for f in members(path)})
    (path/'RELEASE-MANIFEST.json').write_text(json.dumps(info, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    if name.startswith('linux-'):
        out = output / (path.name+'.tar.gz')
        with out.open('wb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=STAMP) as gz:
            with tarfile.open(fileobj=gz, mode='w|') as tar:
                for f in members(path):
                    item = tarfile.TarInfo(f.relative_to(path.parent).as_posix())
                    item.size, item.mtime, item.mode = f.stat().st_size, STAMP, f.stat().st_mode & 0o777
                    with f.open('rb') as handle:
                        tar.addfile(item, handle)
    else:
        out = output / (path.name+'.zip')
        with zipfile.ZipFile(out, 'w') as z:
            for f in members(path):
                item = zipfile.ZipInfo(f.relative_to(path.parent).as_posix(), (2026,12,29,0,0,0))
                item.create_system = 3
                item.external_attr = (0o100000 | (f.stat().st_mode & 0o777)) << 16
                z.writestr(item, f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return out


def build(output):
    output.mkdir(exist_ok=True, parents=True)
    archives = []
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ('source', 'linux-x86_64', 'windows-x64', 'macos'):
            directory = base / (TAG+'-'+kind)
            directory.mkdir()
            if kind == 'macos':
                bundle = directory/'DREN.app'
                write_bundle(bundle, ROOT, VERSION)
                stage(bundle/'Contents/Resources/app')
                for name in ('Install DREN.command','READ-ME.txt'):
                    shutil.copyfile(ROOT/'packaging/macos'/name, directory/name)
                (directory/'Install DREN.command').chmod(0o755)
            elif kind == 'windows-x64':
                stage(directory/'app')
                for name in ('DREN.cmd', 'DREN-debug.cmd', 'bootstrap.py', 'launch.pyw', 'README-WINDOWS.txt'):
                    shutil.copyfile(ROOT/'packaging/windows-public'/name,directory/name)
            else:
                stage(directory)
            archives.append(archive(output, directory, kind))
    manifest = ''.join(f'{digest(f)}  {f.name}\n' for f in sorted(archives))
    (output/'SHA256SUMS.txt').write_text(manifest,encoding='ascii')
    print(manifest, end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'dist')
    build(parser.parse_args().output.resolve())
