#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Offline packaged-runtime check: GUI navigation, branding, PDF text and PNG I/O.

No model inference, training, live endpoint calls or persistent user state.
Run with the portable runtime's python.exe on native Windows for release validation.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screenshot', type=Path)
    args = parser.parse_args()
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    with TemporaryDirectory(prefix='dren-package-smoke-') as directory:
        temporary = Path(directory)
        os.environ.update({
            'DREN_STATE_DIR': str(temporary / 'state'),
            'DREN_CACHE_DIR': str(temporary / 'cache'),
            'DREN_CONFIG_FILE': str(temporary / 'runtime.json'),
            'DREN_CHECKPOINT': str(temporary / 'absent-model'),
        })
        from PySide6.QtCore import QSettings, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtGui import QPainter, QPdfWriter, QPixmap
        from PySide6.QtWidgets import QApplication
        from PySide6.QtPdf import QPdfDocument
        from PIL import Image
        from app import MainWindow, VERSION, apply_theme
        from chat_documents import load_document
        from motion_widgets import PageReveal
        QSettings.setDefaultFormat(QSettings.IniFormat)
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(temporary / 'settings'))
        if QApplication.instance() is None:
            QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
        qt = QApplication.instance() or QApplication([])
        if sys.platform == 'darwin' and os.environ['QT_QPA_PLATFORM'] == 'cocoa':
            assert qt.platformName() == 'cocoa', 'Expected a native Cocoa window'
        extra_checks = []
        if sys.platform == 'win32':
            # Load native bindings without accessing a microphone or playing audio.
            from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices
            from PySide6.QtTextToSpeech import QTextToSpeech
            from PySide6.QtWebEngineWidgets import QWebEngineView
            engines = set(QTextToSpeech.availableEngines())
            assert engines.intersection({'sapi', 'winrt'}), 'Windows speech plugins missing'
            extra_checks.extend(['qt-audio-import', 'windows-speech-plugins', 'webengine-import'])
        apply_theme(qt)
        logo = APP / 'assets/logo.png'
        assert not QPixmap(str(logo)).isNull(), 'Qt cannot decode the app icon'
        with Image.open(logo) as source:
            assert source.mode == 'RGBA', 'App logo must use RGBA pixels'
        pdf = temporary / 'sample.pdf'
        writer = QPdfWriter(str(pdf))
        painter = QPainter(writer)
        painter.drawText(100, 200, 'DREN portable PDF verification')
        painter.end()
        del writer
        document = load_document(pdf)
        assert 'DREN portable PDF verification' in '\n'.join(s['text'] for s in document['sections'])
        with patch.object(MainWindow, 'refresh_all'), patch.object(MainWindow, 'poll'), patch.object(MainWindow, 'refresh_hardware_page'):
            window = MainWindow('http://127.0.0.1:1', persist=False, local_path=temporary / 'absent-model')
            window.timer.stop()
            window.show()
            qt.processEvents()
            for action in (window.open_chat, window.open_tools, window.open_insights, window.open_local_hardware,
                           window.open_fine_tune, window.open_experiments, window.open_weight_programming):
                action()
                qt.processEvents()
            window.open_chat()
            qt.processEvents()
            # The outgoing page's transition covers the composer until it settles.
            deadline = monotonic() + 5
            while any(page.isVisible() for page in window.findChildren(PageReveal)):
                assert monotonic() < deadline, 'Chat page transition did not finish'
                QTest.qWait(10)
            assert window.chat_page.prompt.isVisible(), 'Chat composer did not open'
            if args.screenshot:
                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                assert window.grab().save(str(args.screenshot))
            window.close()
            qt.processEvents()
        print(json.dumps({'verified': True, 'version': VERSION, 'platform': sys.platform,
                          'python': sys.version.split()[0], 'qt_platform': qt.platformName(),
                          'checks': ['startup', 'navigation', 'chat-composer', 'app-logo', 'pillow', 'qt-pdf-text', *extra_checks],
                          'model_execution_requests': 0}, indent=2))


if __name__ == '__main__':
    main()
