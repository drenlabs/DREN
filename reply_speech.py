# SPDX-License-Identifier: GPL-3.0-only
"""On-device playback of one finished Chat or Swarm reply at a time."""
import os
import shutil
import sys
from weakref import ref

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QApplication

from runtime_paths import start_external_process, worker_environment


def _plain_text(markdown):
    # No layout, HTML or embedded media is needed to speak a response.
    document = QTextDocument()
    document.setLayoutEnabled(False)
    document.setMarkdown(markdown, QTextDocument.MarkdownDialectGitHub | QTextDocument.MarkdownNoHTML)
    return document.toPlainText().replace("\ufffc", " ").replace("\0", " ").strip()


def _espeak():
    if sys.platform.startswith("linux"):
        return shutil.which("espeak-ng", path=os.defpath) or shutil.which("espeak", path=os.defpath)


def _native_voice(parent):
    try:
        from PySide6.QtTextToSpeech import QTextToSpeech
    except (ImportError, OSError):
        return None
    # Select installed offline engines explicitly. The Qt default may require a model download.
    installed = QTextToSpeech.availableEngines()
    for engine in ("darwin", "sapi", "winrt", "flite"):
        if engine in installed:
            return QTextToSpeech(engine, parent)
    return None


class ReplySpeech(QObject):
    changed = Signal()
    failed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self._owner = self._key = self._process = self._voice = None
        self._requester = None
        self._text = ""
        self._stopping = False
        parent.aboutToQuit.connect(self._shutdown)

    def is_playing(self, owner, key):
        return self._owner is not None and self._owner() is owner and self._key == key

    def requested_by(self, owner):
        # The playback owner is cleared before an error is reported.
        return self._requester is not None and self._requester() is owner

    def toggle(self, owner, key, text):
        if self.is_playing(owner, key):
            self.stop(owner)
            return
        self._requester = ref(owner)
        plain = _plain_text(text)
        if not plain:
            self.failed.emit("There’s no text to read aloud.")
            return
        self._release()
        self._owner, self._key, self._text = ref(owner), key, plain
        owner.destroyed.connect(self._owner_destroyed)
        self.changed.emit()
        if self._process is None:
            self._start()

    def stop(self, owner=None):
        if self._owner is None or (owner is not None and self._owner() is not owner):
            return
        self._release()
        self.changed.emit()

    def _owner_destroyed(self):
        self._owner = None
        self._release()
        self.changed.emit()

    def _release(self):
        owner = self._owner() if self._owner else None
        self._owner = self._key = None
        self._text = ""
        if owner is not None:
            owner.destroyed.disconnect(self._owner_destroyed)
        if self._voice is not None:
            voice, self._voice = self._voice, None
            voice.stop(voice.BoundaryHint.Immediate)
            voice.deleteLater()
        if self._process is not None and not self._stopping:
            self._stopping = True
            self._process.kill()

    def _shutdown(self):
        self.stop()
        if self._process is not None:
            self._process.waitForFinished(500)

    def _start(self):
        if not self._owner or not self._text:
            return
        try:
            program = _espeak()
            if program:
                process = self._process = QProcess(self)
                env = QProcessEnvironment()
                for key, value in worker_environment().items():
                    env.insert(key, value)
                process.setProcessEnvironment(env)
                process.setStandardOutputFile(QProcess.nullDevice())
                process.setStandardErrorFile(QProcess.nullDevice())
                process.started.connect(self._send)
                process.errorOccurred.connect(self._process_error)
                process.finished.connect(self._finished)
                start_external_process(process, program, ["--stdin", "-b", "1"])
                return
            voice = self._voice = _native_voice(self)
            if voice is None or voice.state() == voice.State.Error:
                self.stop()
                self.failed.emit("No local voice is available. Install a system voice or eSpeak NG.")
                return
            voice.stateChanged.connect(self._voice_state)
            text, self._text = self._text, ""
            voice.say(text)
        except (OSError, RuntimeError):
            if self._process is not None and self._process.state() == QProcess.NotRunning:
                self._process.deleteLater()
                self._process = None
            self.stop()
            self.failed.emit("Could not start Read Aloud. Check your system voice and audio output.")

    def _voice_state(self, state):
        voice = self._voice
        if voice is not None and self.sender() is voice and state in (voice.State.Ready, voice.State.Error):
            self.stop()
            if state == voice.State.Error:
                self.failed.emit("Read Aloud stopped. Check your audio output.")

    def _send(self):
        process = self._process
        if self.sender() is not process:
            return
        if self._stopping:
            process.kill()
            return
        payload, self._text = self._text.encode("utf-8"), ""
        if process.write(payload) != len(payload):
            self.stop()
            self.failed.emit("Could not send the reply to the local voice.")
            return
        process.closeWriteChannel()

    def _process_error(self, error):
        if self.sender() is not self._process:
            return
        if error == QProcess.FailedToStart:
            self._finished(-1, QProcess.CrashExit)
        elif error == QProcess.WriteError and not self._stopping:
            self.stop()
            self.failed.emit("Could not send the reply to the local voice.")

    def _finished(self, code, status):
        if self.sender() is not self._process:
            return
        self._process.deleteLater()
        self._process = None
        if self._stopping:
            # A newer reply may have been selected while the old process was exiting.
            self._stopping = False
            self._start()
            return
        self.stop()
        if code or status != QProcess.NormalExit:
            self.failed.emit("Read Aloud stopped. Check your system voice and audio output.")


def reply_speech():
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("Read Aloud needs a running application.")
    if not hasattr(app, "_dren_reply_speech"):
        app._dren_reply_speech = ReplySpeech(app)
    return app._dren_reply_speech
