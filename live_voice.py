# SPDX-License-Identifier: GPL-3.0-only
"""One explicit microphone session. Audio stays in memory on this device."""
from array import array
import json
from math import isfinite
import sys

from PySide6.QtCore import QByteArray, QMicrophonePermission, QObject, QProcess, QProcessEnvironment, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication

from runtime_paths import configured_path, start_external_process, state_dir, worker_environment, worker_script

_INPUT_ERROR = "Allow microphone access and check the selected input device."


def _paths():
    voice = state_dir() / "voice"
    executable = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    python = configured_path("DREN_VOICE_PYTHON", "voicePython") or voice / "runtime" / executable
    model = configured_path("DREN_VOICE_MODEL", "voiceModel") or voice / "vosk-model-small-en-us-0.15"
    return python, model


def _default_input():
    from PySide6.QtMultimedia import QMediaDevices

    device = QMediaDevices.defaultAudioInput()
    # PulseAudio can expose a speaker monitor when no physical input exists.
    if device.isNull() or bytes(device.id()).endswith(b".monitor"):
        return None
    return device


def _microphone(parent):
    from PySide6.QtMultimedia import QAudioFormat, QAudioSource

    device = _default_input()
    if device is None:
        return None
    audio = QAudioFormat()
    # Prefer Vosk's native input. Some USB and built-in microphones expose
    # only a stereo pair or floating-point samples to Qt.
    for fmt in (QAudioFormat.SampleFormat.Int16, QAudioFormat.SampleFormat.Float):
        audio.setSampleFormat(fmt)
        for channels in (1, 2):
            audio.setChannelCount(channels)
            for rate in (16000, 48000, 44100):
                audio.setSampleRate(rate)
                if device.isFormatSupported(audio):
                    source = QAudioSource(device, audio, parent)
                    source.setProperty("liveInputId", device.id())
                    return source, rate
    raise ValueError("Choose a mono or stereo microphone at 16, 44.1 or 48 kHz.")


def _mono_converter(audio):
    """Normalize one capture stream to signed 16-bit mono, retaining split frames."""
    from PySide6.QtMultimedia import QAudioFormat

    channels = audio.channelCount()
    floating = audio.sampleFormat() == QAudioFormat.SampleFormat.Float
    if channels == 1 and not floating:
        return None
    width = audio.bytesPerFrame()
    pending = b""

    def convert(chunk):
        nonlocal pending
        data = pending + bytes(chunk)
        end = len(data) - len(data) % width
        pending = data[end:]
        samples = memoryview(data)[:end].cast("f" if floating else "h")
        if channels == 2:
            pairs = zip(samples[::2], samples[1::2])
            if not floating:
                return QByteArray(array("h", ((a+b)//2 for a, b in pairs)).tobytes())
            samples = ((a+b)*.5 for a, b in pairs)
        mono = array("h", (max(-32768, min(32767, round(x*32768))) if isfinite(x) else 0 for x in samples))
        return QByteArray(mono.tobytes())

    return convert


class VoiceInput(QObject):
    level = Signal(float)
    status_changed = Signal(str)
    partial = Signal(str)
    final = Signal(str)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._devices = None
        self._permission = None
        self._startup = QTimer(self, singleShot=True)
        self._startup.timeout.connect(self._startup_timeout)
        self._status = "off"
        self._process = None
        self._source = None
        self._stream = None

    @property
    def status(self):
        """Requested input can be waiting, starting or listening. Muting resets it to off."""
        return self._status

    def _set_status(self, status):
        if self._status != status:
            self._status = status
            self.status_changed.emit(status)

    @staticmethod
    def availability():
        python, model = _paths()
        if not python.is_file():
            if sys.platform == "darwin":
                return "Set voicePython in runtime.json to a local Vosk Python interpreter."
            return "Set up a local Vosk runtime using DREN_VOICE_PYTHON."
        if not model.is_dir():
            if sys.platform == "darwin":
                return "Set voiceModel in runtime.json to a local Vosk model folder."
            return "Choose a local Vosk speech model using DREN_VOICE_MODEL."
        return ""

    def start(self):
        if self._devices is not None or self._permission is not None:
            return False
        error = self.availability()
        if error:
            self.failed.emit(error)
            self.stopped.emit()
            return False
        if QGuiApplication.platformName() == "cocoa":
            app = QGuiApplication.instance()
            permission = QMicrophonePermission()
            state = app.checkPermission(permission)
            if state == Qt.PermissionStatus.Undetermined:
                self._permission = permission
                self._set_status("starting")

                def decided(*_):
                    # An answer can arrive after End Live, Mute, or a new session.
                    if self._permission is not permission:
                        return
                    self._permission = None
                    if app.checkPermission(permission) == Qt.PermissionStatus.Granted:
                        self._start_devices()
                    else:
                        self._permission_denied()

                app.requestPermission(permission, self, decided)
                return True
            if state != Qt.PermissionStatus.Granted:
                self._permission_denied()
                return False
        return self._start_devices()

    def _permission_denied(self):
        self._set_status("off")
        self.failed.emit("Allow microphone access in macOS Privacy & Security or type your question.")
        self.stopped.emit()

    def _start_devices(self):
        try:
            # Do not monitor system device changes outside an explicit mic session.
            from PySide6.QtMultimedia import QMediaDevices
            self._devices = QMediaDevices(self)
            self._devices.audioInputsChanged.connect(self._device_changed)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            self._set_status("off")
            self.failed.emit(str(exc))
            self.stopped.emit()
            return False
        self._open_input()
        return self._devices is not None

    def _device_changed(self):
        if self._devices is None or self.sender() is not self._devices:
            return
        if self._source is not None:
            try:
                current = _default_input()
                if current is not None and self._source.property("liveInputId") == current.id():
                    return
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                # The previous device may no longer be the selected input.
                self._fail(self._process, str(exc))
                return
            self._release_stream()
        self._open_input()

    def _open_input(self):
        try:
            microphone = _microphone(self)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            self.failed.emit(str(exc))
            self.stop()
            return
        if microphone is None:
            self._set_status("waiting")
            return
        source, rate = microphone

        process = QProcess(self)
        self._process = process
        self._source = source
        env = QProcessEnvironment()
        for key, value in worker_environment().items():
            env.insert(key, value)
        process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(lambda: self._read(process, rate))
        process.readyReadStandardError.connect(process.readAllStandardError)
        process.errorOccurred.connect(lambda *_: self._fail(process, "The local speech worker could not run."))
        process.finished.connect(lambda *_: self._fail(process, "The local speech worker stopped."))
        process.finished.connect(process.deleteLater)
        python, model = _paths()
        try:
            start_external_process(process, python, ["-B", str(worker_script("live_voice_worker.py")), str(model), str(rate)])
        except OSError as exc:
            self._fail(process, str(exc))
        if self._process is process and self._stream is None:
            self._startup.start(30_000)
            self._set_status("starting")

    def _startup_timeout(self):
        if self._process is not None and self._stream is None:
            self._fail(self._process, "Speech recognition timed out while starting. Check the local voice model.")

    def _listen(self, process, rate):
        if process is not self._process:
            return
        self._startup.stop()
        from PySide6.QtMultimedia import QtAudio
        source = self._source
        try:
            self._stream = source.start()
        except (OSError, RuntimeError):
            self._fail(process, _INPUT_ERROR)
            return
        if self._stream is None or source.state() == QtAudio.State.StoppedState:
            self._fail(process, _INPUT_ERROR)
            return

        def state_changed(state):
            if process is self._process and state == QtAudio.State.StoppedState:
                if source.error() == QtAudio.Error.OpenError:
                    self._fail(process, _INPUT_ERROR)
                    return
                self._release_stream()
                self._set_status("waiting")

        audio = source.format()
        convert = _mono_converter(audio)

        def feed():
            if process is not self._process:
                return
            data = self._stream.readAll()
            # Reject stale audio before paying for a potentially large conversion.
            if data.size() > 3 * rate * audio.bytesPerFrame():
                self._fail(process, "Speech recognition fell behind. Start voice input again.")
                return
            if convert:
                data = convert(data)
                if data.isEmpty():
                    return
            if data.size() >= 2:
                # A short, downsampled meter. Only the level reaches the UI.
                samples = memoryview(data)[:data.size() & ~1].cast("h")
                peak = max(map(abs, samples[::max(1, len(samples)//256)]))
                self.level.emit(min(1., (peak/8000.)**.6))
                if process is not self._process:
                    return
            # Cancel if decoding falls more than three seconds behind a live command.
            if process.bytesToWrite() + data.size() > 3 * 2 * rate or process.write(data) < 0:
                self._fail(process, "Speech recognition fell behind. Start voice input again.")

        source.stateChanged.connect(state_changed)
        self._stream.readyRead.connect(feed)
        self._set_status("listening")

    def _read(self, process, rate):
        while self._process is process and process.canReadLine():
            try:
                event = json.loads(bytes(process.readLine()))
                if not isinstance(event, dict) or len(event) != 1:
                    raise ValueError
                key, text = next(iter(event.items()))
                if key == "ready" and text is True and self._stream is None:
                    self._listen(process, rate)
                    continue
                if key not in ("partial", "final", "error") or not isinstance(text, str):
                    raise ValueError
                if key != "error" and self._stream is None:
                    raise ValueError
            except ValueError:
                self._fail(process, "Invalid local speech result.")
                return
            if key == "error":
                self._fail(process, text)
            elif key == "final":
                self.final.emit(text)
            else:
                self.partial.emit(text)

    def _fail(self, process, reason):
        if self._process is process:
            self.stop()
            self.failed.emit(reason)

    def stop(self):
        if self._permission is not None:
            self._permission = None
            self._set_status("off")
            self.stopped.emit()
        devices, self._devices = self._devices, None
        if devices is None:
            return
        devices.audioInputsChanged.disconnect(self._device_changed)
        devices.deleteLater()
        self._release_stream()
        self._set_status("off")
        self.stopped.emit()

    def _release_stream(self):
        self._startup.stop()
        process, self._process = self._process, None
        if process is None:
            return
        source, self._source = self._source, None
        self._stream = None
        source.stop()
        source.deleteLater()
        if process.state() == QProcess.NotRunning:
            process.deleteLater()
        else:
            process.kill()
