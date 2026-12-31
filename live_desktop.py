# SPDX-License-Identifier: GPL-3.0-only
"""One user-selected display. Linux uses a portal, macOS has view-only Guide."""
from collections import deque
import os
import re
import sys
from time import monotonic
from uuid import uuid4

from PySide6.QtCore import QObject, QProcess, QRect, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage


_PORTAL = "org.freedesktop.portal.Desktop"
_PATH = "/org/freedesktop/portal/desktop"
_REMOTE = "org.freedesktop.portal.RemoteDesktop"
_CAST = "org.freedesktop.portal.ScreenCast"
_KEYBOARD = 1
_POINTER = 2
_CURSOR_METADATA = 4
_PIXEL_FORMATS = {"RGBA": QImage.Format_RGBA8888, "RGBx": QImage.Format_RGBX8888}
if sys.byteorder == "little":
    _PIXEL_FORMATS.update(BGRA=QImage.Format_ARGB32, BGRx=QImage.Format_RGB32)
_KEYSYMS = {
    "enter": 0xff0d, "return": 0xff0d, "escape": 0xff1b, "backspace": 0xff08,
    "left": 0xff51, "up": 0xff52, "right": 0xff53, "down": 0xff54,
    "home": 0xff50, "end": 0xff57, "pageup": 0xff55, "pagedown": 0xff56,
    "space": 0x20, "tab": 0xff09,
}


def mac_guide():
    return sys.platform == "darwin"


def mentioned_applications(request):
    """Visible launchers explicitly named in this turn. No arguments or paths."""
    if sys.platform != "linux" or not request.strip():
        return ()
    try:
        from gi.repository import Gio, GLib
    except (ImportError, ValueError):
        return ()
    try:
        return _mentioned_names(request, (app.get_name() for app in Gio.AppInfo.get_all() if app.should_show()))
    except GLib.Error:
        return ()


def _mentioned_names(request, names):
    text = " ".join(request.casefold().split())
    spans = []
    for name in names:
        if not name or not re.fullmatch(r"[\w .+-]{1,80}", name) or not name[0].isalnum():
            continue
        key = name.casefold()
        if key not in text:
            continue
        for match in re.finditer(r"(?<!\w)" + re.escape(key) + r"(?!\w)", text):
            spans.append((*match.span(), name))
    # A longer title like "Editor Beta" wins over "Editor" only at the
    # same location. A separately mentioned second app remains available.
    found = []
    end = -1
    for start, stop, name in sorted(spans, key=lambda row: (row[0], -row[1])):
        if start >= end:
            if name not in found:
                found.append(name)
            end = stop
    return tuple(found[:4])


def application_for(request):
    """Resolve a user's exact app name. Never interpret model output or arguments."""
    if sys.platform != "linux":
        return None
    match = re.fullmatch(
        r"(?:please )?(?:open|launch|start) (?:my |the |a )?([\w .+-]{1,80})[!?]?",
        request.strip(), re.I)
    if not match:
        return None
    name = match[1].casefold().rstrip(". ")
    try:
        from gi.repository import Gio, GLib
    except (ImportError, ValueError):
        return None
    try:
        if name in ("browser", "web browser", "default browser"):
            return Gio.AppInfo.get_default_for_uri_scheme("https")
        if name in ("file manager", "files", "file explorer"):
            return Gio.AppInfo.get_default_for_type("inode/directory", False)
        if name == "text editor":
            return Gio.AppInfo.get_default_for_type("text/plain", False)
        names = {"brave": "brave web browser", "chrome": "google chrome"}
        matches = [app for app in Gio.AppInfo.get_all()
                   if app.should_show() and app.get_name().casefold() == names.get(name, name)]
        return matches[0] if len(matches) == 1 else None
    except GLib.Error:
        return None


def has_app_search():
    """KDE has an application-only search surface outside the workbench."""
    return (sys.platform == "linux" and "KDE" in os.getenv("XDG_CURRENT_DESKTOP", "").upper().split(":")
            and os.access("/usr/bin/krunner", os.X_OK)
            and os.path.isfile("/usr/lib64/qt6/plugins/kf6/krunner/krunner_services.so"))


def search_application(name):
    """Show a visible application query. Never run a command or activate a result."""
    if not has_app_search() or not re.fullmatch(r"[\w][\w .+-]{0,79}", name):
        return False
    # Use a distinctive word so the search field and the full result are
    # distinguishable. Result selection still requires the exact full name.
    query = max(name.split(), key=len)
    if len(name.split()[0]) >= 4:
        query = name.split()[0]
    started, _ = QProcess.startDetached("/usr/bin/krunner", ["--runner", "krunner_services", query])
    return started


def _libraries():
    if sys.platform != "linux":
        raise ValueError("Desktop sharing needs a Linux desktop with the screen sharing portal.")
    try:
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gio, GLib, Gst, GstVideo
    except (ImportError, ValueError) as exc:
        raise ValueError("Desktop sharing requires PyGObject and GStreamer with video support.") from exc
    Gst.init(None)
    for element in ("pipewiresrc", "videoconvert", "appsink"):
        if not Gst.ElementFactory.find(element):
            raise ValueError(f"Install the GStreamer plugin for {element} to share a screen.")
    return Gio, GLib, Gst, GstVideo


class _Portal:
    """Use a private connection so even an interrupted picker loses its grant on close."""

    def __init__(self, control):
        self.Gio, self.GLib, self.Gst, self.GstVideo = _libraries()
        self.control = control
        self.interface = _REMOTE if control else _CAST
        self.bus = self.pipeline = self.fd = self.request = self.session = None
        self.stream = self.size = self.position = None
        self.cursor = self._probe = None
        self._cursor_metadata = False
        self.devices = 0
        self.events = deque()
        self.subscriptions = []
        self.context = None
        self._input_cancel = self.Gio.Cancellable()
        self.pending_inputs = 0

    def open(self):
        Gio = self.Gio
        address = Gio.dbus_address_get_for_bus_sync(Gio.BusType.SESSION, None)
        flags = Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION
        self.bus = Gio.DBusConnection.new_for_address_sync(address, flags, None, None)
        self.bus.set_exit_on_close(False)
        # The desktop may run Qt without a GLib dispatcher. Only dispatch our
        # own subscriptions from the frame timer, avoiding a nested Qt loop.
        self.context = self.GLib.MainContext.new()
        self.context.push_thread_default()
        try:
            for interface, event in (("Request", "Response"), ("Session", "Closed")):
                self.subscriptions.append(self.bus.signal_subscribe(
                    _PORTAL, "org.freedesktop.portal." + interface, event, None, None,
                    Gio.DBusSignalFlags.NONE, self._signal))
            # A portal restart leaves the session bus connected but orphans
            # any active chooser and invalidates grants from the old owner.
            self.subscriptions.append(self.bus.signal_subscribe(
                "org.freedesktop.DBus", "org.freedesktop.DBus", "NameOwnerChanged",
                "/org/freedesktop/DBus", _PORTAL, Gio.DBusSignalFlags.NONE, self._signal))
        finally:
            self.context.pop_thread_default()
        self._request(self.interface, "CreateSession", session_handle_token=self._token())

    def _token(self):
        return self.GLib.Variant("s", "dren_" + uuid4().hex)

    def _signal(self, bus, sender, path, interface, event, parameters):
        self.events.append((path, event, parameters.unpack()))

    def _request(self, interface, method, **options):
        # Only the request handle is returned synchronously. Decisions from
        # the system picker arrive via Response after the user has chosen.
        options["handle_token"] = self._token()
        if method == "CreateSession":
            params = self.GLib.Variant("(a{sv})", (options,))
        elif method == "Start":
            params = self.GLib.Variant("(osa{sv})", (self.session, "", options))
        else:
            params = self.GLib.Variant("(oa{sv})", (self.session, options))
        handle, = self.bus.call_sync(_PORTAL, _PATH, interface, method, params, None,
                                     self.Gio.DBusCallFlags.NONE, 2000, None).unpack()
        self.request = handle
        self.method = method

    def _supports_cursor(self):
        """Only ask for metadata on the monitor selected for Control."""
        if not self.control or not hasattr(self.GstVideo, "buffer_get_video_region_of_interest_meta_id"):
            return False
        args = self.GLib.Variant("(ss)", (_CAST, "AvailableCursorModes"))
        try:
            modes, = self.bus.call_sync(
                _PORTAL, _PATH, "org.freedesktop.DBus.Properties", "Get", args, None,
                self.Gio.DBusCallFlags.NONE, 400, None).unpack()
        except self.GLib.Error:
            return False
        return type(modes) is int and bool(modes & _CURSOR_METADATA)

    def _response(self, result):
        variant = self.GLib.Variant
        if self.method == "CreateSession":
            self.session = result["session_handle"]
            if self.control:
                self._request(_REMOTE, "SelectDevices", types=variant("u", _KEYBOARD | _POINTER))
                return
        if self.method in ("CreateSession", "SelectDevices"):
            options = {"types": variant("u", 1), "multiple": variant("b", False)}
            self._cursor_metadata = self._supports_cursor()
            if self._cursor_metadata:
                options["cursor_mode"] = variant("u", _CURSOR_METADATA)
            self._request(_CAST, "SelectSources", **options)
        elif self.method == "SelectSources":
            self._request(self.interface, "Start")
        elif self.method == "Start":
            streams = result.get("streams", ())
            if len(streams) != 1:
                raise ValueError("Choose one display in the system screen picker.")
            self.stream, properties = streams[0]
            if properties.get("source_type", 1) != 1:
                raise ValueError("Choose a monitor to share the desktop.")
            self.devices = result.get("devices", 0) if self.control else 0
            self.size = properties.get("size")
            self.position = properties.get("position")
            self._open_stream(properties.get("pipewire-serial"))

    def _open_stream(self, serial):
        params = self.GLib.Variant("(oa{sv})", (self.session, {}))
        reply, fds = self.bus.call_with_unix_fd_list_sync(
            _PORTAL, _PATH, _CAST, "OpenPipeWireRemote", params, None,
            self.Gio.DBusCallFlags.NONE, 2000, None, None)
        index, = reply.unpack()
        if not fds or not 0 <= index < fds.get_length():
            raise ValueError("The desktop portal did not provide a PipeWire connection.")
        self.fd = fds.get(index)
        # Let videoconvert pass through common native monitor formats. Only
        # copy the newest sample when Qt is ready, even on high-refresh displays.
        formats = ",".join(_PIXEL_FORMATS)
        self.pipeline = self.Gst.parse_launch(
            f"pipewiresrc name=monitor ! videoconvert ! video/x-raw,format=(string){{{formats}}} ! "
            "appsink name=frames max-buffers=1 drop=true sync=false enable-last-sample=false")
        source = self.pipeline.get_by_name("monitor")
        source.set_property("fd", self.fd)
        if serial and source.find_property("target-object"):
            source.set_property("target-object", str(serial))
        else:
            source.set_property("path", str(self.stream))
        if source.find_property("on-disconnect"):
            source.set_property("on-disconnect", 2)
        if self._cursor_metadata:
            # KWin sends metadata-only buffers while the desktop is still.
            # Filter them before the one-slot appsink can lose a genuine frame.
            pad = source.get_static_pad("src")
            self._probe = (pad, pad.add_probe(self.Gst.PadProbeType.BUFFER, self._cursor_update))
        self.sink = self.pipeline.get_by_name("frames")
        self.first_frame_deadline = monotonic() + 12
        if self.pipeline.set_state(self.Gst.State.PLAYING) == self.Gst.StateChangeReturn.FAILURE:
            raise ValueError("The selected screen could not start streaming.")

    def _cursor_update(self, pad, info):
        """GStreamer thread. Publish only the latest position, never call Qt here."""
        Gst = self.Gst
        buf = info.get_buffer()
        meta = self.GstVideo.buffer_get_video_region_of_interest_meta_id(buf, 0)
        if meta and self.GLib.quark_to_string(meta.roi_type) == "cursor":
            layout = self.GstVideo.buffer_get_video_meta(buf)
            if layout is not None:
                pixels_w, pixels_h = layout.width, layout.height
            else:
                # Metadata-only pointer updates may omit GstVideoMeta. Use
                # the current source dimensions, including after a resize.
                pixels_w = pixels_h = 0
                caps = pad.get_current_caps()
                if caps is not None and caps.is_fixed():
                    params = caps.get_structure(0)
                    pixels_w = params.get_int("width")[1]
                    pixels_h = params.get_int("height")[1]
            if meta.x < pixels_w and meta.y < pixels_h:
                # PipeWire uses video pixels. Portal input uses logical units.
                width, height = self.size or (pixels_w, pixels_h)
                self.cursor = (meta.x * width / pixels_w, meta.y * height / pixels_h)
        if buf.has_flags(Gst.BufferFlags.CORRUPTED | Gst.BufferFlags.GAP) or not buf.get_size():
            return Gst.PadProbeReturn.DROP
        return Gst.PadProbeReturn.OK

    def read(self):
        if self.bus.is_closed():
            raise ValueError("The desktop portal disconnected.")
        while self.context.iteration(False):
            pass
        while self.events:
            path, event, args = self.events.popleft()
            if event == "NameOwnerChanged" and args[1]:
                raise ValueError("The desktop portal disconnected.")
            if event == "Closed" and path == self.session:
                raise ValueError("Screen sharing ended.")
            if event == "InputError":
                raise ValueError(f"The desktop could not confirm the {args}. Check the result before trying again.")
            if event == "Response" and path == self.request:
                self.request = None
                status, result = args
                if status:
                    raise ValueError("Screen sharing was cancelled." if status == 1
                                     else "The desktop portal declined the sharing request.")
                self._response(result)
        if self.pipeline is None:
            return None
        return self._read_frame()

    def _read_frame(self):
        Gst = self.Gst
        message = self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
        if message:
            if message.type == Gst.MessageType.ERROR:
                error, _ = message.parse_error()
                raise ValueError(f"Screen sharing stopped. {error.message}")
            raise ValueError("Screen sharing ended.")
        sample = self.sink.emit("try-pull-sample", 0)
        if sample is None or sample.get_buffer().has_flags(Gst.BufferFlags.CORRUPTED | Gst.BufferFlags.GAP):
            if self.first_frame_deadline and monotonic() > self.first_frame_deadline:
                raise ValueError("The selected display did not send a frame. Try sharing it again.")
            return None
        self.first_frame_deadline = None
        caps = sample.get_caps()
        pixel_format = _PIXEL_FORMATS[caps.get_structure(0).get_string("format")]
        buffer = sample.get_buffer()
        layout = self.GstVideo.buffer_get_video_meta(buffer)
        if layout is None:
            layout = self.GstVideo.VideoInfo.new_from_caps(caps)
        ok, mapped = buffer.map(Gst.MapFlags.READ)
        if not ok:
            raise ValueError("Could not read the selected display.")
        try:
            offset, stride = layout.offset[0], layout.stride[0]
            if stride < layout.width * 4 or offset + stride * layout.height > mapped.size:
                raise ValueError("The display sent an incomplete video frame.")
            # PyGObject often already returns a detached bytes copy. QImage
            # retains that Python buffer until its last shared copy is gone.
            # A borrowed map must still be detached before buffer.unmap().
            pixels = mapped.data
            image = QImage(memoryview(pixels)[offset:], layout.width, layout.height, stride, pixel_format)
            if not isinstance(pixels, bytes):
                image = image.copy()
            if image.isNull():
                raise ValueError("Could not decode the selected display.")
            return image
        finally:
            buffer.unmap(mapped)

    def notify(self, event, signature, *args):
        params = self.GLib.Variant("(oa{sv}" + signature + ")", (self.session, {}, *args))
        request = (_PORTAL, _PATH, _REMOTE, "Notify" + event, params, None, self.Gio.DBusCallFlags.NONE)
        # If positioning fails, never click the pointer's old location.
        if event == "PointerMotionAbsolute":
            try:
                self.bus.call_sync(*request, 400, None)
            except self.GLib.Error as exc:
                raise ValueError("The desktop portal could not move the pointer.") from exc
        else:
            # A missing callback sends NO_REPLY_EXPECTED, silently losing
            # rejections. Dispatch replies with the normal portal poll so a
            # line of typing doesn't block Qt once for every key transition.
            self.context.push_thread_default()
            try:
                self.bus.call(*request, 2000, self._input_cancel, self._input_finished, event)
                self.pending_inputs += 1
            finally:
                self.context.pop_thread_default()

    def _input_finished(self, bus, result, event):
        self.pending_inputs -= 1
        try:
            bus.call_finish(result)
        except self.GLib.Error:
            if not self._input_cancel.is_cancelled():
                label = {"PointerButton": "click", "PointerAxisDiscrete": "scroll",
                         "KeyboardKeysym": "keyboard input"}.get(event, "input")
                self.events.append((self.session, "InputError", label))

    def close(self):
        if self.bus is not None:
            self._input_cancel.cancel()
            for subscription in self.subscriptions:
                self.bus.signal_unsubscribe(subscription)
            # GIO queues destroy notifications on the subscribing context.
            # After Stop the poll timer no longer services this private loop.
            if self.subscriptions:
                while self.context.iteration(False):
                    pass
                self.subscriptions.clear()
            self.context = None
            self.events.clear()
            # Dropping our dedicated portal connection cancels pending requests
            # and revokes active sessions, including any late CreateSession reply.
            self.bus.close(None)
            self.bus = None
        if self.pipeline is not None:
            self.pipeline.set_state(self.Gst.State.NULL)
            if self._probe:
                pad, probe = self._probe
                pad.remove_probe(probe)
                self._probe = None
            self.cursor = None
            self.pipeline = self.sink = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class _MacGuide:
    """Poll the newest Qt frame only after explicit approval of one display."""

    control = False
    devices = 0
    size = position = cursor = None

    def __init__(self, parent):
        self.parent = parent
        self.picker = self.screen = self.session = self.capture = self.last_frame = None

    def open(self):
        from PySide6.QtWidgets import QInputDialog

        self.screens = QGuiApplication.screens()
        if not self.screens:
            raise ValueError("Connect a display to use DREN Live.")
        self.choices = []
        for index, screen in enumerate(self.screens, 1):
            bounds = screen.geometry()
            name = screen.name() or "Display"
            self.choices.append(f"{index}. {name} ({bounds.width()} × {bounds.height()})")
        self.picker = QInputDialog(self.parent)
        self.picker.setWindowTitle("DREN Live")
        self.picker.setLabelText("Guide can see the entire display until you end Live.\n"
                                 "DREN processes screen images locally.")
        self.picker.setStyleSheet("QPushButton { padding: 6px 14px; min-height: 20px; }")
        self.picker.setComboBoxItems(self.choices)
        self.picker.setOkButtonText("Share display")
        self.picker.open()

    def _start(self):
        from PySide6.QtMultimedia import QMediaCaptureSession, QScreenCapture, QVideoSink

        self.session = QMediaCaptureSession()
        self.capture = QScreenCapture(self.session)
        self.sink = QVideoSink(self.session)
        self.session.setScreenCapture(self.capture)
        self.session.setVideoSink(self.sink)
        self.capture.setScreen(self.screen)
        self.deadline = monotonic() + 20
        self.capture.start()

    def read(self):
        if self.picker:
            if self.picker.isVisible():
                return None
            if self.picker.result() != self.picker.DialogCode.Accepted:
                raise ValueError("Screen sharing was cancelled.")
            self.screen = self.screens[self.choices.index(self.picker.textValue())]
            self.picker.deleteLater()
            self.picker = None
        # Qt can fall back to the primary display when a monitor disconnects.
        # Never pass along a frame from a different screen.
        if self.screen not in QGuiApplication.screens():
            raise ValueError("The selected display disconnected. Choose a display again.")
        if self.capture is None:
            geometry = self.screen.geometry()
            self.position = (geometry.x(), geometry.y())
            self.size = (geometry.width(), geometry.height())
            self._start()
        if self.capture.screen() is not self.screen or self.screen.geometry() != QRect(*self.position, *self.size):
            raise ValueError("The display changed. Choose a display again.")
        error = self.capture.error()
        if error == self.capture.Error.CapturingNotSupported:
            raise ValueError("The current Qt multimedia backend does not support screen sharing.")
        if (error != self.capture.Error.NoError or
                (self.last_frame is None and monotonic() > self.deadline)):
            raise ValueError("Screen sharing stopped. Check Screen Recording in macOS Privacy & Security.")
        if not self.capture.isActive():
            if self.last_frame is None:
                return None  # macOS may still be asking for permission.
            raise ValueError("Screen sharing ended.")
        frame = self.sink.videoFrame()
        if not frame.isValid():
            if self.last_frame is None:
                return None
            raise ValueError("Screen sharing ended.")
        if frame == self.last_frame:
            return None
        image = frame.toImage()
        if image.isNull():
            raise ValueError("DREN could not read the selected display.")
        self.last_frame = frame
        return image

    def close(self):
        if self.picker:
            self.picker.reject()
            self.picker.deleteLater()
            self.picker = None
        if self.capture:
            self.capture.stop()
        if self.session:
            self.session.deleteLater()
        self.last_frame = self.sink = self.session = self.capture = self.screen = None


def _near_cursor(a, b):
    """Allow a few logical pixels of rounding on scaled screens."""
    return abs(a[0] - b[0]) <= 4 and abs(a[1] - b[1]) <= 4


class DesktopSurface(QObject):
    frame = Signal(QImage)
    failed = Signal(str)
    closed = Signal()
    ready = Signal()
    takeover = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.guide_only = mac_guide()
        self._portal = None
        self._output = None
        self._ready = False
        self.frame_number = 0
        self._busy = False
        self._burst_until = 0.
        self._origin = self._expected = None
        self._interrupted = False
        self._timer = QTimer(self, interval=25)
        self._timer.timeout.connect(self._poll)

    def start(self, *, control=True):
        if self._portal is not None:
            return
        try:
            if self.guide_only and control:
                raise ValueError("Desktop control is unavailable on macOS. Use Guide for view-only sharing.")
            self._portal = _MacGuide(self.parent()) if self.guide_only else _Portal(control is True)
            self.destroyed.connect(self._portal.close)
            self._portal.open()
            self._timer.start(25)
        except Exception as exc:
            self._fail(exc)

    @property
    def input_pending(self):
        # Guide-only and synchronous transports have no async input replies.
        return bool(getattr(self._portal, "pending_inputs", 0))

    @property
    def display_geometry(self):
        """Locate the selected output in the same logical coordinates as the Live bar."""
        portal = self._portal
        if not portal or not portal.size:
            return None
        if portal.position is not None:
            return QRect(*portal.position, *portal.size)
        # Position is optional. Never guess among displays of the same size.
        bounds = (screen.geometry() for screen in QGuiApplication.screens())
        matches = [rect for rect in bounds if (rect.width(), rect.height()) == tuple(portal.size)]
        return matches[0] if len(matches) == 1 else None

    def _check_output(self):
        # Portal coordinates describe the start of sharing. A replacement
        # screen may occupy the exact same rectangle after a hotplug.
        if self._output is not None:
            screen, bounds = self._output
            if screen not in QGuiApplication.screens() or screen.geometry() != bounds:
                raise ValueError("The display changed. Choose a display again.")
        elif not self._ready and not self.guide_only:
            bounds = self.display_geometry
            if bounds is not None:
                matches = [screen for screen in QGuiApplication.screens() if screen.geometry() == bounds]
                if len(matches) == 1:
                    self._output = (matches[0], bounds)

    def set_busy(self, busy):
        """Observe a running instruction more frequently than an idle session."""
        if not busy:
            self._expected = None
        if self._busy == bool(busy):
            return
        self._busy = bool(busy)
        self._interrupted = False
        self._origin = self._portal.cursor if self._portal and busy else None
        self._adjust_interval()

    def _adjust_interval(self):
        if not self._ready:
            return
        ms = 24 if monotonic() < self._burst_until else (50 if self._busy else 180)
        if ms != self._timer.interval():
            self._timer.setInterval(ms)

    def refresh(self):
        """Drain revocations and the newest queued image without waiting for a frame."""
        self._poll()
        return self._ready

    def _check_pointer(self, portal):
        pos = portal.cursor
        if not self._busy or self._interrupted or pos is None or not portal.control:
            return
        # Compare against the last stationary point so slow moves also count.
        # A requested absolute click may land a few pixels away on scaled screens.
        if self._expected:
            target, deadline = self._expected
            if monotonic() >= deadline:
                self._expected = None
            elif _near_cursor(pos, target):
                self._origin, self._expected = pos, None
                return
        if self._origin is None:
            self._origin = pos
        elif not _near_cursor(pos, self._origin):
            self._expected = None
            self._interrupted = True
            self.takeover.emit()

    def _poll(self):
        portal = self._portal
        if portal is None:
            return
        try:
            image = portal.read()
            if self._portal is not portal:
                return
            if self._ready or image is not None:
                self._check_output()
        except Exception as exc:
            self._fail(exc)
            return
        self._check_pointer(portal)
        if self._portal is not portal:
            return
        self._adjust_interval()
        if image is None:
            return
        if not self._ready:
            self._ready = True
            self._adjust_interval()
            self.ready.emit()
        if self._portal is portal:
            self.frame_number += 1
            self.frame.emit(image)

    def _fail(self, error):
        self._release()
        self.failed.emit(str(error))

    def _release(self):
        self._timer.stop()
        self._output = None
        self._ready = False
        self._burst_until = 0.
        self._expected = self._origin = None
        self.set_busy(False)
        portal, self._portal = self._portal, None
        if portal is not None:
            self.destroyed.disconnect(portal.close)
            portal.close()

    def stop(self):
        if self._portal is not None:
            self._release()
            self.closed.emit()

    def _device(self, device):
        portal = self._portal
        if not self._ready or not portal or not portal.control or not portal.devices & device:
            raise ValueError("The desktop session has no permission for this input.")
        self._check_output()
        self._burst_until = monotonic() + .6
        self._adjust_interval()
        return portal

    def click(self, x, y):
        portal = self._device(_POINTER)
        if not all(type(n) in (float, int) and 0 <= n <= 1 for n in (x, y)):
            raise ValueError("Choose a point inside the shared monitor.")
        if not portal.size or min(portal.size) < 1:
            raise ValueError("The desktop did not provide a logical monitor size for clicks.")
        if self.display_geometry is None:
            raise ValueError("DREN cannot locate the shared monitor. Choose a display with a distinct size.")
        width, height = portal.size
        pos = x * (width - 1), y * (height - 1)
        before = portal.cursor
        portal.notify("PointerMotionAbsolute", "udd", portal.stream, *pos)
        # The portal move is synchronous, but PipeWire can publish fresh
        # pointer metadata on its own thread while we wait for the reply.
        if self._portal is not portal or not self._ready:
            raise ValueError("The click was interrupted.")
        self._check_output()
        current = portal.cursor
        if (current is not None and before is not None and not _near_cursor(current, before)
                and not _near_cursor(current, pos)):
            raise ValueError("The pointer moved. No click was sent.")
        # Allow cursor metadata to arrive during the observation window. Later
        # keyboard or scroll bursts must never extend this click's exemption.
        self._expected = (pos, monotonic() + 3.)
        portal.notify("PointerButton", "iu", 0x110, 1)
        portal.notify("PointerButton", "iu", 0x110, 0)

    def scroll(self, delta):
        portal = self._device(_POINTER)
        if type(delta) is not int or not 1 <= abs(delta) <= 20:
            raise ValueError("Scroll by 1 to 20 steps.")
        portal.notify("PointerAxisDiscrete", "ui", 0, delta)

    def press(self, key):
        symbol = _KEYSYMS.get(key.casefold()) if isinstance(key, str) else None
        if symbol is None:
            raise ValueError("This key is unavailable in desktop control.")
        self._send_keys([symbol])

    def type_text(self, text):
        if not isinstance(text, str) or not text or not text.isprintable():
            raise ValueError("Type one line of printable text.")
        # XKB uses Latin-1 directly and a Unicode prefix for other characters.
        self._send_keys(ord(c) if ord(c) <= 255 else 0x01000000 | ord(c) for c in text)

    def _send_keys(self, symbols):
        portal = self._device(_KEYBOARD)
        for symbol in symbols:
            portal.notify("KeyboardKeysym", "iu", symbol, 1)
            portal.notify("KeyboardKeysym", "iu", symbol, 0)
            if self._portal is not portal or not self._ready:
                raise ValueError("Keyboard input was interrupted. Check the text before trying again.")
