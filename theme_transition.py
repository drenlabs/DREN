# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""A bounded, one-shot burn reveal between live desktop color themes.

Capture the old window before applying a theme. The overlay covers only the
remaining paper; the holes expose the real updated UI.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import weakref

from PIL import Image, ImageChops, ImageDraw
from PySide6.QtCore import QElapsedTimer, QEvent, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget


@dataclass(frozen=True)
class WindowSnapshot:
    window: weakref.ReferenceType
    image: QPixmap
    size: QSize


def _registry(app):
    if not hasattr(app, "_dren_theme_reveals"):
        app._dren_theme_reveals = []
    return app._dren_theme_reveals


def _eligible(window):
    try:
        return (isinstance(window, QMainWindow) and window.isVisible()
                and not window.isMinimized() and window.centralWidget() is not None
                and window.centralWidget().objectName() == "Root")
    except RuntimeError:
        return False


def cancel_reveals(app=None):
    """Immediately expose the current live theme and release previous images."""
    app = app or QApplication.instance()
    if app is None:
        return
    for overlay in list(_registry(app)):
        try:
            overlay.cancel()
        except RuntimeError:
            if overlay in _registry(app):
                _registry(app).remove(overlay)


def capture_windows(app=None):
    """Capture exactly what is visible, including any partially burned paper."""
    app = app or QApplication.instance()
    if app is None:
        return []
    snapshots = []
    for window in app.topLevelWidgets():
        if _eligible(window):
            image = window.grab()
            if not image.isNull():
                snapshots.append(WindowSnapshot(weakref.ref(window), image, QSize(window.size())))
    cancel_reveals(app)
    return snapshots


def reveal_windows(snapshots, accent, secondary, duration_ms=4200):
    """Start a reveal after applying the new theme; return its active overlays."""
    app = QApplication.instance()
    if app is None:
        return []
    cancel_reveals(app)
    overlays = []
    for snapshot in snapshots:
        window = snapshot.window()
        if not _eligible(window) or window.size() != snapshot.size:
            continue
        overlay = BurnReveal(window, snapshot.image, accent, secondary, duration_ms)
        _registry(app).append(overlay)
        overlays.append(overlay)
        overlay.start()
    return overlays


def _noise(size, cells, rng):
    small = Image.frombytes("L", cells, rng.randbytes(cells[0] * cells[1]))
    return small.resize(size, Image.Resampling.BICUBIC)


def _ignitions(width, height, rng):
    """Scatter the sites, favoring enough separation for distinct early holes."""
    sites = []
    for i in range(rng.randint(3, 5)):
        candidates = [(rng.uniform(.09, .91)*width, rng.uniform(.10, .90)*height)
                      for _ in range(20 if i else 1)]
        x, y = max(candidates, key=lambda pt: min((math.dist(pt, p[:2]) for p in sites), default=0))
        sites.append((x, y, rng.uniform(.025, .075)*min(width, height) if i else 0,
                      rng.uniform(0, math.tau)))
    return sites


def _arrival_field(size, sites, rng):
    """Earliest burn time per pixel. A single monotonic field makes colliding rims disappear."""
    w, h = size
    step = 6
    cols, rows = max(2, math.ceil(w/step)), max(2, math.ceil(h/step))
    values = []
    for j in range(rows):
        y = (j+.5)*h/rows
        for i in range(cols):
            x = (i+.5)*w/cols
            earliest = float("inf")
            for ox, oy, delay, phase in sites:
                dx, dy = x-ox, y-oy
                dy *= .86 if dy < 0 else 1.08
                angle = math.atan2(dy, dx)
                ripple = 1+.078*math.sin(angle*5+phase)+.033*math.sin(angle*9-phase)
                earliest = min(earliest, math.hypot(dx, dy)*ripple+delay)
            values.append(earliest)
    scale = 231/max(1., max(values))
    base = Image.frombytes("L", (cols, rows), bytes(round(v*scale)+12 for v in values))
    base = base.resize(size, Image.Resampling.BICUBIC)
    grain = Image.blend(_noise(size, (max(2, w//30), max(2, h//30)), rng),
                        _noise(size, (max(2, w//9), max(2, h//9)), rng), .31)
    # Long ragged tears and tiny flecks share a static grain, so consumed areas never regrow.
    texture = grain.point(lambda v: round(128+(v-128)*.072))
    return ImageChops.add(base, texture, offset=-128), grain


def _indexed(image, colors):
    w, h = image.size
    frame = QImage(image.tobytes(), w, h, w, QImage.Format_Indexed8)
    frame.setColorTable(colors)
    return frame


def _fire_palette(accent):
    # The cooler outer flame takes its tint from the destination; the inner edge
    # moves through glowing coals, vermilion and a thin hot cream highlight.
    pink = QColor(accent).blueF() > QColor(accent).greenF() + .1
    stops = [(0, (38, 4, 9, 0)), (.12, (72, 8, 22, 16)), (.28, (126, 12, 43 if pink else 20, 88)),
             (.53, (225, 35, 90 if pink else 30, 177)), (.74, (255, 87, 105 if pink else 42, 221)),
             (.90, (255, 169, 122 if pink else 88, 249)), (1, (255, 226, 186, 255))]
    colors = []
    for i in range(256):
        level = i/255.
        for (a, start), (b, end) in zip(stops, stops[1:]):
            if level <= b:
                t = (level-a)/(b-a)
                colors.append(QColor(*(round(v+(u-v)*t) for v, u in zip(start, end))).rgba())
                break
    return colors


class _BurnField:
    """Small material textures, independent of the resolution of the old UI snapshot."""

    def __init__(self, size, accent, seed=None):
        # Preserve the aspect ratio; cap CPU work even on high-DPI displays.
        scale = min(1., 840/max(size.width(), size.height()))
        self.size = (max(2, round(scale*size.width())), max(2, round(scale*size.height())))
        rng = random.Random(seed)
        w, h = self.size
        self.origins = _ignitions(w, h, rng)
        self.arrival, grain = _arrival_field(self.size, self.origins, rng)
        self.first, self.last = self.arrival.getextrema()
        self.finish = self.last+13.
        self.palette = _fire_palette(accent)
        self.phase = rng.uniform(0, math.tau)
        # The fuel has lengthwise fibers which make the flames curl and break up as they rise.
        fine = _noise(self.size, (max(2, w//6), max(2, h//15)), rng)
        self.fuel = Image.blend(grain, fine, .57)
        # Translucent gas and sparks need less resolution than the paper edge.
        self.gas_size = ((w+1)//2, (h+1)//2)
        gw, gh = self.gas_size
        self.gas_arrival = self.arrival.resize(self.gas_size, Image.Resampling.BILINEAR)
        self.gas_fuel = self.fuel.resize(self.gas_size, Image.Resampling.BILINEAR)
        self.sparks = Image.new("L", self.gas_size)
        ink = ImageDraw.Draw(self.sparks)
        for _ in range(gw*gh//230):
            x, y = rng.randrange(gw), rng.randrange(gh)
            ink.line((x,y,x,y+rng.choice((0,0,1))), fill=rng.randrange(140,255))
        gap = 10
        self.mesh = [(x, y, min(x+gap, gw), min(y+gap, gh))
                     for y in range(0, gh, gap) for x in range(0, gw, gap)]

    def layers(self, progress, seconds):
        travel = progress**1.14
        cut = self.first-5 + (self.finish-self.first+5)*travel
        mask, soot, roots, flame = [], [], [], []
        for value in range(256):
            d = value-cut
            keep = min(1., max(0., (d+.45)/.9))
            mask.append(QColor(0, 0, 0, round(255*keep)).rgba())
            # Carbonized paper fades to toasted brown on its unconsumed side.
            char = max(0., 1-max(0., d)/15.)
            soot.append(QColor(round(18-14*char), round(9-7*char), 4, round(248*char**.88)).rgba())
            roots.append(round(250*math.exp(-abs(d)/1.52)))
            flame.append(round(252*math.exp(-abs(d)/3.7)))
        edge = self.arrival.point(roots)
        ribbon = self.gas_arrival.point(flame)
        gw, gh = self.gas_size
        lift = min(36., min(gw, gh)*.16)
        phase = seconds*3.8+self.phase
        # Draw the base and tip of each flame in the same velocity field.
        # Shared vertices keep the advected material continuous across tiles.
        points = {}
        def source(x, y):
            if (x,y) not in points:
                u = x*.085+y*.039
                gas = .54 + .31*math.sin(u+phase) + .22*math.sin(x*.163-y*.072-phase*.73)
                drift = lift*gas*(.33*math.sin(u-phase*.5) + .17*math.sin(y*.091+phase))
                rise = lift*gas
                points[x,y] = ((x+drift*.34, y+rise*.32), (x+drift, y+rise))
            return points[x,y]
        bodies, tips = [], []
        for box in self.mesh:
            x0, y0, x1, y1 = box
            corners = (source(x0,y0), source(x0,y1), source(x1,y1), source(x1,y0))
            bodies.append((box, (*corners[0][0], *corners[1][0], *corners[2][0], *corners[3][0])))
            tips.append((box, (*corners[0][1], *corners[1][1], *corners[2][1], *corners[3][1])))
        body = ribbon.transform(self.gas_size, Image.Transform.MESH, bodies, Image.Resampling.BILINEAR)
        plume = ribbon.transform(self.gas_size, Image.Transform.MESH, tips, Image.Resampling.BILINEAR)
        fuel = ImageChops.offset(self.gas_fuel, round(3*math.sin(phase*.5)), -round(seconds*20))
        spark = ImageChops.offset(self.sparks, round(3*math.sin(phase*.6)), -round(seconds*42))
        spark = ImageChops.multiply(plume, spark)
        tongues = ImageChops.multiply(plume, fuel.point(lambda v: min(255, max(0, 2*v-112))))
        gas = ImageChops.screen(ImageChops.multiply(body, fuel), ImageChops.screen(tongues, spark))
        heat = ImageChops.screen(edge, gas.resize(self.size, Image.Resampling.BILINEAR))
        return _indexed(self.arrival, mask), _indexed(self.arrival, soot), _indexed(heat, self.palette)


class BurnReveal(QWidget):
    """Several holes spread through the captured UI and reveal the live theme beneath."""
    def __init__(self, window, image, accent, secondary, duration_ms=4200):
        super().__init__(window)
        self.setObjectName("ThemeBurnReveal")
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAutoFillBackground(False)
        self.setStyleSheet("background: transparent; border: none;")
        self.setGeometry(window.rect())
        self._window = weakref.ref(window)
        self._app = QApplication.instance()
        self._old = QPixmap(image)
        self._field = _BurnField(self.size(), accent)
        self._paper = QPixmap(self._old.size())
        self._paper.fill(Qt.transparent)
        self._paper.setDevicePixelRatio(self._old.devicePixelRatio())
        self._duration = max(1, min(15000, int(duration_ms)))
        self._progress = 0.0
        self._retired = False
        self._clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        window.installEventFilter(self)
        window.destroyed.connect(self._window_destroyed)

    @property
    def progress(self):
        return self._progress

    def start(self):
        self._clock.start()
        self.show()
        self.raise_()
        self.timer.start()

    def set_progress(self, progress):
        """Advance monotonically; also supports deterministic capture of frames."""
        if self._retired:
            return
        self._progress = max(self._progress, min(1.0, max(0.0, float(progress))))
        if self._progress >= 1:
            self.cancel()
        else:
            self.update()

    def _tick(self):
        self.set_progress(self._clock.elapsed()/self._duration)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Resize, QEvent.Hide, QEvent.Close, QEvent.WindowStateChange):
            self.cancel()
        return False

    def _window_destroyed(self, *_):
        self._retire(window_destroyed=True)

    def cancel(self):
        self._retire()

    def _retire(self, window_destroyed=False):
        if self._retired:
            return
        self._retired = True
        self.timer.stop()
        # The large backing image is released immediately, even before deferred
        # QWidget deletion, so fast repeated switches cannot queue snapshots.
        self._old = QPixmap()
        self._field = None
        self._paper = QPixmap()
        if self in _registry(self._app):
            _registry(self._app).remove(self)
        if not window_destroyed:
            window = self._window()
            try:
                if window is not None:
                    window.removeEventFilter(self)
                    window.destroyed.disconnect(self._window_destroyed)
                self.hide()
                self.deleteLater()
            except RuntimeError:
                pass

    def paintEvent(self, event):
        if self._retired or self._old.isNull():
            return
        painter = QPainter(self)
        if self._progress <= 0:
            painter.drawPixmap(0, 0, self._old)
            return
        mask, soot, heat = self._field.layers(self._progress, self._progress*self._duration/1000.)
        target = QRectF(self.rect())
        # Matte only the old screenshot. DestinationIn on the window's own
        # backing store would also erase the already-painted new interface.
        material = QPainter(self._paper)
        material.setRenderHint(QPainter.SmoothPixmapTransform)
        material.setCompositionMode(QPainter.CompositionMode_Source)
        material.drawPixmap(0, 0, self._old)
        material.setCompositionMode(QPainter.CompositionMode_SourceOver)
        material.drawImage(target, soot)
        material.setCompositionMode(QPainter.CompositionMode_DestinationIn)
        material.drawImage(target, mask)
        material.end()
        painter.drawPixmap(0, 0, self._paper)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawImage(target, heat)
