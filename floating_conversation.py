# SPDX-License-Identifier: GPL-3.0-only
"""Move one live Chat or Swarm between its workspace, desktop and a side dock."""
from PySide6.QtCore import (QEvent, QEasingCurve, QObject, QPoint, QRect, QRectF, QSize, QTimer,
                            Qt, QVariantAnimation)
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QWidget

from conversation_position import (DesktopPosition, owner_minimized, owner_rect,
                                   refresh_panel_areas, watch_panel_area, work_area)
from conversation_snap import (DEFAULT_SIZE, DOCKS, SNAPS, EscapeGuard, ResizeHandle, SnapPreview,
                               dock_target, open_space, resized, screen_target, snap_mode)
from glass_theme import _alpha, _mix, surface_colors, theme
from popup_widgets import GlassMenu
from swarm_chat_widgets import SwarmIconButton


class _Desktop(QWidget):
    def __init__(self, controller):
        # No transient parent: minimizing the workspace must leave this window mapped.
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                         Qt.NoDropShadowWindowHint)
        self.controller = controller
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setWindowTitle("DREN " + controller.title)
        self.setWindowIcon(controller.owner.windowIcon())
        self.setScreen(controller.owner.screen())
        for action in (*controller.owner.zoom_actions, *getattr(controller.owner, "session_actions", ())):
            self.addAction(action)

    def closeEvent(self, event):
        event.ignore()
        self.controller.restore()

    def wheelEvent(self, event):
        if not self.controller.owner._zoom_wheel(event):
            super().wheelEvent(event)


class _DragSurface(QWidget):
    """Keep Wayland pointer coordinates relative to a stationary input surface."""
    def __init__(self, controller, screen, *, icon):
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                         Qt.NoDropShadowWindowHint | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.controller = controller
        self.icon = icon
        self.panel = QRect()
        self.setWindowTitle("DREN icon drag" if icon else "DREN panel drag")
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.setScreen(screen)
        self.position = DesktopPosition(self, preview=True)
        if self.position.shell is not None:
            self.position.shell.setProperty("scope", "dren-icon-drag" if icon else "dren-panel-drag")
            self.position.shell.setProperty("layer", 3)
        self.retire = QTimer(self)
        self.retire.setSingleShot(True)
        self.retire.timeout.connect(self.hide)
        controller.owner.destroyed.connect(self.deleteLater)

    def follow(self, rect, screen, bounds, edge=""):
        starting = not self.isVisible() or self.retire.isActive()
        self.retire.stop()
        if edge:
            # Never commit a size and an origin separately while resizing.
            # Keep a fixed transparent canvas spanning only the range of
            # this handle. Paint the old and new panel areas together.
            if starting:
                extent = QRect(QPoint(bounds.left() if "left" in edge else rect.left(),
                                      bounds.top() if "top" in edge else rect.top()),
                               QPoint(bounds.right() if "right" in edge else rect.right(),
                                      bounds.bottom() if "bottom" in edge else rect.bottom()))
                self.position.set_rect(extent, screen, bounds)
                self.position.finish_move()
            previous = self.panel
            self.panel = rect.translated(-self.position.rect().topLeft())
            self.update(previous.united(self.panel))
        else:
            self.position.set_rect(rect, screen, bounds)
            self.position.finish_move()
            self.panel = self.rect()
        if not self.isVisible():
            self.show()
            if self.icon:
                self.controller.bubble.update()

    def paintEvent(self, event):
        if self.icon:
            self.controller.bubble.paint_icon(self)
        elif not self.retire.isActive():
            # Paint the original widget tree, including live text. Limit
            # transcript reflow to exposed frames, not every input sample.
            card = self.controller.card
            card.resize(self.panel.size())
            with QPainter(self) as painter:
                card.render(painter, self.panel.topLeft(), renderFlags=QWidget.RenderFlag.DrawChildren)


class _Grip(QWidget):
    def menu(self):
        return self.options

    def team_label(self):
        controller = self.parentWidget().controller
        if not controller.chat and len(getattr(controller.owner, "swarm_pages", ())) > 1:
            return controller.title
        return ""

    def paintEvent(self, event):
        with QPainter(self) as paint:
            paint.setRenderHint(QPainter.Antialiasing)
            paint.setPen(Qt.NoPen)
            ink = surface_colors(self)["ink"]
            paint.setBrush(_alpha(ink, 184 if self.underMouse() or self.hasFocus() else 94))
            x = self.parentWidget().width()/2 - self.x() - 23
            paint.drawRoundedRect(QRectF(x, (self.height()-5)/2, 46, 5), 2.5, 2.5)
            label = self.team_label()
            if label and x > 26:
                # Keep the entire header draggable. Text has no child widget,
                # does not shift the handle, and ends before its center mark.
                bounds = QRect(12, 0, int(x)-24, self.height())
                font = self.font()
                font.setWeight(QFont.Medium)
                paint.setFont(font)
                paint.setPen(_alpha(ink, 198))
                text = paint.fontMetrics().elidedText(label, Qt.ElideRight, bounds.width())
                paint.drawText(bounds, Qt.AlignVCenter | Qt.AlignLeft, text)


class _Card(QWidget):
    def __init__(self, controller):
        super().__init__(controller.window)
        self.setObjectName("FloatingConversation")
        self.setAccessibleName(controller.title)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(5, 4, 5, 4)
        self.body.setSpacing(0)
        row = QHBoxLayout()
        row.setSpacing(1)
        self.body.addLayout(row)
        self.controller = controller
        self.menu_button = self.grip = _Grip()
        self.grip.setFocusPolicy(Qt.StrongFocus)
        menu = self.grip.options = GlassMenu(self.grip, anchored=True)
        menu.aboutToShow.connect(lambda: controller.populate(menu))
        self.grip.setMinimumHeight(30)
        self.grip.setCursor(Qt.OpenHandCursor)
        self.grip.setAccessibleName("Move " + controller.title)
        self.grip.setToolTip("Drag to a screen edge to snap, or to a side of DREN to dock. "
                             "Right-click for options. Shift+Arrow resizes.")
        row.addWidget(self.grip, 1)
        def button(glyph, title, action):
            b = SwarmIconButton(glyph, title)
            b.setFixedSize(32, 30)
            b.clicked.connect(action)
            row.addWidget(b)
            return b
        self.minimize = button("minimize", "Minimize to icon", controller.minimize)
        self.expand = button("expand", "Full view", controller.toggle_full)
        self.back = button("remove", "Return to DREN", controller.restore)
        self.edge = ""
        self.handles = {edge: ResizeHandle(self, edge, controller)
                        for edge in ("top", "bottom", "left", "right", "top-left", "top-right",
                                     "bottom-left", "bottom-right")}

    def arrange_handles(self):
        mode = self.controller.mode
        edges = {"full": (), "left": ("top", "right", "top-right"), "right": ("top", "left", "top-left"),
                 "snap-left": ("right",), "snap-right": ("left",)}.get(mode, self.handles)
        for handle in self.handles.values():
            handle.arrange(self.width(), self.height(), edges)

    def resizeEvent(self, event):
        self.arrange_handles()
        super().resizeEvent(event)

    def paintEvent(self, event):
        colors = surface_colors(self)
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            base = colors['field']
            tint = theme().intensity
            fill = QLinearGradient(0, 0, self.width()*.5, self.height())
            fill.setColorAt(0, _alpha(_mix(base, colors['accent'], .19*tint), 251))
            fill.setColorAt(.42, _alpha(_mix(base, colors['raised'], .45), 250))
            fill.setColorAt(1, _alpha(base, 251))
            p.setBrush(fill)
            p.setPen(QPen(QColor(colors["accent"] if self.edge else colors["line"]), 2 if self.edge else 1.2))
            p.drawRoundedRect(rect, 19, 19)


class FloatingConversation(QObject):
    """The original widget tree retains the worker, history, editor and undo stack."""

    def __init__(self, owner, page, *, chat=False):
        super().__init__(page)
        self.owner, self.page, self.chat = owner, page, chat
        self.title = "Chat" if chat else "Agent Swarm"
        self.bubble = page.chat_bubble if chat else page.sheet.bubble
        self.content = page.chat_column if chat else page.stages
        self.editor = page.prompt if chat else page.goal
        self.window = self.card = self.position = None
        self.mode = "workspace"
        self.icon_rect, self.compact_rect = QRect(), QRect()
        self.compact_size = QSize(DEFAULT_SIZE)
        self._dock_size = QSize()
        self._snap_width = 0
        self.preview = None
        self._escape = EscapeGuard(self)
        self._drag = None
        self._drag_icon = None
        self._drag_card = None
        self._initial_edge = ""
        self._screen = None
        self._disposing = False
        self.motion = QVariantAnimation(self)
        self.motion.setEasingCurve(QEasingCurve.OutCubic)
        self.motion.setDuration(180)
        self.motion.valueChanged.connect(self._frame)
        self.bubble.clicked.disconnect(page.show_conversation if chat else page.sheet.restore_swarm)
        self.bubble.clicked.connect(self.open)
        owner.installEventFilter(self)

    @property
    def docked(self):
        return self.mode in DOCKS

    @property
    def detached(self):
        return self.mode not in ("workspace", "icon")

    def refresh_team_label(self):
        if self.card and not self._disposing and not self.chat:
            self.card.grip.setAccessibleName("Move " + self.title)
            self.card.grip.update()

    def _ensure(self):
        if self.window:
            return
        self.window = _Desktop(self)
        self.position = DesktopPosition(self.window)
        if self.position.shell is not None:
            self.window.windowHandle().installEventFilter(self)
        self.card = _Card(self)
        self.card.hide()
        self.card.installEventFilter(self)
        self.bubble.setParent(self.window)
        self.bubble.installEventFilter(self)
        self.card.grip.installEventFilter(self)
        self.window.installEventFilter(self)
        self.owner.destroyed.connect(self.window.deleteLater)
        app = QApplication.instance()
        app.screenRemoved.connect(self._screens_changed)
        app.screenAdded.connect(self._watch_screen)
        for screen in app.screens():
            self._watch_screen(screen)

    def _watch_screen(self, screen):
        if self.position.shell is not None:
            watch_panel_area(screen, self._panel_area_changed)
        screen.availableGeometryChanged.connect(self._screens_changed)
        screen.geometryChanged.connect(self._screens_changed)

    def _panel_area_changed(self, screen):
        if self._disposing or self.mode == "workspace":
            return
        if self._drag:
            if self._drag[2] and self._last_move is not None and self._output(self._last_move) is screen:
                self._preview(*self._target(self._last_move, work_area(screen, self.owner)))
            return
        if self.docked or self._screen is not screen:
            return
        bounds = work_area(screen, self.owner)
        rect = self.position.rect()
        if self.mode == "full" or self.mode in SNAPS:
            rect = screen_target(self.mode, bounds, self._snap_width)
        elif bounds.contains(rect):
            return
        self.motion.stop()
        self._frame(rect)

    def _screens_changed(self, *_):
        if self._disposing or self.mode == "workspace" or not QApplication.screens():
            return
        self.abort_drag()
        if self.docked:
            self._layout_dock()
        else:
            self._place(self.mode, self.position.rect(), animate=False)

    def _output(self, point):
        return (QApplication.screenAt(point) or
                (self._screen if self._screen in QApplication.screens() else None) or
                self.owner.screen() or QApplication.primaryScreen())

    def _frame(self, rect):
        if self.docked:
            self.card.setGeometry(rect)
        else:
            self.position.set_rect(rect, self._screen)
            (self.bubble if self.mode == "icon" else self.card).setGeometry(self.window.rect())

    def _settle(self, rect, animate=True):
        self.motion.stop()
        state = theme()
        if animate and state.motion and state.intensity:
            # Settle over the last few pixels without reflowing a long transcript on every frame.
            self.motion.setStartValue(rect.translated(0, min(15, rect.height() // 5)))
            self.motion.setEndValue(rect)
            self._frame(self.motion.startValue())
            self.motion.start()
        else:
            self._frame(rect)

    def _place(self, mode, source, *, animate=True):
        self.motion.stop()
        if self.position.shell is not None:
            refresh_panel_areas()
        self.mode = mode
        screen = (self._output(source.center()) if source.isValid() else
                  self._screen if self._screen in QApplication.screens() else self.owner.screen())
        self._screen = screen
        bounds = work_area(screen, self.owner)
        if mode == "icon":
            side = self.bubble.SIDE + 8
            rect = QRect(0, 0, side, side)
            if source.isValid():
                rect.moveCenter(source.center())
            else:
                rect.moveBottom(bounds.bottom() - 64)
                rect.moveLeft(bounds.left()+22 if self.chat else bounds.right()-side-22)
        elif mode == "full" or mode in SNAPS:
            rect = screen_target(mode, bounds, self._snap_width)
        else:
            rect = QRect(QPoint(), self.compact_size.boundedTo(bounds.size()))
            rect.moveCenter(source.center())
        if mode == "icon" or (mode == "compact" and source == self.icon_rect and not self.compact_rect.isValid()):
            peers = [self.owner.chat_page.desktop]
            peers.extend(page.sheet.desktop for page in getattr(self.owner, "swarm_pages", ()))
            # A user-placed icon may intentionally sit over a panel. Respect
            # that position while still preventing two icons from coinciding.
            used = [peer.position.rect() for peer in peers if peer and peer is not self and
                    (peer.mode == "icon" or ((mode == "compact" or not source.isValid())
                                             and peer.detached and not peer.docked))]
            rect = open_space(rect, bounds, used)
        active = QApplication.activeWindow()
        self._settle(rect, animate and mode not in SNAPS)
        self.window.show()
        if mode != "icon":
            self.window.raise_()
        elif active is self.owner:
            # Some window managers activate even a non-activating tool window.
            self.owner.activateWindow()

    def ensure_icon(self, *, screen=None):
        if self.mode == "workspace":
            if screen in QApplication.screens():
                self._screen = screen
            self.minimize()

    def minimize(self):
        if self._disposing or self.owner.closing:
            return
        self._ensure()
        self._cancel()
        if self.mode == "compact":
            self.compact_rect = self.position.rect()
        if self.detached:
            self._return_content()
        self.card.hide()
        self.bubble.show()
        self._place("icon", self.icon_rect)

    def open(self, *, mode="compact", target=None):
        if self.mode != "icon":
            return
        self.motion.stop()
        if mode == "compact":
            self.icon_rect = self.position.rect()
        self.bubble.hide()
        self.card.body.addWidget(self.content, 1)
        self.page.set_compact_conversation(True)
        self.content.show()
        origin = self.compact_rect if self.compact_rect.isValid() else self.icon_rect
        self._present(mode, target or origin)
        # Reparenting into a tool window can reset inherited font sizes.
        self.owner._apply_zoom()

    def _configure_card(self, mode):
        expanded = mode == "full" or mode in SNAPS
        self.card.expand.set_glyph("workspace" if expanded else "expand")
        hint = "Compact view" if expanded else "Full view"
        self.card.expand.setAccessibleName(hint)
        self.card.expand.setToolTip(hint)

    def _present(self, mode, rect):
        self._cancel()
        self._snap_width = 0
        self._configure_card(mode)
        if mode in DOCKS:
            self.window.hide()
            self.card.setParent(self.owner)
            self.mode = mode
            self._layout_dock(animate=True)
            self.owner.activate()
        else:
            if self.docked:
                self.card.setParent(self.window)
            # Preserve the exact pointer anchor after undocking. On Wayland the
            # next press reuses the surface position at pointer-enter time.
            self._place(mode, rect, animate=mode != "full" and not self.docked)
        self.card.show()
        self.card.arrange_handles()
        self.card.raise_()
        self.editor.setFocus(Qt.OtherFocusReason)

    def _layout_dock(self, *, animate=False):
        target = self._dock_target(self.mode)
        self._settle(target, animate)

    def _dock_target(self, side):
        size = self._dock_size if self._dock_size.isValid() else self.compact_size
        return dock_target(side, self.owner.rect(), size)

    def toggle_full(self):
        if self.mode == "full" or self.mode in SNAPS:
            self._present("compact", self.compact_rect if self.compact_rect.isValid() else self._global_rect())
        elif self.detached:
            self.compact_rect = self._global_rect()
            self._present("full", self.compact_rect)

    def _global_rect(self):
        if not self.docked:
            return self.position.rect()
        return self.card.geometry().translated(self._owner_origin())

    def _owner_origin(self):
        frame = owner_rect(self.owner)
        return frame.topLeft() + QPoint(0, max(0, frame.height() - self.owner.height()))

    def _return_content(self):
        self.motion.stop()
        self.card.hide()
        self.content.hide()
        self.page.set_compact_conversation(False)
        if self.chat:
            self.page.browser_splitter.insertWidget(0, self.content)
            self.content.setVisible(not self.page.workspace_focused)
        else:
            self.page.sheet.surface.layout().addWidget(self.content, 1)
            self.content.show()
        if self.docked:
            self.card.setParent(self.window)

    def embed(self):
        if self.mode == "workspace":
            return
        self._cancel()
        if self.mode == "icon":
            self.icon_rect = self.position.rect()
        elif self.detached:
            if self.mode == "compact":
                self.compact_rect = self.position.rect()
            self._return_content()
        self.mode = "workspace"
        self.window.hide()
        self.bubble.hide()

    def restore(self):
        self.embed()
        if self.chat:
            self.owner.open_chat()
        else:
            self.owner.show_swarm(page=self.page)
            self.owner.activate()
        self.editor.setFocus(Qt.OtherFocusReason)

    def dispose(self):
        self._disposing = True
        self.embed()
        if self.window:
            self.window.deleteLater()
        if self.preview:
            self.preview.deleteLater()
        if self._drag_icon:
            self._drag_icon.deleteLater()
        if self._drag_card:
            self._drag_card.deleteLater()

    def populate(self, menu):
        if self.position.shell is not None:
            refresh_panel_areas()
        menu.clear()
        if hasattr(self.owner, "populate_session_tools"):
            self.owner.populate_session_tools(menu, self.page)
            menu.addSeparator()
        if self.mode == "icon":
            menu.addAction("Open " + self.title, self.open)
        elif self.docked or self.mode in SNAPS:
            menu.addAction("Float on desktop", lambda: self._present("compact", self._global_rect()))
        for side in DOCKS:
            if side != self.mode:
                menu.addAction("Dock " + side, lambda checked=False, s=side: self._apply_target(s))
        sizes = menu.addMenu("Window size")
        for mode, text in (("snap-left", "Snap left"), ("snap-right", "Snap right"), ("full", "Full view")):
            sizes.addAction(text, lambda checked=False, m=mode: self._apply_target(m))
        sizes.addAction("Reset size", self.reset_size)
        menu.addSeparator()
        menu.addAction("Return to DREN", self.restore)
        menu.addAction("Show tabs", self._tabs)

    def _apply_target(self, mode, rect=None, origin=None):
        if self.mode == "compact":
            self.compact_rect = origin or self._global_rect()
        rect = rect or self._global_rect()
        if self.mode == "icon":
            self.icon_rect = origin or self._global_rect()
            if not self.compact_rect.isValid():
                self.compact_rect = self.icon_rect
            self.open(mode=mode, target=rect)
        else:
            self._present(mode, rect)

    def reset_size(self):
        self._dock_size = QSize()
        self.compact_size = QSize(DEFAULT_SIZE)
        if self.mode == "icon":
            self.open()
        elif self.docked:
            self._layout_dock()
        else:
            self._present("compact", self._global_rect())

    def _tabs(self):
        self.restore()
        dock = self.page.workspace_dock if self.chat else self.page.browser_dock
        if dock.tabs.count():
            dock.show_workspace()
        else:
            dock.open_start()

    def _point(self, event, widget):
        if self.docked:
            return self._owner_origin() + widget.mapTo(self.owner, event.position().toPoint())
        return self.position.pointer(event)

    def _follow_card(self, rect, screen, bounds, edge=""):
        if self._drag_card is None:
            self._drag_card = _DragSurface(self, screen, icon=False)
        # Keep the pressed handle mapped and grabbed. Park the card just
        # outside the input window's clip, then draw it on the drag layer.
        self.card.move(0, self.window.height())
        self._drag_card.follow(rect, screen, bounds, edge)

    def _drop_layer(self, rect, screen, bounds):
        self._cancel(handoff=True)
        # Remap after release for a fresh pointer enter on the next grab.
        self.window.hide()
        self.position.set_rect(rect, screen, bounds)
        if self.mode != "icon":
            self.card.setGeometry(self.window.rect())
        self.window.show()
        self._screen = screen

    def _cancel(self, *, handoff=False):
        self.motion.stop()
        self._drag = None
        self._initial_edge = ""
        if self._drag_icon and self._drag_icon.isVisible():
            if handoff:
                # Normally retired immediately after the first real paint.
                # Bound the lifetime if the compositor withholds exposure.
                self._drag_icon.retire.start(150)
            else:
                self._drag_icon.hide()
            self.bubble.update()
        if self._drag_card and self._drag_card.isVisible():
            if handoff:
                self._drag_card.retire.start(150)
            else:
                self._drag_card.hide()
                self.card.setGeometry(self.window.rect())
        QApplication.instance().removeEventFilter(self._escape)
        if self.preview:
            self.preview.hide()
        if self.card:
            self.card.edge = ""
            self.card.grip.setCursor(Qt.OpenHandCursor)
            self.card.update()
        self.bubble.setDown(False)
        self.bubble.setCursor(Qt.PointingHandCursor)

    def abort_drag(self):
        if not self._drag:
            return
        origin = self._drag[1]
        self._cancel()
        if self.docked:
            self._layout_dock()
        else:
            self.position.set_rect(origin, self._output(origin.center()))
            self.position.finish_move()
            (self.bubble if self.mode == "icon" else self.card).setGeometry(self.window.rect())

    def _target(self, pos, bounds):
        frame = owner_rect(self.owner) if self.owner.isVisible() and not owner_minimized(self.owner) else None
        mode = snap_mode(pos, bounds, frame, self.card.edge)
        if self._initial_edge:
            # A rim press can already be inside the workspace dock strip.
            # Sliding parallel to it is a move, not a request to dock.
            if mode == self._initial_edge:
                delta = pos - self._drag[0]
                towards = (-delta.y() if mode == "full" else
                           delta.x() if mode.endswith("right") else -delta.x())
                if towards < 8:
                    return "", QRect()
            self._initial_edge = ""
        if mode in DOCKS:
            return mode, self._dock_target(mode).translated(self._owner_origin())
        if mode:
            return mode, screen_target(mode, bounds)
        return "", QRect()

    def _preview(self, mode, rect):
        if mode:
            output = self._output(rect.center())
            if not self.preview:
                self.preview = SnapPreview(self, output)
            self.preview.show_target(rect, output)
        elif self.preview:
            self.preview.hide()
        if self.card.edge != mode:
            self.card.edge = mode
            self.card.update()

    def _resize(self, handle, origin, delta, commit):
        screen = self._output(origin.center())
        bounds = (self.owner.rect().adjusted(8, 8, -8, -8).translated(self._owner_origin())
                  if self.docked else work_area(screen, self.owner))
        hint = self.card.minimumSizeHint().boundedTo(DEFAULT_SIZE).expandedTo(QSize(360, 320))
        rect = resized(origin, delta, handle, bounds, hint)
        if self.docked:
            self.card.setGeometry(rect.translated(-self._owner_origin()))
            if commit:
                self._dock_size = rect.size()
        else:
            if not commit and self.position.shell is not None:
                self._follow_card(rect, screen, bounds, handle)
                return
            if self._drag_card and self._drag_card.isVisible() and not self._drag_card.retire.isActive():
                self._drop_layer(rect, screen, bounds)
            else:
                self.position.set_rect(rect, screen, bounds)
                self.card.setGeometry(self.window.rect())
            if commit:
                if self.mode in SNAPS:
                    self._snap_width = rect.width()
                else:
                    self.compact_rect, self.compact_size = rect, rect.size()

    def _move(self, widget, event, release):
        start, origin, dragging = self._drag
        # A Wayland release repeats the last local point after the window moved.
        if release and self._replayed and self._last_move is None:
            # The first click after a drag can replay the previous motion's
            # stale surface coordinates for *both* press and release.
            pos = start
        elif release and self._last_move is not None and QApplication.platformName().startswith("wayland"):
            pos = self._last_move
        else:
            pos = self._point(event, widget)
            self._last_move = pos
        delta = pos-start
        if isinstance(widget, ResizeHandle):
            self._resize(widget.edge, origin, delta, release)
            if release and self._drag:
                self._cancel()
            return
        icon = widget is self.bubble
        threshold = min(4, QApplication.startDragDistance())
        if not dragging and delta.manhattanLength() < threshold:
            if release:
                self._cancel()
                if icon and (widget.rect().contains(event.position().toPoint()) or self._replayed):
                    widget.click()
            return
        self._drag = start, origin, True
        widget.setCursor(Qt.ClosedHandCursor)
        rect = origin.translated(delta)
        screen = self._output(pos)
        bounds = work_area(screen, self.owner)
        if self.mode in SNAPS or self.mode == "full":
            rect.setSize(self.compact_size.boundedTo(bounds.size()))
            rect.moveLeft(pos.x() - round(rect.width() * (start.x()-origin.x()) / max(1, origin.width())))
        edge, target = self._target(pos, bounds)
        if self.docked:
            self.card.move(rect.topLeft()-self._owner_origin())
        elif self.position.shell is not None:
            # A moving input layer can receive events for the previous frame
            # or suppress consecutive identical local positions. Keep the
            # implicit grab fixed until release and move only the artwork.
            if not release:
                if icon:
                    if self._drag_icon is None:
                        self._drag_icon = _DragSurface(self, screen, icon=True)
                    self._drag_icon.follow(rect, screen, bounds)
                else:
                    self._follow_card(rect, screen, bounds)
                self._preview(edge, target)
                return
            if edge:
                self._cancel()
                self._apply_target(edge, target, origin)
                return
            if not icon and self.mode != "compact":
                # Dragging out of a snap already restored the compact size.
                # Do not play the opening animation at the new position.
                self.mode = "compact"
                self._snap_width = 0
                self._configure_card(self.mode)
                self.card.arrange_handles()
            self._drop_layer(rect, screen, bounds)
            if icon:
                self.icon_rect = self.position.rect()
                self.compact_rect = QRect()
            else:
                self.compact_rect = self.position.rect()
            return
        else:
            self.position.set_rect(rect, screen, bounds)
            (self.bubble if icon else self.card).setGeometry(self.window.rect())
        if not release:
            self._preview(edge, target)
            return
        self._cancel()
        self.position.finish_move()
        if edge:
            self._apply_target(edge, target, origin)
        elif icon:
            self.icon_rect = self.position.rect()
            self.compact_rect = QRect()
        elif self.mode != "compact":
            self._present("compact", rect)
        else:
            self._screen = screen
            self.compact_rect = self.position.rect()

    def _resize_key(self, key):
        if self.mode == "full":
            return False
        horizontal = key in (Qt.Key_Left, Qt.Key_Right)
        edge = ("left" if self.mode in ("right", "snap-right") else "right") if horizontal else (
            "top" if self.docked else "bottom")
        if not self.card.handles[edge].isVisible():
            return False
        increment = -24 if key in (Qt.Key_Left, Qt.Key_Up) else 24
        self._resize(edge, self._global_rect(), QPoint(increment, 0) if horizontal else QPoint(0, increment), True)
        return True

    def eventFilter(self, obj, event):
        kind = event.type()
        if self._disposing:
            return False
        if obj is self.card:
            if kind == QEvent.Paint and self._drag_card and self._drag_card.retire.isActive():
                self._drag_card.retire.start(0)
            return False
        if (kind == QEvent.Paint and obj is self.bubble and self._drag_icon
                and self._drag_icon.isVisible()):
            if self._drag_icon.retire.isActive():
                # Let Qt flush the remapped button before retiring the artwork.
                self._drag_icon.retire.start(0)
            else:
                self._drag_icon.update()
                return True
        if obj is self.owner:
            if kind == QEvent.Resize and self.docked:
                self._layout_dock()
            return False
        right_double = kind == QEvent.MouseButtonDblClick and event.button() == Qt.RightButton
        if self.window and obj is self.window.windowHandle():
            # Near the screen edge Qt may open the icon menu under the
            # pointer on press, then send the same click to dismiss it.
            if right_double and self.mode == "icon" and self.card.grip.menu().isVisible():
                return True
            return False
        if kind == QEvent.KeyPress and event.key() == Qt.Key_Escape:
            if self._drag:
                self.abort_drag()
            elif self.mode == "full" or self.mode in SNAPS:
                self.toggle_full()
            elif self.detached:
                self.minimize()
            else:
                self.restore()
            return True
        if obj is self.window and self.mode == "icon" and kind in (
                QEvent.MouseButtonPress, QEvent.MouseMove, QEvent.MouseButtonRelease):
            obj = self.bubble
        elif obj is self.window:
            return False
        # Qt can deliver a second right press as a double-click without a
        # context-menu event, even when the first menu was dismissed.
        repeat_menu = right_double and obj in (self.card.grip, self.bubble)
        if repeat_menu or kind == QEvent.ContextMenu or (kind == QEvent.KeyPress and (
                event.key() == Qt.Key_Menu or event.key() == Qt.Key_F10 and event.modifiers() & Qt.ShiftModifier)):
            menu = self.card.grip.menu()
            if not menu.isVisible():
                menu.popup(obj.mapToGlobal(obj.rect().center()))
            return True
        if kind in (QEvent.UngrabMouse, QEvent.TouchCancel, QEvent.Hide, QEvent.WindowDeactivate) and self._drag:
            self.abort_drag()
        if kind == QEvent.MouseButtonDblClick and obj is self.card.grip and event.button() == Qt.LeftButton:
            self.toggle_full()
            return True
        icon_double = kind == QEvent.MouseButtonDblClick and obj is self.bubble
        if (kind == QEvent.MouseButtonPress or icon_double) and event.button() == Qt.LeftButton:
            if self.position.shell is not None:
                refresh_panel_areas()
            self.motion.stop()
            self._replayed = (obj is self.bubble and self.position.shell is not None
                              and not obj.rect().contains(event.position().toPoint()))
            self._last_move = None
            point = self.position.rect().center() if self._replayed else self._point(event, obj)
            self._drag = point, self._global_rect(), False
            QApplication.instance().installEventFilter(self._escape)
            if obj is self.bubble:
                screen = self._output(point)
                frame = owner_rect(self.owner) if self.owner.isVisible() and not owner_minimized(self.owner) else None
                self._initial_edge = snap_mode(point, work_area(screen, self.owner), frame, "")
                obj.setDown(True)
            return True
        if self._drag and kind in (QEvent.MouseMove, QEvent.MouseButtonRelease):
            self._move(obj, event, kind == QEvent.MouseButtonRelease)
            return True
        if kind == QEvent.KeyPress and obj is self.card.grip and event.modifiers() & Qt.ShiftModifier:
            if event.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
                return self._resize_key(event.key())
        if kind == QEvent.KeyPress and obj is self.bubble:
            step = {Qt.Key_Left: QPoint(-24, 0), Qt.Key_Right: QPoint(24, 0),
                    Qt.Key_Up: QPoint(0, -24), Qt.Key_Down: QPoint(0, 24)}.get(event.key())
            if step:
                self._place("icon", self.position.rect().translated(step), animate=False)
                self.compact_rect = QRect()
                return True
        return False
