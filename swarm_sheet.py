# SPDX-License-Identifier: GPL-3.0-only
"""A movable native sheet over the existing Chat workspace."""
from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRect, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QKeySequence, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import QApplication, QHBoxLayout, QWidget

from glass_theme import _alpha, theme
from swarm_bubble import SwarmBubble
from swarm_transition import SwarmEntrance, blurred_frame


def paint_veil(painter, rect, glass, opacity):
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    outline = QPainterPath()
    outline.addRoundedRect(QRectF(rect), 26, 26)
    painter.setClipPath(outline)
    if not glass.isNull():
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setOpacity(opacity * .66 * theme().intensity)
        painter.drawPixmap(rect, glass)
    painter.setOpacity(opacity)
    painter.fillRect(rect, _alpha("#090712", 52))
    painter.restore()


class SwarmTitleBar(QWidget):
    """The title and grip move the sheet. Buttons keep their own mouse events."""

    def __init__(self, sheet):
        super().__init__(sheet.surface)
        self.sheet = sheet
        self.origin = None
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(3, 11, 0, 0)
        self.row.setSpacing(8)
        self.setFocusPolicy(Qt.TabFocus)
        self.setCursor(Qt.OpenHandCursor)
        self.setAccessibleName("Move Agent Swarm")
        self.setToolTip("Drag up to fill the workspace or to either side to dock. Double-click to reset.")
        self.setAccessibleDescription("Use Shift with Up to expand or Left and Right to dock. Home resets the layout.")

    def paintEvent(self, event):
        active = self.underMouse() or self.hasFocus() or self.origin is not None
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(_alpha(theme().colors["ink"], 220 if active else 128))
            painter.drawRoundedRect(QRectF(self.width() / 2 - 22, 2, 44, 4), 2, 2)

    def event(self, event):
        if event.type() in (QEvent.Enter, QEvent.Leave, QEvent.FocusIn, QEvent.FocusOut):
            self.update()
        elif event.type() in (QEvent.UngrabMouse, QEvent.WindowDeactivate, QEvent.Hide):
            self.cancel_drag()
        return super().event(event)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        sheet = self.sheet
        sheet.animation.stop()
        self.origin = event.globalPosition().toPoint()
        self.start = sheet.surface.geometry()
        self.previous = sheet.placement, sheet.floating, sheet.side_docked, sheet.full_swarm
        self.dragging = False
        self.setCursor(Qt.ClosedHandCursor)
        self.update()

    def mouseMoveEvent(self, event):
        if self.origin is None:
            return
        sheet = self.sheet
        cursor = event.globalPosition().toPoint()
        delta = cursor - self.origin
        if not self.dragging:
            if delta.manhattanLength() < 8 and delta.y() > -5:
                return
            self.dragging = True
            if sheet.full_swarm:
                sheet.full_swarm = False
                if sheet.split:
                    sheet.position_surface(1.)
            if not sheet.split:
                sheet.floating = True
                sheet.side_docked = False
                if sheet.glass.isNull():
                    sheet.capture()
            # Keep the grab point under the hand even when leaving a tiled size.
            grab = sheet.mapFromGlobal(self.origin) - self.start.topLeft()
            width = sheet.target_rect().width()
            if sheet.split:
                width = max(470, round(width * .94))
            self.anchor = QPoint(round(grab.x() * width / self.start.width()), grab.y())
            self.drag_width = width
        point = sheet.mapFromGlobal(cursor)
        pos = point - self.anchor
        edge = None
        if sheet.split:
            rect = sheet.target_rect()
            rect.setWidth(self.drag_width)
            x = max(8, min(sheet.width() - rect.width() - 8, pos.x()))
            inset = min(32, rect.height() // 20)
            rect.adjust(0, inset, 0, -inset)
            rect.moveLeft(x)
            sheet.surface.setGeometry(rect)
            sheet.surface.update()
            sheet.update()
            edge = Qt.RightEdge if point.x() >= sheet.width() // 2 else Qt.LeftEdge
        else:
            sheet.move_to(pos)
            # Accept either the pointer or the leading edge of a moving sheet.
            area, travel = sheet.bounds()
            if point.x() <= 36 or (travel.x() and delta.x() < 0 and pos.x() <= area.left() + 18):
                edge = Qt.LeftEdge
            elif point.x() >= sheet.width() - 36 or (travel.x() and delta.x() > 0
                                                   and pos.x() >= area.left() + travel.x() - 18):
                edge = Qt.RightEdge
        # A horizontal pull on the already full-width grip should still detach it.
        rising = delta.y() < 0 and (self.start.width() < sheet.width() or -delta.y() > abs(delta.x()))
        near_top = point.y() <= (36 if sheet.preview.edge == Qt.TopEdge else 24)
        if not sheet.split and delta.y() <= -8:
            near_top = near_top or pos.y() <= area.top()
        if near_top and rising and 36 < point.x() < sheet.width() - 36:
            edge = Qt.TopEdge
        sheet.preview.set_edge(edge)

    def end_drag(self):
        self.origin = None
        self.sheet.preview.set_edge(None)
        self.setCursor(Qt.OpenHandCursor)
        self.update()

    def cancel_drag(self):
        if self.origin is not None:
            self.end_drag()
            sheet = self.sheet
            sheet.placement, sheet.floating, sheet.side_docked, sheet.full_swarm = self.previous
            if not sheet.floating:
                sheet.glass = QPixmap()
            sheet.position_surface(1.)

    def mouseReleaseEvent(self, event):
        if self.origin is None or event.button() != Qt.LeftButton:
            return
        self.mouseMoveEvent(event)
        if not self.dragging:
            self.cancel_drag()
            return
        edge = self.sheet.preview.edge
        self.end_drag()
        if edge == Qt.TopEdge:
            self.sheet.placement = self.previous[0]
            self.sheet.expand_swarm()
        elif edge is not None:
            self.sheet.dock(edge == Qt.RightEdge)
        else:
            self.sheet.save_position()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.cancel_drag()
            self.sheet.reset_position()

    def keyPressEvent(self, event):
        steps = {Qt.Key_Left: QPoint(-24, 0), Qt.Key_Right: QPoint(24, 0),
                 Qt.Key_Up: QPoint(0, -24), Qt.Key_Down: QPoint(0, 24)}
        if event.key() in steps or event.key() == Qt.Key_Home:
            self.cancel_drag()
        if event.key() == Qt.Key_Up and event.modifiers() & Qt.ShiftModifier:
            self.sheet.expand_swarm()
        elif (self.sheet.split or self.sheet.full_swarm or event.modifiers() & Qt.ShiftModifier) and event.key() in steps:
            if event.key() in (Qt.Key_Left, Qt.Key_Right):
                self.sheet.dock(event.key() == Qt.Key_Right)
        elif event.key() in steps:
            self.sheet.floating = True
            self.sheet.side_docked = False
            if self.sheet.glass.isNull():
                self.sheet.capture()
            self.sheet.position_surface(1.)
            self.sheet.move_to(self.sheet.surface.pos() + steps[event.key()])
            self.sheet.save_position()
        elif event.key() == Qt.Key_Home:
            self.sheet.reset_position()
        else:
            super().keyPressEvent(event)


class FrostedSurface(QWidget):
    width_changed = Signal()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.width_changed.emit()

    def paintEvent(self, event):
        layer = self.parentWidget()
        colors = theme().colors
        strength = theme().intensity
        rect = QRectF(self.rect()).adjusted(.7, .7, -.7, -.7)
        outline = QPainterPath()
        outline.addRoundedRect(rect, 24, 24)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.setClipPath(outline)
            if layer.work_open and self is layer.surface:
                # Preserve readable type as the panel slides across a live page.
                painter.fillPath(outline, QColor(colors["field"]))
            if not layer.glass.isNull():
                painter.drawPixmap(-self.x(), -self.y(), layer.width(), layer.height(), layer.glass)
            tint = QLinearGradient(rect.topLeft(), rect.bottomRight())
            tint.setColorAt(0, _alpha(colors["raised"], 246 - 124 * strength))
            tint.setColorAt(.43, _alpha(colors["surface"], 249 - 87 * strength))
            tint.setColorAt(1, _alpha(colors["field"], 253 - 63 * strength))
            painter.fillPath(outline, tint)
            sheen = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            sheen.setColorAt(0, _alpha(colors["tint"], 26 * strength))
            sheen.setColorAt(.13, _alpha(colors["tint"], 0))
            painter.fillPath(outline, sheen)
            rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
            rim.setColorAt(0, _alpha(colors["ink"], 158))
            rim.setColorAt(.48, _alpha(colors["tint"], 45))
            rim.setColorAt(1, _alpha(colors["tint"], 95))
            painter.setPen(QPen(rim, 1.2))
            painter.drawPath(outline)


class SheetDismissal(QWidget):
    """A short exit frame lets the real chat receive input immediately."""
    def __init__(self, sheet):
        super().__init__(sheet.underlay)
        self.frame = sheet.surface.grab()
        self.glass = sheet.glass
        self.start = sheet.surface.geometry()
        self.target = sheet.bubble.target_rect(sheet.chat_bubble_area())
        self.progress = 0.
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.NoFocus)
        self.setGeometry(sheet.underlay.rect())
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(220)
        self.animation.setStartValue(0.)
        self.animation.setEndValue(1.)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        self.animation.valueChanged.connect(self.move_frame)
        self.animation.finished.connect(self.hide)

    def move_frame(self, progress):
        self.progress = progress
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            paint_veil(painter, self.rect(), self.glass, 1 - self.progress)
            paint_fold(painter, self.frame, QRectF(self.start), QRectF(self.target), self.progress)


def paint_fold(painter, pixels, expanded, compact, amount):
    rect = QRectF(expanded.topLeft() * (1 - amount) + compact.topLeft() * amount,
                  expanded.bottomRight() * (1 - amount) + compact.bottomRight() * amount)
    outline = QPainterPath()
    outline.addRoundedRect(rect, 24, 24)
    painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
    painter.setClipPath(outline)
    painter.setOpacity(1 - amount**2)
    painter.drawPixmap(rect, pixels, QRectF(pixels.rect()))


class PaneDivider(QWidget):
    """Resize from a stable position in the parent, even while the grip moves."""
    def __init__(self, sheet):
        super().__init__(sheet)
        self.sheet = sheet
        self.start = None
        self.setCursor(Qt.SplitHCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Resize swarm and workspace")
        self.setToolTip("Drag to resize. Double-click to reset.")

    def event(self, event):
        if event.type() in (QEvent.Enter, QEvent.Leave, QEvent.FocusIn, QEvent.FocusOut):
            self.update()
        if event.type() in (QEvent.WindowDeactivate, QEvent.UngrabMouse, QEvent.Hide):
            self.cancel_drag()
        return super().event(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.start = event.globalPosition().x()
            self.initial_width = self.sheet.surface.width()
            self.initial_share = self.sheet.share

    def mouseMoveEvent(self, event):
        if self.start is not None:
            dx = round(event.globalPosition().x() - self.start)
            self.sheet.set_split_width(self.initial_width + (-dx if self.sheet.right else dx))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.start is not None:
            self.mouseMoveEvent(event)
            self.start = None
            self.sheet.save_position()

    def cancel_drag(self):
        if self.start is not None:
            self.start = None
            self.sheet.share = self.initial_share
            self.sheet.position_surface(1.)

    def mouseDoubleClickEvent(self, event):
        self.start = None
        self.sheet.share = .46
        self.sheet.position_surface(1.)
        self.sheet.save_position()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Left, Qt.Key_Right):
            # Commit from the current width. A later mouse release must not undo it.
            self.start = None
            grow = (event.key() == Qt.Key_Right) != self.sheet.right
            self.sheet.set_split_width(self.sheet.surface.width() + (24 if grow else -24))
            self.sheet.save_position()
        elif event.key() == Qt.Key_Home:
            self.mouseDoubleClickEvent(event)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        active = self.underMouse() or self.hasFocus()
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(_alpha(theme().colors["ink"], 191 if active else 88))
            painter.drawRoundedRect(QRectF(self.width()/2-1.5, self.height()/2-23, 3, 46), 1.5, 1.5)


class SwarmFold(QWidget):
    """Animate a single swarm snapshot. The live browser only resizes once."""
    def __init__(self, sheet):
        super().__init__(sheet)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.motion = QVariantAnimation(self)
        self.motion.setEasingCurve(QEasingCurve.OutCubic)
        self.motion.valueChanged.connect(self.frame)
        self.motion.finished.connect(sheet.finish_fold)
        self.pixels = QPixmap()
        self.start_focus = None
        self.amount = 0.
        self.hide()

    def start(self, pixels, expanded, compact, first, last):
        self.motion.stop()
        self.start_focus = QApplication.focusWidget()
        self.pixels = pixels
        self.expanded = QRectF(expanded)
        self.compact = QRectF(compact)
        self.setGeometry(self.parentWidget().rect())
        self.amount = first
        self.show()
        self.raise_()
        self.motion.setDuration(max(75, round(abs(last - first) * 250)))
        self.motion.setStartValue(first)
        self.motion.setEndValue(last)
        self.motion.start()

    def frame(self, value):
        self.amount = value
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            paint_fold(painter, self.pixels, self.expanded, self.compact, self.amount)


class SnapPreview(QWidget):
    """An input-transparent outline of the exact resting bounds."""

    def __init__(self, sheet):
        super().__init__(sheet)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.edge = None
        self.progress = 1.
        self.motion = QVariantAnimation(self)
        self.motion.setStartValue(0.)
        self.motion.setEndValue(1.)
        self.motion.setEasingCurve(QEasingCurve.OutCubic)
        self.motion.setDuration(145)
        self.motion.valueChanged.connect(self.frame)
        self.hide()

    def set_edge(self, edge):
        if self.edge == edge:
            return
        self.motion.stop()
        self.edge = edge
        if edge is None:
            self.hide()
            return
        sheet = self.parentWidget()
        self.setGeometry(sheet.full_rect() if edge == Qt.TopEdge else sheet.dock_rect(edge == Qt.RightEdge))
        self.show()
        self.raise_()
        if theme().motion and theme().intensity:
            self.frame(0.)
            self.motion.start()
        else:
            self.frame(1.)

    def frame(self, progress):
        self.progress = progress
        self.update()

    def paintEvent(self, event):
        colors = theme().colors
        inset = 1.5 + 13 * (1 - self.progress)
        bounds = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setOpacity(.35 + .65 * self.progress)
            fill = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
            fill.setColorAt(0, _alpha(colors["ink"], 48))
            fill.setColorAt(.36, _alpha(colors["tint"], 19))
            fill.setColorAt(1, _alpha(colors["tint"], 53))
            painter.setBrush(fill)
            painter.setPen(QPen(_alpha(colors["ink"], 193), 2.))
            painter.drawRoundedRect(bounds, 24, 24)


class SwarmSheet(QWidget):
    minimize_requested = Signal()
    restore_requested = Signal()
    focus_changed = Signal(bool)
    restored = Signal()

    def __init__(self, underlay, parent, settings=None):
        super().__init__(parent)
        self.underlay = underlay
        self.workspace = FrostedSurface(self)
        self.workspace.hide()
        self.work_open = self.focused = self.right = False
        self._compact_focus = False
        self.full_swarm = False
        self.share = .46
        self.divider = PaneDivider(self)
        self.divider.hide()
        self.surface = FrostedSurface(self)
        self.preview = SnapPreview(self)
        self.header = SwarmTitleBar(self)
        self.fold = SwarmFold(self)
        self.entrance = SwarmEntrance(self)
        self.desktop = None
        self.icon_dismissed = False
        self.bubble = SwarmBubble(self)
        self.bubble.hide()
        self.bubble.clicked.connect(self.restore_swarm)
        self.underlay.parentWidget().installEventFilter(self)
        self.settings = settings
        self.floating = False
        self.side_docked = False
        self.placement = QPointF(1., .5)
        saved = settings.value("swarm/placement") if settings is not None else None
        if isinstance(saved, QPointF) and 0 <= saved.x() <= 1 and 0 <= saved.y() <= 1:
            self.placement = saved
        if settings is not None:
            self.right = settings.value("swarm/side", "left") == "right"
            share = settings.value("swarm/share", .46, type=float)
            if 0 < share < 1:
                self.share = share
        self.surface_start = QRect()
        self.work_start = QRect()
        self.glass = QPixmap()
        self.progress = 1.
        self.dismissal = None
        self.animation = QVariantAnimation(self)
        spring = QEasingCurve(QEasingCurve.BezierSpline)
        spring.addCubicBezierSegment(QPointF(.20, .83), QPointF(.25, 1.06), QPointF(1, 1))
        self.animation.setEasingCurve(spring)
        self.animation.valueChanged.connect(self.position_surface)
        self.refresh = QTimer(self, singleShot=True, interval=100)
        self.refresh.timeout.connect(self.capture)
        self.escape = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self.escape.setContext(Qt.WidgetWithChildrenShortcut)
        self.escape.activated.connect(self.escape_pressed)
        theme().changed.connect(self.appearance_changed)

    @property
    def can_split(self):
        return self.width() >= 860

    @property
    def split(self):
        return self.work_open and not self.full_swarm and self.can_split

    def full_rect(self):
        return self.rect().adjusted(0, 6, 0, 0)

    def expand_swarm(self):
        # Keep any tabs mounted and the last split ratio intact for the next dock.
        self.full_swarm = self.work_open
        self.side_docked = self.floating = False
        self.glass = QPixmap()
        self.settle()

    def pane_rects(self, on_right=None):
        on_right = self.right if on_right is None else on_right
        area = self.rect().adjusted(8, 8, -8, -8)
        total = area.width() - 12
        width = min(total - 350, max(470, round(total * self.share)))
        left_width = total - width if on_right else width
        left = QRect(8, 8, left_width, area.height())
        right = QRect(20 + left_width, 8, total - left_width, area.height())
        return (right, left) if on_right else (left, right)

    def dock_rect(self, right):
        if self.can_split:
            return self.pane_rects(right)[0]
        area = self.rect().adjusted(8, 8, -8, -8)
        rect = QRect(area)
        rect.setWidth(min(area.width(), max(470, area.width() // 2)))
        if right:
            rect.moveRight(area.right())
        return rect

    def set_split_width(self, width):
        total = self.width() - 28
        self.share = min(total - 350, max(470, width)) / total
        self.animation.stop()
        self.position_surface(1.)

    def dock(self, right):
        self.full_swarm = False
        if not self.split:
            self.side_docked = self.floating = True
            if self.glass.isNull():
                self.capture()
        self.right = right
        self.save_position()
        self.settle()

    def show_workspace(self, visible):
        self.entrance.finish()
        self.finish_fold()
        self.animation.stop()
        self.header.cancel_drag()
        self.work_open = visible
        self._compact_focus = False
        self.full_swarm = False
        self.workspace.setVisible(visible)
        self.focused = visible and not self.split
        self._show_bubble(self.focused)
        self.surface.setVisible(not self.focused)
        self.position_surface(1.)
        self.focus_changed.emit(self.focused)

    def finish_fold(self):
        restoring = not self.fold.isHidden() and not self.focused
        focus = QApplication.focusWidget()
        # The workspace is interactive during restoration. Respect a new focus
        # choice made while the swarm snapshot was still moving.
        focus_changed = focus is not None and focus is not self.fold.start_focus
        self.fold.start_focus = None
        self.fold.motion.stop()
        self.fold.hide()
        self.fold.pixels = QPixmap()
        self.surface.setVisible(not self.focused)
        if restoring and self.isVisible() and not focus_changed:
            self.restored.emit()

    def restore_swarm(self):
        if self.bubble.parentWidget() is self:
            self.set_focused(False)
        else:
            self.restore_requested.emit()
            self.set_focused(False)

    def chat_bubble_area(self):
        area = self.underlay.parentWidget().rect()
        return area.adjusted(18, 54, -20, -min(186, area.height() // 3))

    def float_over_chat(self):
        if self.icon_dismissed:
            return
        if self.desktop:
            self.desktop.ensure_icon()
            return
        stack = self.underlay.parentWidget()
        if self.bubble.parentWidget() is not stack:
            self.bubble.setParent(stack)
        self.bubble.arrange(self.chat_bubble_area())
        self.bubble.show()
        self.bubble.raise_()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Resize and self.bubble.parentWidget() is watched:
            self.bubble.arrange(self.chat_bubble_area())
        return super().eventFilter(watched, event)

    def _show_bubble(self, visible):
        if self.desktop:
            if visible and not self.icon_dismissed:
                self.desktop.ensure_icon()
            elif self.isVisible():
                self.desktop.embed()
        elif self.bubble.parentWidget() is self:
            self.bubble.setVisible(visible)

    def set_focused(self, focused):
        if focused == self.focused or not self.work_open:
            return
        self._compact_focus = False
        self.entrance.finish()
        self.header.cancel_drag()
        self.divider.cancel_drag()
        self.animation.stop()
        start = self.fold.amount if self.fold.isVisible() else float(self.focused)
        self.focused = focused
        self.position_surface(1.)
        self._show_bubble(focused)
        animate = self.isVisible() and theme().motion and theme().intensity
        if animate:
            pixels = self.surface.grab()
            self.surface.hide()
            target = self.bubble.target_rect(self.rect().adjusted(32, 64, -44, -55))
            self.fold.start(pixels, self.surface.geometry(), target, start, float(focused))
        else:
            self.finish_fold()
        self.focus_changed.emit(focused)

    def bounds(self):
        """Return the usable rectangle and the free travel on each axis."""
        w, h = self.width(), self.height()
        gap = 8 if w < 840 else 16
        available = QRect(gap, gap, max(1, w - 2 * gap), max(1, h - 2 * gap))
        width = max(610, min(890, round(w * .62)), self.surface.minimumWidth())
        height = max(600, min(900, round(h * .84)), self.surface.minimumHeight())
        travel = QPoint(max(0, available.width() - width), max(0, available.height() - height))
        return available, travel

    def target_rect(self):
        if self.split:
            return self.pane_rects()[0]
        if self.side_docked:
            return self.dock_rect(self.right)
        if not self.floating:
            return self.full_rect()
        rect, travel = self.bounds()
        rect.setBottomRight(rect.bottomRight() - travel)
        rect.translate(round(travel.x() * self.placement.x()), round(travel.y() * self.placement.y()))
        return rect

    def position_surface(self, progress):
        self.progress = progress
        self.divider.setVisible(self.split and not self.focused and progress == 1.)
        covering_tabs = self.full_swarm and progress != 1.
        self.workspace.setVisible(self.work_open and (self.split or self.focused or covering_tabs))
        if self.work_open:
            work = self.work_start if covering_tabs else self.rect().adjusted(8, 8, -8, -8)
            if self.split and not self.focused:
                swarm, work = self.pane_rects()
                x = (work if self.right else swarm).right() + 1
                self.divider.setGeometry(x, 8, 12, work.height())
                if progress != 1.:
                    work = self.interpolate(self.work_start, work, progress)
            self.workspace.setGeometry(work)
            if self.bubble.parentWidget() is self:
                self.bubble.arrange(self.rect().adjusted(32, 64, -44, -55))
                self.bubble.raise_()
        rect = self.target_rect()
        if progress != 1.:
            rect = self.interpolate(self.surface_start, rect, progress)
        self.surface.setGeometry(rect)
        # The cached blur samples workspace coordinates even while the panel moves.
        self.surface.update()
        self.update()

    def move_to(self, pos):
        self.animation.stop()
        area, travel = self.bounds()
        local = pos - area.topLeft()

        def fraction(value, distance, previous):
            if not distance:
                return previous
            return min(1., max(0., value / distance))

        self.placement = QPointF(fraction(local.x(), travel.x(), self.placement.x()),
                                 fraction(local.y(), travel.y(), self.placement.y()))
        self.position_surface(1.)

    def save_position(self):
        if self.settings is not None:
            self.settings.setValue("swarm/placement", self.placement)
            self.settings.setValue("swarm/side", "right" if self.right else "left")
            self.settings.setValue("swarm/share", self.share)

    def reset_position(self):
        self.full_swarm = False
        if self.split:
            self.share = .46
            self.dock(False)
            return
        self.placement = QPointF(1., .5)
        self.side_docked = self.floating = False
        self.glass = QPixmap()
        self.settle()
        self.save_position()

    def escape_pressed(self):
        if self.header.origin is not None:
            self.header.cancel_drag()
        elif self.divider.start is not None:
            self.divider.cancel_drag()
        elif self.focused:
            self.restore_swarm()
        else:
            self.minimize()

    @staticmethod
    def interpolate(start, end, progress):
        origin = start.topLeft() + (end.topLeft() - start.topLeft()) * progress
        final = start.bottomRight() + (end.bottomRight() - start.bottomRight()) * progress
        return QRect(origin, final)

    def settle(self):
        self.animation.stop()
        self.surface_start = self.surface.geometry()
        self.work_start = self.workspace.geometry()
        if (not self.isVisible() or not theme().motion or not theme().intensity
                or (self.surface_start == self.target_rect()
                    and (not self.split or self.work_start == self.pane_rects()[1]))):
            self.position_surface(1.)
            return
        self.animation.setDuration(325)
        self.animation.setStartValue(0.)
        self.animation.setEndValue(1.)
        self.position_surface(0.)
        self.animation.start()

    def capture(self):
        if not self.floating or self.split or not self.isVisible() or not self.underlay.isVisible() or not self.width():
            return
        self.glass = blurred_frame(self.underlay.grab())
        self.update()

    def refresh_later(self):
        if self.floating and self.isVisible() and not self.refresh.isActive():
            self.refresh.start()

    def appearance_changed(self):
        if not theme().motion or not theme().intensity:
            self.entrance.finish()
            self.finish_fold()
            self.animation.stop()
            self.position_surface(1.)
            self.clear_dismissal()
        self.refresh_later()

    def clear_dismissal(self):
        if self.dismissal is not None:
            self.dismissal.animation.stop()
            self.dismissal.hide()
            self.dismissal.deleteLater()
            self.dismissal = None

    def reveal(self):
        self.clear_dismissal()
        if self.desktop:
            self._show_bubble(self.focused)
        elif self.bubble.parentWidget() is not self:
            self.bubble.setParent(self)
            self.bubble.setVisible(self.focused)
        self.animation.stop()
        self.underlay.setGeometry(self.parentWidget().geometry())
        self.underlay.show()
        self.underlay.stackUnder(self.parentWidget())
        self.capture()
        self.position_surface(1.)

    def minimize(self):
        self.entrance.finish()
        if self.work_open:
            self.set_focused(True)
            return
        self.clear_dismissal()
        if self.isVisible() and theme().motion and theme().intensity:
            self.dismissal = SheetDismissal(self)
        self.minimize_requested.emit()
        if self.dismissal is not None and self.underlay.isVisible():
            self.dismissal.show()
            self.dismissal.raise_()
            self.dismissal.animation.finished.connect(self.clear_dismissal)
            self.dismissal.animation.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.entrance.finish()
        self.finish_fold()
        self.divider.cancel_drag()
        self.header.cancel_drag()
        self.animation.stop()
        # When a split no longer fits, keep the pane being edited. Only a
        # resize-driven focus change should unwind automatically on widening.
        focus = QApplication.focusWidget()
        in_workspace = focus is not None and self.workspace.isAncestorOf(focus)
        compact = (not self.can_split and self.work_open and not self.full_swarm
                   and not self.focused and in_workspace)
        switching = compact or (self._compact_focus and self.can_split)
        if switching:
            self.focused = self._compact_focus = compact
            self.surface.setVisible(not compact)
            self._show_bubble(compact)
        self.position_surface(1.)
        if switching:
            self.focus_changed.emit(self.focused)
            if in_workspace:
                focus.setFocus()
        if self.isVisible():
            self.underlay.setGeometry(self.parentWidget().geometry())
        self.refresh_later()

    def hideEvent(self, event):
        self.entrance.finish()
        self.finish_fold()
        self.animation.stop()
        self.refresh.stop()
        self.glass = QPixmap()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self.position_surface(1.)
        self.refresh_later()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            # The underlay can contain an unrelated draft. Only show its blur.
            painter.fillRect(self.rect(), QColor(theme().colors["field"]))
            paint_veil(painter, self.rect(), self.glass, 1.)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            frame = QRectF((self.workspace if self.focused else self.surface).geometry()).translated(-1, 4)
            for spread in (9, 5, 2):
                painter.setBrush(QColor(4, 3, 10, 13))
                painter.drawRoundedRect(frame.adjusted(-spread, -spread, spread, spread), 24 + spread, 24 + spread)

    def mouseReleaseEvent(self, event):
        if (event.button() == Qt.LeftButton and not self.work_open
                and not self.surface.geometry().contains(event.position().toPoint())):
            self.minimize()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.escape_pressed()
            event.accept()
        else:
            super().keyPressEvent(event)
