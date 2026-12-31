# SPDX-License-Identifier: GPL-3.0-only
"""Local image selection and previews for a swarm goal or a single agent request."""
import base64
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton,
                               QToolButton, QVBoxLayout, QWidget)

from chat_images import MAX_IMAGES, load_image, normalize_attachments
from glass_theme import GlassFrame
from widgets import label


def choose_images(parent, receive, *, several=False):
    dialog = QFileDialog(parent, "Choose images" if several else "Choose an image", str(Path.home() / "Pictures"))
    dialog.setNameFilter("Images (*.png *.jpg *.jpeg *.webp)")
    dialog.setFileMode(QFileDialog.ExistingFiles if several else QFileDialog.ExistingFile)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.filesSelected.connect(receive)
    dialog.open()


def image_button(item, parent, size):
    pixmap = QPixmap()
    pixmap.loadFromData(base64.b64decode(item["data"]))
    button = QToolButton(parent)
    button.setIcon(QIcon(pixmap))
    button.setIconSize(size)
    button.setAccessibleName(f'Preview {item["name"]}')
    button.setToolTip(f'{item["name"]}\n{item["width"]} × {item["height"]}')
    def enlarge():
        dialog = QDialog(parent)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setWindowTitle(item["name"])
        layout = QVBoxLayout(dialog)
        preview = QLabel(dialog)
        screen_size = parent.screen().availableSize()
        bounds = QSize(min(780, int(screen_size.width() * .80)), min(620, int(screen_size.height() * .75)))
        preview.setPixmap(pixmap.scaled(pixmap.size().boundedTo(bounds), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        layout.addWidget(preview)
        dialog.open()
    button.clicked.connect(enlarge)
    return button


class ImageDraft(QWidget):
    changed = Signal()
    error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.images = []
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(4)
        self.recipient = label("", "SmallMuted", True)
        self.row.addWidget(self.recipient, 1)
        self.hide()

    def add(self, paths):
        if not paths or not self.isEnabled():
            return
        try:
            if len(paths) + len(self.images) > MAX_IMAGES:
                raise ValueError(f"Choose up to {MAX_IMAGES} images for one goal.")
            self.images = normalize_attachments(self.images + [load_image(path) for path in paths])
        except (ValueError, OSError) as exc:
            self.error.emit(str(exc))
            return
        self.refresh()

    def remove(self, item):
        self.images.remove(item)
        self.refresh()

    def clear(self):
        if self.images:
            self.images.clear()
            self.refresh()

    def refresh(self):
        while self.row.count() > 1:
            widget = self.row.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for item in self.images:
            tile = QWidget(self)
            controls = QHBoxLayout(tile)
            controls.setContentsMargins(0, 0, 0, 0)
            controls.setSpacing(0)
            controls.addWidget(image_button(item, tile, QSize(48, 42)))
            remove = QToolButton(tile)
            remove.setText("×")
            remove.setAccessibleName(f'Remove {item["name"]}')
            remove.setToolTip(remove.accessibleName())
            remove.clicked.connect(lambda checked=False, selected=item: self.remove(selected))
            controls.addWidget(remove, 0, Qt.AlignTop)
            self.row.insertWidget(self.row.count() - 1, tile)
        self.setVisible(bool(self.images))
        self.changed.emit()


class ImageReview(GlassFrame):
    decided = Signal(str, object)

    def __init__(self, request, model, parent=None):
        super().__init__(parent)
        self.token = request["token"]
        self.attachment = None
        self.setObjectName("Panel")
        self.setAccessibleName("Review swarm image request")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)
        layout.addWidget(label(f'{request["role"]} requests an image', "SectionTitle", True))
        layout.addWidget(label(request["reason"], "", True))
        self.preview_row = QHBoxLayout()
        layout.addLayout(self.preview_row)
        self.preview = None
        self.details = label("", "SmallMuted", True)
        self.preview_row.addWidget(self.details, 1)
        actions = QHBoxLayout()
        destination = f'{model} at {request["endpoint"]}'
        actions.addWidget(label(f"Share with {request['role']} on {destination}.", "SmallMuted", True), 1)
        self.deny = QPushButton("Deny")
        self.deny.setToolTip("Decline image requests for the rest of this goal.")
        self.choose = QPushButton("Choose image…")
        self.share = QPushButton("Share once")
        self.share.setEnabled(False)
        self.deny.clicked.connect(lambda: self.decided.emit(self.token, None))
        self.choose.clicked.connect(lambda: choose_images(self, self.select))
        self.share.clicked.connect(lambda: self.decided.emit(self.token, self.attachment))
        for button in (self.deny, self.choose, self.share):
            button.setAutoDefault(False)
            actions.addWidget(button)
        layout.addLayout(actions)

    def select(self, paths):
        if not paths:
            return
        if self.preview:
            self.preview.hide()
            self.preview_row.removeWidget(self.preview)
            self.preview.deleteLater()
            self.preview = None
        self.attachment = None
        self.share.setEnabled(False)
        try:
            item = load_image(paths[0])
        except (OSError, ValueError) as exc:
            self.details.setText(str(exc))
            return
        self.attachment = item
        self.preview = image_button(item, self, QSize(112, 70))
        self.preview_row.insertWidget(0, self.preview)
        self.preview.show()
        self.details.setText(f'{item["name"]}\n{item["width"]} × {item["height"]}')
        self.share.setEnabled(True)
