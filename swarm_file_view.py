# SPDX-License-Identifier: GPL-3.0-only
"""Read-only previews for files opened in the Chat and Swarm workspaces."""
from __future__ import annotations

import html
import codecs
from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import re
import stat
from xml.etree import ElementTree as ET
import zipfile
import zlib

from PySide6.QtCore import (
    QAbstractTableModel, QBuffer, QFileSystemWatcher, QIODevice, QModelIndex, QRect,
    QSignalBlocker, QSize, Qt, QTimer, Signal,
)
from PySide6.QtGui import QColor, QBrush, QFontDatabase, QImage, QPainter, QTextCharFormat, QTextCursor, QTextDocument, QTextFormat, QTextTable
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QTableView, QTextBrowser, QVBoxLayout, QWidget,
)

from chat_documents import MAX_PDF_PAGES, MAX_SOURCE_BYTES, _docx_sections
from chat_images import _decode
from text_files import SAMPLE_BYTES, TextEncoding, decode_text, legacy_text_encoding, text_encoding
from swarm_chat_widgets import SwarmIconButton


_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}
_MARKDOWN = {".md", ".markdown"}
_PAGE_SIZE = 64 * 1024
_MAX_IMAGE_BYTES = 20 * 1024**2
_MAX_OFFICE_BYTES = 32 * 1024**2
_MAX_OFFICE_XML = 16 * 1024**2


@contextmanager
def _open_regular(path):
    # Resolve once on opening. Do not follow a file replaced with a link on refresh.
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Choose a regular local file.")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Choose a regular local file.")
        yield source, info.st_size


def _read(path, limit):
    with _open_regular(path) as (source, size):
        if size <= limit:
            data = source.read(size + 1)
            if len(data) == size:
                return data
            raise ValueError("File changed while opening. Refresh to try again.")
        raise ValueError(f"This type of file is limited to {limit // 1024**2} MiB for preview.")


def _page_boundary(source, offset, size, encoding):
    if offset >= size:
        return size
    codec = encoding.codec
    width = 4 if codec.startswith("utf-32") else 2 if codec.startswith("utf-16") else 1
    source.seek(offset - width)
    prior = source.read(width)
    edge = source.read(max(4, width))
    if prior == "\r".encode(codec) and edge.startswith("\n".encode(codec)):
        return offset + width
    if width == 1 and edge and edge[0] & 0xc0 == 0x80:
        # Only move the boundary if a complete UTF-8 scalar spans it. With
        # single-byte legacy text, a standalone high-bit punctuation byte at
        # the edge must still appear on one page.
        back = min(offset, 3)
        source.seek(offset - back)
        overlap = source.read(back + 3)
        for index in range(back):
            lead = overlap[index]
            if 0xc2 <= lead <= 0xdf:
                length = 2
            elif 0xe0 <= lead <= 0xef:
                length = 3
            elif 0xf0 <= lead <= 0xf4:
                length = 4
            else:
                continue
            if index + length > back:
                try:
                    overlap[index:index + length].decode("utf-8")
                except UnicodeDecodeError:
                    continue
                return offset + index + length - back
    if width == 2 and len(edge) >= 2:
        order = "little" if codec.endswith("le") else "big"
        if 0xdc00 <= int.from_bytes(edge[:2], order) <= 0xdfff:
            return offset + 2
    return offset


def _text_page(path, requested):
    with _open_regular(path) as (source, size):
        if size > MAX_SOURCE_BYTES:
            raise ValueError(f"Documents may be up to {MAX_SOURCE_BYTES // 1024**2} MiB.")
        sample = source.read(SAMPLE_BYTES)
        encoding = text_encoding(sample, size)
        fallback = None
        if encoding == TextEncoding():
            fallback = legacy_text_encoding(sample)
            if fallback:
                try:
                    codecs.getincrementaldecoder("utf-8")().decode(sample, final=len(sample) == size)
                except UnicodeDecodeError:
                    encoding, fallback = fallback, None

        def read_page(codec):
            total = max(1, (size + _PAGE_SIZE - 1) // _PAGE_SIZE)
            if total > 1 and _page_boundary(source, (total - 1) * _PAGE_SIZE, size, codec) == size:
                total -= 1
            page = min(max(1, requested), total)
            start = _page_boundary(source, (page - 1) * _PAGE_SIZE, size, codec) if page > 1 else 0
            end = _page_boundary(source, page * _PAGE_SIZE, size, codec)
            source.seek(start)
            data = source.read(end - start)
            if len(data) != end - start:
                raise ValueError("File changed while opening. Refresh to try again.")
            text = decode_text(data, codec, strip_bom=page == 1)
            return text.replace("\r\n", "\n").replace("\r", "\n"), page, total

        try:
            return read_page(encoding)
        except ValueError as error:
            if fallback and isinstance(error.__cause__, UnicodeDecodeError):
                return read_page(fallback)
            raise


class _OfficeTree(ET.TreeBuilder):
    def __init__(self, nodes):
        super().__init__()
        self.nodes = nodes
        self.depth = 0

    def doctype(self, *args):
        raise ValueError("XML document types and entities are disabled for preview.")

    def start(self, tag, attrs):
        self.nodes += 1
        self.depth += 1
        if self.nodes > 250_000 or self.depth > 64:
            raise ValueError("This document is too complex to preview.")
        return super().start(tag, attrs)

    def end(self, tag):
        self.depth -= 1
        return super().end(tag)


def _rich_text(element):
    """Join plain and formatted runs, excluding phonetic annotations."""
    if element is None:
        return ""
    return "".join(t.text or "" for t in element.findall("{*}t") + element.findall("{*}r/{*}t"))


def _sheet_rows(sheet, strings):
    rows = []
    for number, row in enumerate(sheet.findall("{*}sheetData/{*}row"), 1):
        if row.get("hidden") in ("1", "true"):
            continue
        cells = {}
        for cell in row.findall("{*}c"):
            address = re.fullmatch(r"([A-Z]{1,3})[1-9][0-9]{0,6}", cell.get("r", ""))
            if not address:
                raise ValueError("The spreadsheet contains an unsupported cell address.")
            value = cell.findtext("{*}v", "")
            kind = cell.get("t")
            if kind == "inlineStr":
                value = _rich_text(cell.find("{*}is"))
            elif not value and cell.find("{*}f") is not None:
                value = "(no saved result)"
            elif kind == "s" and value:
                if not re.fullmatch("[0-9]{1,8}", value) or int(value) >= len(strings):
                    raise ValueError("The spreadsheet references a missing text value.")
                value = strings[int(value)]
            elif kind == "b":
                value = {"0": "FALSE", "1": "TRUE"}.get(value, value)
            if value:
                if len(value) > 32_767:
                    raise ValueError("A spreadsheet cell is too long to preview.")
                cells[address[1]] = value
        if cells:
            rows.append((row.get("r", str(number))[:7], cells))
    return rows


def _slide_text(slide):
    paragraphs = []
    for paragraph in slide.findall(".//{*}p"):
        parts = []
        for item in paragraph:
            if item.tag.endswith("}br"):
                parts.append("\n")
            else:
                parts.append(item.findtext("{*}t", ""))
        if text := "".join(parts).strip():
            paragraphs.append(text)
    content = "\n\n".join(paragraphs)
    if len(content) > _PAGE_SIZE:
        raise ValueError("A slide contains too much text to preview.")
    return content


def _office_pages(path):
    """Read only local slide text or saved worksheet values in manifest order."""
    workbook = path.suffix.lower() == ".xlsx"
    if workbook:
        folder, name, part = "xl", "workbook", "worksheets/sheet"
    else:
        folder, name, part = "ppt", "presentation", "slides/slide"
    remaining = _MAX_OFFICE_XML
    nodes = 0

    def xml(member):
        nonlocal remaining, nodes
        info = archive.getinfo(member)
        remaining -= info.file_size
        if remaining < 0:
            raise ValueError("Preview is limited to 16 MiB of document XML.")
        if info.flag_bits & 1 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("Choose a standard unencrypted Office document.")
        tree = _OfficeTree(nodes)
        root = ET.fromstring(archive.read(info), parser=ET.XMLParser(target=tree))
        nodes = tree.nodes
        return root

    try:
        with zipfile.ZipFile(BytesIO(_read(path, _MAX_OFFICE_BYTES))) as archive:
            names = archive.namelist()
            if len(names) > 4096 or len(set(names)) != len(names):
                raise ValueError("The document has too many or duplicate parts.")
            manifest = xml(f"{folder}/{name}.xml")
            relations = xml(f"{folder}/_rels/{name}.xml.rels")
            # Only allow the known package subdirectory. Never follow URLs,
            # hyperlinks, embedded objects or relationships outside the ZIP.
            targets = {rel.get("Id"): rel.get("Target", "").removeprefix(f"/{folder}/")
                       for rel in relations if rel.get("TargetMode", "Internal") == "Internal"}
            strings = []
            if workbook and "xl/sharedStrings.xml" in names:
                strings = [_rich_text(si) for si in xml("xl/sharedStrings.xml").findall("{*}si")]
            pages = []
            characters = 0
            entries = manifest.findall("{*}sheets/{*}sheet" if workbook else "{*}sldIdLst/{*}sldId")
            if len(entries) > 512:
                raise ValueError("Preview is limited to 512 sheets or slides.")
            for entry in entries:
                if workbook and entry.get("state", "visible") != "visible":
                    continue
                rid = next((v for k, v in entry.attrib.items() if k.endswith("}id")), None)
                target = targets.get(rid, "")
                if not rid or not re.fullmatch(part + r"[0-9]+\.xml", target):
                    raise ValueError("This document references an unsupported sheet or slide.")
                root = xml(f"{folder}/{target}")
                if workbook:
                    rows = _sheet_rows(root, strings)
                    # A single shared string can be referenced by thousands of cells.
                    characters += sum(len(value) for _, row in rows for value in row.values())
                    if characters > _MAX_OFFICE_XML:
                        raise ValueError("The workbook contains too much text to preview.")
                    pages.append((entry.get("name", "Sheet")[:64], rows))
                elif root.get("show") not in ("0", "false"):
                    pages.append(_slide_text(root))
            if not pages:
                raise ValueError("The document has no visible sheets or slides.")
            return pages
    except (zipfile.BadZipFile, zlib.error, LookupError, ET.ParseError, NotImplementedError, EOFError) as exc:
        raise ValueError("Could not read this Office document. Choose a valid, unencrypted copy.") from exc


class _SheetModel(QAbstractTableModel):
    """Sparse grid using the original row numbers and column letters."""
    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []
        self.columns = []

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.columns = sorted({col for _, row in rows for col in row}, key=lambda col: (len(col), col))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and index.isValid():
            return self.rows[index.row()][1].get(self.columns[index.column()], "")

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            return self.columns[section] if orientation == Qt.Horizontal else self.rows[section][0]


class _Location(QLabel):
    def __init__(self, path):
        super().__init__()
        self._path = str(path)
        self._caption = f"{path.parent.name}  ›  {path.name}" if path.parent.name else path.name
        self.setTextFormat(Qt.PlainText)
        self.setToolTip(f"<qt>{html.escape(self._path)}<br>Read-only preview</qt>")
        self.setObjectName("Muted")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(self._caption, Qt.ElideLeft, self.width()))


class _Markdown(QTextBrowser):
    def __init__(self):
        super().__init__()
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.setAcceptDrops(False)
        self.setPlaceholderText("Empty file")
        self.document().setDocumentMargin(20)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Keep prose readable when the workspace fills a wide display.
        inset = max(0, (self.width() - 830) // 2)
        if self.viewportMargins().left() != inset:
            self.setViewportMargins(inset, 0, inset, 0)

    def display(self, content):
        y = self.verticalScrollBar().value()
        doc = self.document()
        doc.setLayoutEnabled(False)
        doc.setMarkdown(content, QTextDocument.MarkdownDialectGitHub | QTextDocument.MarkdownNoHTML)
        # Keep link labels legible on every palette and show alt text instead
        # of omitting a linked illustration without explanation.
        cursor = QTextCursor(doc)
        cursor.select(QTextCursor.Document)
        neutral = QTextCharFormat()
        neutral.setForeground(QBrush())
        neutral.setAnchor(False)
        neutral.setAnchorHref("")
        cursor.mergeCharFormat(neutral)
        cursor.movePosition(QTextCursor.Start)
        while not (cursor := doc.find("\ufffc", cursor)).isNull():
            if cursor.charFormat().isImageFormat():
                alt = cursor.charFormat().property(QTextFormat.ImageAltText) or "Image"
                cursor.insertText(f"[{alt}]", QTextCharFormat())
        block = doc.begin()
        while block.isValid():
            heading = block.blockFormat().headingLevel()
            if heading:
                heading_cursor = QTextCursor(block)
                fmt = block.blockFormat()
                fmt.setTopMargin(2 if block == doc.begin() else 20)
                fmt.setBottomMargin(10 if heading == 1 else 7)
                heading_cursor.setBlockFormat(fmt)
            block = block.next()
        for frame in doc.rootFrame().childFrames():
            if isinstance(frame, QTextTable):
                table = frame.format()
                table.setCellPadding(7)
                table.setBorderBrush(QColor(203, 189, 219, 100))
                table.setBorderCollapse(True)
                frame.setFormat(table)
        doc.setLayoutEnabled(True)
        self.verticalScrollBar().setValue(y)

    def loadResource(self, kind, url):
        # A null image would allow Qt's image handler to retry the filename.
        image = QImage(1, 1, QImage.Format_ARGB32)
        image.fill(Qt.transparent)
        return image


class _Picture(QWidget):
    def __init__(self, paper):
        super().__init__()
        self.paper = paper
        self.image = QImage()
        self._scaled = QImage()
        self.enlarged = False

    def display(self, image, enlarged):
        self.image = image
        self._scaled = QImage()
        self.enlarged = enlarged
        self.setMinimumSize(image.size() if enlarged else QSize(0, 0))
        self.update()

    def paintEvent(self, event):
        if self.image.isNull():
            return
        size = self.image.size()
        if not self.enlarged:
            size = size.scaled(size.boundedTo(self.size()), Qt.KeepAspectRatio)
        area = QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
                     size.width(), size.height())
        target = (size * self.devicePixelRatioF()).boundedTo(self.image.size())
        if self._scaled.size() != target:
            self._scaled = self.image.scaled(target, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            if self.paper:
                painter.fillRect(area, Qt.white)
            painter.drawImage(area, self._scaled)


def _load_pdf(raw):
    try:
        from PySide6.QtPdf import QPdfDocument
    except ImportError as exc:
        raise ValueError("PDF preview requires the Qt PDF module.") from exc
    document = QPdfDocument()
    # Qt reads pages lazily. Keep the buffer alive with the document.
    buffer = QBuffer(document)
    buffer.setData(raw)
    buffer.open(QIODevice.ReadOnly)
    document.load(buffer)
    if document.status() != QPdfDocument.Status.Ready or not document.pageCount():
        raise ValueError("Choose a valid, unencrypted PDF.")
    if document.pageCount() > MAX_PDF_PAGES:
        raise ValueError(f"PDF preview is limited to {MAX_PDF_PAGES} pages.")
    return document


def _render(document, page):
    # Only render the selected page. No link, form, or navigation actions.
    size = document.pagePointSize(page - 1).scaled(1800, 1800, Qt.KeepAspectRatio).toSize()
    if not size.isEmpty() and max(size.width(), size.height()) <= 1800:
        image = document.render(page - 1, size)
        if not image.isNull():
            return image
    raise ValueError(f"Page {page} could not be displayed.")


class SwarmFileView(QWidget):
    """Preview a local file without attaching it to a conversation."""

    selection_requested = Signal(str)

    def __init__(self, path: Path, parent=None):
        resolved = Path(path).resolve(strict=True)
        super().__init__(parent)
        self.path = resolved
        self.setObjectName("FileSurface")
        self.setAttribute(Qt.WA_StyledBackground)
        self._suffix = self.path.suffix.lower()
        self._pdf = None
        self._stale = False
        self._displayed_page = None
        self._displayed_text = None
        self._picture = None
        self._markdown = None
        self._word_text = ""
        self._pages = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 10)
        layout.setSpacing(5)
        row = QHBoxLayout()
        row.setSpacing(3)
        row.addWidget(_Location(self.path), 1)
        layout.addLayout(row)
        self.error = QLabel()
        self.error.setObjectName("Banner")
        self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.PlainText)
        layout.addWidget(self.error)
        self.error.hide()

        if self._suffix == ".xlsx":
            self.sheet = QComboBox()
            self.sheet.setAccessibleName("Worksheet")
            self.sheet.setToolTip("Saved cell values only. Formulas are not recalculated.")
            self.sheet.setMaximumWidth(190)
            self.sheet.currentIndexChanged.connect(self._show_sheet)
            row.addWidget(self.sheet)
        elif self._suffix not in _IMAGES:
            self.page = QSpinBox()
            self.page.setAccessibleName({".pdf": "PDF page number", ".pptx": "Slide number"}.get(
                self._suffix, "Text page number"))
            if self._suffix == ".pptx":
                self.page.setPrefix("Slide ")
            self.page.setKeyboardTracking(False)
            self.page.valueChanged.connect(self._change_page)
            self.page.hide()
            row.addWidget(self.page)

        self.use_selection = QPushButton("Use selection")
        self.use_selection.setAccessibleName("Use selection")
        self.use_selection.setToolTip("Use selection in your draft without sending it.")
        self.use_selection.setFocusPolicy(Qt.TabFocus)
        self.use_selection.clicked.connect(self._request_selection)
        self.use_selection.hide()
        row.addWidget(self.use_selection)

        self.mode = QPushButton()
        self.mode.setObjectName("Quiet")
        self.mode.clicked.connect(self._switch_mode)
        row.addWidget(self.mode)
        self.refresh = SwarmIconButton("refresh", "Refresh from disk")
        row.addWidget(self.refresh)
        self.refresh.clicked.connect(self.reload)

        if self._suffix in _IMAGES or self._suffix == ".pdf":
            self._picture = _Picture(self._suffix == ".pdf")
            self.view = QScrollArea()
            self.view.setWidgetResizable(True)
            self.view.setWidget(self._picture)
            self.mode.setText("Enlarge" if self._picture.paper else "100%")
        elif self._suffix == ".xlsx":
            self.mode.hide()
            self.value = QLineEdit()
            self.value.setReadOnly(True)
            self.value.setAcceptDrops(False)
            self.value.setAccessibleName("Saved cell value")
            self.value.setToolTip("Saved values only. Formulas and date formats are not applied.")
            self.value.setMaxLength(65534)
            layout.addWidget(self.value)
            self.view = QTableView()
            self.view.setModel(_SheetModel(self.view))
            self.view.selectionModel().currentChanged.connect(self._show_value)
            self.view.setEditTriggers(QTableView.NoEditTriggers)
            self.view.setAlternatingRowColors(True)
            self.view.setWordWrap(False)
            self.view.horizontalHeader().setDefaultSectionSize(145)
        else:
            self.view = QPlainTextEdit()
            self.view.setObjectName("FileSource")
            self.view.setReadOnly(True)
            self.view.setAcceptDrops(False)
            self.view.setPlaceholderText("Empty file")
            if self._suffix in _MARKDOWN:
                self.mode.setText("Source")
                self.mode.setToolTip("Markdown preview omits linked images and disables links.")
                self._markdown = _Markdown()
                self._markdown.setObjectName("FileReading")
                layout.addWidget(self._markdown, 1)
                self.view.hide()
            elif self._suffix in (".docx", ".pptx"):
                self.mode.hide()
                detail = QLabel("Text only")
                detail.setObjectName("SmallMuted")
                row.insertWidget(1, detail)
            else:
                self.view.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
                self.view.setLineWrapMode(QPlainTextEdit.NoWrap)
                self.mode.setText("Wrap lines")
        layout.addWidget(self.view, 1)
        if self._picture is None:
            self._selection_editor().selectionChanged.connect(self._sync_selection)
            if self._markdown is not None:
                self.view.selectionChanged.connect(self._sync_selection)

        self._watch = QFileSystemWatcher(self)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.reload)
        self._watch.fileChanged.connect(self._schedule_reload)
        self._watch.directoryChanged.connect(self._schedule_reload)
        try:
            self._load()
        except (OSError, ValueError):
            self.deleteLater()
            raise

    def tab_text(self):
        """Read the displayed preview from memory. Never reopen a path on a model's behalf."""
        if self._stale:
            raise ValueError("Refresh this file before reading.")
        if self._displayed_text is not None:
            return self._displayed_text, self._displayed_page
        if self._pdf is not None:
            text = self._pdf.getAllText(self._displayed_page - 1).text()
            if text.strip():
                return text, self._displayed_page
        if self._suffix == ".xlsx":
            index = self.sheet.currentIndex()
            rows = self._pages[index][1]
            return "\n".join(f"{column}{row}\t{value}" for row, cells in rows
                             for column, value in cells.items()), index + 1
        raise ValueError("There is no readable text in this preview.")

    def _selection_editor(self):
        if self._suffix == ".xlsx":
            return self.value
        if self._markdown is not None and self.view.isHidden():
            return self._markdown
        return self.view

    def _sync_selection(self):
        editor = self._selection_editor()
        selected = editor.hasSelectedText() if isinstance(editor, QLineEdit) else editor.textCursor().hasSelection()
        if selected:
            self._fit_selection_button()
        self.use_selection.setVisible(selected)

    def _fit_selection_button(self):
        paging = self.sheet.count() > 1 if self._suffix == ".xlsx" else self.page.maximum() > 1
        compact = self.width() < (480 if paging else 320)
        self.use_selection.setText("+" if compact else "Use selection")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.use_selection.isHidden():
            self._fit_selection_button()

    def _request_selection(self):
        # Resolve the selection at click time. A hidden Markdown/source pane
        # may still have a selection, and the file may have changed on disk.
        if not self.use_selection.isVisible():
            return
        editor = self._selection_editor()
        if isinstance(editor, QLineEdit):
            text = editor.selectedText()
        else:
            cursor = editor.textCursor()
            # Qt encodes table cells as frame markers in selectedText().
            text = cursor.selection().toPlainText() if editor is self._markdown else cursor.selectedText()
        if text:
            self.selection_requested.emit(text.replace("\u2029", "\n").replace("\u2028", "\n"))

    def _schedule_reload(self, path):
        if path == str(self.path) or self.path.is_file():
            self._timer.start()

    def _load(self):
        # Editors often replace the inode on save, which drops the file watch.
        path, parent = str(self.path), str(self.path.parent)
        if path not in self._watch.files() and self.path.is_file() and not self.path.is_symlink():
            self._watch.addPath(path)
        if not self._watch.files() and not self._watch.directories():
            self._watch.addPath(parent)
        elif self._watch.files() and self._watch.directories():
            self._watch.removePath(parent)

        if self._suffix == ".pdf":
            document = _load_pdf(_read(self.path, MAX_SOURCE_BYTES))
            page = max(1, min(self.page.value(), document.pageCount()))
            image = _render(document, page)
            self._pdf = document
            self._displayed_page = page
            with QSignalBlocker(self.page):
                self.page.setRange(1, document.pageCount())
                self.page.setSuffix(f" / {document.pageCount()}")
                self.page.setValue(page)
                self.page.setVisible(document.pageCount() > 1)
        elif self._picture is not None:
            image = _decode(_read(self.path, _MAX_IMAGE_BYTES))
        elif self._suffix == ".xlsx":
            pages = _office_pages(self.path)
            if pages != self._pages:
                self._pages = pages
                sheet = self.sheet.currentText()
                with QSignalBlocker(self.sheet):
                    self.sheet.clear()
                    self.sheet.addItems([name for name, _ in pages])
                    self.sheet.setCurrentIndex(max(0, self.sheet.findText(sheet)))
                    self.sheet.setVisible(len(pages) > 1)
                self._show_sheet(self.sheet.currentIndex())
            return
        else:
            if self._suffix == ".docx":
                try:
                    self._word_text = "\n\n".join(item["text"] for item in _docx_sections(_read(self.path, MAX_SOURCE_BYTES)))
                except LookupError as exc:
                    raise ValueError("Unknown text encoding in Word document.") from exc
            elif self._suffix == ".pptx":
                self._pages = _office_pages(self.path)
                self.view.setPlaceholderText("No text on this slide")
            self._show_text(self.page.value())
            return
        self._picture.display(image, self._picture.enlarged)

    def _show_sheet(self, index):
        rows = self._pages[index][1]
        self.view.model().set_rows(rows)
        self.value.clear()
        self.value.setPlaceholderText("Select a cell to see its saved value" if rows else "Empty worksheet")

    def _show_value(self, index):
        self.value.setText(index.data() or "")
        self.value.setCursorPosition(0)

    def _show_text(self, requested):
        if self._suffix == ".docx":
            total = max(1, (len(self._word_text) + _PAGE_SIZE - 1) // _PAGE_SIZE)
            page = max(1, min(total, requested))
            content = self._word_text[(page - 1) * _PAGE_SIZE:page * _PAGE_SIZE]
        elif self._suffix == ".pptx":
            total = len(self._pages)
            page = max(1, min(total, requested))
            content = self._pages[page - 1]
        else:
            content, page, total = _text_page(self.path, requested)
        with QSignalBlocker(self.page):
            self.page.setRange(1, total)
            self.page.setValue(page)
            self.page.setSuffix(f" / {total}")
            self.page.setVisible(total > 1)
        if not self.use_selection.isHidden():
            self._fit_selection_button()
        # An editor can save another part of the file. Rebuilding an unchanged
        # page would throw away the selection in both source and preview.
        if page == self._displayed_page and content == self._displayed_text:
            return
        self._displayed_page, self._displayed_text = page, content
        vertical = self.view.verticalScrollBar().value()
        horizontal = self.view.horizontalScrollBar().value()
        self.view.setPlainText(content)
        self.view.verticalScrollBar().setValue(vertical)
        self.view.horizontalScrollBar().setValue(horizontal)
        if self._markdown is not None:
            self._markdown.display(content)

    def reload(self):
        """Keep the last good preview visible if a save is incomplete or invalid."""
        self._timer.stop()
        try:
            self._load()
        except (OSError, ValueError) as exc:
            self._stale = True
            self.error.setText(f"Showing the previous version. {getattr(exc, 'strerror', None) or exc}")
            self.error.show()
            return False
        self._stale = False
        self.error.hide()
        return True

    def _change_page(self, page):
        try:
            if self._suffix == ".pdf":
                image = _render(self._pdf, page)
                self._picture.display(image, self._picture.enlarged)
                self._displayed_page = page
            else:
                self._show_text(page)
                if self._suffix not in (".docx", ".pptx"):
                    self._stale = False  # Text pages were just read from disk.
                if self._markdown is not None:
                    self._markdown.verticalScrollBar().setValue(0)
        except (OSError, ValueError) as exc:
            # Leave the last readable page visible and allow the same retry.
            with QSignalBlocker(self.page):
                self.page.setValue(self._displayed_page)
            if not self._stale:
                self.error.setText(str(exc))
                self.error.show()
            return
        if not self._stale:
            self.error.hide()
        self.view.verticalScrollBar().setValue(0)
        self.view.horizontalScrollBar().setValue(0)

    def _switch_mode(self):
        if self._picture is not None:
            enlarge = not self._picture.enlarged
            self._picture.display(self._picture.image, enlarge)
            self.mode.setText("Fit" if enlarge else "Enlarge" if self._picture.paper else "100%")
        elif self._markdown is not None:
            source = self.view.isHidden()
            self._markdown.setVisible(not source)
            self.view.setVisible(source)
            self.mode.setText("Preview" if source else "Source")
            self._sync_selection()
        else:
            wrap = self.view.lineWrapMode() == QPlainTextEdit.NoWrap
            self.view.setLineWrapMode(QPlainTextEdit.WidgetWidth if wrap else QPlainTextEdit.NoWrap)
            self.mode.setText("Unwrap lines" if wrap else "Wrap lines")
