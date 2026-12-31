# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""A native, persistent document library and read-only citation inspector."""
from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate
import copy
import json
import os
from pathlib import Path
import tempfile
import threading

from PySide6.QtCore import QLockFile, QObject, QRunnable, QSignalBlocker, QSize, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem,
    QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from chat_documents import (
    MAX_DOCUMENTS, MAX_TOTAL_CHARACTERS, load_document, normalize_documents,
    normalize_sources, _line_break_count,
)
from widgets import glass_panel, label
from runtime_paths import state_dir


_LIBRARY_VERSION = 1
_MAX_LIBRARY_BYTES = 2 * 1024**3
_LIBRARY_HEADER = b'{"version":1,"documents":[\n'
_PREVIEW_CHARACTERS = 16_384
_FILE_FILTER = (
    "Documents (*.pdf *.docx *.txt *.md *.markdown *.csv *.tsv *.json *.jsonl "
    "*.py *.js *.ts *.tsx *.jsx *.html *.css *.qml *.cpp *.c *.h *.rs *.go "
    "*.java *.sh *.yaml *.yml *.toml *.ini *.log);;All files (*)"
)


def _document_characters(document):
    return sum(len(section["text"]) for section in document["sections"])


def _merge_documents(*groups):
    merged = {}
    for group in groups:
        for document in group:
            merged[document["id"]] = document
    return list(merged.values())


class _CompactList(QListWidget):
    def __init__(self, preferred_height, parent=None):
        super().__init__(parent)
        self.preferred_height = preferred_height

    def sizeHint(self):
        return QSize(super().sizeHint().width(), self.preferred_height)


class _DocumentPreview(QPlainTextEdit):
    def sizeHint(self):
        return QSize(super().sizeHint().width(), 160)


class _ImportSignals(QObject):
    completed = Signal(int, object)
    failed = Signal(int, str)


class _ImportTask(QRunnable):
    """Only extraction runs off the GUI thread; selection commits happen together."""

    def __init__(self, token, paths, cancelled):
        super().__init__()
        self.token = token
        self.paths = paths
        self.cancelled = cancelled
        self.signals = _ImportSignals()

    def run(self):
        try:
            documents = {}
            characters = 0
            for path in self.paths:
                if self.cancelled.is_set():
                    return
                document = load_document(path)
                if document["id"] not in documents:
                    characters += _document_characters(document)
                    if characters > MAX_TOTAL_CHARACTERS:
                        raise ValueError(f"Selected documents exceed the {MAX_TOTAL_CHARACTERS:,}-character corpus limit.")
                documents[document["id"]] = document
            documents = list(documents.values())
            if not self.cancelled.is_set():
                self.signals.completed.emit(self.token, documents)
        except Exception as exc:
            if not self.cancelled.is_set():
                self.signals.failed.emit(self.token, str(exc) or "Document import failed.")


class DocumentPanel(QWidget):
    """Portable selected documents, with a global library that starts unselected.

    Restoring a model/session changes selection without writing the global library
    or emitting ``changed``. Manual imports and removals persist library contents;
    each successful user selection change emits ``changed`` once.
    """

    changed = Signal()
    importing_changed = Signal(bool)
    error = Signal(str)

    def __init__(self, parent=None, *, library_path=None):
        super().__init__(parent)
        self.setMinimumWidth(270)
        self.library_path = Path(library_path) if library_path is not None else (
            state_dir() / "document-library.json"
        )
        self._documents = {}
        self._selected = set()
        self._sources = []
        self._busy = False
        self._importing = False
        self._updating = False
        self._token = 0
        self._worker = None
        self._cancelled = threading.Event()
        # This callback captures only the event, so the worker never retains a
        # deleted QWidget and Qt can disconnect its bound completion slots.
        self.destroyed.connect(lambda *_, event=self._cancelled: event.set())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout.addWidget(self.scroll)
        panel, body = glass_panel("Document sources")
        self.scroll.setWidget(panel)
        body.setSpacing(8)
        body.addWidget(label(
            "Select documents for your next message.",
            "SmallMuted", True,
        ))
        self.add_button = QPushButton("Add documents…")
        self.add_button.clicked.connect(self.choose_documents)
        body.addWidget(self.add_button)
        self.search = QLineEdit()
        self.search.setAccessibleName("Filter document library")
        self.search.setPlaceholderText("Filter your library…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_library)
        body.addWidget(self.search)

        self.library_list = _CompactList(100)
        self.library_list.setObjectName("DocumentLibrary")
        self.library_list.setAccessibleName("Document library")
        self.library_list.setAccessibleDescription("Check documents to include them in the next question. Select a document to preview it.")
        self.library_list.setTextElideMode(Qt.ElideMiddle)
        self.library_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.library_list.setMinimumHeight(100)
        self.library_list.setMaximumHeight(175)
        self.library_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.library_list.itemChanged.connect(self._selection_changed)
        self.library_list.currentItemChanged.connect(self._show_document_item)
        body.addWidget(self.library_list, 1)

        selection_row = QHBoxLayout()
        self.selection_note = label("0 documents selected", "SmallMuted")
        self.clear_button = QPushButton("Clear")
        self.clear_button.setToolTip("Clear document selection")
        self.clear_button.clicked.connect(self.clear_selection)
        selection_row.addWidget(self.selection_note, 1)
        selection_row.addWidget(self.clear_button)
        body.addLayout(selection_row)
        self.remove_button = QPushButton("Remove from library")
        self.remove_button.setToolTip("Remove the highlighted document's stored copy. The original file stays on disk.")
        self.remove_button.clicked.connect(self.remove_current_document)
        body.addWidget(self.remove_button)
        self.status = label("Select up to 8 documents.", "SmallMuted", True)
        body.addWidget(self.status)

        self.sources_heading = label("Retrieved passages", "SectionTitle")
        body.addWidget(self.sources_heading)
        self.source_list = _CompactList(60)
        self.source_list.setObjectName("DocumentSources")
        self.source_list.setAccessibleName("Retrieved source passages")
        self.sources_heading.setBuddy(self.source_list)
        self.source_list.setTextElideMode(Qt.ElideMiddle)
        self.source_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.source_list.setMinimumHeight(60)
        self.source_list.setMaximumHeight(90)
        self.source_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.source_list.currentItemChanged.connect(self._show_source_item)
        body.addWidget(self.source_list)
        self.preview_title = label("Document preview", "Muted", True)
        self.preview_location = label("Select a document or cited passage to inspect its text.", "SmallMuted", True)
        preview_heading = QHBoxLayout()
        preview_heading.addWidget(self.preview_title, 1)
        self.preview_page = QSpinBox()
        self.preview_page.setAccessibleName("Document preview page")
        self.preview_page.setPrefix("Page ")
        self.preview_page.setKeyboardTracking(False)
        self.preview_page.valueChanged.connect(self._preview_text)
        self.preview_page.hide()
        preview_heading.addWidget(self.preview_page)
        body.addLayout(preview_heading)
        self._preview_document = None
        self._section_ends = []
        body.addWidget(self.preview_location)
        self.preview = _DocumentPreview()
        self.preview.setAccessibleName("Document or source text")
        self.preview_title.setBuddy(self.preview)
        self.preview.setReadOnly(True)
        self.preview.setPlaceholderText("Imported text and retrieved passages appear here.")
        self.preview.setMinimumHeight(120)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        body.addWidget(self.preview, 2)
        self.set_sources([])

        try:
            self._documents = {doc["id"]: doc for doc in self._read_library()}
        except (OSError, ValueError) as exc:
            self.status.setText("Could not load the document library: " + str(exc))
        self._stored_ids = set(self._documents)
        self._refresh_library()

    @property
    def importing(self):
        return self._importing

    @property
    def has_selection(self):
        return bool(self._selected)

    def selected_names(self):
        return [doc["name"] for key, doc in self._documents.items() if key in self._selected]

    def selected_for_search(self):
        """The panel replaces complete records. A worker may hold this read-only snapshot."""
        return [doc for key, doc in self._documents.items() if key in self._selected]

    def selected_documents(self):
        """Return independent portable text records; source paths are not stored."""
        return copy.deepcopy(self.selected_for_search())

    def set_documents(self, documents):
        """Restore only this model's selection, retaining the rest of the library."""
        normalized = normalize_documents(documents)
        self.cancel_import()
        self._documents.update((doc["id"], doc) for doc in normalized)
        self._selected = {doc["id"] for doc in normalized}
        self._refresh_library()

    def set_busy(self, busy):
        if self._busy != bool(busy):
            self._busy = bool(busy)
            self._update_controls()

    def set_sources(self, sources):
        normalized = normalize_sources(sources)
        self._sources = normalized
        self.source_list.blockSignals(True)
        try:
            self.source_list.clear()
            for source in normalized:
                item = QListWidgetItem(f"[{source['id']}] {source['name']}\n{source['location']}")
                item.setData(Qt.UserRole, source)
                item.setToolTip(source["name"] + "\n" + source["location"])
                self.source_list.addItem(item)
        finally:
            self.source_list.blockSignals(False)
        self.sources_heading.setText(
            f"Retrieved passages ({len(normalized)})" if normalized else "Retrieved passages"
        )
        self.source_list.setVisible(bool(normalized))
        if normalized:
            self.source_list.setCurrentRow(0)
        else:
            item = self.library_list.currentItem()
            if item:
                self._show_document_item(item)
            else:
                self.preview_page.hide()
                self.preview_title.setText("Document preview")
                self.preview_location.setText("Select a document or cited passage to inspect its text.")
                self.preview.clear()

    def show_source(self, source):
        """Display a supplied citation as plain text without opening paths or URLs."""
        if isinstance(source, str):
            source = next((item for item in self._sources if item["id"] == source), None)
            if source is None:
                return
        normalized = normalize_sources([source])
        if not normalized:
            return
        source = normalized[0]
        self._preview_document = None
        self._section_ends = []
        self.preview_page.hide()
        self.preview_title.setText(f"[{source['id']}] {source['name']}")
        self.preview_location.setText(source["location"])
        self.preview.setPlainText(source["text"])
        for row in range(self.source_list.count()):
            item = self.source_list.item(row)
            if item.data(Qt.UserRole) == source and item != self.source_list.currentItem():
                self.source_list.blockSignals(True)
                self.source_list.setCurrentItem(item)
                self.source_list.blockSignals(False)
                break
        # Citation links should reveal their evidence even in a short window.
        QTimer.singleShot(25, self._reveal_preview)

    @Slot()
    def _reveal_preview(self):
        # The source tab can become visible or resize in the same event turn as
        # a citation click. Reveal after that layout, with the passage in view.
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def choose_documents(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add document sources", "", _FILE_FILTER)
        if paths:
            self.add_paths(paths)

    def add_paths(self, paths):
        if self._busy or self._importing:
            return
        paths = list(dict.fromkeys(str(path) for path in paths))
        if not paths:
            return
        if len(paths) > MAX_DOCUMENTS:
            self._report_error(f"Import up to {MAX_DOCUMENTS} documents at a time.")
            return
        self._token += 1
        self._cancelled = threading.Event()
        self.destroyed.connect(lambda *_, event=self._cancelled: event.set())
        task = _ImportTask(self._token, paths, self._cancelled)
        task.signals.completed.connect(self._import_completed)
        task.signals.failed.connect(self._import_failed)
        self._worker = task
        self._set_importing(True)
        self.status.setText(f"Reading {len(paths)} document{'s' if len(paths) != 1 else ''}…")
        QThreadPool.globalInstance().start(task)

    def cancel_import(self):
        if self._importing:
            self._cancelled.set()
            self._token += 1
            self._worker = None
            self._set_importing(False)
            self.status.setText("Document import cancelled.")

    def clear_selection(self):
        if self._busy or self._importing or not self._selected:
            return
        self._selected.clear()
        self._refresh_library()
        self.changed.emit()

    def remove_current_document(self):
        item = self.library_list.currentItem()
        if item is None or item.isHidden() or self._busy or self._importing:
            return
        identifier = item.data(Qt.UserRole)
        try:
            saved = self._persist_library([], removed={identifier})
        except (OSError, ValueError) as exc:
            self._report_error("Could not remove the library copy: " + str(exc))
            return
        was_selected = identifier in self._selected
        self._selected.discard(identifier)
        self._documents.pop(identifier, None)
        self._sync_stored(saved)
        self._refresh_library()
        self.status.setText("Removed the stored copy. The original file stays on disk.")
        if was_selected:
            self.changed.emit()

    @Slot(int, object)
    def _import_completed(self, token, imported):
        if token != self._token or self._cancelled.is_set():
            return
        previous = self.selected_documents()
        try:
            selected = normalize_documents(_merge_documents(previous, imported))
            saved = self._persist_library(imported)
        except (OSError, ValueError) as exc:
            self._import_failed(token, str(exc))
            return
        self._selected = {doc["id"] for doc in selected}
        self._sync_stored(saved)
        self._worker = None
        self._set_importing(False)
        self.search.clear()
        self._refresh_library(current_id=imported[0]["id"] if imported else None)
        self.status.setText("Documents ready. Checked documents are used for your next question.")
        if selected != previous:
            self.changed.emit()

    @Slot(int, str)
    def _import_failed(self, token, message):
        if token != self._token or self._cancelled.is_set():
            return
        self._worker = None
        self._set_importing(False)
        self._report_error(message)

    def _set_importing(self, importing):
        if self._importing == importing:
            return
        self._importing = importing
        self._update_controls()
        self.importing_changed.emit(importing)

    def _report_error(self, message):
        self.status.setText(message)
        self.error.emit(message)

    def _read_library(self):
        if not self.library_path.exists():
            return []
        if self.library_path.stat().st_size > _MAX_LIBRARY_BYTES:
            raise ValueError(f"The stored library exceeds {_MAX_LIBRARY_BYTES // 1024**2:,} MiB.")
        with self.library_path.open("rb") as stream:
            if stream.read(len(_LIBRARY_HEADER)) == _LIBRARY_HEADER:
                # The on-disk JSON has one document per line. Parse each record
                # individually so other records never share its decoding buffer.
                documents = []
                line = stream.readline()
                while line != b"]}\n":
                    document = json.loads(line)
                    documents.extend(normalize_documents([document]))
                    line = stream.readline()
                    if line == b",\n":
                        line = stream.readline()
                        if not line.startswith(b"{"):
                            raise ValueError("Invalid document library record.")
                    elif line != b"]}\n":
                        raise ValueError("Invalid document library separator.")
                if stream.read(1):
                    raise ValueError("Invalid data after the document library.")
                return _merge_documents(documents)
            stream.seek(0)
            data = json.load(stream)
        if not isinstance(data, dict) or data.get("version") != _LIBRARY_VERSION or not isinstance(data.get("documents"), list):
            raise ValueError("The document library format is unsupported.")
        documents = []
        for record in data["documents"]:
            documents.extend(normalize_documents([record]))
        return _merge_documents(documents)

    def _sync_stored(self, saved):
        # Keep portable session sources in this window, including an active
        # selection whose stored copy was removed from another window.
        local = [doc for key, doc in self._documents.items() if key not in self._stored_ids or key in self._selected]
        self._documents = {doc["id"]: doc for doc in _merge_documents(local, saved)}
        self._stored_ids = {doc["id"] for doc in saved}

    def _persist_library(self, added, *, removed=frozenset()):
        self.library_path.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self.library_path) + ".lock")
        if not lock.tryLock(100):
            raise OSError("The document library is busy or cannot be locked. Try again.")
        try:
            documents = [doc for doc in _merge_documents(self._read_library(), added) if doc["id"] not in removed]
            self._write_library(documents)
            return documents
        finally:
            lock.unlock()

    def _write_library(self, documents):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=self.library_path.parent,
                                             prefix=".document-library-", suffix=".json", delete=False) as stream:
                temporary = Path(stream.name)
                os.chmod(temporary, 0o600)
                stream.write(_LIBRARY_HEADER)
                encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
                for index, document in enumerate(documents):
                    if index:
                        stream.write(b",\n")
                    for part in encoder.iterencode(document):
                        for start in range(0, len(part), 65536):
                            block = part[start:start + 65536].encode("utf-8")
                            if stream.tell() + len(block) + 4 > _MAX_LIBRARY_BYTES:
                                raise ValueError(f"The document library is full ({_MAX_LIBRARY_BYTES // 1024**2:,} MiB). "
                                                 "Remove a stored copy first.")
                            stream.write(block)
                    stream.write(b"\n")
                stream.write(b"]}\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.library_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _refresh_library(self, current_id=None):
        if current_id is None and self.library_list.currentItem() is not None:
            current_id = self.library_list.currentItem().data(Qt.UserRole)
        self._updating = True
        self.library_list.blockSignals(True)
        try:
            self.library_list.clear()
            target = None
            for identifier, document in self._documents.items():
                count = _document_characters(document)
                item = QListWidgetItem(f"{document['name']}\n{document['format'].upper()} ({count:,} characters)")
                item.setData(Qt.UserRole, identifier)
                item.setToolTip(document["name"])
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if identifier in self._selected else Qt.Unchecked)
                self.library_list.addItem(item)
                if identifier == current_id:
                    target = item
            if target is None and self.library_list.count():
                target = self.library_list.item(0)
            self.library_list.setCurrentItem(target)
        finally:
            self.library_list.blockSignals(False)
            self._updating = False
        self._filter_library()
        self._update_controls()
        self._show_document_item(self.library_list.currentItem())

    def _filter_library(self):
        query = self.search.text().strip().casefold()
        first_visible = None
        for row in range(self.library_list.count()):
            item = self.library_list.item(row)
            item.setHidden(bool(query) and query not in item.text().casefold())
            if first_visible is None and not item.isHidden():
                first_visible = item
        current = self.library_list.currentItem()
        if current is None or current.isHidden():
            self.library_list.setCurrentItem(first_visible)

    def _update_controls(self):
        enabled = not self._busy and not self._importing
        self.add_button.setEnabled(enabled)
        self.search.setEnabled(enabled)
        self.library_list.setEnabled(enabled)
        self.clear_button.setEnabled(enabled and bool(self._selected))
        self.remove_button.setEnabled(enabled and self.library_list.currentItem() is not None)
        count = len(self._selected)
        characters = sum(_document_characters(doc) for key, doc in self._documents.items() if key in self._selected)
        self.selection_note.setText(f"{count}/{MAX_DOCUMENTS} selected ({characters:,} characters)")
        self.selection_note.setToolTip(f"Up to {MAX_TOTAL_CHARACTERS:,} selected characters.")

    def _selection_changed(self, item):
        if self._updating:
            return
        identifier = item.data(Qt.UserRole)
        proposed = self._selected | {identifier} if item.checkState() == Qt.Checked else self._selected - {identifier}
        try:
            if self._busy or self._importing:
                raise ValueError("Wait for the current operation before changing document selection.")
            normalize_documents([doc for key, doc in self._documents.items() if key in proposed])
        except ValueError as exc:
            self.library_list.blockSignals(True)
            item.setCheckState(Qt.Checked if identifier in self._selected else Qt.Unchecked)
            self.library_list.blockSignals(False)
            self._report_error(str(exc))
            return
        if proposed != self._selected:
            self._selected = proposed
            self._update_controls()
            self.changed.emit()

    def _show_document_item(self, item, previous=None):
        self._update_controls()
        if item is None:
            self._preview_document = None
            self._section_ends = []
            self.preview_page.hide()
            self.preview_title.setText("Document preview")
            self.preview_location.setText("Add a document or select a retrieved passage.")
            self.preview.clear()
            return
        document = self._documents.get(item.data(Qt.UserRole))
        if document is None:
            return
        self.preview_title.setText(document["name"])
        if document is not self._preview_document:
            self._preview_document = document
            self._section_ends = list(accumulate(len(section["text"]) for section in document["sections"]))
            length = self._section_ends[-1]
            pages = (length + _PREVIEW_CHARACTERS - 1) // _PREVIEW_CHARACTERS
            with QSignalBlocker(self.preview_page):
                self.preview_page.setRange(1, pages)
                self.preview_page.setSuffix(f" / {pages}")
                self.preview_page.setValue(1)
            self.preview_page.setVisible(pages > 1)
        self._preview_text(self.preview_page.value())

    def _preview_text(self, page):
        if not self._preview_document:
            return
        sections = self._preview_document["sections"]
        start = (page - 1) * _PREVIEW_CHARACTERS
        end = min(start + _PREVIEW_CHARACTERS, self._section_ends[-1])
        index = bisect_right(self._section_ends, start)
        position = self._section_ends[index - 1] if index else 0
        parts = []
        while position < end:
            section = sections[index]
            first = max(0, start - position)
            last = min(len(section["text"]), end - position)
            excerpt = section["text"][first:last]
            location = section["location"]
            if location.startswith("Lines 1–") and (first or last < len(section["text"])):
                line = 1 + _line_break_count(section["text"], first)
                last_line = line + _line_break_count(excerpt)
                location = f"Line {line:,}" if line == last_line else f"Lines {line:,}–{last_line:,}"
            parts.append(location + "\n" + excerpt)
            position = self._section_ends[index]
            index += 1
        self.preview_location.setText(f"{len(sections):,} section{'s' if len(sections) != 1 else ''}"
                                      if self.preview_page.maximum() == 1 else
                                      f"Characters {start + 1:,}–{end:,} of {self._section_ends[-1]:,}")
        self.preview.setPlainText("\n\n".join(parts))

    def _show_source_item(self, item, previous=None):
        if item is not None:
            self.show_source(item.data(Qt.UserRole))

    def closeEvent(self, event):
        self.cancel_import()
        super().closeEvent(event)
