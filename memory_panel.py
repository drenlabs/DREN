# SPDX-License-Identifier: GPL-3.0-only
"""Local shared memory management for DREN Chat."""
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton,
    QSpinBox, QVBoxLayout, QWidget)
from memory_jobs import LocalJob
from motion_widgets import GlassTabWidget
from popup_widgets import GlassDialog
from session_memory import context_call, eligible, forget_note, save_note
from session_activity import SessionActivityView

def action(caption, fn, row):
    button = QPushButton(caption)
    button.clicked.connect(fn)
    button.setAutoDefault(False)
    row.addWidget(button)
    return button

def note(text=""):
    label = QLabel()
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    label.setText(text)
    return label

class MemoryPanel(GlassDialog):
    def __init__(self, chat):
        super().__init__(chat)
        self.chat = chat
        self.setWindowTitle("Memory")
        self.resize(660, 540)
        self.setMinimumSize(430, 385)
        self.setWindowModality(Qt.WindowModal)
        self.job, self.reader = LocalJob(self), LocalJob(self)
        self.checked = {}
        self.current = self.prepared = None
        self.corpus = ""
        self.next_offset = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        self.tabs = GlassTabWidget()
        outer.addWidget(self.tabs, 1)
        def page(title):
            widget = QWidget()
            self.tabs.addTab(widget, title)
            return QVBoxLayout(widget)
        notes = page("Saved notes")
        self.recall = QCheckBox("Use relevant notes in this local chat")
        self.recall.toggled.connect(self.toggle_recall)
        notes.addWidget(self.recall)
        filters = QHBoxLayout()
        notes.addLayout(filters)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a note…")
        self.search.setAccessibleName("Find saved notes")
        self.search.returnPressed.connect(self.refresh)
        filters.addWidget(self.search, 1)
        action("Search", self.refresh, filters)
        self.stale = QCheckBox("Include expired")
        self.stale.toggled.connect(self.refresh)
        filters.addWidget(self.stale)
        self.rows = QListWidget()
        self.rows.setAccessibleName("Saved notes. Check notes to include in optional training.")
        self.rows.setSelectionMode(QAbstractItemView.SingleSelection)
        self.rows.currentItemChanged.connect(self.select)
        self.rows.itemChanged.connect(self.check)
        notes.addWidget(self.rows, 2)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setAccessibleName("Saved note text and source")
        self.preview.setPlaceholderText("Select a note to read it.")
        notes.addWidget(self.preview, 1)
        row = QHBoxLayout()
        notes.addLayout(row)
        action("New note", lambda: self.edit(None), row)
        self.edit_btn = action("Edit", lambda: self.edit(self.current), row)
        self.del_btn = action("Forget…", self.forget, row)
        row.addStretch(1)
        self.more = action("Load more", self.load_more, row)
        used = page("Used in chat")
        self.route = note()
        used.addWidget(self.route)
        transcript_row = QHBoxLayout()
        used.addLayout(transcript_row)
        self.autosave = QCheckBox("Keep a local text transcript")
        self.autosave.toggled.connect(self.toggle_transcript)
        transcript_row.addWidget(self.autosave)
        transcript_row.addStretch()
        self.delete_copy = action("Delete copy…",self.delete_transcript,transcript_row)
        self.location = note()
        self.location.setTextInteractionFlags(Qt.TextSelectableByMouse)
        used.addWidget(self.location)
        self.used = QPlainTextEdit(readOnly=True)
        self.used.setAccessibleName("Shared notes actually sent to this local model")
        used.addWidget(self.used, 1)
        self.external = QPushButton("Start external chat…")
        self.external.clicked.connect(self.enable_external)
        used.addWidget(self.external, 0, Qt.AlignLeft)
        self.tabs.addTab(SessionActivityView(parent=self), "Commands")
        train = page("Training")
        train.addWidget(note("Mix checked notes with a local dataset for adapter training. Deleting a note later does not remove it from an exported dataset or a trained adapter."))
        self.selection = note()
        train.addWidget(self.selection)
        self.chosen = QListWidget()
        self.chosen.setAccessibleName("Notes selected for training")
        train.addWidget(self.chosen, 1)
        corpus_row = QHBoxLayout()
        train.addLayout(corpus_row)
        self.pick_corpus = action("Choose dataset…", self.pick, corpus_row)
        self.corpus_label = note("No local dataset selected")
        corpus_row.addWidget(self.corpus_label, 1)
        form = QFormLayout()
        self.percent = QSpinBox()
        self.percent.setRange(1, 50)
        self.percent.setValue(10)
        self.percent.setSuffix("%")
        self.percent.valueChanged.connect(self.invalidate)
        form.addRow("Maximum share of examples from memory", self.percent)
        train.addLayout(form)
        buttons = QHBoxLayout()
        train.addLayout(buttons)
        self.prepare = action("Prepare dataset", self.build, buttons)
        self.open_train = action("Review in Fine-tune", self.transfer, buttons)
        self.status = note()
        self.status.setAccessibleName("Memory status")
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer.addWidget(self.status)
        foot = QDialogButtonBox(QDialogButtonBox.Close)
        foot.rejected.connect(self.close)
        outer.addWidget(foot)
        self.tabs.currentChanged.connect(self.update_state)
        self.update_state()

    def reopen(self):
        self.show()
        self.raise_()
        self.activateWindow()
        self.update_state()
        if not self.job.busy:
            self.refresh()

    def update_state(self, *_):
        self.rows.setEnabled(not self.job.busy)
        self.pick_corpus.setEnabled(not self.job.busy)
        self.percent.setEnabled(not self.job.busy)
        archive=self.chat.text_archive
        self.autosave.blockSignals(True)
        self.autosave.setChecked(archive.enabled)
        self.autosave.blockSignals(False)
        self.autosave.setEnabled(self.chat.uses_local_inference() and not self.chat.external_session)
        self.delete_copy.setVisible(bool(archive.path))
        self.location.setText(archive.error or (str(archive.path) if archive.path else ""))
        self.location.setVisible(bool(self.location.text()))
        self.recall.blockSignals(True)
        self.recall.setChecked(self.chat.auto_recall and not self.chat.external_session)
        self.recall.blockSignals(False)
        self.recall.setEnabled(not self.chat.external_session and not self.chat.busy)
        self.route.setText("External chat for the selected destination. Shared memory is off." if self.chat.external_session
                           else "On-device chat. Shared notes and conversation text stay on this machine.")
        self.external.setEnabled(not self.chat.busy and bool(self.chat.tag) and not self.chat.external_session)
        self.edit_btn.setEnabled(bool(self.current) and not self.job.busy)
        self.del_btn.setEnabled(self.edit_btn.isEnabled())
        self.more.setVisible(self.next_offset is not None)
        self.more.setEnabled(not self.job.busy)
        self.selection.setText(f"{len(self.checked)} saved note(s) checked")
        self.chosen.clear()
        self.chosen.addItems([i.get("title", k) for k,i in self.checked.items()])
        self.prepare.setEnabled(bool(self.checked and self.corpus) and not self.job.busy)
        self.open_train.setEnabled(bool(self.prepared) and not self.job.busy)
        lines = []
        for i,t in enumerate(self.chat.turns, 1):
            for rec in t.get("_memory_refs", []):
                lines.append(f"Reply {i}\n{rec['title']}\n{rec['text']}\n{rec['key']} (revision {rec['revision']})")
        if self.chat.pending:
            for r in self.chat.pending.get("_memory_refs", []):
                lines.append(f"Current reply\n{r['title']}\n{r['text']}\n{r['key']} (revision {r['revision']})")
        self.used.setPlainText("\n\n".join(lines) or self.chat.memory_last or "No shared notes have been used in this chat.")

    def toggle_transcript(self, enabled):
        try:
            if enabled:
                self.chat.text_archive.start()
            else:
                self.chat.text_archive.stop()
        except (OSError,ValueError) as exc:
            self.status.setText(str(exc))
        self.update_state()

    def delete_transcript(self):
        if QMessageBox.question(self, "Delete local transcript?", "Delete the saved text file for this chat? The open conversation will stay in DREN.",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)==QMessageBox.Yes:
            try:self.chat.text_archive.remove()
            except OSError as exc:self.status.setText(str(exc))
        self.update_state()

    def toggle_recall(self, value):
        if not self.chat.busy and not self.chat.external_session:
            self.chat.auto_recall = bool(value)

    def enable_external(self):
        if QMessageBox.question(self, "Start external chat?",
                "Messages may leave this device for the selected model or tools. Shared memory will be off. An empty conversation is required.",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        try:
            self.chat.open_external_session()
        except ValueError as exc:
            self.status.setText(str(exc))
        self.update_state()

    def run(self, fn, done, label):
        if self.job.busy:
            return
        self.status.setText(label)
        def finish(result, error):
            self.status.setText(error)
            if not error:
                done(result)
            self.update_state()
        self.job.start(fn, finish)
        self.update_state()

    def refresh(self, *_):
        self.page(0)

    def load_more(self):
        if self.next_offset is not None:
            self.page(self.next_offset)

    def page(self, offset):
        query = self.search.text().strip()
        key = (query,self.stale.isChecked())
        if offset and key != getattr(self,"page_filter",None):
            offset = 0
        params = {"action":"search" if query else "list", "limit":25, "offset":offset,"include_stale":key[1]}
        if query:
            params["query"] = query
        def show(data):
            if not offset:
                self.rows.clear()
            self.page_filter = key
            self.next_offset = data.get("next_offset")
            for rec in data.get("items", []):
                row = QListWidgetItem(rec["title"] + ("  (expired)" if rec.get("stale") else ""))
                row.setData(Qt.UserRole, rec)
                row.setToolTip(rec["key"] + "\n" + rec["source_kind"])
                if eligible(rec):
                    row.setFlags(row.flags() | Qt.ItemIsUserCheckable)
                    checked = self.checked.get(rec["key"],{})
                    row.setCheckState(Qt.Checked if checked.get("revision")==rec.get("revision") else Qt.Unchecked)
                self.rows.addItem(row)
            self.status.setText("" if self.rows.count() else "No matching notes.")
        self.run(lambda: context_call(params), show, "Reading local notes…")

    def select(self, row, old=None):
        self.reader.cancel()
        self.current = None
        self.preview.clear()
        self.update_state()
        if row is None:
            return
        key = row.data(Qt.UserRole)["key"]
        def show(data, error):
            self.current = (data or {}).get("item")
            if self.current:
                rec = self.current
                self.preview.setPlainText(rec["content"]+"\n\n"+rec["source"]+"\n"+rec["key"])
            else:
                self.preview.setPlainText(error or "This note was removed. Refresh to update the list.")
            self.update_state()
        self.reader.start(lambda:context_call({"action":"get","key":key}),show)

    def check(self, row):
        rec = row.data(Qt.UserRole)
        if row.checkState() == Qt.Checked and eligible(rec):
            self.checked[rec["key"]] = dict(rec)
        else:
            self.checked.pop(rec["key"],None)
        self.invalidate()

    def invalidate(self, *_):
        self.prepared = None
        self.update_state()

    def edit(self, rec):
        if self.job.busy:
            return
        dlg = GlassDialog(self)
        dlg.setWindowTitle("Edit saved note" if rec else "New saved note")
        layout = QVBoxLayout(dlg)
        title = QLineEdit(rec["title"] if rec else "")
        title.setPlaceholderText("Title")
        title.setAccessibleName("Note title")
        body = QPlainTextEdit(rec["content"] if rec else "")
        body.setAccessibleName("Factual note")
        body.setPlaceholderText("Write the fact you want to keep across apps.")
        layout.addWidget(title)
        layout.addWidget(body)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if dlg.exec():
            t,c = title.text(),body.toPlainText()
            self.run(lambda:save_note(t,c,prior=rec), self.changed, "Saving note…")

    def changed(self, _):
        self.checked.clear()
        self.invalidate()
        self.refresh()

    def forget(self):
        rec = self.current
        if not rec or QMessageBox.question(self, "Forget shared note?", "Delete this note from DREN, OpenCode and Codex on this machine?",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        self.run(lambda:forget_note(rec), self.changed, "Removing note…")

    def pick(self):
        path,_ = QFileDialog.getOpenFileName(self, "Choose a local training dataset", "", "JSON Lines (*.jsonl);;All files (*)")
        if path:
            self.corpus = path
            self.corpus_label.setText(Path(path).name)
            self.invalidate()

    def build(self):
        from memory_training import build_memory_dataset
        selected = list(self.checked.values())
        corpus, fraction = self.corpus, self.percent.value()
        def work():
            records = []
            for rec in selected:
                row = context_call({"action":"get","key":rec["key"]}).get("item")
                if not eligible(row) or row["revision"] != rec["revision"]:
                    raise ValueError("A selected note changed or expired. Refresh and review the selection.")
                records.append(row)
            return build_memory_dataset(corpus, records, percent=fraction)
        def done(result):
            self.prepared = result
            missing = len(result.get("omitted_keys", []))
            extra = f" {missing} checked note(s) omitted to stay within the cap." if missing else ""
            self.status.setText(f"Prepared {result['memory_count']} memory and {result['corpus_count']} ordinary examples ({result['actual_percent']:.1f}% memory).{extra} No training has started.\n{result['path']}")
        self.run(work, done, "Preparing a private local dataset…")

    def transfer(self):
        if self.prepared:
            self.chat.memory_training_requested.emit(str(self.prepared["path"]))
            self.hide()

