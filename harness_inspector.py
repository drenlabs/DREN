# SPDX-License-Identifier: GPL-3.0-only
"""Local diagnostic view shared by Model Insights and Chat's existing inspector."""

from PySide6.QtCore import QSignalBlocker, QTimer, Qt, QSaveFile, QIODevice
from PySide6.QtGui import QSyntaxHighlighter, QColor, QFontDatabase
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QPlainTextEdit,
    QSplitter,
    QFileDialog,
    QMessageBox,
    QSizePolicy,
)
from popup_widgets import GlassChoiceBox
from harness_trace import recorder, SECTIONS, diff, pretty
from widgets import label


def summary(row, key, store=recorder):
    """Readable first screen, with the redacted transport structure below."""
    req, response = row["Request"], row["Response"]
    context, tools = row["Context"], row["Tools"]
    counts = response["reported"]

    def value(v):
        if v is None:
            return "unavailable"
        if isinstance(v, float):
            return f"{v:,.3f}"
        return str(v)

    def count(k):
        return value(counts.get(k))

    if key == "Request":
        prefs = req["preferences"]
        return (
            f"{req['provider']}  /  {req['model']}\n"
            f"Agent effort   {prefs.get('agent_effort', 'standard')}\n"
            f"Answer detail  {prefs.get('answer_detail', 'automatic')}  ·  {prefs.get('detail_method', 'automatic')}\n"
            f"Output cap     {req['requested'].get('max_new_tokens', 'model default')}\n"
            f"DREN context   {req['requested'].get('context', 'unavailable')}\n\n"
            "Applied settings and redacted payload\n" + pretty(req)
        )
    if key == "Instructions":
        parts = [
            f"{i}. {item['source']}\n"
            + (
                pretty(row[key]["runtime"])
                if item["source"] == "Runtime"
                else item["body"].get("preview", f"{item['body']['characters']} characters withheld")
            )
            for i, item in enumerate(row[key]["order"], 1)
        ]
        if row[key].get("adapter_prefix"):
            parts.insert(0, "Signed-in account base instructions include the following layers.")
        return "\n\n".join([*parts, "Developer   " + row[key]["developer"]])
    if key == "Context":
        return (
            f"Input           {count('input_tokens')} reported\n"
            f"Estimate        {context['estimated_input_tokens']} text tokens\n"
            f"DREN space left {value(context.get('remaining_after_input'))}\n\n" + pretty(context)
        )
    if key == "Tools":
        return (
            "Available now\n"
            + (", ".join(tools["available"]) or "No callable tools")
            + "\n\nPermissions and schemas\n"
            + pretty(tools)
        )
    if key == "Execution":
        return (
            "First token (s)   "
            + count("time_to_first_token")
            + "\nTokens per second "
            + count("tokens_per_second")
            + "\nElapsed (s)       "
            + value(row[key]["elapsed_seconds"])
            + "\n\n"
            + "Turn timeline · seconds from first retained start\n"
            + "\n".join(
                f"{e['at_s']:7.3f}  #{e['request']} {e['role']}  {e['event']} {e.get('name', '')}"
                for e in store.timeline(row)
            )
        )
    same = {None: "unavailable", True: "identical", False: "changed"}.get(response.get("unchanged"))
    out = [
        f"Finish       {value(response['stop_reason'])}",
        f"Input        {count('input_tokens')}",
        f"Cached       {count('cached_tokens')}",
        f"Output       {count('output_tokens')}",
        f"Reasoning    {count('reasoning_tokens')}",
        f"Visible      {value(response.get('estimated_visible_tokens'))} estimated",
        "",
        f"Provider to display   {same}",
    ]
    if response.get("error_category"):
        out.insert(0, "Error        " + response["error_category"])
    for stage in ("provider", "parsed", "rendered"):
        item = response.get(stage)
        if item:
            out.append(f"{stage.title():10} {item['characters']} chars   {item['tag'][:8]}")
    return "\n".join(out) + "\n\nMeasurements\n" + pretty(response)


class _Highlight(QSyntaxHighlighter):
    def highlightBlock(self, text):
        if text.startswith(("+", "-")):
            self.setFormat(0, len(text), QColor("#d6a0ff" if text.startswith("+") else "#ff9dbd"))
        elif text.startswith("@@"):
            self.setFormat(0, len(text), QColor("#9ea9ff"))


def _view(name):
    view = QPlainTextEdit()
    view.setReadOnly(True)
    view.setMinimumSize(64, 52)
    view.setAccessibleName(name)
    view.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
    return view


def _show(view, text):
    if view.toPlainText() != text:
        pos = view.verticalScrollBar().value()
        view.setPlainText(text)
        view.verticalScrollBar().setValue(pos)


class HarnessInspector(QWidget):
    def __init__(self, parent=None, *, compact=False, store=recorder):
        super().__init__(parent)
        self.store = store
        self.compact = compact
        self.setAccessibleName("Harness Inspector")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*([5 if compact else 16] * 4))
        layout.setSpacing(8)
        header = QHBoxLayout()
        header.addWidget(label("Harness Inspector", "SectionTitle"))
        header.addStretch()
        self.record = QPushButton("Record")
        self.record.setCheckable(True)
        self.record.setToolTip(
            "Keep the last 40 requests in this app process. Includes all Chat and Swarm windows."
        )
        self.record.toggled.connect(store.enable)
        header.addWidget(self.record)
        layout.addLayout(header)
        self.notice = label("", "SmallMuted", True)
        self.notice.setTextFormat(Qt.PlainText)
        layout.addWidget(self.notice)
        self.a, self.b, self.section = (GlassChoiceBox() for _ in range(3))
        for obj, title in zip(
            (self.a, self.b, self.section), ("Request A", "Compare with request B", "Inspector section")
        ):
            obj.setAccessibleName(title)
            obj.setMinimumWidth(64)
            obj.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.section.addItems(list(SECTIONS))
        self.section.setCurrentIndex(5)
        selectors = QVBoxLayout() if compact else QHBoxLayout()
        selectors.addWidget(self.a)
        selectors.addWidget(self.b)
        layout.addLayout(selectors)
        actions = QHBoxLayout()
        actions.addWidget(self.section, 1)
        self.export_button = QPushButton("Export")
        self.export_button.setToolTip("Save sanitized JSON without text previews or comparison identifiers")
        self.export_button.clicked.connect(self.export)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setToolTip("Forget all recorded requests now")
        self.clear_button.clicked.connect(store.clear)
        for button in (self.export_button, self.clear_button):
            button.setObjectName("Quiet")
            actions.addWidget(button)
        layout.addLayout(actions)
        self.stack = QSplitter(Qt.Vertical)
        self.pair = QSplitter(Qt.Horizontal)
        self.left = _view("Request A details")
        self.right = _view("Request B details")
        self.delta = _view("Comparison — all sections")
        self.highlight = _Highlight(self.delta.document())
        self.pair.addWidget(self.left)
        self.pair.addWidget(self.right)
        self.stack.addWidget(self.pair)
        self.stack.addWidget(self.delta)
        self.stack.setSizes([330, 190])
        layout.addWidget(self.stack, 1)
        self.empty = label("Record a turn in Chat or Agent Swarm to inspect it here.", "Muted", True)
        self.empty.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.empty, 1)
        self.caption = label("", "SmallMuted", True)
        self.caption.setTextFormat(Qt.PlainText)
        layout.addWidget(self.caption)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        store.changed.connect(self._schedule)
        for box in (self.a, self.b, self.section):
            box.currentIndexChanged.connect(self.display)
        self.latest = None
        self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def _schedule(self):
        if not self.store.rows:
            self.refresh()
        elif self.isVisible() and not self.timer.isActive():
            self.timer.start(85)

    def refresh(self):
        rows = list(reversed(self.store.rows))
        with QSignalBlocker(self.record):
            self.record.setChecked(self.store.enabled)
            self.record.setText("Stop" if self.store.enabled else "Record")
        self.notice.setText(
            ("Recording all windows in memory · " if self.store.enabled else "Recording off · ")
            + f"{len(rows)} of 40 requests"
            if rows
            else (
                "Recording all windows in memory."
                if self.store.enabled
                else "Off by default. Record up to 40 requests across Chat and Swarm in memory."
            )
        )
        for box in (self.a, self.b):
            with QSignalBlocker(box):
                chosen = box.currentData()
                box.clear()
                if box is self.b:
                    box.addItem("Compare with…", None)
                for row in rows:
                    req = row["Request"]
                    box.addItem(f"#{row['id']}   {req['model']} · {req['role']}", row["id"])
                if chosen and not (box is self.a and chosen == self.latest):
                    box.setCurrentIndex(max(0, box.findData(chosen)))
        self.latest = rows[0]["id"] if rows else None
        self.display()

    def display(self, *_):
        one = self.store.get(self.a.currentData())
        two = self.store.get(self.b.currentData())
        show = bool(one)
        for control in (self.stack, self.a, self.b, self.section, self.export_button, self.clear_button):
            control.setVisible(show)
        self.empty.setVisible(not show)
        self.right.setVisible(bool(two))
        self.delta.setVisible(bool(two))
        key = SECTIONS[max(0, self.section.currentIndex())]
        if not one:
            for box in (self.left, self.right, self.delta):
                box.clear()
            self.caption.setText(
                "Text and tool data are restricted. Clear removes the in-memory traces. Export omits previews."
            )
            return
        for view, row in ((self.left, one), (self.right, two)):
            if row:
                r = row["Response"]
                header = f"#{row['id']}   Turn {row['turn']}   {r['status']}"
                _show(view, header + "\n\n" + summary(row, key, self.store))
            else:
                view.clear()
        _show(self.delta, diff(one, two) or "No differences" if two else "")
        self.caption.setText(
            ("− A   + B   ·   Changes across all sections. " if two else "")
            + "Null means unavailable. Text stays in the transcript. Tags compare exact text locally. Estimates exclude images and template overhead."
        )

    def export(self):
        keys = [self.a.currentData(), self.b.currentData()]
        path, _ = QFileDialog.getSaveFileName(self, "Export sanitized traces", "harness.json", "JSON (*.json)")
        if path:
            data = self.store.export(keys).encode()
            file = QSaveFile(path)
            if not file.open(QIODevice.WriteOnly) or file.write(data) != len(data) or not file.commit():
                QMessageBox.warning(self, "Could not save traces", file.errorString())
