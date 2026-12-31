# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Desktop workspace for inspecting user-selected static analysis reports."""
from html import escape
from pathlib import Path

from PySide6.QtCore import (
    QAbstractTableModel, QModelIndex, QObject, QRunnable, Qt, QThreadPool, Signal, Slot,
)
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QHeaderView, QLineEdit,
    QPlainTextEdit, QPushButton, QSizePolicy, QSplitter,
    QTableView, QVBoxLayout, QWidget,
)

from cybersecurity_reports import LEVELS, ReportError, read_report
from interface_detail import detail_index
from popup_widgets import GlassChoiceBox
from widgets import label


class _Signals(QObject):
    loaded = Signal(str, object, str)


class _ReadReport(QRunnable):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.signals = _Signals()

    def run(self):
        try:
            findings = read_report(self.path)
        except ReportError as exc:
            self.signals.loaded.emit(self.path.name, None, str(exc))
        else:
            self.signals.loaded.emit(self.path.name, findings, "")


class _FindingsModel(QAbstractTableModel):
    headers = ("Severity", "Rule", "Location")

    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.DisplayRole):
        if role != Qt.DisplayRole or not index.isValid():
            return None
        finding = self.rows[index.row()]
        return (finding.level.capitalize(), finding.rule or "—", finding.location or "—")[index.column()]


class CybersecurityPage(QWidget):
    review_requested = Signal(object)
    share_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.detail_index = 2
        self.findings = []
        self.filename = ""
        self.loading = False
        self._closed = False
        self.setAccessibleName("Static analysis report")
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        self.toolbar = QHBoxLayout()
        body.addLayout(self.toolbar)
        self.open_button = QPushButton("Open report…")
        self.open_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.open_button.setAccessibleDescription("Choose a local SARIF 2.1.0 file. Opening a file does not share it.")
        self.open_button.setToolTip("Open a local SARIF 2.1.0 report")
        self.open_button.clicked.connect(self._choose_report)
        self.toolbar.addWidget(self.open_button)
        self.search = QLineEdit()
        self.search.setAccessibleName("Filter by rule or location")
        self.search.setAccessibleDescription("Narrows the findings shown and the results available to share.")
        self.search.setPlaceholderText("Filter by rule or location")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        self.toolbar.addWidget(self.search, 1)
        self.severity = GlassChoiceBox()
        self.severity.setAccessibleName("Severity filter")
        self.severity.setAccessibleDescription("Show only findings with this severity.")
        self.severity.addItem("All severities", "")
        for level in LEVELS:
            self.severity.addItem(level.capitalize(), level)
        self.severity.currentIndexChanged.connect(self._filter)
        self.toolbar.addWidget(self.severity)
        self.status = label("", "SmallMuted", True)
        self.status.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.status.setAccessibleName("Report opening error")
        self.status.hide()
        body.addWidget(self.status)
        self.empty = label("", "SmallMuted", True)
        self.empty.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.hide()
        body.addWidget(self.empty)

        self.report_page = QWidget()
        body.addWidget(self.report_page, 1)
        report = QVBoxLayout(self.report_page)
        report.setContentsMargins(0, 0, 0, 0)
        report.setSpacing(8)
        attribution = QHBoxLayout()
        self.source = label("", "SmallMuted")
        self.source.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        attribution.addWidget(self.source, 1)
        self.count = label("", "SmallMuted")
        attribution.addWidget(self.count)
        report.addLayout(attribution)

        self.split = QSplitter(Qt.Vertical)
        report.addWidget(self.split, 1)
        self.split.setChildrenCollapsible(False)
        self.table = QTableView()
        self.table.setAccessibleName("Report findings")
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.model = _FindingsModel(self)
        self.table.setModel(self.model)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Interactive)
        self.table.horizontalHeader().resizeSection(1, 180)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.selectionModel().currentRowChanged.connect(self._selection)
        self.split.addWidget(self.table)

        self.details = QPlainTextEdit()
        self.details.setAccessibleName("Finding details")
        self.details.setAccessibleDescription("Message, rule, reporting tool and location of the selected finding.")
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(100)
        self.details.setStyleSheet("QPlainTextEdit { font-family: Inter, Noto Sans; font-size: 14px; }")
        self.split.addWidget(self.details)
        self.split.setSizes([320, 150])
        self.split.setStretchFactor(0, 2)
        self.split.setStretchFactor(1, 1)
        actions = QHBoxLayout()
        self.copy = QPushButton("Copy finding")
        self.copy.setAccessibleDescription("Copy the selected finding to the clipboard.")
        self.copy.setEnabled(False)
        self.copy.clicked.connect(self._copy)
        actions.addWidget(self.copy)
        self.review = QPushButton("Review finding")
        self.review.setAccessibleDescription("Draft an editable Agent Swarm goal from the selected finding.")
        self.review.setToolTip(self.review.accessibleDescription())
        self.review.setEnabled(False)
        self.review.clicked.connect(self._review)
        actions.addWidget(self.review)
        actions.addStretch()
        self.share_button = QPushButton("Share results")
        self.share_button.setObjectName("Primary")
        self.share_button.setEnabled(False)
        self.share_button.clicked.connect(self._share)
        actions.addWidget(self.share_button)
        report.addLayout(actions)
        self._show_report(False)

        for button in (self.open_button, self.copy, self.review, self.share_button):
            # Pressing Enter in the filter must never share results.
            button.setAutoDefault(False)

    def _show_report(self, visible):
        self.report_page.setVisible(visible)
        self.severity.setVisible(visible)
        self.search.setVisible(visible and (self.detail_index > 0 or bool(self.search.text())))
        self.layout().setAlignment(Qt.Alignment() if visible else Qt.AlignVCenter)
        self.toolbar.setAlignment(Qt.Alignment() if visible else Qt.AlignHCenter)
        self.status.setAlignment(Qt.AlignLeft if visible else Qt.AlignCenter)

    def set_interface_detail(self, level):
        self.detail_index = detail_index(level)
        basic = self.detail_index == 0
        # File/location and the full selected finding, including its tool and rule, remain available.
        self.table.setColumnHidden(1, basic)
        self.search.setVisible(bool(self.findings) and (not basic or bool(self.search.text())))
        self.copy.setVisible(not basic)

    def _choose_report(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open SARIF report", "", "SARIF reports (*.sarif *.sarif.json *.json);;All files (*)"
        )
        if path:
            self.load_report(path)

    def load_report(self, path):
        if self.loading or self._closed:
            return
        self.loading = True
        self.open_button.setEnabled(False)
        self.open_button.setText("Opening…")
        self.report_page.setEnabled(False)
        self.status.hide()
        job = _ReadReport(Path(path))
        job.signals.loaded.connect(self._loaded, Qt.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    @Slot(str, object, str)
    def _loaded(self, filename, findings, error):
        if self._closed:
            return
        self.loading = False
        self.open_button.setEnabled(True)
        self.open_button.setText("Open report…")
        self.report_page.setEnabled(True)
        if error:
            hint = {"Choose a SARIF 2.1.0 report.": "Export as SARIF 2.1.0 and try again.",
                    "The file could not be read as JSON.": "Open a valid JSON report."}.get(error, error)
            self.status.setText(hint)
            self.status.setAccessibleDescription(hint)
            self.status.show()
            return
        self.status.hide()
        self.filename = filename
        self.findings = findings
        self.source.setText(filename)
        self.source.setToolTip(f"<qt>{escape(filename)}</qt>")
        self.search.clear()
        self.severity.setCurrentIndex(0)
        self._filter()
        self._show_report(bool(findings))
        self.empty.setVisible(not findings)
        self.empty.setText("" if findings else f"{filename} has no inline findings.")

    def _filter(self):
        self.search.setVisible(bool(self.findings) and (self.detail_index > 0 or bool(self.search.text()) or self.search.hasFocus()))
        level = self.severity.currentData()
        query = self.search.text().strip().casefold()
        rows = [f for f in self.findings if (not level or level == f.level)
                and (not query or query in f.rule.casefold() or query in f.location.casefold())]
        self.model.replace(rows)
        self.share_button.setEnabled(bool(rows))
        summary = f"{len(rows):,} of {len(self.findings):,} findings"
        self.table.setAccessibleDescription(f"{self.filename}. {summary}. Select a row to read the full finding.")
        self.share_button.setAccessibleDescription(f"Share {summary} from {self.filename} with Agent Swarm.")
        self.share_button.setToolTip(f"<qt>{escape(self.share_button.accessibleDescription())}</qt>")
        if rows:
            self.table.selectRow(0)
            self.count.setText(summary)
        else:
            self._selection(QModelIndex())
            self.count.setText("No findings match these filters.")

    def _selection(self, current, *_):
        valid = current.isValid()
        self.copy.setEnabled(valid)
        self.review.setEnabled(valid)
        self.details.setPlainText(self.model.rows[current.row()].details() if valid else "")

    def _review(self):
        current = self.table.currentIndex()
        if not self._closed and not self.loading and current.isValid():
            self.review_requested.emit(self.model.rows[current.row()])

    def _share(self):
        if not self._closed and not self.loading and self.model.rows:
            self.share_requested.emit(tuple(self.model.rows))

    def _copy(self):
        if self.table.currentIndex().isValid():
            QApplication.clipboard().setText(self.details.toPlainText())

    def shutdown(self):
        self._closed = True
