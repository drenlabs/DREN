# SPDX-License-Identifier: GPL-3.0-only
"""User-operated, read-only plugins. Only reviewed text enters a model request."""
from dataclasses import dataclass, field
from threading import Event

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QLineEdit, QListWidget,
                               QListWidgetItem, QPlainTextEdit, QPushButton, QStackedWidget, QStyle,
                               QStyledItemDelegate, QVBoxLayout, QWidget)

import google_plugin_auth as auth
import google_plugin_sources as sources
from backend import loopback_endpoint
from glass_theme import GlassFrame, _alpha, surface_colors
from memory_jobs import LocalJob
from popup_widgets import GlassDialog, GlassMenu
from reply_context import MAX_SELECTION_BYTES
from swarm_chat_widgets import SwarmIconButton
from widgets import label


@dataclass(frozen=True)
class Plugin:
    name: str
    summary: str
    permission: str
    placeholder: str
    recent: str


PLUGINS = {
    "gmail": Plugin("Gmail", "Find and read messages", "Read messages in your mailbox.",
                    "Search mail or enter a Gmail filter", "recent mail"),
    "calendar": Plugin("Google Calendar", "Review upcoming events", "Read events. DREN searches your primary calendar.",
                       "Search upcoming events", "upcoming events"),
    "drive": Plugin("Google Drive", "Find files by name", "Read file names, links and metadata. File contents stay in Drive.",
                    "Search file names", "recent files"),
}


@dataclass(repr=False)
class Connections:
    """One set of manually connected services per running DREN instance."""
    client: auth.Client | None = None
    grants: dict = field(default_factory=dict)


def connections():
    app = QApplication.instance()
    if not hasattr(app, "_dren_plugins"):
        app._dren_plugins = Connections()
    return app._dren_plugins


def _icon(p, key, x, y, colors):
    p.save()
    p.translate(x, y)
    tint = QColor({"gmail": "#ff839e", "calendar": "#77baff", "drive": "#6cd9bc"}[key])
    p.setBrush(_alpha(tint, 32))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(0, 0, 40, 40), 13, 13)
    if QColor(colors["surface"]).lightness() > 160:
        tint = tint.darker(185)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(tint, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    if key == "gmail":
        p.drawRoundedRect(QRectF(9, 12, 22, 16), 3, 3)
        p.drawPolyline([QPointF(10, 14), QPointF(20, 21), QPointF(30, 14)])
    elif key == "calendar":
        p.drawRoundedRect(QRectF(10, 11, 20, 19), 3, 3)
        p.drawLine(10, 17, 30, 17)
        p.drawLine(15, 9, 15, 13)
        p.drawLine(25, 9, 25, 13)
        for a, b in ((15, 22), (20, 22), (25, 22), (15, 26), (20, 26)):
            p.drawPoint(a, b)
    else:
        p.drawPolygon([QPointF(a, b) for a, b in ((9, 13), (17, 13), (20, 16), (31, 16), (31, 28), (9, 28))])
        p.drawLine(10, 19, 30, 19)
    p.restore()


class _Rows(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(150, max(68, option.fontMetrics.height() * 2 + 24))

    def paint(self, painter, option, index):
        c = surface_colors(option.widget)
        key, first, second, detail = index.data(Qt.UserRole)
        p = painter
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        box = QRectF(option.rect).adjusted(2, 3, -2, -3)
        hover = bool(option.state & (QStyle.State_MouseOver | QStyle.State_Selected))
        focus = bool(option.state & QStyle.State_HasFocus)
        p.setPen(QPen(_alpha(c["accent"], 155), 1.2) if focus else Qt.NoPen)
        p.setBrush(_alpha(c["accent"], 32 if hover else 12))
        p.drawRoundedRect(box, 14, 14)
        x, y = box.left() + 12, box.center().y()
        if key:
            _icon(p, key, x, y - 20, c)
            x += 52
        font = QFont(option.font)
        font.setWeight(QFont.Medium)
        p.setFont(font)
        fm = QFontMetrics(font)
        if detail:
            detail = fm.elidedText(detail, Qt.ElideRight, max(30, int(box.width() * .32)))
        inset = 30 + (fm.horizontalAdvance(detail) + 10 if detail else 0)
        width = max(1, int(box.right() - x) - inset)
        p.setPen(QColor(c["ink"]))
        p.drawText(QPointF(x, y - 3), fm.elidedText(first, Qt.ElideRight, width))
        if detail:
            p.setPen(QColor(c["accent"] if key else c["muted"]))
            p.drawText(QPointF(box.right() - inset + 10, y + (5 if key else -3)), detail)
        font.setWeight(QFont.Normal)
        font.setPixelSize(max(11, fm.height() - 5))
        p.setFont(font)
        p.setPen(QColor(c["muted"]))
        p.drawText(QPointF(x, y + fm.height() - 1), QFontMetrics(font).elidedText(
            second, Qt.ElideRight, width if key else int(box.right() - x) - 28))
        p.setPen(QPen(QColor(c["quiet"]), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        x = box.right() - 18
        p.drawPolyline([QPointF(x, y - 4), QPointF(x + 4, y), QPointF(x, y + 4)])
        p.restore()


def _list(name, on_open):
    widget = QListWidget()
    widget.setAccessibleName(name)
    widget.setFrameShape(QFrame.NoFrame)
    widget.setMouseTracking(True)
    widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    widget.setVerticalScrollMode(QListWidget.ScrollPerPixel)
    widget.setStyleSheet("QListWidget {background:transparent; border:none; outline:none; padding:0;}")
    widget.setItemDelegate(_Rows(widget))
    widget.itemClicked.connect(on_open)
    widget.itemActivated.connect(on_open)
    return widget


def _row(widget, key, title, subtitle, detail=""):
    item = QListWidgetItem()
    item.setData(Qt.UserRole, (key, title, subtitle, detail))
    item.setData(Qt.AccessibleTextRole, ", ".join(filter(None, (title, subtitle, detail))))
    widget.addItem(item)


def _button(title, slot, role=""):
    button = QPushButton(title)
    button.setAutoDefault(False)
    button.setCursor(Qt.PointingHandCursor)
    if role:
        button.setObjectName(role)
    button.clicked.connect(slot)
    return button


def _launch(url):
    return QDesktopServices.openUrl(QUrl(url))


class PluginDialog(GlassDialog):
    _browser_requested = Signal(object, str)

    def __init__(self, parent, *, target=None, swarm=False, session=None):
        super().__init__(parent, Qt.Dialog | Qt.FramelessWindowHint)
        self.setWindowTitle("Plugins")
        self.setWindowModality(Qt.ApplicationModal)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.session = session or connections()
        self.target, self.swarm = target, swarm
        self.scope = target._quote_scope() if target else None
        self.service = ""
        self.items = []
        self.active_grant = None
        self.pending = None
        self.job = LocalJob(self)
        self._browser_requested.connect(self._open_browser, Qt.QueuedConnection)
        self.finished.connect(self._cleanup)
        QApplication.instance().aboutToQuit.connect(self.reject)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        material = GlassFrame(radius=22)
        material.setObjectName("Panel")
        outer.addWidget(material)
        body = QVBoxLayout(material)
        body.setContentsMargins(20, 16, 20, 18)
        body.setSpacing(12)
        header = QHBoxLayout()
        self.back = _button("‹  Back", self._back, "Quiet")
        self.heading = label("Plugins", "SectionTitle")
        self.heading.setTextInteractionFlags(Qt.NoTextInteraction)
        self.manage = _button("Manage", self._menu, "Quiet")
        self.close_button = SwarmIconButton("remove", "Close plugins", parent=self)
        self.close_button.clicked.connect(self.reject)
        for widget in (self.back, self.heading, self.manage, self.close_button):
            header.addWidget(widget, int(widget is self.heading))
        body.addLayout(header)
        self.pages = QStackedWidget()
        body.addWidget(self.pages, 1)

        home = self._page()
        self.catalog = _list("Available plugins", self._choose)
        home.addWidget(self.catalog, 1)
        home.addWidget(label("Read-only connections last until you quit DREN.", "Muted", True))
        if not self.target:
            home.addWidget(label("Use + → Plugins in Chat or Swarm to attach a result.", "Muted", True))
        self._setup_page()
        self._search_page()
        self._preview_page()
        self.notice = label("", "Muted", True)
        body.addWidget(self.notice)
        self.cancel = _button("Cancel", self._cancel)
        body.addWidget(self.cancel, 0, Qt.AlignRight)
        self._home()
        area = parent.screen().availableGeometry()
        self.resize(min(510, area.width()-16), min(360 if target else 382, area.height()-16))

    def _page(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self.pages.addWidget(widget)
        return layout

    def _setup_page(self):
        page = self._page()
        self.permission = label("", "", True)
        page.addWidget(self.permission)
        self.setup_note = label("", "Muted", True)
        page.addWidget(self.setup_note)
        page.addStretch()
        row = QHBoxLayout()
        self.help = _button("Setup guide ↗", lambda: _launch(
            "https://developers.google.com/workspace/guides/create-credentials"), "Quiet")
        self.choose = _button("Choose client JSON…", self._load_client, "Primary")
        self.connect_google = _button("Connect Google", self._authorize, "Primary")
        row.addWidget(self.help)
        row.addStretch()
        row.addWidget(self.choose)
        row.addWidget(self.connect_google)
        page.addLayout(row)

    def _search_page(self):
        page = self._page()
        row = QHBoxLayout()
        self.query = QLineEdit()
        self.query.setAccessibleName("Search term")
        self.query.setClearButtonEnabled(True)
        self.query.setMaxLength(400)
        self.query.returnPressed.connect(self._search)
        row.addWidget(self.query, 1)
        self.search = _button("Search", self._search)
        row.addWidget(self.search)
        page.addLayout(row)
        self.results = _list("Search results", self._preview)
        page.addWidget(self.results, 1)
        self.empty = label("", "Muted", True)
        self.empty.setAlignment(Qt.AlignCenter)
        page.addWidget(self.empty, 1)

    def _preview_page(self):
        page = self._page()
        self.content = QPlainTextEdit()
        self.content.setObjectName("SwarmOutput")
        self.content.setReadOnly(True)
        self.content.setTabChangesFocus(True)
        self.content.setAccessibleName("Plugin preview")
        page.addWidget(self.content, 1)
        self.sharing = label("", "Muted", True)
        page.addWidget(self.sharing)
        self.attach = _button("Attach to draft", self._attach, "Primary")
        self.attach.setVisible(bool(self.target))
        page.addWidget(self.attach, 0, Qt.AlignRight)
        self.content.selectionChanged.connect(self._selection_changed)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().y() < 58 and self.windowHandle():
            self.windowHandle().startSystemMove()
        super().mousePressEvent(event)

    def _stage(self, index):
        self.pages.setCurrentIndex(index)
        self.back.setVisible(index != 0)
        self.manage.setVisible(index >= 2)
        self.heading.setText(PLUGINS[self.service].name if index else "Plugins")
        self._status("")

    def _home(self):
        self.active_grant = None
        self.service = ""
        self._clear_results()
        self.query.clear()
        self.catalog.clear()
        for key, plugin in PLUGINS.items():
            _row(self.catalog, key, plugin.name, plugin.summary,
                 "Connected" if key in self.session.grants else "")
        self._stage(0)
        self.catalog.setFocus()

    def _back(self):
        if self.pending:
            self._cancel()
        if self.pages.currentIndex() == 3:
            self.content.clear()
            self._stage(2)
            self.results.setFocus()
        else:
            self._home()

    def _choose(self, item):
        if self.pages.currentIndex() != 0 or self.pending:
            return
        self.service = item.data(Qt.UserRole)[0]
        if self.service in self.session.grants:
            self._connected()
        else:
            self._setup()

    def _setup(self):
        self.active_grant = None
        self._stage(1)
        self._clear_results()
        self.query.clear()
        plugin = PLUGINS[self.service]
        self.permission.setText(plugin.permission + " You choose which text to share.")
        configured = self.session.client is not None
        if not configured:
            self.setup_note.setText(
                f"1. Enable the {plugin.name} API in a Google Cloud project.\n\n"
                "2. Configure Google Auth and create a Desktop app client. Download its JSON file.\n\n"
                "3. Choose the file here, then sign in through your browser.")
        else:
            self.setup_note.setText("Sign in through your system browser. DREN requests read-only access. "
                                    "Your Google password stays with Google.")
        self.help.setVisible(not configured)
        self.choose.setVisible(not configured)
        self.connect_google.setVisible(configured)
        self.manage.setVisible(configured)

    def _load_client(self):
        path, _ = QFileDialog.getOpenFileName(self, "Google Desktop OAuth client", "", "Desktop client (*.json)")
        if path:
            def loaded(client):
                self.session.client = client
                self._setup()
                self.connect_google.setFocus()
            self._run("Checking the client file…", lambda _: auth.load_client(path), loaded)

    def _authorize(self):
        scope = sources.SCOPES[self.service]
        client = self.session.client
        browser = self._browser_requested
        def work(cancelled):
            return auth.authorize(client, scope, lambda url: browser.emit(cancelled, url), cancelled)
        def done(grant):
            if grant.scope != scope or grant.client is not self.session.client:
                self._status("The connection changed. Please connect again.")
                return
            self.session.grants[self.service] = grant
            self._connected()
        self._run("Finish signing in through your browser…", work, done)

    def _open_browser(self, event, url):
        if event is self.pending and not event.is_set() and not _launch(url):
            self._cancel()
            self._status("The system browser could not open. Check your browser settings.")

    def _connected(self):
        self.active_grant = self.session.grants[self.service]
        self._stage(2)
        self._clear_results()
        plugin = PLUGINS[self.service]
        self.query.setPlaceholderText(plugin.placeholder)
        self.query.setFocus()
        self.empty.setText(f"Enter a search or leave it blank for {plugin.recent}.")

    def _clear_results(self):
        self.items.clear()
        self.results.clear()
        self.results.hide()
        self.empty.show()
        self.content.clear()

    def _search(self):
        if self.pending or self.pages.currentIndex() != 2:
            return
        query = self.query.text().strip()
        key = self.service
        self._clear_results()
        self.empty.setText("")
        def display(rows):
            self.items = list(rows)
            for row in self.items:
                _row(self.results, "", row.title, row.subtitle, row.snippet)
            self.empty.setText("No matches. Try a different search." if query else "No recent items found.")
            self.results.setVisible(bool(rows))
            self.empty.setVisible(not rows)
            if rows:
                self.results.setFocus()
        self._read("Searching…", lambda token, event: sources.search(key, token, query, event), display)

    def _preview(self, item):
        if self.pending or self.pages.currentIndex() != 2:
            return
        index = self.results.row(item)
        if not 0 <= index < len(self.items):
            return
        key, row = self.service, self.items[index]
        def display(value):
            self._stage(3)
            self.content.setPlainText(value)
            self.content.setFocus()
            self._selection_changed()
        self._read("Opening preview…", lambda token, event: sources.preview(key, token, row, event), display)

    def _read(self, progress, operation, complete):
        grant = self.session.grants.get(self.service)
        if not grant or grant is not self.active_grant or grant.scope != sources.SCOPES[self.service]:
            self._home()
            self._status("The connection changed. Choose a plugin again.")
            return
        def work(event):
            return operation(auth.access_token(grant, event), event)
        def done(value):
            if grant is self.session.grants.get(self.service):
                complete(value)
            else:
                self._home()
                self._status("The connection changed. Choose a plugin again.")
        self._run(progress, work, done)

    def _status(self, text, *, busy=False):
        self.cancel.setVisible(busy)
        self.pages.setEnabled(not busy)
        self.manage.setEnabled(not busy)
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def _cancel(self):
        if self.pending:
            self.destroyed.disconnect(self._destroy_connection)
            self.pending.set()
            self.pending = None
            self.job.cancel()
        self._status("")

    def _cleanup(self, _=None):
        self._cancel()
        self._clear_results()
        self.query.clear()

    def _run(self, message, operation, finished):
        if self.pending:
            return
        active = self.pending = Event()
        self._destroy_connection = self.destroyed.connect(active.set)
        self._status(message, busy=True)
        def run():
            try:
                return operation(active), "", False
            except auth.PluginAuthError as exc:
                return None, str(exc), True
            except sources.PluginSourceError as exc:
                return None, str(exc), exc.expired
            except Exception:
                return None, "Could not complete this request. Try again.", False
        def complete(outcome, error):
            if active is not self.pending or active.is_set():
                return
            self.pending = None
            self.destroyed.disconnect(self._destroy_connection)
            value, failure, expired = outcome or (None, "The plugin did not respond. Try again.", False)
            self._status("")
            if failure:
                if expired and self.active_grant and self.active_grant is self.session.grants.get(self.service):
                    self.session.grants.pop(self.service, None)
                    self._setup()
                self._status(failure)
                return
            finished(value)
        self.job.start(run, complete)

    def _menu(self):
        menu = self.manage_menu = GlassMenu(self.manage)
        if self.service in self.session.grants:
            menu.addAction("Disconnect from DREN", self._disconnect)
        menu.addAction("Google account permissions ↗", lambda: _launch("https://myaccount.google.com/connections"))
        menu.addAction("Forget client configuration", self._forget).setEnabled(not self.session.grants)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.manage.mapToGlobal(self.manage.rect().bottomLeft()))

    def _forget(self):
        if self.pending or self.session.grants:
            return
        self.session.client = None
        self._setup()

    def _disconnect(self):
        if self.pending:
            return
        self.session.grants.pop(self.service, None)
        self._setup()
        self._status("Disconnected from DREN. Manage Google account permissions to revoke access at Google.")

    def _available(self):
        if not self.active_grant or self.active_grant is not self.session.grants.get(self.service):
            return False
        page = self.target
        if not page or self.scope != page._quote_scope() or page.reply_selection.editor.isReadOnly():
            return False
        if self.swarm:
            return (bool(page.confirmed_model) and page.selected_model == (page.confirmed_model, page._confirmed_source)
                    and not page.engine.busy and not page.security_findings)
        return (bool(page.tag) and not page.busy and not page.external_busy and not page.questions.waiting
                and not page.swarm_blocks_generation)

    def _selection_changed(self):
        if not self.target:
            self.sharing.setText("To use this result, open + → Plugins in Chat or Swarm.")
            return
        page = self.target
        available = self._available()
        if not available:
            self.sharing.setText("Choose an idle model and reopen Plugins to attach this result.")
        else:
            profile = page.selected_api_profile if self.swarm else page.tag.get("api_profile")
            model = page.confirmed_model if self.swarm else page.tag.get("name", "model")
            destination = model
            if profile:
                destination += " via " + profile.get("name", "API")
            elif not (page.selected_model[1] if self.swarm else page.tag.get("backend") == "local"):
                endpoint = page.endpoint if self.swarm else page.ollama_client.endpoint
                if not loopback_endpoint(endpoint):
                    destination += " at " + (QUrl(endpoint).host() or "the configured Ollama server")
            note = f"Sending your draft shares the attached text with {destination}."
            if self.swarm:
                note += " Shared workers can see it."
            self.sharing.setText(note)
        self.attach.setEnabled(available)
        part = self.content.textCursor().hasSelection()
        self.attach.setText("Replace quote" if page.reply_selection.text() else
                            "Attach selection" if part else "Attach to draft")

    def _attach(self):
        if self.pending or self.pages.currentIndex() != 3 or not self._available():
            self._selection_changed()
            return
        cursor = self.content.textCursor()
        text = cursor.selection().toPlainText() if cursor.hasSelection() else self.content.toPlainText()
        passage = PLUGINS[self.service].name + "\n" + text.strip()
        if not text.strip() or len(passage.encode("utf-8")) > MAX_SELECTION_BYTES:
            self._status("Select a shorter, nonempty passage to attach.")
            return
        if not self.target.reply_selection.set_text(passage):
            self._status("Could not attach this passage.")
            return
        self.accept()
        self.target.reply_selection.editor.setFocus(Qt.OtherFocusReason)


def show_plugins(parent, *, manage=False, swarm=False):
    dialog = PluginDialog(parent, target=None if manage else parent, swarm=swarm)
    dialog.show()
    return dialog
