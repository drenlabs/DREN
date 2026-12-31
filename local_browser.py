# SPDX-License-Identifier: GPL-3.0-only
"""On-device web view and user-initiated page attachments for Chat."""
import json
import time
from functools import cache
from pathlib import Path
from urllib.parse import urlencode
import weakref

import shiboken6
from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QSizePolicy,
    QToolButton, QVBoxLayout, QWidget,
)

from popup_widgets import GlassMenu
from browser_pointer import MAP_CONTROLS, TabPointer


MAX_PAGE_TEXT = 6000

# One fixed extractor in Chromium's isolated application world. Rebuild
# painted text or an inert outline without serializing the page, attributes,
# form state or scripts. A separate interaction request enables pointer
# targets. File and web tab reads never create or replace that live map.
_VISIBLE_CONTENT = r"""
(() => {
    if (!document.body || document.visibilityState !== 'visible' || location.href.length > 16384) return '';
    const mode = "SNAPSHOT_MODE", structure = mode === "structure";
    const tags = new Set(('body main article section aside header footer nav h1 h2 h3 h4 h5 h6 ' +
        'p a button summary details ul ol li dl dt dd pre code blockquote strong em ' +
        'table caption thead tbody tfoot tr th td figure figcaption').split(' '));
    const blocked = 'form,[form],input,textarea,select,option,script,style,noscript,template,iframe,frame,object,:disabled,' +
        'embed,canvas,svg,math,[hidden],[inert],[contenteditable],[aria-hidden="true" i],' +
        '[role="textbox"],[role="searchbox"],[role="combobox"]';
    const range = document.createRange();
    let deadline, nodes, remaining, pageText;
    // Use a fixed vocabulary for rendered landmarks. Never copy names or
    // attributes chosen by the page into the browser's control metadata.
    function landmark(node) {
        if (!node) return '';
        if (node.matches('footer,[role="contentinfo" i]')) return 'footer';
        if (node.matches('header,[role="banner" i]')) return 'header';
        if (node.matches('nav,[role="navigation" i]')) return 'navigation';
        return '';
    }
    function paintedText(node) {
        const owner = node.parentElement;
        const style = getComputedStyle(owner);
        if (style.webkitTextSecurity !== 'none' || parseFloat(style.fontSize) < 1) return '';
        for (const ink of [style.color, style.webkitTextFillColor]) {
            if (ink === 'transparent' || /(?:,|\/)\s*0(?:\.0+)?%?\)$/.test(ink) &&
                    (ink.startsWith('rgba(') || ink.includes('/'))) return '';
        }
        // A single text node can contain visible and clipped lines. Split
        // mixed ranges rather than disclosing the entire node on one hit.
        function fragment(start, end) {
            if (end <= start || performance.now() >= deadline) return '';
            range.setStart(node, start);
            range.setEnd(node, end);
            let painted = false, obscured = false;
            for (const rect of range.getClientRects()) {
                if (performance.now() >= deadline) return '';
                if (!rect.width || !rect.height) continue;
                const y = (rect.top + rect.bottom) / 2;
                if (y < 0 || y >= innerHeight || rect.right <= 0 || rect.left >= innerWidth) {
                    obscured = true;
                    continue;
                }
                for (const u of [0.05, 0.5, 0.95]) {
                    const x = rect.left + rect.width * u;
                    if (document.elementFromPoint(x, y) === owner) painted = true;
                    else obscured = true;
                }
            }
            if (!painted) return '';
            if (!obscured) return node.substringData(start, end - start);
            if (end - start <= 1) return '';
            const middle = Math.floor((start + end) / 2);
            return fragment(start, middle) + fragment(middle, end);
        }
        return fragment(0, Math.min(node.length, remaining));
    }
    function visit(node, depth, pre) {
        nodes--;
        if (node.nodeType === Node.TEXT_NODE) {
            const raw = paintedText(node);
            const words = pre ? raw : raw.replace(/\s+/g, ' ').trim();
            remaining -= words.length;
            return structure ? words.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;') : words;
        }
        if (node.nodeType !== Node.ELEMENT_NODE || depth > 48 || node.matches(blocked)) return '';
        const style = getComputedStyle(node);
        if (style.display === 'none' || style.visibility !== 'visible' || Number(style.opacity) === 0 ||
            style.contentVisibility === 'hidden' || style.clip !== 'auto' || style.clipPath !== 'none' ||
            style.filter !== 'none') return '';
        const tag = node.localName;
        const parts = [];
        for (let child=node.firstChild; child && nodes>0 && remaining>0 && performance.now()<deadline;
             child=child.nextSibling) {
            const part = visit(child, depth + 1, pre || tag === 'pre');
            if (part) parts.push(part);
        }
        if (!parts.length) return '';
        const inner = parts.join(pre ? '' : structure ? '\n' : ' ');
        if (pageText && !pre) {
            const region = landmark(node);
            if (region) {
                const name = region[0].toUpperCase() + region.slice(1);
                remaining -= 2 * name.length + 9;
                return '\n[' + name + ']\n' + inner + '\n[/' + name + ']\n';
            }
        }
        if (!structure || !tags.has(tag)) return inner;
        remaining -= 2 * tag.length + 5;
        return '<' + tag + '>' + inner + '</' + tag + '>';
    }
    function snapshot(root, timeLimit, nodeLimit, textLimit) {
        pageText = !structure && root === document.body;
        deadline = performance.now() + timeLimit;
        nodes = nodeLimit;
        remaining = textLimit;
        return visit(root, 0, false);
    }
    const text = snapshot(document.body, 180, 12000, 32000);
    if (mode !== "interactive") return JSON.stringify({text, url: location.href});
    MAP_CONTROLS
    return JSON.stringify({controls, url: location.href, title: document.title.slice(0, 200), text});
})()
"""
_READ_PAGE = _VISIBLE_CONTENT.replace("SNAPSHOT_MODE", "interactive").replace("MAP_CONTROLS", MAP_CONTROLS)
_TAB_TEXT = _VISIBLE_CONTENT.replace("SNAPSHOT_MODE", "text").replace("MAP_CONTROLS", "")
_TAB_STRUCTURE = _VISIBLE_CONTENT.replace("SNAPSHOT_MODE", "structure").replace("MAP_CONTROLS", "")


# loadFinished only promises the DOM is ready. Wait for Chromium to report a
# presented frame and for layout/paint to advance after this specific request.
_PAINTED_VIEWPORT = """
(() => {
    if (document.visibilityState !== 'visible') return '';
    const id = CAPTURE_ID;
    if (globalThis.drenCaptureFrame?.id !== id) {
        const frame = {id, ready: false};
        globalThis.drenCaptureFrame = frame;
        requestAnimationFrame(() => requestAnimationFrame(() => { frame.ready = true; }));
    }
    return globalThis.drenCaptureFrame.ready && performance.getEntriesByType('paint').length
        ? location.href : '';
})()
"""


def _web_url(url):
    return url.isValid() and url.scheme() in ("https", "http") and bool(url.host()) and not url.userInfo()


def _share_url(url):
    public = QUrl(url)
    public.setQuery(None)
    public.setFragment(None)
    public.setUserInfo(None)
    return public.toString()


def _origin(url):
    return (url.scheme(), url.host(), url.port(443 if url.scheme() == "https" else 80))


def _without_fragment(url):
    result = QUrl(url)
    result.setFragment(None)
    return result


@cache
def _browser_page_type():
    # Import Chromium only when a real address needs a renderer.
    from PySide6.QtWebEngineCore import QWebEnginePage

    class BrowserPage(QWebEnginePage):
        opening_origin = None

        def acceptNavigationRequest(self, url, kind, main_frame):
            return (_web_url(url) and
                    (not main_frame or self.opening_origin is None or _origin(url) == self.opening_origin))

        def createWindow(self, kind):
            return None

        def chooseFiles(self, mode, old_files, mime_types):
            return []

    return BrowserPage


def _tool_button(owner, name, glyph):
    button = QToolButton(owner)
    button.setText(glyph)
    button.setCursor(Qt.PointingHandCursor)
    button.setAccessibleName(name)
    button.setToolTip(name)
    button.setAutoRaise(True)
    button.setFixedSize(30, 30)
    button.setStyleSheet("QToolButton { padding: 0; min-height: 0; font-size: 18px; background: transparent; border: none; border-radius: 7px; } QToolButton:hover { background: rgba(160,160,170,30); }")
    return button


class LocalBrowserPane(QFrame):
    closed = Signal()
    renderer_starting = Signal()
    renderer_stopped = Signal()
    navigation_started = Signal()
    document_changed = Signal()
    title_changed = Signal(str)
    loading_changed = Signal(object)
    page_shared = Signal(dict)
    screenshot_shared = Signal(dict, QImage)
    user_link_requested = Signal(str)
    state_changed = Signal()
    extraction_failed = Signal(str)

    def __init__(self, parent=None, *, tabbed=False, profile=None, profile_factory=None):
        super().__init__(parent)
        self.setAccessibleName("Browser")
        self.setObjectName("BrowserSurface")
        self.setMinimumWidth(250)
        self._tabbed = tabbed
        self._generation = 0
        self._loaded_url = QUrl()
        self._loading = False
        self._ready = False
        self._capturing = False
        self._canvas_check = None
        self._shot_timer = QTimer(self)
        self._shot_timer.setInterval(50)
        self._shot_timer.timeout.connect(self._check_screenshot_frame)
        self._shot_check_pending = False
        self._shot_url = QUrl()
        self._shot_deadline = 0.
        self._can_share = False
        self._vision = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(7)
        heading_widget = QFrame()
        heading = QHBoxLayout(heading_widget)
        heading.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Browser")
        title.setObjectName("SectionTitle")
        heading.addWidget(title, 1)
        self.share_button = QToolButton()
        self.share_button.setText("Use page in chat")
        self.share_button.setAccessibleName("Use page in chat")
        self.share_button.setPopupMode(QToolButton.MenuButtonPopup)
        arrow = (Path(__file__).resolve().parent / "assets/chevron-down.svg").as_posix()
        self.share_button.setStyleSheet(f"""
            QToolButton {{ padding: 4px 22px 4px 10px; }}
            QToolButton::menu-button {{ subcontrol-origin: border; subcontrol-position: center right;
                                       width: 22px; background: transparent; border: none; }}
            QToolButton::menu-arrow {{ image: url("{arrow}"); width: 9px; height: 6px; }}
        """)
        share_menu = GlassMenu(self.share_button)
        share_menu.addAction("Attach page text", self.share_page)
        self.screenshot_action = share_menu.addAction("Attach screenshot", self.share_screenshot)
        self.share_button.setMenu(share_menu)
        self.share_button.clicked.connect(self.share_page)
        heading.addWidget(self.share_button)
        self.close_button = _tool_button(self, "Close browser", "×")
        self.close_button.clicked.connect(self._close_pane)
        heading.addWidget(self.close_button)
        layout.addWidget(heading_widget)
        heading_widget.setVisible(not tabbed)

        toolbar = self.toolbar = QHBoxLayout()
        toolbar.setSpacing(2)
        self.back_button = _tool_button(self, "Back", "‹")
        self.forward_button = _tool_button(self, "Forward", "›")
        self.reload_button = _tool_button(self, "Reload", "↻")
        self.address = QLineEdit()
        self.address.setObjectName("WorkspaceAddress")
        self.address.setClearButtonEnabled(True)
        self.address.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.address.setAccessibleName("Web address")
        self.address.setPlaceholderText("Search or enter a URL" if tabbed else "Enter a web address")
        if tabbed:
            self.address.setToolTip("Enter a website or search with DuckDuckGo")
        self.address.returnPressed.connect(self._submit_address)
        self.address.editingFinished.connect(self._finish_address_edit)
        for button in (self.back_button, self.forward_button):
            toolbar.addWidget(button)
        if not tabbed:
            toolbar.addWidget(self.address, 1)
        toolbar.addWidget(self.reload_button)
        self.structure_button = _tool_button(self, "Page structure", "")
        self.structure_button.setObjectName("WorkspaceStructure")
        self.structure_button.setIconSize(QSize(19, 19))
        self.structure_button.setCheckable(True)
        self.structure_button.setToolTip("Page structure\nInspect a snapshot of visible elements")
        self.structure_button.toggled.connect(self._toggle_structure)
        self.structure_button.hide()
        self.structure_panel = None
        self._structure_request = None
        self.document_changed.connect(self._clear_structure)
        self.navigation_started.connect(self._clear_structure)
        self.renderer_stopped.connect(self._clear_structure)
        toolbar.addWidget(self.structure_button)
        layout.addLayout(toolbar)
        self.notice = QLabel()
        self.notice.setObjectName("SmallMuted")
        self.notice.setWordWrap(True)
        self.notice.hide()
        layout.addWidget(self.notice)

        self.page = self.agent_pointer = None
        self.page_targets = []
        self.profile = profile
        self._profile_factory = profile_factory
        if tabbed:
            from workspace_chrome import WorkspaceStart
            self.view = WorkspaceStart(self.address)
            for button in (self.back_button, self.forward_button, self.reload_button):
                button.hide()
        else:
            self.view = QWidget(self)
        layout.addWidget(self.view, 1)
        if not tabbed:
            self._start_renderer()
        self._update_actions()

    def _start_renderer(self):
        from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineSettings
        from PySide6.QtWebEngineWidgets import QWebEngineView

        profile = self._profile_factory() if self._profile_factory else self.profile
        view = QWebEngineView(self)
        self.profile = profile if profile is not None else QWebEngineProfile(view)
        page = _browser_page_type()(self.profile, view if profile is not None else self.profile)
        view.setPage(page)
        # Let the blank tab show through while Chromium has no document.
        # This also avoids flashing white before a dark site paints.
        page.setBackgroundColor(QColor(Qt.transparent))
        view.setAccessibleName("Web page")
        view.setContextMenuPolicy(Qt.NoContextMenu)
        settings = page.settings()
        settings.setUnknownUrlSchemePolicy(QWebEngineSettings.DisallowUnknownUrlSchemes)
        for attribute in (QWebEngineSettings.JavascriptCanOpenWindows, QWebEngineSettings.JavascriptCanAccessClipboard,
                          QWebEngineSettings.LocalContentCanAccessFileUrls, QWebEngineSettings.LocalContentCanAccessRemoteUrls,
                          QWebEngineSettings.AllowWindowActivationFromJavaScript):
            settings.setAttribute(attribute, False)
        page.permissionRequested.connect(lambda permission: permission.deny())
        page.fileSystemAccessRequested.connect(lambda request: request.reject())
        page.registerProtocolHandlerRequested.connect(lambda request: request.reject())
        page.newWindowRequested.connect(self._follow_user_link)
        page.selectClientCertificate.connect(lambda choice: choice.selectNone())
        if profile is None:
            self.profile.downloadRequested.connect(lambda download: download.cancel())
        self.agent_pointer = TabPointer(view)
        self.back_button.clicked.connect(view.back)
        self.forward_button.clicked.connect(view.forward)
        self.reload_button.clicked.connect(self._reload_or_stop)
        view.urlChanged.connect(self._url_changed)
        view.titleChanged.connect(self.title_changed)
        page.contentsSizeChanged.connect(self._document_sized)
        page.loadingChanged.connect(self._loading_changed)
        page.renderProcessTerminated.connect(self._renderer_stopped)
        blank, self.view, self.page = self.view, view, page
        if self._tabbed:
            from workspace_chrome import workspace_icon
            blank.release_address()
            self.toolbar.insertWidget(2, self.address, 1)
            self.structure_button.setIcon(workspace_icon("code"))
            self.structure_button.show()
            for button in (self.address, self.back_button, self.forward_button, self.reload_button):
                button.show()
        self.layout().replaceWidget(blank, view)
        blank.hide()
        blank.deleteLater()
        view.show()

    def _submit_address(self):
        # Only a deliberate address-bar submission may become a search. Agent
        # requests, links and typed schemes still go through URL validation.
        text = self.address.text().strip()
        if self._tabbed and text:
            first = text.split()[0]
            if (first.lower() != "localhost" and not first.startswith(("~", ".", "["))
                    and not any(char in first for char in ("/", "\\", ":", "@"))
                    and (" " in text or "." not in text)):
                text = "https://duckduckgo.com/?" + urlencode({"q": text})
        self.navigate(text)

    def navigate(self, address, *, restrict_opening_origin=False):
        address = address.strip()
        url = QUrl.fromUserInput(address) if address else QUrl()
        scheme = QUrl(address).scheme()
        host_with_port = url.port() >= 0 and (url.host() == "localhost" or "." in url.host())
        if not _web_url(url) or (scheme and scheme not in ("https", "http") and not host_with_port):
            self._notice("Enter an HTTP or HTTPS web address.")
            return False
        # Hostnames typed without a scheme open over HTTPS. Preserve explicit
        # URLs (including a local development server's HTTP address).
        if "://" not in address and url.scheme() == "http":
            url.setScheme("https")
        if self.page is None:
            self.renderer_starting.emit()
            try:
                self._start_renderer()
            except (ImportError, RuntimeError) as error:
                self._notice(f"The local browser could not start. {error}")
                return False
        # Mark explicit requests separately from Chromium's redirect chain.
        self.navigation_started.emit()
        # Fragment jumps can emit urlChanged without any loadingChanged.
        # Retain readiness only for the current, already loaded document.
        self._ready = (self._ready and url.hasFragment()
                       and _without_fragment(url) == _without_fragment(self._loaded_url))
        self._invalidate_capture()
        self.reset_pointer()
        self._notice("")
        self.address.setText(url.toDisplayString())
        self.page.opening_origin = _origin(url) if restrict_opening_origin else None
        self._update_actions()
        self.view.setUrl(url)
        return True

    def _follow_user_link(self, request):
        url = request.requestedUrl()
        if request.isUserInitiated() and _web_url(url):
            if self._tabbed:
                self.user_link_requested.emit(url.toString())
            else:
                self.navigate(url.toString())

    def _close_pane(self):
        self._invalidate_capture()
        self.closed.emit()

    def hideEvent(self, event):
        self._clear_structure()
        self.reset_pointer()
        self._invalidate_capture()
        super().hideEvent(event)

    def reset_pointer(self):
        if self.agent_pointer is not None:
            self.agent_pointer.reset()
        self.page_targets = []

    def showEvent(self, event):
        super().showEvent(event)
        self._update_actions()

    def _notice(self, text):
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def _invalidate_capture(self):
        self._generation += 1
        self._capturing = False
        self._shot_timer.stop()
        self._shot_check_pending = False

    def _finish_address_edit(self):
        if (not self.address.hasFocus() and self.address.isModified()
                and self.page is not None and _web_url(self.view.url())):
            self.address.setText(self.view.url().toDisplayString())

    def _url_changed(self, url):
        self.reset_pointer()
        self._invalidate_capture()
        self.document_changed.emit()
        if self._ready and not self._loading:
            self._loaded_url = url
        # Redirects and history.pushState can arrive while the user is typing.
        if not (self.address.hasFocus() and self.address.isModified()):
            self.address.setText(url.toDisplayString())
        self._update_actions()

    def _document_sized(self, size):
        if not size.isEmpty() and _web_url(self.view.url()):
            self._restore_canvas()

    def _restore_canvas(self):
        # Layout and load completion can both precede Chromium's first frame.
        # Keep the blank tab behind it until the renderer reports a paint.
        if self._canvas_check is not None or self.page.backgroundColor().alpha():
            return
        from PySide6.QtWebEngineCore import QWebEngineScript

        token = self._canvas_check = object()
        pane_ref = weakref.ref(self)
        deadline = time.monotonic() + 1.

        def observed(painted):
            pane = pane_ref()
            if pane is None or not shiboken6.isValid(pane) or pane._canvas_check is not token:
                return
            if painted or time.monotonic() >= deadline:
                pane._canvas_check = None
                # Empty documents may never paint. If still loading, leave
                # the tab transparent and retry on completion instead.
                if painted or pane._ready:
                    pane.page.setBackgroundColor(QColor(Qt.white))
            else:
                QTimer.singleShot(32, pane, check)

        def check():
            pane = pane_ref()
            if pane is not None and shiboken6.isValid(pane) and pane._canvas_check is token:
                pane.page.runJavaScript("performance.getEntriesByType('paint').length > 0",
                                        QWebEngineScript.ApplicationWorld, observed)

        check()

    def _loading_changed(self, info):
        from PySide6.QtWebEngineCore import QWebEngineLoadingInfo
        state = info.status()
        self._loading = state == QWebEngineLoadingInfo.LoadStartedStatus
        self._ready = False
        message = ""
        if self._loading:
            self._canvas_check = None
            self.reset_pointer()
            self._invalidate_capture()
            self.document_changed.emit()
        elif state == QWebEngineLoadingInfo.LoadSucceededStatus and _web_url(self.view.url()):
            self._ready = True
            self._loaded_url = self.view.url()
            self.page.opening_origin = None
            # Also handle empty pages or a layout with unchanged dimensions.
            self._restore_canvas()
        elif (state == QWebEngineLoadingInfo.LoadStoppedStatus and _web_url(self._loaded_url)
              and self.view.url() == self._loaded_url and info.url() != self._loaded_url):
            # Stopping a different request before it commits can leave the
            # previous page intact. Keep its actions usable without reloading.
            self._ready = True
            if not _web_url(info.url()):
                message = "This browser opens HTTP and HTTPS links."
        else:
            self._loaded_url = QUrl()
            message = "The page did not finish loading."
        self._notice(message)
        self._update_actions()
        self.loading_changed.emit(info)

    def _renderer_stopped(self, *_):
        self._canvas_check = None
        self.reset_pointer()
        self._invalidate_capture()
        self.page.setBackgroundColor(QColor(Qt.transparent))
        self._loading = self._ready = False
        self._loaded_url = QUrl()
        self._notice("The browser stopped. Reload the page to continue.")
        self._update_actions()
        self.renderer_stopped.emit()

    def _reload_or_stop(self):
        if self._loading:
            self.view.stop()
        else:
            self.view.reload()

    def set_sharing_available(self, available, *, vision=False):
        if (self._can_share and not available) or (self._shot_timer.isActive() and not vision):
            self._invalidate_capture()
        self._can_share = bool(available)
        self._vision = bool(vision)
        self._update_actions()

    def _update_actions(self):
        live = self.page is not None
        self.structure_button.setEnabled(live and self._ready)
        self.back_button.setEnabled(live and self.view.history().canGoBack())
        self.forward_button.setEnabled(live and self.view.history().canGoForward())
        reload_name = "Stop loading" if self._loading else "Reload"
        self.reload_button.setText("■" if self._loading else "↻")
        self.reload_button.setToolTip(reload_name)
        self.reload_button.setAccessibleName(reload_name)
        self.reload_button.setEnabled(live and (self._loading or _web_url(self.view.url())))
        self.share_button.setEnabled(self._can_share and self._ready and not self._capturing)
        self.screenshot_action.setEnabled(self._can_share and self._vision and self._ready and not self._capturing)
        self.screenshot_action.setToolTip("Attach the visible web page" if self._vision
                                          else "Choose a local vision model to attach a screenshot")
        self.share_button.setToolTip("Attach this page’s text to your next message" if self._can_share
                                     else "Choose a local model to share this page")
        self.state_changed.emit()

    def _clear_structure(self):
        self.structure_button.setChecked(False)

    def _toggle_structure(self, checked):
        self._structure_request = None
        if not checked:
            if self.structure_panel is not None:
                self.structure_panel.hide()
                self.structure_text.clear()
            return
        if self.structure_panel is None:
            self.structure_panel = QWidget()
            layout = QVBoxLayout(self.structure_panel)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(2)
            row = QHBoxLayout()
            label = QLabel("Visible page structure")
            label.setObjectName("SmallMuted")
            row.addWidget(label, 1)
            refresh = _tool_button(self, "Refresh structure", "↻")
            refresh.clicked.connect(self._refresh_structure)
            row.addWidget(refresh)
            close = _tool_button(self, "Close page structure", "×")
            close.clicked.connect(self._clear_structure)
            row.addWidget(close)
            layout.addLayout(row)
            self.structure_text = QPlainTextEdit()
            self.structure_text.setObjectName("FileSource")
            self.structure_text.setAccessibleName("Visible page structure")
            self.structure_text.setReadOnly(True)
            self.structure_text.setTabChangesFocus(True)
            layout.addWidget(self.structure_text, 1)
            self.layout().setStretchFactor(self.view, 3)
            self.layout().addWidget(self.structure_panel, 2)
        self.structure_panel.show()
        self._refresh_structure()

    def _refresh_structure(self):
        # Never render markup or grant sharing, pointer or command access here.
        request = self._structure_request = object()
        self.structure_text.clear()
        self.structure_text.setPlaceholderText("Reading visible elements…")

        def display(text):
            if (not shiboken6.isValid(self) or request is not self._structure_request
                    or not self.isVisible() or not self.view.isVisible()):
                return
            self._structure_request = None
            self.structure_text.setPlaceholderText("No visible structure available. Try refreshing.")
            self.structure_text.setPlainText(text or "")

        self.read_for_agent(display, structure=True)

    def share_screenshot(self):
        if not (self.screenshot_action.isEnabled() and self.view.isVisible()):
            return
        self._invalidate_capture()
        self._capturing = True
        self._shot_url = self.view.url()
        self._shot_deadline = time.monotonic() + 8.
        self._update_actions()
        self._shot_timer.start()
        self._check_screenshot_frame()

    def _check_screenshot_frame(self):
        if time.monotonic() >= self._shot_deadline:
            self._invalidate_capture()
            self._update_actions()
            message = "The browser hasn’t drawn this page yet. Try attaching it again."
            self._notice(message)
            self.extraction_failed.emit(message)
            return
        if self._shot_check_pending:
            return
        self._shot_check_pending = True
        generation = self._generation
        pane_ref = weakref.ref(self)

        def observed(painted_url):
            pane = pane_ref()
            if pane is None or not shiboken6.isValid(pane) or generation != pane._generation:
                return
            pane._shot_check_pending = False
            if painted_url and QUrl(painted_url) == pane._shot_url:
                pane._take_screenshot(generation)

        from PySide6.QtWebEngineCore import QWebEngineScript
        self.page.runJavaScript(_PAINTED_VIEWPORT.replace("CAPTURE_ID", str(generation)),
                                QWebEngineScript.ApplicationWorld, observed)

    def _take_screenshot(self, generation):
        url = self._shot_url
        if self.view.url() != url or not self.view.isVisible():
            self._invalidate_capture()
            self._update_actions()
            return
        image = self.view.grab().toImage()
        if generation != self._generation:
            return
        self._invalidate_capture()
        self._update_actions()
        if image.isNull():
            message = "The browser could not capture this page."
            self._notice(message)
            self.extraction_failed.emit(message)
            return
        if max(image.width(), image.height()) > 1600:
            image = image.scaled(1600, 1600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        image.setDevicePixelRatio(1.)
        title = self.page.title()
        title_url = QUrl(title)
        if title_url.scheme() in ("http", "https") and title_url.host():
            title = _share_url(title_url)
        self.screenshot_shared.emit({"url": _share_url(url), "title": title[:200]}, image)

    def read_for_agent(self, done, *, structure=False, controls=False):
        """Only a fresh interactive read may replace a tab's live target map."""
        from PySide6.QtWebEngineCore import QWebEngineScript
        generation, url = self._generation, self.view.url()
        if not self._ready or not self.view.isVisible() or not _web_url(url) or (structure and controls):
            done(None)
            return
        if controls:
            self.page_targets = reading = []

        def extracted(raw):
            if (not shiboken6.isValid(self) or not self._ready or not self.view.isVisible()
                    or self._generation != generation or self.view.url() != url
                    or (controls and self.page_targets is not reading)):
                done(None)
                return
            try:
                fields = json.loads(raw)
                if not isinstance(fields, dict) or QUrl(fields.get("url", "")) != url:
                    done(None)
                    return
                text = self._interactive_text(fields) if controls else fields.get("text", "").strip()
            except (TypeError, ValueError, KeyError, AttributeError):
                done(None)
                return
            # An otherwise blank view can still be scrollable. Preserve its
            # valid, empty controls map so an authorized scroll can move it.
            done(text or ("No visible controls." if controls else None))

        script = _READ_PAGE if controls else _TAB_STRUCTURE if structure else _TAB_TEXT
        self.page.runJavaScript(script, QWebEngineScript.ApplicationWorld, extracted)

    def _interactive_text(self, fields):
        self.page_targets = fields.get("controls", [])
        text = fields.get("text", "").strip()
        if self.page_targets:
            targets = "\n".join(
                f'[{row["id"]}] <{row["kind"]}> {row["label"]}'
                + (f' ({row["region"]})' if row.get("region") else "")
                for row in self.page_targets)
            text = "Visible elements\n" + targets + "\n\n" + text
        return text

    def share_page(self, *, pointer=False):
        if not self.share_button.isEnabled() or not self.isVisible():
            return
        generation = self._generation
        current_url = self.view.url()
        self._capturing = True
        self._notice("")
        self._update_actions()
        pane_ref = weakref.ref(self)

        def extracted(raw):
            pane = pane_ref()
            if pane is None or not shiboken6.isValid(pane) or generation != pane._generation:
                return
            pane._capturing = False
            pane._update_actions()
            if not pane._ready or not pane._can_share or not pane.isVisible() or pane.view.url() != current_url:
                return
            try:
                fields = json.loads(raw)
            except (ValueError, TypeError):
                fields = {}
            if not isinstance(fields, dict) or QUrl(fields.get("url", "")) != current_url:
                message = "The page changed. Try sharing it again."
                pane._notice(message)
                pane.extraction_failed.emit(message)
                return
            text = pane._interactive_text(fields)[:MAX_PAGE_TEXT]
            if not text and pointer:
                # A blank viewport still has a valid empty target map. Let
                # the user scroll again or receive "No unique visible target".
                text = "No visible controls."
            if not text:
                message = "This page has no readable text to share."
                pane._notice(message)
                pane.extraction_failed.emit(message)
                return
            title = fields.get("title", "")[:200]
            title_url = QUrl(title)
            if title_url.scheme() in ("http", "https") and title_url.host():
                title = _share_url(title_url)
            pane.page_shared.emit({"url": _share_url(current_url), "title": title, "text": text})

        from PySide6.QtWebEngineCore import QWebEngineScript
        self.page.runJavaScript(_READ_PAGE, QWebEngineScript.ApplicationWorld, extracted)
