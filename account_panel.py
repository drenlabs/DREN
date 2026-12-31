# SPDX-License-Identifier: GPL-3.0-only
"""Connect DREN's Codex session to a ChatGPT account using a device code."""
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import QApplication, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from glass_theme import GlassFrame
from chat_controls import ChatModelMenu
from popup_widgets import GlassChoiceBox
from provider_settings import account_fingerprint
from widgets import label


class AccountModelMenu(ChatModelMenu):
    """Choose a model from the signed-in account without leaving the composer."""
    saved = Signal(str)
    manage_requested = Signal()
    selection_error = Signal(str)

    def __init__(self, store, parent):
        super().__init__(parent)
        self.setTitle("More ChatGPT models")
        self.store = store
        self.account = store.account
        self._open = False
        self._loading = False
        self.aboutToShow.connect(self._refresh)
        self.aboutToHide.connect(self._dismiss)
        self.account.changed.connect(self._account_changed)
        self.account.models_ready.connect(self._list_models)
        self.account.model_error.connect(self._show_error)

    def _dismiss(self):
        self._open = self._loading = False

    def _refresh(self):
        self._open = True
        self._loading = False
        self.clear()
        self.addAction("Loading models…").setEnabled(False)
        if self.account.state in {"starting", "waiting", "signing_out"}:
            self._show_error("Finish connecting your ChatGPT account.")
        elif self.account.state != "checking":
            self.account.check()

    def _profile(self):
        reference = account_fingerprint(self.account.email)
        return next((entry for entry in self.store.profiles() if entry["provider"] == "chatgpt"
                     and entry["account_ref"] == reference), None)

    def _account_changed(self):
        if not self._open:
            return
        if self.account.state == "checking":
            self._loading = False
        elif self.account.state == "connected" and not self._loading:
            if self._profile() is None:
                self._show_error("Connect this account to choose a model.")
                return
            self._loading = True
            self.account.load_models()
        elif self.account.state in {"idle", "error"}:
            self._show_error(self.account.error or "Connect your ChatGPT account.")

    def _show_error(self, message):
        if self._open:
            self._loading = False
            self.clear()
            self.addAction(message).setEnabled(False)
            self.add_command("Manage account…", self.manage_requested.emit, icon="account")

    def _list_models(self, models):
        if not self._open or not self._loading:
            return
        self._loading = False
        self.clear()
        profile = self._profile()
        if not profile:
            self._show_error("Reconnect your ChatGPT account.")
            return
        choices = [("default", "Account default")]
        choices.extend((m["id"], m["name"]) for m in models if m["id"] != "default")
        for model_id, title in choices:
            self.add_model(title, lambda key=model_id, name=title: self._choose(profile, key, name),
                           checked=model_id == profile["model"], key=model_id)
        self.addSeparator()
        self.add_command("Manage account…", self.manage_requested.emit, icon="account")

    def _choose(self, profile, model_id, title):
        if self._profile() != profile or not self.isEnabled():
            return
        try:
            identifier = self.store.save_account_model(model_id, title)
        except (ValueError, OSError) as error:
            self.selection_error.emit(str(error))
            return
        self.saved.emit(identifier)


class AccountPanel(GlassFrame):
    saved = Signal(str)

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.account = store.account
        self._login_requested = False
        self._opened_code = ""
        self._catalog_active = False
        self._catalog_pending = False
        self.setObjectName("Panel")
        self.setMaximumWidth(590)
        body = QVBoxLayout(self)
        body.setContentsMargins(22, 20, 22, 20)
        body.setSpacing(12)
        body.addWidget(label("ChatGPT via Codex", "SectionTitle"))
        self.status = label("", "Muted", True)
        self.status.setTextFormat(Qt.PlainText)
        self.status.setAccessibleName("Account status")
        body.addWidget(self.status)

        self.code = QLabel()
        self.code.setAccessibleName("One-time device code")
        self.code.setTextFormat(Qt.PlainText)
        self.code.setTextInteractionFlags(Qt.TextSelectableByKeyboard | Qt.TextSelectableByMouse)
        self.code.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.code.setObjectName("MetricValue")
        body.addWidget(self.code)
        self.address = label("", "SmallMuted", True)
        self.address.setAccessibleName("OpenAI verification address")
        self.address.setTextFormat(Qt.PlainText)
        self.address.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        body.addWidget(self.address)

        self.model_controls = QWidget()
        model_layout = QVBoxLayout(self.model_controls)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.setSpacing(6)
        self.model = GlassChoiceBox()
        self.model.setAccessibleName("OpenAI model")
        self.model.setMinimumContentsLength(12)
        self.model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        model_label = label("Model")
        model_label.setBuddy(self.model)
        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model)
        feedback = QHBoxLayout()
        self.model_note = label("", "SmallMuted", True)
        self.model_note.setTextFormat(Qt.PlainText)
        feedback.addWidget(self.model_note, 1)
        self.retry_models = QPushButton("Retry")
        self.retry_models.setAccessibleName("Retry loading OpenAI models")
        self.retry_models.setAutoDefault(False)
        self.retry_models.clicked.connect(self._request_models)
        feedback.addWidget(self.retry_models)
        model_layout.addLayout(feedback)
        body.addWidget(self.model_controls)

        buttons = QHBoxLayout()
        body.addLayout(buttons)
        self.secondary = QPushButton()
        self.secondary.setAutoDefault(False)
        self.secondary.clicked.connect(self._secondary_action)
        buttons.addWidget(self.secondary)
        buttons.addStretch()
        self.copy_button = QPushButton("Copy code")
        self.copy_button.setAutoDefault(False)
        self.copy_button.clicked.connect(self._copy_code)
        buttons.addWidget(self.copy_button)
        self.primary = QPushButton()
        self.primary.setObjectName("Primary")
        self.primary.setAutoDefault(False)
        self.primary.clicked.connect(self._primary_action)
        buttons.addWidget(self.primary)
        self.account.changed.connect(self._sync)
        self.account.models_ready.connect(self._models_ready)
        self.account.model_error.connect(self._model_error)
        self._sync()

    def activate(self):
        if self.account.state in {"idle", "connected"}:
            self.account.check()
        if self.account.state == "connected":
            self._sync()
        else:
            self.primary.setFocus(Qt.OtherFocusReason)

    def hideEvent(self, event):
        self._reset_models()
        if self._login_requested:
            self._cancel()
        super().hideEvent(event)

    def _sync(self):
        account = self.account
        state = account.state
        waiting = state == "waiting"
        connected = state == "connected"
        self.code.setVisible(waiting)
        self.code.setText(account.user_code if waiting else "")
        self.address.setVisible(waiting)
        self.address.setText(account.verification_url if waiting else "")
        self.copy_button.setVisible(waiting)
        self.model_controls.setVisible(connected)
        if not connected:
            self._reset_models()
        self.secondary.setVisible(state in {"starting", "waiting", "connected"})
        self.secondary.setText("Disconnect" if connected else "Cancel")
        self.primary.setVisible(state in {"idle", "error", "waiting", "connected"})
        if waiting:
            self.status.setText("Enter this code on OpenAI’s sign-in page. DREN will connect when you finish.")
            self.primary.setText("Open sign-in page")
            if self._login_requested and self._opened_code != account.user_code:
                self._opened_code = account.user_code
                self.copy_button.setText("Copy code")
                self._open_page()
        elif connected:
            detail = "\n".join(str(value) for value in (account.email, account.plan) if value)
            self.status.setText(f"Connected as {detail}" if detail else "Account connected")
            self.primary.setText("Use model")
            if self._login_requested:
                self._use_account(automatic=True)
            elif self.isVisible() and not self._catalog_active:
                self._start_models()
        else:
            self._opened_code = ""
            self.primary.setText("Try again" if state == "error" else "Connect account")
            if state == "error":
                self._login_requested = False
            text = {"checking": "Checking your connection…", "starting": "Requesting a sign-in code…",
                    "signing_out": "Disconnecting…", "error": account.error}.get(state)
            self.status.setText(text or "Use your ChatGPT plan in DREN. You’ll sign in with OpenAI in your browser.")

    def _reset_models(self):
        self._catalog_active = self._catalog_pending = False
        self.model.clear()
        self.model_note.clear()
        self.model_note.hide()
        self.retry_models.hide()

    def _start_models(self):
        self._catalog_active = True
        self.model.addItem("Account default", "default")
        reference = account_fingerprint(self.account.email)
        profile = next((item for item in self.store.profiles() if item.get("provider") == "chatgpt"
                        and reference and item.get("account_ref") == reference), None)
        if profile and profile["model"] != "default":
            self.model.addItem(profile.get("model_display_name") or profile["model"], profile["model"])
            self.model.setCurrentIndex(1)
        self.model.setFocus(Qt.OtherFocusReason)
        self._request_models()

    def _request_models(self):
        self._catalog_pending = True
        self.retry_models.hide()
        self.model_note.setText("Loading models…")
        self.model_note.show()
        self.account.load_models()

    def _models_ready(self, models):
        if not self._catalog_pending:
            return
        self._catalog_pending = False
        current = self.model.currentData()
        self.model.clear()
        default = next((item["name"] for item in models if item.get("default")), "")
        self.model.addItem(f"Account default ({default})" if default else "Account default", "default")
        for item in models:
            if item["id"] != "default":
                self.model.addItem(item["name"], item["id"])
        index = self.model.findData(current)
        self.model.setCurrentIndex(max(0, index))
        self.model_note.setText("Your saved model is no longer listed. Choose a model to continue." if index < 0 else "")
        self.model_note.setVisible(index < 0)

    def _model_error(self, error):
        if not self._catalog_pending:
            return
        self._catalog_pending = False
        self.model_note.setText(error or "Couldn’t load account models.")
        self.model_note.show()
        self.retry_models.show()

    def _primary_action(self):
        if self.account.state == "connected":
            self._use_account()
        elif self.account.state == "waiting":
            self._open_page()
        elif self.account.state in {"idle", "error"}:
            self._login_requested = True
            self.account.start_login()

    def _use_account(self, *, automatic=False):
        self._login_requested = False
        try:
            if automatic:
                identifier = self.store.save_account_model()
            else:
                model = self.model.currentData()
                identifier = self.store.save_account_model(
                    model=model, display_name=self.model.currentText() if model != "default" else "")
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self.saved.emit(identifier)

    def _secondary_action(self):
        if self.account.state == "connected":
            self.account.logout()
        else:
            self._cancel()

    def _cancel(self):
        self._login_requested = False
        self._opened_code = ""
        if self.account.state in {"starting", "waiting"}:
            self.account.cancel()

    def _open_page(self):
        if self.account.state == "waiting":
            # The controller validates the official device URL before exposing it.
            if not QDesktopServices.openUrl(QUrl(self.account.verification_url)):
                self.status.setText("Open the address below in your browser and enter this code.")

    def _copy_code(self):
        if self.account.state == "waiting" and self.account.user_code:
            QApplication.clipboard().setText(self.account.user_code)
            self.copy_button.setText("Copied")
