# SPDX-License-Identifier: GPL-3.0-only
"""Named BYO API models and their session-scoped credentials."""
from __future__ import annotations

from ipaddress import ip_address
from hashlib import sha256
import json
import os
import re
from urllib.parse import urlsplit
from uuid import uuid4

from PySide6.QtCore import QObject, QSettings, QSignalBlocker, QStringListModel, QTimer, QUrl, Signal, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QCompleter, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListView, QMessageBox, QPushButton, QVBoxLayout,
)

from glass_theme import GlassFrame, theme
from codex_account import CodexAccount, valid_account_model_id
from cli_provider_specs import CLI_PROVIDERS, CLI_HINTS, cli_program
from popup_widgets import GlassChoiceBox
from widgets import label


# Service keys are only eligible for requests to the provider's documented API.
# A custom connection always uses its own credential, including when a preset has a key.
PROVIDERS = {
    "openai": ("OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "anthropic": ("Anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral": ("Mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek": ("DeepSeek", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "llamacpp": ("Local llama.cpp", "", ""),
    "custom": ("Custom API endpoint", "", ""),
    **CLI_PROVIDERS,
}
PROTOCOLS = {"chat": "OpenAI Chat Completions", "responses": "OpenAI Responses", "messages": "Anthropic Messages"}
AUTH_HEADERS = {"bearer": "Bearer token", "api-key": "api-key header", "x-api-key": "x-api-key header", "none": "No authentication"}


def requires_api_key(provider):
    return provider not in ("chatgpt", "custom", "llamacpp") and provider not in CLI_PROVIDERS


def wire_protocol(profile):
    provider = profile.get("provider")
    default = "messages" if provider == "anthropic" else "chat"
    value = profile.get("protocol", default)
    if value not in PROTOCOLS or (provider == "openai" and value == "messages") or (
            provider not in ("openai", "custom") and value != default):
        raise ValueError("Choose a supported API protocol for this provider.")
    return value


def auth_method(profile):
    default = "x-api-key" if wire_protocol(profile) == "messages" else "bearer"
    value = profile.get("auth", default)
    if value not in AUTH_HEADERS or (profile.get("provider") != "custom" and value != default):
        raise ValueError("Choose a supported authentication method.")
    return value


def provider_route(profile):
    """The original route stays empty so saved Chat sessions and Swarm runs remain usable."""
    original = {"provider": profile["provider"]}
    selected = (wire_protocol(profile), auth_method(profile))
    return [] if selected == (wire_protocol(original), auth_method(original)) else list(selected)


def set_api_headers(request, profile, key):
    protocol, method = wire_protocol(profile), auth_method(profile)
    if protocol == "messages":
        request.setRawHeader(b"anthropic-version", b"2023-06-01")
    if method != "none" and key:
        if len(key) > 8192 or not key.isascii() or any(not 33 <= ord(ch) <= 126 for ch in key):
            raise ValueError("Enter an API key without whitespace or control characters.")
        if method == "bearer":
            request.setRawHeader(b"Authorization", b"Bearer " + key.encode("ascii"))
        else:
            request.setRawHeader(method.encode("ascii"), key.encode("ascii"))


def loopback_url(value):
    host = urlsplit(value).hostname or ""
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host.lower().rstrip(".") == "localhost"


_GROUP = "api_models"
_PROFILE_ID = re.compile(r"[a-f0-9]{32}\Z")
_ACCOUNT_SETTING = "accounts/chatgpt"
LLAMA_BASE_URL = "http://127.0.0.1:8080/v1"


def account_fingerprint(email):
    if not isinstance(email, str) or not email.strip():
        return ""
    return sha256(email.strip().casefold().encode("utf-8")).hexdigest()


def validated_base_url(provider, base_url):
    if provider == "chatgpt":
        if base_url != "https://chatgpt.com":
            raise ValueError("Reconnect the ChatGPT account to restore its service address.")
        return base_url
    if provider not in PROVIDERS:
        raise ValueError("Choose a supported provider.")
    if not isinstance(base_url, str):
        raise ValueError("Enter an API base URL.")
    value = base_url.strip().rstrip("/")
    if provider in CLI_PROVIDERS:
        if value:
            raise ValueError("CLI connections use their installed client.")
        return ""
    if provider == "llamacpp" and not value:
        value = LLAMA_BASE_URL
    official = PROVIDERS[provider][1]
    if official:
        if value and value != official:
            raise ValueError("Choose OpenAI-compatible to enter a custom base URL.")
        return official
    if (not value or len(value) > 2048 or not value.isascii() or any(ord(c) < 33 or ord(c) == 127 for c in value)
            or any(c in value for c in "\\?#")):
        raise ValueError("Enter a base URL without credentials, spaces, a query or a fragment.")
    try:
        url = urlsplit(value)
        host = url.hostname or ""
        port = url.port
    except ValueError:
        raise ValueError("Enter a valid API base URL.") from None
    if not host or url.username is not None or url.password is not None or "%" in url.netloc or port == 0:
        raise ValueError("Enter a base URL with a valid host and no credentials.")
    if not re.fullmatch(r"[A-Za-z0-9.:-]+", host):
        raise ValueError("Enter a valid API hostname.")
    local = loopback_url(value)
    if provider == "llamacpp" and not local:
        raise ValueError("Choose a llama.cpp server on this computer using a loopback address.")
    if url.scheme != "https" and not (url.scheme == "http" and local):
        raise ValueError("Use HTTPS, or HTTP for a server on this computer.")
    if url.path.rstrip("/").endswith(("/chat/completions", "/messages", "/responses", "/models")):
        raise ValueError("Enter the base URL without the final chat method.")
    return value


def _profile(raw):
    if not isinstance(raw, dict):
        raise ValueError("Invalid API model.")
    provider = raw.get("provider")
    model = raw.get("model")
    if not isinstance(provider, str) or provider not in PROVIDERS:
        raise ValueError("Choose a supported provider.")
    if not isinstance(model, str) or not model.strip() or len(model) > 300 or any(c.isspace() for c in model.strip()) or not model.isprintable():
        raise ValueError("Enter the model ID from your provider.")
    model = model.strip()
    if provider in CLI_PROVIDERS and model.startswith("-"):
        raise ValueError("Enter a model ID beginning with a name.")
    if provider == "cli_opencode" and "/" not in model.strip("/"):
        raise ValueError("Enter an OpenCode model in provider/model format.")
    name = raw.get("name", "")
    if not isinstance(name, str) or len(name) > 150 or (name and not name.isprintable()):
        raise ValueError("Enter a display name of up to 150 characters.")
    identifier = raw.get("id")
    if not isinstance(identifier, str) or not _PROFILE_ID.fullmatch(identifier):
        raise ValueError("Invalid API model ID.")
    result = {"id": identifier, "name": name.strip() or model[:150], "model": model,
              "provider": provider, "base_url": validated_base_url(provider, raw.get("base_url", ""))}
    if provider in ("openai", "custom"):
        result["protocol"] = wire_protocol(raw)
    if provider == "custom":
        result["auth"] = auth_method(raw)
    return result


class ProviderStore(QObject):
    changed = Signal()

    def __init__(self, parent=None, *, settings=None, account=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else QSettings("DREN", "ModelInsightsPublic")
        self._session_keys = {}
        self._credential_versions = {}
        self.account = account if account is not None else CodexAccount(self)
        self.account.signed_out.connect(self._forget_account)
        from model_controls import ModelPreferences
        self.model_preferences = ModelPreferences(self)

    def _account_model(self):
        raw = self.settings.value(_ACCOUNT_SETTING, "")
        if not isinstance(raw, str) or not raw or len(raw) > 2500:
            return None
        model, display = "default", ""
        if re.fullmatch(r"[a-f0-9]{32}:[a-f0-9]{64}", raw):
            identifier, reference = raw.split(":")
        else:
            try:
                identifier, reference, model, display = json.loads(raw)
            except (ValueError, TypeError, RecursionError):
                return None
            if not all(isinstance(v, str) for v in (identifier, reference, model, display)):
                return None
            if (not _PROFILE_ID.fullmatch(identifier) or not re.fullmatch(r"[a-f0-9]{64}", reference)
                    or not valid_account_model_id(model)
                    or len(display) > 200 or any(not c.isprintable() for c in display)):
                return None
        return {"id": identifier, "name": "ChatGPT via Codex" if model == "default" else f"{display or model} on ChatGPT",
                "model": model, "model_display_name": display, "provider": "chatgpt",
                "base_url": "https://chatgpt.com", "account_ref": reference}

    def save_account_model(self, model=None, display_name=""):
        reference = account_fingerprint(self.account.email)
        if self.account.state != "connected" or not reference:
            raise ValueError("Connect your ChatGPT account before using it.")
        existing = self._account_model()
        same_account = existing and existing["account_ref"] == reference
        if model is None and same_account:
            return existing["id"]
        model = "default" if model is None else model
        if not valid_account_model_id(model):
            raise ValueError("Choose a model from the account's list.")
        if not isinstance(display_name, str) or len(display_name) > 200 or any(not c.isprintable() for c in display_name):
            raise ValueError("The model display name is invalid.")
        display = "" if model == "default" else display_name.strip() or model
        if same_account and (model, display) == (existing["model"], existing["model_display_name"]):
            return existing["id"]
        identifier = existing["id"] if same_account else uuid4().hex
        value = json.dumps([identifier, reference, model, display], ensure_ascii=False, separators=(",", ":"))
        self.settings.setValue(_ACCOUNT_SETTING, value)
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            raise OSError("DREN could not save the account connection.")
        self.changed.emit()
        return identifier

    def _forget_account(self):
        if self.settings.contains(_ACCOUNT_SETTING):
            self.settings.remove(_ACCOUNT_SETTING)
            self.settings.sync()
            self.changed.emit()

    def profile(self, identifier):
        if not isinstance(identifier, str) or not _PROFILE_ID.fullmatch(identifier):
            return None
        account_model = self._account_model()
        if account_model and identifier == account_model["id"]:
            return account_model
        stored = self.settings.value(f"{_GROUP}/{identifier}", "")
        if not isinstance(stored, str) or not stored or len(stored) > 12000:
            return None
        try:
            value = _profile(json.loads(stored))
        except (ValueError, TypeError, RecursionError):
            return None
        return value if value["id"] == identifier else None

    def profiles(self):
        self.settings.beginGroup(_GROUP)
        try:
            identifiers = self.settings.childKeys()
        finally:
            self.settings.endGroup()
        entries = [self.profile(identifier) for identifier in identifiers]
        entries.append(self._account_model())
        return sorted((entry for entry in entries if entry), key=lambda p: (p["name"].casefold(), p["id"]))

    def _session_key(self, profile):
        key = self._session_keys.get(profile["id"])
        if key and key[:2] == (profile["provider"], profile["base_url"]):
            return key[2]
        return ""

    def credential_version(self, identifier):
        """Opaque, process-local identity. No key material leaves the store."""
        return self._credential_versions.get(identifier)

    def api_key(self, identifier):
        profile = self.profile(identifier)
        if not profile or profile["provider"] == "chatgpt" or profile["provider"] in CLI_PROVIDERS or auth_method(profile) == "none":
            return ""
        variable = PROVIDERS[profile["provider"]][2]
        return self._session_key(profile) or (os.environ.get(variable, "").strip() if variable else "")

    def save(self, profile, api_key=None):
        if not isinstance(profile, dict):
            raise ValueError("Invalid API model.")
        identifier = profile.get("id") or uuid4().hex
        entry = _profile({**profile, "id": identifier})
        original = self.profile(identifier) if profile.get("id") else None
        if original and original["provider"] == "chatgpt":
            raise ValueError("Manage this connection in Connect account.")
        if profile.get("id") and not original:
            raise ValueError("This connection has been removed. Add it as a new model.")
        if any(p["id"] != identifier and p["name"].casefold() == entry["name"].casefold() for p in self.profiles()):
            raise ValueError("Give this connection a different display name.")
        if entry["provider"] in CLI_PROVIDERS or auth_method(entry) == "none":
            key = ""
        elif api_key is not None:
            if not isinstance(api_key, str) or len(api_key) > 8192 or (api_key.strip() and
                    (not api_key.strip().isascii() or any(ord(c) < 33 or ord(c) == 127 for c in api_key.strip()))):
                raise ValueError("Enter an API key without spaces or line breaks.")
            key = api_key.strip()
        else:
            key = self._session_key(entry)
        self.settings.setValue(f"{_GROUP}/{identifier}", json.dumps(entry))
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            raise OSError("DREN could not save API model settings.")
        if key != self._session_key(entry):
            self._credential_versions[identifier] = object()
        if key:
            self._session_keys[identifier] = (entry["provider"], entry["base_url"], key)
        else:
            self._session_keys.pop(identifier, None)
        self.changed.emit()
        return entry

    def remove(self, identifier):
        profile = self.profile(identifier)
        if not profile:
            return
        if profile["provider"] == "chatgpt":
            raise ValueError("Disconnect your account in Connect account.")
        self.settings.remove(f"{_GROUP}/{identifier}")
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            raise OSError("DREN could not remove the API model.")
        self._session_keys.pop(identifier, None)
        self._credential_versions.pop(identifier, None)
        self.changed.emit()


class ProviderEditor(GlassFrame):
    """Manage connections without copying stored secrets into editable widgets."""
    saved = Signal(str)
    cancelled = Signal()

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.current_id = ""
        self.setObjectName("Panel")
        self.setMaximumWidth(590)
        body = QVBoxLayout(self)
        body.setContentsMargins(20, 16, 20, 16)
        body.setSpacing(12)
        self.connections = GlassChoiceBox()
        self.connections.setAccessibleName("Saved API model")
        self.connections.currentIndexChanged.connect(self._load)
        body.addWidget(self.connections)

        form = QFormLayout()
        form.setSpacing(9)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        body.addLayout(form)
        self.provider = GlassChoiceBox()
        for code, (name, _, _) in PROVIDERS.items():
            self.provider.addItem(name, code)
        form.addRow("Provider", self.provider)
        self.url = QLineEdit()
        self.url.setPlaceholderText("https://host.example/v1")
        self.url_label = QLabel("Base URL")
        form.addRow(self.url_label, self.url)
        self.protocol = GlassChoiceBox()
        self.protocol.setAccessibleName("API protocol")
        self.protocol_label = QLabel("Protocol")
        form.addRow(self.protocol_label, self.protocol)
        self.auth = GlassChoiceBox()
        self.auth.setAccessibleName("API authentication")
        for code, title in AUTH_HEADERS.items():
            self.auth.addItem(title, code)
        self.auth_label = QLabel("Authentication")
        form.addRow(self.auth_label, self.auth)
        self.model = QLineEdit()
        self.model.setMaxLength(300)
        self.model.setPlaceholderText("Model ID from your provider")
        self.browse_models = QPushButton("Browse models…")
        self.browse_models.setAccessibleName("Browse OpenAI API models")
        self.browse_models.setAutoDefault(False)
        self.browse_models.clicked.connect(self._browse_models)
        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        model_row.addWidget(self.model, 1)
        model_row.addWidget(self.browse_models)
        form.addRow("Model ID", model_row)
        self.catalog = QStringListModel(self)
        self.completer = QCompleter(self.catalog, self)
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchContains)
        self.completer.setMaxVisibleItems(9)
        self.completer.setPopup(QListView())
        popup = self.completer.popup()
        popup.setAccessibleName("OpenAI API models")
        popup.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.model.setCompleter(self.completer)
        theme().changed.connect(self._style_catalog)
        self._style_catalog()
        self.network = QNetworkAccessManager(self)
        self.local_network = QNetworkAccessManager(self)
        self.local_network.setProxy(QNetworkProxy(QNetworkProxy.NoProxy))
        self._catalog_reply = None
        self.display_name = QLineEdit()
        self.display_name.setMaxLength(150)
        self.display_name.setPlaceholderText("Optional")
        form.addRow("Display name", self.display_name)
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.Password)
        self.key.setMaxLength(8192)
        self.key.setInputMethodHints(Qt.ImhHiddenText | Qt.ImhSensitiveData | Qt.ImhNoPredictiveText)
        self.key_label = QLabel("API key")
        form.addRow(self.key_label, self.key)
        for widget, title in ((self.provider, "API provider"), (self.url, "API base URL"),
                              (self.model, "Model ID"), (self.display_name, "Connection display name"),
                              (self.key, "Session API key")):
            widget.setAccessibleName(title)
        self.key_hint = label("", "SmallMuted", True)
        body.addWidget(self.key_hint)
        self.error = label("", "Muted", True)
        self.error.setAccessibleName("Connection error")
        self.error.hide()
        self.completer.activated[str].connect(self.error.hide)
        body.addWidget(self.error)
        buttons = QHBoxLayout()
        body.addLayout(buttons)
        self.remove_button = QPushButton("Remove…")
        self.remove_button.clicked.connect(self._remove)
        self.remove_button.setAutoDefault(False)
        buttons.addWidget(self.remove_button)
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.cancelled)
        buttons.addWidget(cancel)
        self.save_button = QPushButton("Save model")
        self.save_button.setObjectName("Primary")
        self.save_button.setAutoDefault(False)
        self.save_button.clicked.connect(self._save)
        buttons.addWidget(self.save_button)

        for field in (self.url, self.model, self.display_name, self.key):
            field.returnPressed.connect(self._save)
        self.key.textChanged.connect(self._clear_catalog)
        self.provider.currentIndexChanged.connect(self._provider_changed)
        self.protocol.currentIndexChanged.connect(self._protocol_changed)
        self.auth.currentIndexChanged.connect(self._auth_changed)
        self.url.textChanged.connect(self._credential_hint)
        self.url.textChanged.connect(self._clear_catalog)
        self.reset_form()
        self.model.setFocus()

    def reset_form(self):
        entries = [entry for entry in self.store.profiles() if entry["provider"] != "chatgpt"]
        with QSignalBlocker(self.connections):
            self.connections.clear()
            self.connections.addItem("Add a model…", "")
            for entry in entries:
                self.connections.addItem(entry["name"], entry["id"])
            self.connections.setCurrentIndex(0)
        self.connections.setVisible(bool(entries))
        self._load()

    def _load(self, *_):
        self.current_id = self.connections.currentData() or ""
        entry = self.store.profile(self.current_id) or {}
        with QSignalBlocker(self.provider):
            self.provider.setCurrentIndex(self.provider.findData(entry.get("provider", "openai")))
        self.model.setText(entry.get("model", ""))
        self.display_name.setText(entry.get("name", ""))
        self.url.setText(entry.get("base_url", "") if entry.get("provider") in ("custom", "llamacpp") else "")
        self.remove_button.setVisible(bool(entry))
        self._provider_changed(loaded=True)
        if entry.get("provider") in ("openai", "custom"):
            self.protocol.setCurrentIndex(self.protocol.findData(wire_protocol(entry)))
        if entry.get("provider") == "custom":
            self.auth.setCurrentIndex(self.auth.findData(auth_method(entry)))

    def _provider_changed(self, *_, loaded=False):
        self._clear_catalog()
        provider = self.provider.currentData()
        local = provider == "llamacpp"
        service = PROVIDERS[provider][0]
        self.browse_models.setVisible(provider not in CLI_PROVIDERS and (provider != "custom" or bool(self.url.text().strip())))
        self.browse_models.setAccessibleName(f"Browse {service} models")
        self.completer.popup().setAccessibleName(f"{service} models")
        self.url_label.setVisible(provider == "custom" or local)
        self.url.setVisible(provider == "custom" or local)
        choices = PROTOCOLS if provider == "custom" else ("chat", "responses") if provider == "openai" else (wire_protocol({"provider":provider}),)
        with QSignalBlocker(self.protocol):
            self.protocol.clear()
            for code in choices:
                self.protocol.addItem(PROTOCOLS[code], code)
        for widget in (self.protocol_label,self.protocol):
            widget.setVisible(provider in ("custom","openai"))
        for widget in (self.auth_label,self.auth):
            widget.setVisible(provider == "custom")
        with QSignalBlocker(self.auth):
            self.auth.setCurrentIndex(self.auth.findData(auth_method({"provider":provider})))
        if not loaded:
            self.url.setText(LLAMA_BASE_URL if local else "")
        self.key.clear()
        self.error.hide()
        self._credential_hint()

    def _protocol_changed(self, *_):
        if self.provider.currentData() == "custom":
            self.auth.setCurrentIndex(self.auth.findData("x-api-key" if self.protocol.currentData() == "messages" else "bearer"))
        self._clear_catalog()

    def _auth_changed(self, *_):
        self.key.clear()
        self._clear_catalog()
        self._credential_hint()

    def hideEvent(self, event):
        self._clear_catalog()
        super().hideEvent(event)

    def _clear_catalog(self, *_):
        reply, self._catalog_reply = self._catalog_reply, None
        if reply is not None:
            reply.abort()
        self.browse_models.setText("Browse models…")
        self.catalog.setStringList([])
        self.completer.popup().hide()
        self.error.hide()

    def _style_catalog(self):
        colors = theme().colors
        popup = self.completer.popup()
        palette = popup.palette()
        palette.setColor(QPalette.Base, QColor(colors["surface"]))
        palette.setColor(QPalette.Text, QColor(colors["ink"]))
        popup.setPalette(palette)
        popup.setStyleSheet(f"""
            QListView {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
                stop:0 {colors['raised']}, stop:1 {colors['surface']});
                color: {colors['ink']}; border: 1px solid {colors['tint']};
                border-radius: 10px; padding: 0 4px; outline: none; }}
            QListView::item {{ min-height: 27px; padding: 0 8px; border-radius: 6px; }}
            QListView::item:selected {{ color: {colors['ink']}; background: {colors['selection']}; }}
        """)

    def _catalog_status(self, message):
        self.error.setText(message)
        self.error.show()

    def _browse_models(self):
        provider = self.provider.currentData()
        if provider in CLI_PROVIDERS:
            return
        if self._catalog_reply is not None:
            self._clear_catalog()
            return
        original = self.store.profile(self.current_id)
        service = PROVIDERS[provider][0]
        try:
            base = validated_base_url(provider, self.url.text() if provider in ("llamacpp", "custom") else "")
        except ValueError as error:
            self._catalog_status(str(error))
            return
        saved_key = self.store.api_key(self.current_id) if original and (original["provider"], original["base_url"]) == (provider, base) else ""
        key = self.key.text().strip() or saved_key
        variable = PROVIDERS[provider][2]
        key = key or (os.environ.get(variable,"").strip() if variable else "")
        if requires_api_key(provider) and not key:
            key_label = "an OpenAI API key" if provider == "openai" else f"your {service} API key"
            self._catalog_status(f"Enter {key_label} or set {variable} to browse models.")
            self.key.setFocus()
            return
        self._clear_catalog()
        request = QNetworkRequest(QUrl(base + "/models"))
        request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.ManualRedirectPolicy)
        request.setAttribute(QNetworkRequest.CacheSaveControlAttribute, False)
        for attribute in (QNetworkRequest.CookieLoadControlAttribute, QNetworkRequest.CookieSaveControlAttribute,
                          QNetworkRequest.AuthenticationReuseAttribute):
            request.setAttribute(attribute, QNetworkRequest.Manual)
        try:
            set_api_headers(request, self._protocol_fields(), key)
        except ValueError as error:
            self._catalog_status(str(error))
            return
        request.setRawHeader(b"Accept", b"application/json")
        self.browse_models.setText("Cancel")
        self._catalog_status(f"Loading {service} models…")
        network = self.local_network if loopback_url(base) else self.network
        reply = self._catalog_reply = network.get(request)
        limit = 1024 * 1024
        reply.setReadBufferSize(limit + 1)
        timer = QTimer(reply)
        timer.setSingleShot(True)
        timer.timeout.connect(reply.abort)
        timer.start(15000)
        body = bytearray()

        def read():
            if self._catalog_reply is reply:
                body.extend(bytes(reply.readAll()))
                if len(body) > limit:
                    self._clear_catalog()
                    self._catalog_status(f"The {service} model list was too large. Enter a model ID manually.")

        def finish():
            timer.stop()
            reply.deleteLater()
            if self._catalog_reply is not reply:
                return
            read()
            if self._catalog_reply is not reply:
                return
            self._catalog_reply = None
            self.browse_models.setText("Browse models…")
            status = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
            if status != 200 or reply.error() != QNetworkReply.NoError:
                message = ("Could not reach llama.cpp. Start llama-server and check the address." if provider == "llamacpp"
                           else f"Could not load {service} models. Enter the model ID manually.")
                if status in (401, 403):
                    message = f"{service} denied model access for this key. Check the key and its permissions."
                elif status == 429:
                    message = f"{service} is limiting requests. Try again shortly."
                self._catalog_status(message)
                return
            try:
                response = json.loads(body)
            except (ValueError, UnicodeError, RecursionError):
                response = None
            models = response.get("data") if isinstance(response, dict) else None
            if not isinstance(models, list) or len(models) > 5000:
                self._catalog_status(f"{service} returned an unreadable model list. Enter a model ID manually.")
                return
            identifiers = {row["id"] for row in models if isinstance(row, dict)
                           and isinstance(row.get("id"), str) and 0 < len(row["id"]) <= 300
                           and row["id"].isascii() and row["id"].isprintable() and " " not in row["id"]}
            if not identifiers:
                self._catalog_status(f"{service} returned no models. Enter a model ID manually.")
                return
            self.catalog.setStringList(sorted(identifiers, key=str.casefold))
            self._catalog_status("Choose a model from this server.")
            self.model.setFocus()
            self.completer.setCompletionPrefix("")
            self.completer.complete(self.model.rect())

        reply.readyRead.connect(read)
        reply.finished.connect(finish)

    def _credential_hint(self, *_):
        provider = self.provider.currentData()
        cli = provider in CLI_PROVIDERS
        show_key = not cli and (provider != "custom" or self.auth.currentData() != "none")
        self.key_label.setVisible(show_key)
        self.key.setVisible(show_key)
        self.browse_models.setVisible(not cli and (provider != "custom" or bool(self.url.text().strip())))
        if cli:
            installed = cli_program(provider)
            self.key_hint.setText(CLI_HINTS[provider] + (f" Installed at {installed}." if installed else " CLI not found on PATH."))
            return
        custom = provider in ("custom", "llamacpp")
        variable = PROVIDERS[provider][2]
        original = self.store.profile(self.current_id)
        matching = original and original["provider"] == provider
        if matching and custom:
            matching = self.url.text().strip().rstrip("/") == original["base_url"]
        if matching and self.store._session_key(original):
            self.key.setPlaceholderText("Leave blank to keep the current key")
        else:
            self.key.setPlaceholderText("Optional for a keyless endpoint" if custom else "Paste a key for this session")
        self.key_hint.setText("Start llama-server with your GGUF on this computer." if provider == "llamacpp" else
                              f"Keys entered here last until DREN closes. To reuse a key across sessions, set {variable}."
                              if variable else "Entered keys last until DREN closes." if show_key else "")

    def _protocol_fields(self):
        provider = self.provider.currentData()
        fields = {"provider": provider}
        if provider in ("openai", "custom"):
            fields["protocol"] = self.protocol.currentData()
        if provider == "custom":
            fields["auth"] = self.auth.currentData()
        return fields

    def _save(self):
        provider = self.provider.currentData()
        values = {**self._protocol_fields(), "base_url": self.url.text() if provider in ("custom", "llamacpp") else "",
                  "model": self.model.text(), "name": self.display_name.text()}
        if self.current_id:
            values["id"] = self.current_id
        try:
            entry = self.store.save(values, self.key.text().strip() or None)
        except (OSError, ValueError) as error:
            self.error.setText(str(error))
            self.error.show()
            return
        self.key.clear()
        self.saved.emit(entry["id"])

    def _remove(self):
        if not self.current_id:
            return
        selection = QMessageBox.question(self, "Remove API model", "Remove this model connection from DREN?",
                                         QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if selection != QMessageBox.Yes:
            return
        try:
            self.store.remove(self.current_id)
        except OSError as error:
            self.error.setText(str(error))
            self.error.show()
            return
        self.reset_form()
