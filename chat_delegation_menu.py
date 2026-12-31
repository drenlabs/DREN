# SPDX-License-Identifier: GPL-3.0-only
"""Conversation-local subagent model choices. The menu never switches Chat's model."""
from PySide6.QtCore import Qt

from chat_controls import chat_model_title
from device_access import _review
from popup_widgets import GlassMenu
from provider_settings import PROVIDERS, loopback_url, validated_base_url


_NOTE = ("Chat decides when to delegate. Each subagent receives only its assigned task. "
         "Up to two levels. API calls may cost extra.")
_LIMITS = (1, 2, 4, 6, 8)


def _provider_label(profile):
    return "ChatGPT" if profile["provider"] == "chatgpt" else PROVIDERS[profile["provider"]][0]


class _ModelMenu(GlassMenu):
    """Keep native menu navigation while checking more than one model."""

    def _extra_style(self, colors):
        return ("QMenu#GlassMenu { menu-scrollable: 1; padding: 6px; }"
                "QMenu#GlassMenu::item { padding: 6px 24px 6px 11px; margin: 0; }")

    @staticmethod
    def _toggle(action):
        if action and action.isEnabled() and action.data() == "model":
            action.trigger()
            return True
        return False

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._toggle(self.actionAt(event.position().toPoint())):
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            if event.isAutoRepeat() or self._toggle(self.activeAction()):
                event.accept()
                return
        super().keyPressEvent(event)


class DelegationMenu:
    def __init__(self, page):
        self.page = page
        self.catalog = lambda: [page.tag]
        self.menu = _ModelMenu(page.attach_menu, lift=True)
        self.menu.setTitle("Subagents")
        self.menu.setAccessibleName("Subagents")
        self.menu.menuAction().setToolTip(_NOTE)
        self.menu.setToolTipsVisible(True)
        self.menu.aboutToShow.connect(self._populate)
        page.attach_menu.aboutToShow.connect(self._before_open)
        self._epoch = 0
        self.reset()

    def reset(self):
        self._epoch += 1
        self.limit = 4
        self._choices = None  # Follow Chat. An empty set is explicitly off.
        self.menu.close()

    def _before_open(self):
        self.menu.menuAction().setEnabled(not self.page.busy)

    def _key(self, tag):
        if not isinstance(tag, dict) or not tag.get("name"):
            return None
        backend = tag.get("backend", "ollama")
        if backend not in ("api", "ollama", "local") or (backend != "api" and tag.get("api_profile")):
            return None
        try:
            route = self.page.model_identity(tag, self.page.ollama_client.endpoint)
            if not route:
                return None
            if backend == "api":
                profile = tag["api_profile"]
                if set(profile) - {"id", "provider", "model", "base_url", "name", "protocol",
                                    "auth", "account_ref", "model_display_name"}:
                    return None
                validated_base_url(profile["provider"], profile["base_url"])
                store = self.page.provider_store
                marker = getattr(store, "credential_version", None)
                return route, profile.get("account_ref"), marker(profile["id"]) if marker else None
            return route, str(tag.get("digest", "")), tag.get("remote_host"), tag.get("remote_model")
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

    def _available(self):
        main = self._key(self.page.tag)
        available = {}
        profiles = None
        for tag in self.catalog():
            key = self._key(tag)
            if key is None or (tag.get("backend") == "local" and key != main):
                continue
            if tag.get("backend") == "api" and self.page.provider_store is not None:
                if profiles is None:
                    profiles = self.page.provider_store.profiles()
                if tag["api_profile"] not in profiles:
                    continue
            available.setdefault(key, tag)
        if self._choices is not None:
            self._choices.intersection_update(available)
        return available

    def selected(self):
        """Resolve live destinations in catalog order. Never substitute a missing choice."""
        if self._choices is None:
            tag = self.page.tag
            key = self._key(tag)
            if key is None or (tag.get("backend") == "api" and key not in self._available()):
                return []
            return [tag]
        if not self._choices:
            return []
        return [tag for key, tag in self._available().items() if key in self._choices]

    def _scope(self):
        return self._epoch, self.page.active_session_id, self._key(self.page.tag)

    def _choose(self, key, scope):
        if scope != self._scope() or self.page.busy:
            return
        if self._choices and key in self._choices:
            self._choices.remove(key)
            return
        tag = self._available().get(key)
        if not tag:
            return
        main = self._key(self.page.tag)
        endpoint = self.page.ollama_client.endpoint
        external = (tag.get("backend") == "api" or tag.get("remote_model") or tag.get("remote_host")
                    or tag["name"].lower().endswith((":cloud", "-cloud")) or not loopback_url(endpoint))
        if key != main and external:
            profile = tag.get("api_profile", {})
            provider = _provider_label(profile) if profile else "Ollama"
            route = profile.get("base_url", endpoint)
            model = profile.get("model", tag["name"])
            self.menu.close()
            self.page.attach_menu.close()
            if not _review(self.page, f"Allow {provider} for subagents?",
                           "Chat can send assigned tasks to this model in this conversation. "
                           "API calls may cost extra.", "Allow model", preview=f"{model}\n{route}".strip()):
                return
            if scope != self._scope() or self.page.busy or key not in self._available():
                return
        if self._choices is None:
            self._choices = set()
        self._choices.add(key)

    def _populate(self):
        menu = self.menu
        menu.clear()
        scope = self._scope()
        choices = self._available()
        follow = menu.addAction("Follow Chat")
        follow.setToolTip(_NOTE)
        follow.setCheckable(True)
        off = menu.addAction("Off")
        off.setToolTip("Keep this conversation with the Chat model alone.")
        off.setCheckable(True)
        rows = {}

        def refresh():
            if scope != self._scope():
                return
            follow.setChecked(self._choices is None)
            off.setChecked(self._choices == set())
            for key, row in rows.items():
                row.setChecked(bool(self._choices and key in self._choices))

        def mode(value):
            if scope == self._scope() and not self.page.busy:
                self._choices = value
            refresh()

        def choose(key):
            self._choose(key, scope)
            refresh()

        follow.triggered.connect(lambda: mode(None))
        off.triggered.connect(lambda: mode(set()))
        if choices:
            menu.addSeparator()
        for key, tag in choices.items():
            title = chat_model_title(tag)
            profile = tag.get("api_profile")
            if profile:
                title += " · " + _provider_label(profile)
            text = menu.fontMetrics().elidedText(title, Qt.ElideMiddle, 252)
            row = menu.addAction(text.replace("&", "&&"))
            rows[key] = row
            row.setData("model")
            row.setToolTip(f"{title}\nChoose one or more models for subagents. {_NOTE}")
            row.setCheckable(True)
            row.triggered.connect(lambda checked=False, key=key: choose(key))
        refresh()
        menu.addSeparator()
        limits = menu.addMenu(f"Limit   {self.limit}")
        limits.menuAction().setToolTip("Maximum total subagents across both levels for one message.")

        def set_limit(n):
            if scope == self._scope() and not self.page.busy:
                self.limit = n

        for number in _LIMITS:
            action = limits.addAction(str(number))
            action.setCheckable(True)
            action.setChecked(number == self.limit)
            action.triggered.connect(lambda checked=False, n=number: set_limit(n))
