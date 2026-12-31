# SPDX-License-Identifier: GPL-3.0-only
"""Reopen the last local chat and revalidate its explicit tool selection."""
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QObject

import session_resume as prefs
from session_identity import chat_binding


_MEMORY_TOOLS = frozenset({"context_tool", "personal_context", "shared_context"})


def revision(model, body):
    return sha256((model + "\0" + body).encode("utf-8")).hexdigest()


class ChatResume(QObject):
    def __init__(self, history):
        super().__init__(history)
        self.history = history
        self.page = history.page
        self.pending = {}
        self.expected = {}
        self.blank = {}
        self.closed = False
        self.start = prefs.read("active-chat") if history.enabled else {}
        if not isinstance(self.start.get("model"), str):
            self.start = {}
        self.page.harness.changed.connect(history.schedule)
        self.page.account_commands.mode_changed.connect(self.account_mode_changed)
        account = getattr(self.page.provider_store, "account", None)
        if hasattr(account, "changed"):
            account.changed.connect(self.account_changed)

    def cancel_start(self):
        self.start = {}

    def startup_model(self, models, endpoint):
        """Wait for the actual model instead of assigning the grant to a fallback."""
        if not self.start:
            return ""
        if self.page._session_title() or self.page.harness.full_access or self.page.account_commands.mode == "full":
            self.cancel_start()
            return ""
        return next((m["name"] for m in models
                     if self.page.model_identity(m, endpoint) == self.start["model"]), "")

    def reopen(self):
        if not self.start or self.page.model_identity() != self.start["model"]:
            return
        start, self.start = self.start, {}
        key = start.get("session")
        if not key or not self.history.enabled:
            return
        if start.get("blank") is True and isinstance(key, str) and key not in self.history.keys.values():
            sid = self.page.active_session_id
            self.blank[sid] = key
            self.restore(sid, key, revision(self.page.model_identity(), ""))
            return
        sid = next((sid for sid, value in self.history.keys.items() if value == key), None)
        if sid is not None:
            self.page.activate_session(sid)

    def shutdown(self):
        """Called before the provider and model clients lose their live identity."""
        if self.closed:
            return
        self.history.flush()
        self.closed = True
        page = self.page
        sid = page.active_session_id
        if not self.history.enabled or sid in self.history.excluded:
            prefs.forget("active-chat")
            return
        if self.start and not page._session_title() and not page.harness.full_access and page.account_commands.mode != "full":
            # A catalog can still be loading, or temporarily offline.
            return
        model = page.model_identity()
        if not model:
            return
        key = self.history.keys.get(sid)
        blank = False
        if not key and not page.prompt.toPlainText() and not page.pending and (
                page.harness.full_access or page.account_commands.mode == "full" or sid in self.pending):
            key = self.blank.setdefault(sid, uuid4().hex)
            self.save(sid, key, revision(model, ""))
            blank = True
        previous = prefs.read("active-chat")
        if previous.get("blank") is True and previous.get("session") != key:
            prefs.forget("chat-" + str(previous.get("session")))
        prefs.write("active-chat", dict(model=model, session=key, blank=blank))

    def remove(self, sid):
        self.pending.pop(sid, None)
        self.expected.pop(sid, None)
        key = self.history.keys.get(sid) or self.blank.pop(sid, None)
        if key:
            prefs.forget("chat-" + key)

    def clear(self):
        self.pending.clear()
        self.expected.clear()
        self.blank.clear()
        self.cancel_start()
        prefs.clear_group("chat")

    def current(self, sid):
        """Check an active, persisted grant without refreshing any provider."""
        record = self.expected.get(sid)
        if not record:
            return True  # Session-only access has no saved grant to recheck.
        key = self.blank.get(sid) or self.history.keys.get(sid)
        return bool(key and prefs.read("chat-" + key) == record)

    def save(self, sid, key, stamp):
        page = self.page
        name = "chat-" + key
        # The first saved message gets a new database key. Compare against
        # the original empty conversation until the new preference commits.
        previous_key = self.blank.get(sid, key)
        old = prefs.read("chat-" + previous_key)
        migrating = previous_key != key
        if sid in self.expected and old != self.expected[sid]:
            # Another window revoked or replaced the grant. A stale close must
            # not recreate it, even if the transcript itself is unchanged.
            return
        record = {}
        account = page.account_commands.park_access()
        if account or (page.harness.full_access and page.uses_local_inference()):
            binding = chat_binding(page)
            if binding:
                tools = account[2] if account else page.harness.allowed_tools
                record = dict(kind="account" if account else "local", tools=sorted(tools), binding=binding)
                if not account:
                    record["directory"] = page.harness._directory()
                    if _MEMORY_TOOLS.intersection(tools):
                        if page.auto_recall:
                            record["local_notes"] = True
                        else:
                            record["tools"] = sorted(set(tools) - _MEMORY_TOOLS)
                            if not record["tools"]:
                                record = {}
        elif sid in self.pending and old:
            record = dict(old)
        if record:
            record["revision"] = stamp
        if old != record or migrating:
            saved = prefs.write(name, record) if record else prefs.forget(name)
            if not saved:
                page.status.setText("Could not update saved access for this chat.")
                return
        self.expected[sid] = record
        if sid in self.blank and self.blank[sid] != key:
            prefs.forget("chat-" + self.blank.pop(sid))
        if sid in self.pending:
            if record and not (page.harness.full_access or account):
                self.pending[sid] = key
            else:
                self.pending.pop(sid, None)

    def restore(self, sid, key, stamp):
        if self.closed or not self.history.enabled:
            return
        record = self.expected[sid] = prefs.read("chat-" + key)
        if not record:
            return
        tools = record.get("tools")
        if (record.get("revision") != stamp or not isinstance(tools, list)
                or not all(isinstance(value, str) and value for value in tools)):
            self.remove(sid)
            return
        self.pending[sid] = key
        self.retry()

    def account_mode_changed(self):
        if self.closed or not self.history.enabled:
            return
        self.history.schedule()
        # A profile can appear in the catalog before the CLI has confirmed
        # its account. Do not persist a new grant based on the profile alone.
        remote = getattr(self.page.provider_store, "account", None)
        if (self.page.account_commands.mode == "full" and remote
                and remote.state == "idle" and callable(getattr(remote, "check", None))):
            remote.check()

    def account_changed(self):
        if self.closed:
            return
        page = self.page
        if page.account_commands.mode == "full":
            account = page.provider_store.account
            if account.state == "connected" and chat_binding(page):
                self.history.schedule()
            elif account.state not in ("idle", "checking"):
                page.account_commands.set_mode("off")
                self.remove(page.active_session_id)
        self.retry()

    def retry(self):
        page = self.page
        sid = page.active_session_id
        key = self.pending.get(sid)
        if self.closed or key is None or not self.history.enabled:
            return
        record = self.expected[sid]
        account = page.account_commands
        harness = page.harness
        if (harness.mode.currentIndex() != 0 or account.mode != "off"
                or harness.consent_dialog or account.consent_dialog):
            self.pending.pop(sid, None)
            return
        if record.get("kind") == "account":
            remote = getattr(page.provider_store, "account", None)
            if remote and remote.state in ("idle", "checking"):
                if remote.state == "idle":
                    remote.check()
                return
        elif record.get("kind") == "local":
            if (page.tag.get("backend") in (None, "ollama") and "capabilities" not in page._model_details
                    and chat_binding(page) == record.get("binding")):
                return
        self.pending.pop(sid, None)
        binding = chat_binding(page)
        if record != prefs.read("chat-" + key):
            return
        if not binding or binding != record.get("binding"):
            self.remove(sid)
            return
        tools = frozenset(record["tools"])
        if record["kind"] == "account":
            profile = account._selected_profile()
            if profile:
                account.resume_access((account._scope(profile), profile, tools))
        elif record["kind"] == "local" and page.uses_local_inference():
            directory = record.get("directory")
            try:
                if isinstance(directory, str) and Path(directory).is_absolute() and Path(directory).is_dir():
                    # access_options() needs recall enabled to resolve note tools.
                    # Roll back that temporary state if the grant did not apply.
                    prior_recall = page.auto_recall
                    try:
                        if record.get("local_notes") is True and tools.intersection(_MEMORY_TOOLS):
                            page.auto_recall = True
                        harness.resume_access(tools, directory)
                    finally:
                        if not (harness.full_access and harness.allowed_tools.intersection(_MEMORY_TOOLS)):
                            page.auto_recall = prior_recall
            except (OSError, ValueError):
                pass
        if not harness.full_access and account.mode != "full":
            self.remove(sid)
        page.update_controls()
