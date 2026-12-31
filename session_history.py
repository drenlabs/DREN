# SPDX-License-Identifier: GPL-3.0-only
"""Device-only text history. The sidebar reads titles, never full transcripts."""
from contextlib import closing
import json
import os
import sqlite3
from time import time_ns
from uuid import uuid4

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QMessageBox

from chat_resume import ChatResume, revision
import session_resume
from popup_widgets import GlassMenu
from harness_context import DEFAULT_CAP, DEFAULT_CONTEXT
from reply_branch import branch_title
from runtime_paths import state_dir
from workspace_data import normalize_delegations, normalize_session


def history_enabled():
    return not (state_dir() / "chat-history" / "disabled").exists()


def _text_turns(turns):
    if not isinstance(turns, list):
        raise ValueError("Invalid chat history")
    rows = []
    for turn in turns:
        if not isinstance(turn, dict):
            raise ValueError("Invalid chat turn")
        # Only completed conversation turns. Receipts, local diagnostics and
        # partial/error messages can contain private file contents.
        if (not turn.get("history", True) or turn.get("label") in
                ("Terminal", "Browser", "Chat access", "Local command", "Local tool", "Benchmark",
                 "Local Hardware", "Device check", "System terminal", "Memory", "Command declined", "Command failed")):
            continue
        rows.append({key: turn[key] for key in ("user", "assistant", "label", "history", "tokens_per_second")
                     if key in turn})
        if "delegations" in turn:
            rows[-1]["delegations"] = normalize_delegations(turn["delegations"])
    if rows and turns[0].get("branched") is True:
        rows[0]["branched"] = True
        number = turns[0].get("branch_number")
        if type(number) is int and number > 0:
            rows[0]["branch_number"] = number
    return rows


class SessionHistory(QObject):
    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.folder = state_dir() / "chat-history"
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.folder.is_symlink() or (os.name == "posix" and (
                self.folder.stat().st_uid != os.getuid() or self.folder.stat().st_mode & 0o077)):
            raise OSError("The chat history directory must be private to your account.")
        self.path = self.folder / "chats.sqlite"
        if self.path.is_symlink():
            raise OSError("The chat history file must not be a symbolic link.")
        self.path.touch(mode=0o600, exist_ok=True)
        if os.name == "posix" and (self.path.stat().st_uid != os.getuid() or self.path.stat().st_mode & 0o077):
            raise OSError("The chat history file must be private to your account.")
        self.enabled = history_enabled()
        self.keys = {}
        self.revisions = {}
        self.excluded = set()
        self.timer = QTimer(self, singleShot=True, interval=500)
        self.timer.timeout.connect(self.flush)
        page.context_controls.controls["history_turns"].valueChanged.connect(self.schedule)
        page.context_controls.controls["context_overflow"].currentIndexChanged.connect(self.schedule)
        page.context.valueChanged.connect(self.schedule)
        page.reply_cap.valueChanged.connect(self.schedule)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, model TEXT, "
                       "updated INTEGER, body TEXT)")
            rows = db.execute("SELECT id, title, model FROM chats ORDER BY updated DESC")
            # Live session ids are positive. Historic ids are process-local aliases.
            for number, (key, title, model) in enumerate(rows, 1):
                if all(isinstance(value, str) and value for value in (key, title, model)):
                    sid = str(-number)
                    self.keys[sid] = key
                    page._older_sessions[sid] = dict(_id=sid, _title=title, model_path=model, _saved=True)
        self.menu = GlassMenu(page.session_menu)
        self.menu.setTitle("Local history")
        page.session_menu.addMenu(self.menu)
        self.toggle = self.menu.addAction("Save history on device")
        self.toggle.setCheckable(True)
        self.toggle.setChecked(self.enabled)
        self.toggle.triggered.connect(self.set_enabled)
        self.remove_action = self.menu.addAction("Remove this chat from history…", self.remove)
        self.menu.addAction("Clear saved history…", self.clear)
        self.menu.aboutToShow.connect(self.update_actions)
        self.resume = ChatResume(self)

    def _connect(self):
        if self.folder.is_symlink() or self.path.is_symlink():
            raise OSError("The chat history path is not a private file.")
        return closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=.25))

    def update_actions(self):
        active = self.page.active_session_id
        self.remove_action.setEnabled(active in self.keys or
                                      (self.enabled and active not in self.excluded and bool(self.page._session_title())))

    def set_enabled(self, enabled):
        try:
            path = self.folder / "disabled"
            if enabled:
                path.unlink(missing_ok=True)
            else:
                path.touch(mode=0o600)
                self.resume.clear()
                session_resume.clear_group("swarm")
                self.timer.stop()
        except OSError as exc:
            self.page.status.setText(f"Could not change local history. {exc}")
            self.toggle.setChecked(self.enabled)
            return
        self.toggle.setChecked(enabled)
        self.enabled = enabled
        self.page.history_toggled.emit(enabled)
        self.schedule()

    def schedule(self):
        if self.enabled and not self.resume.closed and self.page.active_session_id not in self.excluded:
            self.timer.start()

    def flush(self):
        self.timer.stop()
        page = self.page
        sid = page.active_session_id
        model = page.model_identity()
        if self.resume.closed or not model or not self.enabled or sid in self.excluded or not history_enabled():
            return
        try:
            turns = _text_turns(page.turns)
            draft = page.prompt.toPlainText()
            if page.pending and not draft and not page.pending.get("benchmark"):
                draft = page.pending.get("prompt", "")
            if not turns and not draft:
                if sid in self.keys:
                    self._delete(sid, unchanged_only=True)
                return
            title = branch_title(turns) or " ".join((turns[0]["user"] if turns else draft)[:256].split()) or "Conversation"
            if len(title) > 96:
                title = title[:95].rstrip() + "…"
            # Reopening a "This message only" session must not silently opt
            # the next request into sending its entire transcript.
            controls = page.context_controls.controls
            policy = {"history_turns": controls["history_turns"].value(),
                      "context": page.context.value(), "max_new_tokens": page.reply_cap.value(),
                      "context_overflow": controls["context_overflow"].currentData()}
            document = {"turns": turns, "draft": draft, "history_policy": policy}
            workers = page.delegation_menu.history_policy()
            if workers is not None:
                document["delegation"] = workers
            body = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
            key = self.keys.get(sid)
            stamp = revision(model, body)
            conflict = False
            with self._connect() as db, db:
                if key is not None:
                    # Compare under the writer lock. A stale close must neither
                    # restore a deleted row nor overwrite a newer conversation.
                    db.execute("BEGIN IMMEDIATE")
                    current = db.execute("SELECT body FROM chats WHERE id=? AND model=?", (key, model)).fetchone()
                    if not current:
                        return
                    loaded = self.revisions.get(sid)
                    if current[0] != body and loaded != revision(model, current[0]):
                        if loaded == stamp:
                            return
                        # Both copies changed. Keep this draft as an independent
                        # conversation without inheriting the original grant.
                        conflict = True
                        key = None
                    elif current[0] != body:
                        db.execute("UPDATE chats SET title=?, updated=?, body=? WHERE id=?",
                                   (title, time_ns(), body, key))
                if key is None:
                    key = uuid4().hex
                    db.execute("INSERT INTO chats VALUES (?,?,?,?,?)", (key, title, model, time_ns(), body))
            # COMMIT can still fail after a successful INSERT. Never cache a
            # fresh key or revision until the transaction has committed.
            self.keys[sid] = key
            self.revisions[sid] = stamp
            if conflict:
                self.resume.pending.pop(sid, None)
                self.resume.expected.pop(sid, None)
                page._reset_command_grants()
                page.status.setText("This chat changed in another window. Saved your edits as a separate chat.")
            self.resume.save(sid, key, stamp)
        except (OSError, sqlite3.Error, ValueError) as exc:
            page.status.setText(f"Could not save local chat history. {exc}")

    def read(self, row):
        with self._connect() as db:
            match = db.execute("SELECT body FROM chats WHERE id=? AND model=?",
                               (self.keys[row["_id"]], row["model_path"])).fetchone()
        if not match:
            raise ValueError("This chat is no longer stored.")
        body = json.loads(match[0])
        if not isinstance(body, dict):
            raise ValueError("Invalid chat history")
        # Whitelist on read as well as write. Do not import tool runs, access, files or prior consent.
        policy = body.get("history_policy", {})
        if not isinstance(policy, dict):
            raise ValueError("Invalid saved history settings")
        policy = {k: policy[k] for k in ("history_turns", "context_overflow", "context", "max_new_tokens")
                  if k in policy}
        if "context" not in policy or "max_new_tokens" not in policy:
            policy.update(context=DEFAULT_CONTEXT, max_new_tokens=DEFAULT_CAP)
        snapshot = normalize_session(dict(format="dren-chat-session", version=1,
                                         model_path=row["model_path"], turns=_text_turns(body.get("turns")),
                                         draft=body.get("draft"), profile=policy, auto_recall=False), local_history=True)
        for turn in snapshot["turns"]:
            if turn.get("history", turn["label"] not in ("Failed", "Cancelled", "Tool error", "No final answer")):
                snapshot["messages"].extend(({"role": "user", "content": turn["user"]},
                                             {"role": "assistant", "content": turn["assistant"]}))
        snapshot.update(_id=row["_id"], _title=row["_title"], _undo=(None, "Restore previous session"))
        snapshot["_delegation_policy"] = body.get("delegation")
        snapshot["_resume_stamp"] = revision(row["model_path"], match[0])
        self.revisions[row["_id"]] = snapshot["_resume_stamp"]
        return snapshot

    def _delete(self, sid=None, *, unchanged_only=False):
        with self._connect() as db, db:
            db.execute("PRAGMA secure_delete=ON")
            if sid is None:
                db.execute("DELETE FROM chats")
            elif sid in self.keys:
                if unchanged_only:
                    db.execute("BEGIN IMMEDIATE")
                    row = db.execute("SELECT model, body FROM chats WHERE id=?", (self.keys[sid],)).fetchone()
                    if not row or revision(*row) != self.revisions.get(sid):
                        return
                db.execute("DELETE FROM chats WHERE id=?", (self.keys[sid],))
        if sid is not None:
            self.resume.remove(sid)
            self.keys.pop(sid, None)
            self.revisions.pop(sid, None)
        else:
            self.revisions.clear()
            self.resume.clear()

    def discard_session(self, sid):
        """Forget one session, without interrupting another draft's autosave."""
        if sid in self.keys:
            self._delete(sid)
        if sid == self.page.active_session_id:
            self.timer.stop()
        self.excluded.discard(sid)

    def remove(self):
        if QMessageBox.question(self.page, "Remove saved chat?",
                "Remove this chat from local history? It will stay open without automatic saving.",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        try:
            sid = self.page.active_session_id
            self._delete(sid)
            self.excluded.add(sid)
            self.timer.stop()
        except (OSError, sqlite3.Error) as exc:
            self.page.status.setText(f"Could not remove this chat. {exc}")

    def clear(self):
        if QMessageBox.question(self.page, "Clear saved history?",
                "Delete saved Chat and Swarm history on this device? Open conversations stay in memory. "
                "Manually saved files are unchanged.",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        try:
            self._delete()
        except (OSError, sqlite3.Error) as exc:
            self.page.status.setText(f"Could not clear local history. {exc}")
            return
        self.timer.stop()
        self.excluded.update(self.keys)
        self.excluded.update(self.page._older_sessions)
        self.excluded.update(chat["_id"] for chat in self.page.model_sessions.values() if chat["_title"])
        self.keys.clear()
        if self.page._session_title():
            self.excluded.add(self.page.active_session_id)
        for sid, item in list(self.page._older_sessions.items()):
            if item.get("_saved"):
                del self.page._older_sessions[sid]
        self.page.history_cleared.emit()
        self.page.sessions_changed.emit()
