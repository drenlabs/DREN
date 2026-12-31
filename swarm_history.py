# SPDX-License-Identifier: GPL-3.0-only
"""Private text history for the Swarm conversation. Never serialize coordinator state."""
import hashlib
import json
import os
import re
import stat

from PySide6.QtCore import QLockFile, QObject, QTimer
from PySide6.QtGui import QTextCursor

from backend import loopback_endpoint
from question_options import clarification_text
from runtime_paths import state_dir
import session_resume
from history_context import asks_for_receipts, tool_receipts, wire_size
from swarm_context import SharedNote, TURN_LIMIT
from workspace_data import MAX_SESSION_FILE_BYTES, write_utf8_atomic

HISTORY_LIMIT = 10
EARLIER_BYTES = 8 * 1024 * 1024
_TEXT_ROUTE = re.compile(r"(?:branch/[1-9][0-9]?/)?(?:request:|preset:)?(?:api:)?[0-9a-f]{64}")


def _archive_row(row):
    """An unshareable side task needs only a branch pointer. Never archive its payload."""
    route = row.get("route", "")
    if delegated_skip(route) is not None:
        return dict(route=route, status="completed", goal="", answer="", questions=[])
    if not _TEXT_ROUTE.fullmatch(route):
        return None
    if row.get("status") != "completed":
        # A cancelled run is still a link to its parent, never a source of text.
        return dict(row, goal="", answer="", questions=[])
    if "request:" in route:
        return dict(row, answer="", questions=[])
    return row


def _earlier(turns):
    """Retain contiguous, route-bound text independently of the run picker."""
    extra = []
    remaining = EARLIER_BYTES - 2
    for row in reversed(turns[:-HISTORY_LIMIT]):
        row = _archive_row(row)
        if not row:
            break
        remaining -= wire_size(row) + 2
        if remaining < 0 or len(extra) >= TURN_LIMIT - HISTORY_LIMIT:
            break
        extra.append(row)
    return extra[::-1]


def _path(key="swarm", *, create=False):
    if key != "swarm" and not re.fullmatch(r"swarm-[0-9a-f]{32}", key):
        raise ValueError("Invalid swarm session ID.")
    folder = state_dir() / "swarm-history"
    if create:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / ("current.json" if key == "swarm" else key + ".json")
    for entry, kind in ((folder, stat.S_ISDIR), (path, stat.S_ISREG)):
        try:
            info = entry.lstat()
        except FileNotFoundError:
            continue
        if not kind(info.st_mode) or (os.name == "posix" and
                (info.st_uid != os.getuid() or info.st_mode & 0o077)):
            raise OSError("Swarm history requires a private folder and file.")
    return path


def _revision(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return info.st_ino, info.st_mtime_ns, info.st_size


def _title(text):
    return " ".join(text[:500].split())[:80]


class _HistoryChanged(ValueError):
    """A different window replaced the saved conversation."""


def _load(key="swarm"):
    path = _path(key)
    revision = _revision(path)
    if revision is None:
        return [], "", None
    if path.stat().st_size > MAX_SESSION_FILE_BYTES:
        raise ValueError("Invalid history size.")
    document = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(document, dict) or document.get("version") != 1
            or not isinstance(document.get("draft"), str)
            or not isinstance(document.get("turns"), list) or len(document["turns"]) > HISTORY_LIMIT):
        raise ValueError("Invalid Swarm history.")
    earlier = document.get("earlier", [])
    if (not isinstance(earlier, list) or len(earlier) > TURN_LIMIT - HISTORY_LIMIT
            or wire_size(earlier) > EARLIER_BYTES):
        raise ValueError("Invalid earlier Swarm text.")
    turns = earlier + document["turns"]
    for row in turns:
        if (not isinstance(row, dict) or set(row) != {"goal", "answer", "status", "route", "questions"}
                or not isinstance(row["questions"], list)
                or not all(isinstance(pair, list) and len(pair) == 3 for pair in row["questions"])
                or not isinstance(row["status"], str)
                or row["status"] not in {"completed", "limited", "failed", "cancelled", "interrupted"}):
            raise ValueError("Invalid Swarm message.")
        for value in (row["goal"], row["answer"], row["route"], *(v for pair in row["questions"] for v in pair)):
            if not isinstance(value, str):
                raise ValueError("Invalid Swarm text.")
            value.encode("utf-8")
    document["draft"].encode("utf-8")
    if _revision(path) != revision:
        raise _HistoryChanged("Swarm history changed while opening.")
    return turns, document["draft"], revision


def saved_session_info(key="swarm"):
    try:
        turns, draft, revision = _load(key)
        title = _title(turns[0]["goal"] if turns else draft)
        return title or ("Agent Swarm" if revision else ""), revision
    except (OSError, ValueError, RecursionError):
        return "", None


def additional_sessions():
    """Discover only DREN's private, named swarms. Leave current.json in place."""
    try:
        paths = _path().parent.glob("swarm-*.json")
        rows = {}
        for path in paths:
            if re.fullmatch(r"swarm-[0-9a-f]{32}", path.stem):
                title, revision = saved_session_info(path.stem)
                if revision is not None:
                    rows[path.stem] = (title or "Agent Swarm", revision)
        return dict(sorted(rows.items(), key=lambda row: row[1][1][1], reverse=True))
    except OSError:
        return {}


def saved_session_title():
    return saved_session_info()[0]


def _replace_history(expected_revision, payload, key="swarm"):
    # Keep the revision check and mutation together across autosave and deletion.
    path = _path(key, create=payload is not None)
    if payload is None and expected_revision is None and _revision(path) is None:
        return None
    lock = QLockFile(str(path) + ".lock")
    if not lock.tryLock(100):
        raise OSError("Swarm history is busy or cannot be locked. Try again.")
    try:
        if _revision(path) != expected_revision:
            raise _HistoryChanged("Swarm history changed in another window.")
        if payload is None:
            path.unlink(missing_ok=True)
            return None
        write_utf8_atomic(path, json.dumps(payload, ensure_ascii=False))
        return _revision(path)
    finally:
        lock.unlock()


def delete_saved_session(expected_revision, key="swarm"):
    _replace_history(expected_revision, None, key)
    session_resume.forget(key)


def clear_saved_history(key="swarm"):
    _path(key).unlink(missing_ok=True)
    session_resume.forget(key)


def _route(origin, model):
    # Match a model and its exact local source without storing paths or endpoints.
    return hashlib.sha256(json.dumps([origin, model]).encode()).hexdigest()


def plain_conversation(run):
    """A question or answer after a tool, private worker or attachment can quote its inputs."""
    return (not any(run.get(key) for key in (
        "tool_history", "command_history", "browser_history", "web_search", "goal_image_count",
        "image_history", "skill_history", "security_finding_count", "isolate_workers"))
        and all(step.get("context_mode", "shared") == "shared" for step in run["steps"]))


def delegated_skip(route):
    """Number of newer sibling turns to pass before the selected parent."""
    if route == "delegated":
        return 0
    match = re.fullmatch(r"delegated/([1-9][0-9]?)", route or "")
    return int(match[1]) if match else None


def _text_turn(run):
    status = run["status"]
    answer = run.get("result", "") if status in ("completed", "limited") else ""
    # A saved-notes lookup can be displayed verbatim in place of an answer.
    if any(row.get("command") == "personal_context" or answer == row.get("output")
           for row in run.get("command_history", ())):
        answer = ""
    # Route markers are distinct for a private model, verified account,
    # request-only row and delegated branch. Never persist account details.
    route = "delegated" if run.get("delegated_from") else ""
    if route and run.get("conversation_parent"):
        # A relative distance survives truncation of the oldest rows.
        distance = run["run_number"] - run["conversation_parent"] - 1
        if distance > 0:
            route += f"/{distance}"
    if (not route and not run.get("standalone_goal")
            and not run.get("isolate_workers") and not run.get("security_finding_count")):
        if run["backend"] == "api" and run.get("_history_binding"):
            route = "api:" + run["_history_binding"]
        elif (run["backend"] == "local" or run["backend"] == "ollama" and loopback_endpoint(run["endpoint"])
              and not run["model"].casefold().endswith(("-cloud", ":cloud"))):
            route = _route(run.get("local_path") or run["endpoint"], run["model"])
    if route and not route.startswith("delegated"):
        if status != "completed" or not answer or not plain_conversation(run):
            route = "request:" + route
        elif run["pattern"] != "adaptive":
            # Presets can resume text but never supply related goal-loop notes.
            route = "preset:" + route
        if run.get("conversation_parent"):
            distance = run["run_number"] - run["conversation_parent"] - 1
            if distance > 0:
                route = f"branch/{distance}/" + route
    questions = [[q["role"], clarification_text(q), q["answer"]] for q in run.get("question_history", ())
                 if q["status"] == "answered"]
    return {"goal": run.get("user_message", run["task"]), "answer": answer, "questions": questions,
            "status": "interrupted" if status == "running" else status, "route": route}


class SwarmHistory(QObject):
    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.key = "swarm"
        self.archived = []
        self._retired = []
        self.baseline = self.saved = []
        self.revision = None
        self.resume = {}
        self._stored_resume = {}
        self.restore_pending = False
        self.last_title = ""
        self.enabled = self.loaded = self.dirty = False
        self.boundary = 0
        self.timer = QTimer(self, singleShot=True, interval=600)
        self.timer.timeout.connect(self.flush)

    def load(self):
        from session_history import history_enabled
        if self.loaded or self.page.run_number:
            return
        self.loaded = True
        try:
            self.archived, draft, self.revision = _load(self.key)
            self.baseline = self.saved = self.archived
            self.enabled = history_enabled()
        except (OSError, ValueError, RecursionError):
            self.page._image_error("Swarm history could not be opened. Automatic saving is paused.")
            return
        page = self.page
        if self.archived or draft:
            page.run_number = page.engine.restore_text_history(self)
            page.goal.setPlainText(draft)
            page.goal.moveCursor(QTextCursor.End)
            self.timer.stop()
            self.dirty = False
            page._resume_conversation()
            page.session_changed.emit()
        if self.enabled:
            record = session_resume.read(self.key)
            if (self.revision and record.get("revision") == list(self.revision) and isinstance(record.get("model"), str)
                    and re.fullmatch("[a-f0-9]{64}", record["model"])):
                self._stored_resume = record
                self.resume = {"model": record["model"]}
                tools = record.get("tools")
                if (isinstance(tools, list) and tools and all(isinstance(t, str) for t in tools)
                        and isinstance(record.get("binding"), str) and re.fullmatch("[a-f0-9]{64}", record["binding"])):
                    self.resume.update(tools=tools, binding=record["binding"])
                self.restore_pending = True
                page._restore_session_model()
            elif record:
                session_resume.forget(self.key)

    def current_resume(self):
        """An imported or replaced transcript and another window's revoked grant cannot authorize tools."""
        from session_history import history_enabled
        try:
            return (self.enabled and history_enabled() and self.revision == _revision(_path(self.key))
                    and self._stored_resume == session_resume.read(self.key))
        except (OSError, ValueError):
            return False

    def remember(self, model, *, binding=None, tools=()):
        if not self.enabled:
            return
        self.restore_pending = False
        self.resume = {"model": model}
        if binding and tools:
            self.resume.update(binding=binding, tools=sorted(tools))
        if self.revision is None:
            # Even before the first message, this preference belongs to one
            # saved team with its own revision. Never use a default grant.
            self.dirty = True
            self.flush()
        else:
            self._save_resume()

    def revoke(self):
        if self.enabled and self.resume.get("tools"):
            self.remember(self.resume["model"])

    def _save_resume(self):
        if not self.resume or not self.revision:
            return
        if not self.current_resume():
            self._reset_resume()
            return
        record = dict(self.resume, revision=list(self.revision))
        if session_resume.write(self.key, record):
            self._stored_resume = record
        else:
            session_resume.forget(self.key)
            self._stored_resume = {}
            self.page._image_error("Could not save this team's model and permissions.")

    def _reset_resume(self):
        self.restore_pending = False
        self.resume = self._stored_resume = {}
        self.page._reset_full_access()

    def recent(self):
        count = HISTORY_LIMIT - len(self.page.runs)
        return self.archived[-count:] if count > 0 else []

    def title(self):
        items = self.recent()
        if items:
            return _title(items[0]["goal"])
        if self.page.runs:
            return _title(self.page.runs[-1]["task"])
        draft = _title(self.page.goal.toPlainText())
        return draft or (getattr(self.page, "team_name", "Agent Swarm") if self.resume and self.revision else "")

    def notes(self, origin, model):
        route = _route(origin, model)
        return [SharedNote.make("lead", row["answer"], row["goal"], i)
                for i, row in enumerate(self.archived, 1) if i > self.page.run_number - HISTORY_LIMIT
                if row["route"] == route and row["answer"] and row["status"] == "completed"]

    def retire(self, run):
        """Drop live objects, preserving eligible text on the same route."""
        row = _archive_row(_text_turn(run)) if run["run_number"] > self.page.followup_boundary else None
        if not row or wire_size(row) + 4 > EARLIER_BYTES:
            self._retired.clear()
            # Preserve the boundary even when the older contents are gone.
            row = dict(route="", status="interrupted", goal="", answer="", questions=[])
        self._retired.append((run["run_number"], row))
        available = EARLIER_BYTES - 2
        for i, (_, item) in enumerate(reversed(self._retired)):
            available -= wire_size(item) + 2
            if available < 0 or i >= TURN_LIMIT - HISTORY_LIMIT:
                del self._retired[:-i]
                break

    def _lineage(self):
        page = self.page
        selected = page._selected()
        end = selected["run_number"] if selected else page.run_number
        for run in page.runs:
            number = run["run_number"]
            if number > end:
                continue
            if number <= page.followup_boundary:
                return
            end = run.get("conversation_parent", number - 1)
            yield run

    def regular_runs(self):
        """Follow the selected branch. Incoming tasks are side conversations."""
        for run in self._lineage():
            if not run.get("delegated_from"):
                yield run

    def conversation(self, *, repeat=False):
        """Newest first, ending at the selected run. Never infer a destination from display text."""
        page = self.page
        end = page.run_number
        binding = None
        if page.selected_api_profile:
            from session_identity import swarm_binding
            binding = swarm_binding(page)
        for run in self._lineage():
            end = run.get("conversation_parent", run["run_number"] - 1)
            if run.get("delegated_from"):
                continue
            if (not page._matches_run_model(run)
                    or run.get("_history_binding") != binding
                    or run.get("standalone_goal") or run.get("isolate_workers")
                    or run.get("security_finding_count")):
                return
            if repeat:
                # Rebuild the context that preceded the original request. A
                # retry must not use the very answer it was asked to replace.
                repeat = bool(run.get("follows_run"))
                continue
            if run["status"] != "completed":
                continue
            row = {"user": run.get("user_message", run["task"])}
            if plain_conversation(run):
                row["assistant"] = run["result"]
            elif (run.get("tool_history") and asks_for_receipts(page.goal.toPlainText())
                  and page._private_model() and all(step.get("context_mode", "shared") == "shared" for step in run["steps"])):
                receipts = tool_receipts(run["tool_history"])
                if receipts:
                    row["tool_receipts"] = receipts
            # A later tool call cannot retroactively taint an earlier public
            # choice. Require positive provenance for both halves of the exchange.
            questions = [[clarification_text(q), q["answer"]] for q in run.get("question_history", ())
                         if q["status"] == "answered" and q["agent"] == "lead" and q.get("before_tools") is True]
            if questions:
                row["clarifications"] = questions
            yield row

        if binding:
            route = "api:" + binding
        elif page._private_model():
            route = _route(page.selected_local_path or page.endpoint, page.selected_model[0])
        else:
            return
        verified = False
        for number, turn in reversed(list(enumerate(self.archived, 1)) + self._retired):
            if number > end:
                continue
            if number <= page.followup_boundary or number != end:
                break
            if binding and number <= len(self.archived) and not verified:
                # A file copied from another team cannot opt itself into sharing.
                if (self.resume.get("model") != page._resume_model_id(page.selected_model)
                        or not self.current_resume()):
                    break
                verified = True
            end -= 1
            distance = delegated_skip(turn["route"])
            if distance is not None:
                end -= distance
                continue
            branch = re.fullmatch(r"branch/([1-9][0-9]?)/(.+)", turn["route"])
            if branch:
                end -= int(branch[1])
            destination = branch[2] if branch else turn["route"]
            if destination not in (route, "preset:" + route, "request:" + route):
                break
            if turn["status"] != "completed":
                continue
            if destination.startswith("request:"):
                yield {"user": turn["goal"]}
                continue
            row = {"user": turn["goal"], "assistant": turn["answer"]}
            questions = [[q, a] for role, q, a in turn["questions"] if role == "Lead"]
            if questions:
                row["clarifications"] = questions
            yield row

    def set_enabled(self, enabled):
        if self.enabled != enabled:
            self.boundary = self.page.run_number
            self.baseline = self.saved
            self.timer.stop()
            self.dirty = False
            self.enabled = enabled
            if not enabled:
                self._reset_resume()
                session_resume.forget(self.key)

    def clear(self):
        self._reset_resume()
        self.timer.stop()
        self.dirty = False
        self.boundary = self.page.run_number
        self.archived.clear()
        self._retired.clear()
        self.baseline = self.saved = []
        self.page._show_run()
        self.page.session_changed.emit()
        try:
            clear_saved_history(self.key)
            self.revision = None
        except (OSError, ValueError):
            self.page._image_error("Could not remove the saved swarm conversation.")

    def delete_session(self):
        """Delete the page's conversation before teardown, leaving it intact on error."""
        if self.loaded:
            delete_saved_session(self.revision, self.key)
        self.timer.stop()
        self.enabled = self.dirty = False
        self._reset_resume()
        self.revision = None
        self.archived = self.baseline = self.saved = []
        self._retired.clear()

    def changed(self):
        if self.enabled:
            self.dirty = True
            self.timer.start()
        title = self.title()
        if title != self.last_title:
            self.last_title = title
            self.page.session_changed.emit()

    def flush(self):
        if not self.enabled or not self.dirty:
            return
        self.timer.stop()
        self.dirty = False
        page = self.page
        turns = self.baseline + [row for number, row in self._retired if number > self.boundary]
        turns += [_text_turn(r) for r in reversed(page.runs) if r["run_number"] > self.boundary]
        draft = "" if page._reply_token or page.security_findings else page.goal.toPlainText()
        if getattr(page, "incoming_task", None) and not page.security_findings:
            draft = page.incoming_task.draft
        try:
            from session_history import history_enabled
            if not history_enabled():
                return
            payload = ({"version": 1, "draft": draft, "turns": turns[-HISTORY_LIMIT:]}
                       if turns or draft or self.resume else None)
            earlier = _earlier(turns)
            if earlier:
                payload["earlier"] = earlier
            self.revision = _replace_history(self.revision, payload, self.key)
            self.saved = earlier + payload["turns"] if payload else []
            self._save_resume()
        except _HistoryChanged:
            self.enabled = False
            page._image_error("Swarm history changed in another window. Saving here is paused.")
        except (OSError, ValueError):
            self.enabled = False
            page._image_error("Could not save Swarm history. Automatic saving is paused.")
