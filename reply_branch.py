# SPDX-License-Identifier: GPL-3.0-only
"""Start an independent sidebar conversation through a completed reply."""


def _in_history(turn):
    return turn.get("history", turn.get("label") not in (
        "Cancelled", "Benchmark", "Failed", "Tool error", "Token limit", "No final answer"))


def branch_title(turns):
    if not turns or turns[0].get("branched") is not True:
        return ""
    number = turns[0].get("branch_number")
    prefix = f"Branch {number} of " if type(number) is int and number > 1 else "Branch of "
    question = next((turn["user"] for turn in turns if _in_history(turn)), "")
    title = prefix + (" ".join(question[:256].split()) or "Conversation")
    return title[:95].rstrip() + "…" if len(title) > 96 else title


def can_branch(turn):
    return _in_history(turn) and bool(turn["assistant"].strip())


def branch_chat(page, index: int) -> bool:
    if (type(index) is not int or not 0 <= index < len(page.turns)
            or not can_branch(page.turns[index])):
        page.status.setText("Choose a completed reply to branch from.")
        return False
    # _restore_snapshot deep-copies the payload. Don't import live references
    # that could reattach a browser page or a memory lookup when editing a turn.
    private = {"_browser_page", "_memory_refs", "selected_excerpt", "_quote_identity"}
    turns = [{key: value for key, value in turn.items() if key not in private}
             for turn in page.turns[:index + 1]]
    return _open_branch(page, turns, from_swarm=False)


def branch_swarm_to_chat(page, turns) -> bool:
    """Accept ordered (goal, final answer) pairs, never agent traces or actions."""
    replies = []
    for pair in turns:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not all(isinstance(text, str) for text in pair) or not pair[1].strip()):
            page.status.setText("Choose a completed Swarm reply to branch from.")
            return False
        replies.append(dict(user=pair[0], assistant=pair[1], label="Agent Swarm", history=True))
    if not replies:
        page.status.setText("Choose a completed Swarm reply to branch from.")
        return False
    return _open_branch(page, replies, from_swarm=True)


def _open_branch(page, turns, *, from_swarm):
    if not page.model_identity():
        page.status.setText("Choose a Chat model before starting a branch.")
        return False
    if not page._can_switch_chat():
        page.status.setText("Finish the current operation before starting a branch.")
        return False

    # Build just the prefix. Full snapshots would include later replies, draft
    # uploads, the original transcript handle and potentially tool grants.
    messages = []
    for turn in turns:
        if _in_history(turn):
            user = {key: turn[key] for key in ("attachments", "sources") if turn.get(key)}
            messages.extend((dict(user, role="user", content=turn["user"]),
                             dict(role="assistant", content=turn["assistant"])))
    taken = {title for _, title, _ in page.session_rows()}
    turns[0].update(branched=True, branch_number=1)
    while branch_title(turns) in taken:
        turns[0]["branch_number"] += 1

    source = page.active_session_id
    sid = str(next(page._session_ids))
    history = page.session_history
    activated = False
    try:
        profile = page.effective_profile()
        if from_swarm:
            profile["system_prompt"] = ""
        elif history and source in history.excluded:
            history.excluded.add(sid)
        # Use the ordinary switch path to park the original draft and undo,
        # reset permissions and emit the existing sidebar notifications.
        page._older_sessions[sid] = dict(
            _id=sid, _title=branch_title(turns), _undo=(None, "Restore previous session"),
            model_path=page.model_identity(), profile=profile, depth=page.depth.currentIndex(),
            auto_recall=not from_swarm and page.auto_recall, draft="", turns=turns, messages=messages,
            _external_epoch=page._external_epoch if not from_swarm else 0,
            _external_session=(page.external_session if not from_swarm
                               and page.external_session == page.model_identity() else False))
        activated = page.activate_session(sid)
        if not activated:
            page.status.setText("Could not switch to the new branch.")
            return False
        page.flush_session_history()
        return True
    except (OSError, ValueError) as exc:
        page.status.setText(f"Could not start a branch. {exc}")
        return False
    finally:
        if not activated:
            page._older_sessions.pop(sid, None)
            # A failed restore can leave a parked copy of the still-active chat.
            if page.active_session_id == source:
                page._older_sessions.pop(source, None)
            if history:
                history.excluded.discard(sid)
