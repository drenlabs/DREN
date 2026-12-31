# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 DREN contributors
"""Small, in-memory lexical index for text the goal coordinator may share."""
from collections import Counter
from dataclasses import dataclass
import json
import re

from history_context import excerpt, keywords, relevance


_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_FILLER = frozenset("""
a an and are as at be by can could do does for from has have how in into is it its of on
or our please should than that the their them then this to use using we what which with
would you your goal task work agent assignment give compare find check review
""".split())
BOARD_BYTES = 1600
PRIOR_BYTES = 960
CONVERSATION_BYTES = 4096
# Keep a safety bound on untrusted iterators independently of the ten live
# inspector entries. The actual context window limits what reaches the model.
TURN_LIMIT = 16384


def _terms(text):
    return {w for w in _WORDS.findall(text.casefold()) if len(w) > 1 and w not in _FILLER}


def clip_utf8(text, size):
    raw = text.encode("utf-8")
    if len(raw) <= size:
        return text
    if size < 3:
        return raw[:max(0, size)].decode("utf-8", errors="ignore")
    return raw[:size - 3].decode("utf-8", errors="ignore") + "…"


def conversation_bytes(value):
    """Charge for the escaped angle brackets in the coordinator's JSON prompt."""
    payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
    return len(payload) + 5 * (payload.count(b"<") + payload.count(b">"))


def recent_conversation(turns, query="", *, budget=CONVERSATION_BYTES, stats=None):
    """Select from one eligible branch, newest first. Return chronological JSON rows."""
    turns = [{k: row[k] for k in ("user", "assistant", "clarifications", "tool_receipts") if k in row}
             for row in turns]
    full_size = conversation_bytes(turns)
    if full_size <= budget:
        if stats is not None:
            stats.update(available_turns=len(turns), included_turns=len(turns), omitted_turns=0,
                         summarized_turns=0, retrieved_turns=max(0, len(turns) - 10),
                         history_bytes=full_size if turns else 0,
                         tool_receipts=sum(bool(row.get("tool_receipts")) for row in turns))
        return turns[::-1]
    # Rank only when this branch really exceeds the available window.
    terms = keywords(query)
    recent = list(range(min(10, len(turns))))
    ranked = sorted(((relevance(turn["user"], turn.get("assistant", ""), terms), i)
                     for i, turn in enumerate(turns) if i >= 10), key=lambda item: -item[0])
    older = [i for score, i in ranked if score][:max(4, budget // 1024)]
    if budget > CONVERSATION_BYTES:
        # Include the start of a long thread and fill additional space in
        # recency order. Leave enough room to keep both sides of each turn.
        count = max(1, (budget - CONVERSATION_BYTES) // 256)
        older = list(dict.fromkeys(older + [len(turns)-1] + list(range(10, min(10+count, len(turns))))))
        older = [i for i in older if i >= 10]
    eligible = sorted(recent + older, reverse=True)
    if len(eligible) < len(turns) and conversation_bytes([turns[i] for i in eligible]) <= budget:
        full = [turns[i] for i in eligible]
        if stats is not None:
            stats.update(available_turns=len(turns), included_turns=len(full), omitted_turns=len(turns)-len(full),
                         summarized_turns=0, retrieved_turns=len(older), history_bytes=conversation_bytes(full) if full else 0,
                         tool_receipts=sum(bool(row.get("tool_receipts")) for row in full))
        return full
    rows = {}
    remaining = budget - 2
    for i in recent[:2] + older + recent[2:]:
        for limit in (160, 48):
            row = {"user": excerpt(turns[i]["user"], terms, limit)}
            cost = conversation_bytes(row) + (2 if rows else 0)
            if cost <= remaining:
                rows[i] = row
                remaining -= cost
                break

    # Keep both latest answers and matched historical references in scope
    # before one lengthy exchange can consume the remaining space.
    for i in recent[:2] + older:
        if i in rows and turns[i].get("assistant"):
            brief = excerpt(turns[i]["assistant"], terms, 96)
            cost = conversation_bytes({**rows[i], "assistant": brief}) - conversation_bytes(rows[i])
            if cost <= remaining:
                rows[i]["assistant"] = brief
                remaining -= cost
    # Restore full recent text where possible. Under pressure prefer a
    # relevant window to a fixed prefix. Always charge escaped JSON bytes.
    for i, row in rows.items():
        turn = turns[i]
        fields = {"user": turn["user"]}
        if turn.get("clarifications"):
            fields["clarifications"] = [[excerpt(q, terms, 640), excerpt(a, terms, 384)]
                                        for q, a in turn["clarifications"][-2:]]
        if turn.get("tool_receipts"):
            fields["tool_receipts"] = turn["tool_receipts"]
        if turn.get("assistant"):
            fields["assistant"] = turn["assistant"]
        for key, value in fields.items():
            if isinstance(value, str):
                # Keep room for the second-most-recent result as well.
                ceiling = (1450 if key == "user" else 1150) if i < 2 else 520
                if budget > CONVERSATION_BYTES:
                    ceiling = max(ceiling, remaining // max(1, len(rows)))
                limits = (ceiling, 800, 384, 160, 64)
                choices = (excerpt(value, terms, size) for size in limits if size <= ceiling)
            else:
                choices = (value,)
            for choice in choices:
                extra = conversation_bytes({**row, key: choice}) - conversation_bytes(row)
                if 0 <= extra <= remaining:
                    row[key] = choice
                    remaining -= extra
                    break

    selected = [rows[i] for i in sorted(rows, reverse=True)]
    if stats is not None:
        stats.update(available_turns=len(turns), included_turns=len(rows), omitted_turns=len(turns)-len(rows),
                     summarized_turns=sum(rows[i] != turns[i] for i in rows),
                     retrieved_turns=sum(i >= 10 for i in rows), history_bytes=conversation_bytes(selected) if rows else 0,
                     tool_receipts=sum(bool(row.get("tool_receipts")) for row in selected))
    return selected


@dataclass(frozen=True)
class SharedNote:
    author: str
    text: str
    words: frozenset
    topic: frozenset
    run: int

    @classmethod
    def make(cls, author, text, topic="", run=0):
        # Index the decision or both ends. A fixed prefix discarded conclusions
        # before the later goal even had an opportunity to search for them.
        text = excerpt(text, (), 2400)
        return cls(author, text, frozenset(_terms(text)), frozenset(_terms(topic)), run)


def _excerpt(note, query, size):
    if len(note.text.encode("utf-8")) <= size:
        return note.text
    # Keep a window around the first matching term when it lies beyond the prefix.
    prefix = clip_utf8(note.text, size)
    if note.words & query and not (_terms(prefix) & query):
        hit = next((m for m in _WORDS.finditer(note.text) if m.group().casefold() in query), None)
        if hit:
            before = note.text[:hit.start()].encode("utf-8")[-min(64, size // 4):]
            window = before.decode("utf-8", errors="ignore") + note.text[hit.start():]
            return clip_utf8("…" + window, size)
    return prefix


def select_notes(notes, assignment, *, budget, limit, include_latest=False):
    """Select matching excerpts, deduplicate, and bound the encoded JSON array.

    Exact content overlap outranks assignment-topic overlap; rarer matching words
    weigh more. Equal scores favor the more recent note. A live board also keeps
    one recent update when no vocabulary matches the current assignment.
    """
    query = _terms(assignment)
    candidates = []
    seen = set()
    for note in reversed(notes):
        if note.text not in seen:
            seen.add(note.text)
            candidates.append(note)
    frequency = Counter(term for note in candidates for term in (note.words | note.topic) & query)

    def score(note):
        # Sorted terms keep floating-point sums stable across process hash seeds.
        return sum((3 if t in note.words else 1) / frequency[t]
                   for t in sorted((note.words | note.topic) & query))

    ranked = sorted((note for note in candidates if query & (note.words | note.topic)), key=score, reverse=True)
    if include_latest and candidates and candidates[0] not in ranked[:limit]:
        ranked = ranked[:limit - 1] + [candidates[0]]
    selected = []
    remaining = budget - 2
    for note in ranked[:limit]:
        row = {"from": note.author, "text": ""}
        if note.run:
            row["run"] = note.run
        allowance = remaining - len(json.dumps(row, ensure_ascii=False).encode("utf-8")) - 2
        if allowance < 32:
            break
        size = min(540, allowance)
        # Escaping quotes or control characters can grow a JSON string.
        while size >= 16:
            row["text"] = _excerpt(note, query, size)
            encoded = len(json.dumps(row, ensure_ascii=False).encode("utf-8"))
            if encoded + 2 <= remaining:
                selected.append(row)
                remaining -= encoded + 2
                break
            size //= 2
    return selected
