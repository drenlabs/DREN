# SPDX-License-Identifier: GPL-3.0-only
"""Turn selection for Chat and Swarm. No storage, global index or model calls."""
import json
import re


# Keep excerpts in the original sender's role. Never move past messages into
# the system prompt, or infer permission to repeat an action from an excerpt.
_DECISION = re.compile(
    r"\b(?:decision|decided|agreed|instead|correction|actually|remember|must|never|"
    r"always|do not|don't|prefer|keep|we chose|we will|call (?:it|this)|please use|"
    r"from now on|going forward|only use|make sure)\b", re.I)
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_COMMON = frozenset("""
    and the was your our for what why how when where which their these those that this
    about again have can should would could please tell you did with any earlier
""".split())
_RECEIPT_QUERY = re.compile(
    r"\b(?:which|what|did|last|previous|earlier|recall|already|remember)\b", re.I)
_TOOL_QUERY = re.compile(r"\b(?:tools?|commands?|executed?|ran|run|status|calls?)\b", re.I)
_EXCERPT = "[Earlier excerpt] "
_RECEIPT = "\n[Past tool status only, no current access or result] "


def wire_size(value):
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def keywords(prompt):
    return {word for word in _WORDS.findall(prompt.casefold()) if len(word) >= 3 and word not in _COMMON}


def _interest(text, terms):
    matches = {word for word in _WORDS.findall(text.casefold()) if word in terms}
    return min(4, len(matches))


def relevance(user, reply, terms):
    # A user correction matters even without a literal match. A match in an
    # answer may explain a technical reference missing from the original question.
    return (4 * bool(_DECISION.search(user)) + 2 * _interest(user, terms)
            + _interest(reply, terms))


def excerpt(text, terms, limit):
    """UTF-8 excerpt near a decision, relevant passage or concluding sentence."""
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    if limit < 12:
        return ""
    # Prefer the most recent correction inside a message.
    decision = None
    for match in _DECISION.finditer(text):
        decision = match
    hit = decision or next((m for m in _WORDS.finditer(text) if m[0].casefold() in terms), None)
    if hit:
        first = len(text[:hit.start()].encode("utf-8")) - limit // 4
        first = min(max(first, 0), len(raw) - limit + 6)
        return (("…" if first else "") + raw[first:first + limit - 6].decode("utf-8", "ignore")
                + ("…" if first + limit - 6 < len(raw) else ""))
    return (raw[:limit // 2 - 3].decode("utf-8", "ignore") + "…" +
            raw[-(limit // 2 - 3):].decode("utf-8", "ignore"))


def asks_for_receipts(prompt):
    return bool(_TOOL_QUERY.search(prompt) and _RECEIPT_QUERY.search(prompt))


def tool_receipts(runs):
    """Only known names and coarse states. Never quote arguments, errors or output."""
    from ai_tools import TAB_DEFINITIONS, TOOL_NAMES
    from swarm_skills import SKILL_ACTIONS
    receipts = []
    for run in runs[-8:]:
        name = run.get("name")
        if not isinstance(name, str) or not (name in TOOL_NAMES or name in TAB_DEFINITIONS or name in SKILL_ACTIONS):
            continue
        result = run.get("result")
        state = run.get("status") or (result.get("status") if isinstance(result, dict) else "")
        if run.get("error"):
            state = "failed"
        elif state not in ("completed", "denied", "declined", "cancelled", "failed", "opened", "unavailable"):
            state = "returned"
        receipts.append(f"{name} ({state})")
    return receipts


def include_receipts(messages, turns, prompt):
    """Enrich an explicit local follow-up without mutating the saved transcript."""
    if not asks_for_receipts(prompt):
        return
    index = len(messages) - 2
    for turn in reversed(turns):
        if index < 1 or messages[index]["role"] != "assistant":
            return
        if not turn.get("history", True):
            continue
        if (messages[index]["content"] != turn.get("assistant")
                or messages[index-1]["content"] != turn.get("user")):
            return  # No association by fuzzy text matching across branches.
        receipts = tool_receipts(turn.get("tool_runs", []))
        if receipts:
            messages[index]["content"] += _RECEIPT + ", ".join(receipts)
        index -= 2


def _size(message):
    # Base64 is accounted for separately by the image transport. Its encoded
    # length would not measure visual tokens.
    return wire_size({k: v for k, v in message.items() if k != "attachments"}) + 2


def message_bytes(messages):
    """Conservative wire cost of messages, excluding the outer envelope."""
    return sum(map(_size, messages))


def available_for_reports(messages, budget, *, compact):
    # Only alternating earlier turns can be removed by fit_history. Reserve
    # every other byte including the current user message and system profile.
    first, end = _history_span(messages)
    fixed = messages[:first] + messages[end:] if compact else messages
    return budget - wire_size({"messages": []}) - message_bytes(fixed)


def _short_pair(pair, terms, available):
    # Keep alternating roles and leave already-short messages untouched.
    if available < 200 or pair[0].get("attachments") or pair[0].get("sources"):
        return None
    for scale in (1, 2, 4):
        shortened = []
        for msg in pair:
            original = msg["content"]
            text = excerpt(original, terms, (available - 128) // (2 * scale))
            if not text and original:
                return None
            shortened.append(dict(msg, content=(_EXCERPT if original != text else "") + text))
        if sum(map(_size, shortened)) <= available:
            return shortened
    return None


def _choose(pairs, costs, prompt, budget):
    """Spend on the two newest turns, then retrieve earlier decisions by relevance."""
    terms = keywords(prompt)
    older = range(max(0, len(pairs) - 2))
    ranked = [(relevance(user["content"], reply["content"], terms), i)
              for i in older for user, reply in (pairs[i],)]
    important = [i for score, i in sorted(ranked, reverse=True) if score]
    result = {}
    for i in range(len(pairs) - 1, max(-1, len(pairs) - 3), -1):
        # Reserve enough for another exchange and one earlier decision.
        room = budget - min(budget // 3, 720) if important else budget
        if i and i == len(pairs) - 1:
            room -= min(900, room // 3)
        pair = pairs[i] if costs[i] <= room else _short_pair(pairs[i], terms, room)
        if pair:
            result[i] = pair
            budget -= sum(map(_size, pair))
    for i in important:
        if budget <= 0:
            break
        room = min(860, budget)
        pair = pairs[i] if costs[i] <= room else _short_pair(pairs[i], terms, room)
        if pair:
            result[i] = pair
            budget -= sum(map(_size, pair))
    for i in reversed(range(len(pairs))):
        if i not in result and costs[i] <= budget:
            result[i] = pairs[i]
            budget -= costs[i]
    return [result[i] for i in sorted(result)]


def _history_span(messages):
    first = 0
    while first < len(messages) and messages[first]["role"] == "system":
        first += 1
    end = first
    while (end + 2 < len(messages) and messages[end]["role"] == "user"
           and messages[end + 1]["role"] == "assistant" and not messages[end + 1].get("tool_calls")
           and messages[end + 2]["role"] == "user"):
        end += 2
    return first, end


def fit_history(messages, prompt, stats, budget, *, compact):
    """Bound only earlier complete pairs. Safe to repeat after tool/evidence injection.

    budget covers the text message envelope, after tools and output reserve.
    "Stop" does not opt into discarding any input. Stats contain no free text.
    """
    first, end = _history_span(messages)
    pairs = [messages[i:i + 2] for i in range(first, end, 2)]
    stats.setdefault("available_turns", len(pairs))
    if pairs and compact:
        costs = [sum(map(_size, pair)) for pair in pairs]
        remaining = budget - wire_size({"messages": []}) - sum(map(_size, messages[:first] + messages[end:]))
        if sum(costs) > remaining:
            pairs = _choose(pairs, costs, prompt, max(0, remaining))
            messages[first:end] = [msg for pair in pairs for msg in pair]
    stats.update(included_turns=len(pairs), omitted_turns=max(0, stats["available_turns"] - len(pairs)),
                 summarized_turns=sum(any(m["content"].startswith(_EXCERPT) for m in pair) for pair in pairs),
                 history_bytes=sum(_size(m) for pair in pairs for m in pair),
                 tool_receipts=sum(_RECEIPT in pair[1]["content"] for pair in pairs))
