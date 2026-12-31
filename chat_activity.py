# SPDX-License-Identifier: GPL-3.0-only
"""Display existing Chat receipts in the current window, outside the model transcript."""
from html import escape
import json
from math import isfinite
from urllib.parse import urlsplit

from ai_tools import TOOL_TITLES
from workspace_links import linked_text
from session_activity import command_view, safe_text


def elapsed_label(seconds):
    total = int(seconds) if isinstance(seconds, (float, int)) and isfinite(seconds) and seconds > 0 else 0
    minutes, seconds = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return " ".join(f"{value}{unit}" for value, unit in ((hours,"h"), (minutes,"m"), (seconds,"s")) if value) or "<1s"


def sleep_note(delays):
    """Describe elapsed time without implying an experiment succeeded."""
    total = sum(row["elapsed_seconds"] for row in delays)
    reason = {"timer": "Timer ended", "experiment_ended": "Experiment ended",
              "user_woke": "Woken early"}.get(delays[-1]["reason"], "Resumed")
    detail = reason if len(delays) == 1 else f"{len(delays)} waits"
    return f'Slept for {escape(elapsed_label(total))} &nbsp; {detail}'


def complete_activity(turn, pending, now):
    """Use one wall clock across retrieval, tool round trips and final generation."""
    start = pending.get("started_at")
    if isinstance(start, (float, int)):
        turn["worked_seconds"] = max(0, now - start)
    for field in ("account_activity", "reasoning_summary", "research_activity", "_turn_profile", "_command_views", "sleep_returns"):
        if pending.get(field):
            turn[field] = pending[field]
    # A failed/cancelled request can close before an account callback.
    for row in turn.get("account_activity", ()):
        if row.get("status") == "running":
            row["status"] = "cancelled" if turn.get("label") == "Cancelled" else "interrupted"
    if pending.get("delegations"):
        # Do not retain worker replies, client handles or progress callbacks.
        turn["delegations"] = [{key: row[key] for key in ("depth", "model", "task", "seconds", "status")}
                               for row in pending["delegations"]]
        for row in turn["delegations"]:
            if row["status"] == "running":
                row["status"] = "cancelled" if turn.get("label") == "Cancelled" else "failed"


def research_activity(report):
    """Web excerpts stay in the evidence payload. Keep only sources actually read."""
    pages = [item for item in report.get("results", ()) if item.get("read")]
    names = []
    for item in pages:
        try:
            name = urlsplit(item.get("url") or "").hostname
        except ValueError:
            continue
        if name and name not in names:
            names.append(name)
    count = report.get("pages_read", len(pages))
    return f"Read {count} {'page' if count == 1 else 'pages'}" + (" · " + ", ".join(names) if names else "")


def has_activity(turn):
    return any(turn.get(key) for key in
               ("tool_runs", "account_activity", "reasoning_summary", "research_activity", "delegations", "thinking",
                "_command_views", "sleep_returns"))


def terminal_mark(color):
    return f'<span style="font-family:monospace;color:{color};font-weight:600">&gt;_</span>'


def command_html(view, color, *, mark=True):
    code = f' &nbsp; <small>{escape(view["exit"])}</small>' if view["exit"] else ""
    prefix = terminal_mark(color) + " " if mark else ""
    return (f'<p style="white-space:pre-wrap;margin:3px 0 6px 12px">{prefix}'
            f'<code>{escape(view["text"])}</code>{code}</p>')


def profile_html(profile, color, *, inline=False, duration=""):
    """A read-only line when the turn has settings but no work to unfold."""
    if not profile:
        return ""
    fields = [f'<span style="color:{color}">{escape(label)}</span>&nbsp;{escape(value)}'
              for label, value in profile]
    if duration:
        fields.append(f'<span style="color:{color}">{escape(duration)}</span>')
    padding = 0 if inline else 12
    return f'<p style="margin:3px 0 6px {padding}px">' + " &nbsp; ".join(fields) + "</p>"


def _agent_label(row):
    return "Nested agent" if row["depth"] == 2 else "Subagent"


def _delegation_html(rows, color):
    nested = any(row["depth"] == 2 and row["status"] == "running" for row in rows)
    for row in rows:
        indent = 18 if row["depth"] == 2 else 0
        status = row["status"].capitalize()
        if nested and row["depth"] == 1 and row["status"] == "running":
            status = "Waiting for nested agent"
        elif row["status"] != "running" and row["seconds"]:
            status += " in " + elapsed_label(row["seconds"])
        model = escape(" ".join(row["model"].split()))
        task = escape(" ".join(row["task"].split()))
        yield (f"<p style='margin-left:{indent}px;margin-top:5px;margin-bottom:10px'>"
               f"<b>{_agent_label(row)}</b> · {model}<br>{task}<br>"
               f"<span style='color:{color}'>{escape(status)}</span></p>")


def _row(name, status, seconds, run=None, view=None, color=""):
    title = TOOL_TITLES.get(name, "Device check" if name == "dren_device_info" else name)
    body = ""
    code = None
    if run is not None:
        result = run["result"]
        code = result.get("returncode")
        if status in ("", "completed"):
            status = "failed" if run.get("error") else str(result.get("status") or "completed")
        detail = run.get("error") or result.get("output")
        if not isinstance(detail, str):
            detail = json.dumps(result, ensure_ascii=False, indent=2) if result else ""
        args = run.get("arguments", {})
        if view:
            detail = safe_text(result.get("output"), 32768) if view["text"] != "Hidden for privacy" else ""
        elif args and not all(result.get(key) == value for key, value in args.items()):
            detail = json.dumps(args, ensure_ascii=False) + ("\n" + detail if detail else "")
        if (name == "calculate" and set(result) <= {"expression", "value"} and "value" in result
                and not run.get("error") and set(args) <= {"expression"}
                and (result.get("expression") or args.get("expression"))):
            detail = f"{result.get('expression') or args['expression']} = {result['value']}"
        if detail:
            body = "<pre>" + linked_text(detail, verbatim=True) + "</pre>"
    meta = status.replace("_", " ").capitalize()
    if seconds and status != "running":
        duration = f"{seconds:.2f} s" if seconds >= 1 else f"{max(1,round(seconds*1000))} ms"
        meta += " in " + duration
    if type(code) is int:
        meta += f" with exit code {code}"
    if view and (code == 0 or view["exit"].startswith("HTTP ")) and status not in ("failed", "interrupted"):
        return command_html(view, color, mark=False) + body
    label = f'<b title="{escape(name)}">{escape(title)}</b>'
    line = command_html(dict(view, exit="") if type(code) is int else view, color, mark=False) if view else ""
    return f"<p>{label} · {escape(meta)}</p>{line}{body}"


def activity_html(turn, index, color, expanded, *, waiting=False):
    live = index == "live"
    runs = turn.get("tool_runs", [])
    calls = turn.get("account_activity", [])
    workers = turn.get("delegations", [])
    sleeps = turn.get("sleep_returns", [])
    research = turn.get("research_activity")
    summary = turn.get("reasoning_summary")
    thought = turn.get("thinking")
    profile = turn.get("_turn_profile", ())
    views = dict(turn.get("_command_views", {}))
    for offset, run in enumerate(runs):
        if offset not in views and (view := command_view(run)):
            views[offset] = view
    commands = list(views.values()) + [call["_command"] for call in calls
                                       if call.get("_command") and call.get("receipt_index") not in views]
    # The live model stream owns its own incremental Thinking link.
    if not (calls or runs or workers or research or summary or commands or sleeps or ((thought or profile) and not live)):
        return ""
    seconds = turn.get("worked_seconds")
    if live:
        active = next((item for item in reversed(calls) if item["status"] == "running"), None)
        if active and not (commands or runs or workers or summary or research or expanded or len(calls) > 1):
            return ""  # The first tool already has a live strip, no empty disclosure.
        if waiting:
            # The model has paused. Point to the latest receipt without
            # suggesting a running check or repeating the countdown.
            previous = (calls or runs or [{}])[-1].get("name")
            label = "Activity" if commands else TOOL_TITLES.get(previous, "Activity")
        else:
            label = "Checking results" if runs or calls else "Resumed" if sleeps else "Activity"
    elif seconds is None:
        label = "Activity" if calls or runs or research else "Thinking"
    else:
        verb = {"Cancelled":"Stopped after", "Failed":"Failed after", "Tool error":"Failed after"}.get(
            turn.get("label"), "Worked for")
        label = verb + " " + elapsed_label(seconds)
    if workers:
        active = next((row for row in reversed(workers) if row["status"] == "running"), None)
        if live and active and not expanded:
            model = " ".join(active["model"].split())
            label = _agent_label(active) + " · " + (model[:32] + "…" if len(model) > 33 else model)
        else:
            count = f"{len(workers)} subagent" + ("s" if len(workers) != 1 else "")
            label = f"{label} · {count}" if seconds is not None else count
    if commands:
        label += " · " + (commands[0]["program"] if len(commands) == 1 else f"{len(commands)} commands")
    elif profile and not (runs or calls or workers or summary or research or thought or sleeps):
        return profile_html(profile, color, inline=True, duration=label if seconds is not None else "")
    scheme = "thinking" if thought and not (runs or calls or workers or summary or research or commands or sleeps) else "activity"
    arrow = "⌄" if expanded else "›"
    icon = terminal_mark(color) + "&nbsp; " if commands else ""
    line = (f"<p style='margin-top:5px;margin-bottom:8px'><a href='{scheme}:{index}' "
            f"style='color:{color};text-decoration:none'>{icon}{escape(label)}&nbsp; "
            f"<b>{arrow}</b></a></p>")
    if not expanded:
        return line
    parts = [line, profile_html(profile, color)]
    if -1 in views:
        parts.append(command_html(views[-1], color))
    parts.extend(_delegation_html(workers, color))
    for delay in sleeps:
        parts.append(f'<p>{sleep_note([delay])}</p>')
    if research:
        parts.append(f"<p>{escape(research)}</p>")
        if turn.get("_site_excerpt") and turn.get("assistant"):
            parts.append(f"<p><b>Website excerpt</b></p><pre>{escape(turn['_site_excerpt'])}</pre>")
    for title, text in (("Reasoning summary", summary), ("Thinking", thought)):
        if text:
            parts.append(f"<p><b>{title}</b></p><pre style='color:{color}'>{escape(text)}</pre>")
    covered = set()
    for call in calls:
        offset = call.get("receipt_index")
        run = None
        if type(offset) is int and 0 <= offset < len(runs):
            run = runs[offset]
            covered.add(offset)
        parts.append(_row(call["name"], call["status"], call.get("seconds", 0), run,
                          call.get("_command") or views.get(offset), color))
    for offset, run in enumerate(runs):
        if offset not in covered:
            parts.append(_row(run["name"], "completed", run.get("seconds", 0), run, views.get(offset), color))
    return "".join(parts)
