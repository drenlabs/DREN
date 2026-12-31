# SPDX-License-Identifier: GPL-3.0-only
"""Display existing Chat receipts in the current window, outside the model transcript."""
from html import escape
import json
from math import isfinite
from urllib.parse import urlsplit

from ai_tools import TOOL_TITLES
from workspace_links import linked_text


def elapsed_label(seconds):
    total = int(seconds) if isinstance(seconds, (float, int)) and isfinite(seconds) and seconds > 0 else 0
    minutes, seconds = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return " ".join(f"{value}{unit}" for value, unit in ((hours,"h"), (minutes,"m"), (seconds,"s")) if value) or "<1s"


def complete_activity(turn, pending, now):
    """Use one wall clock across retrieval, tool round trips and final generation."""
    start = pending.get("started_at")
    if isinstance(start, (float, int)):
        turn["worked_seconds"] = max(0, now - start)
    for field in ("account_activity", "reasoning_summary", "research_activity"):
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
               ("tool_runs", "account_activity", "reasoning_summary", "research_activity", "delegations", "thinking"))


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


def _row(name, status, seconds, run=None):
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
        if args and not all(result.get(key) == value for key, value in args.items()):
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
    label = f'<b title="{escape(name)}">{escape(title)}</b>'
    return f"<p>{label} · {escape(meta)}</p>{body}"


def activity_html(turn, index, color, expanded):
    live = index == "live"
    runs = turn.get("tool_runs", [])
    calls = turn.get("account_activity", [])
    workers = turn.get("delegations", [])
    research = turn.get("research_activity")
    summary = turn.get("reasoning_summary")
    thought = turn.get("thinking")
    # The live model stream owns its own incremental Thinking link.
    if not (calls or runs or workers or research or summary or (thought and not live)):
        return ""
    seconds = turn.get("worked_seconds")
    if live:
        label = "Activity"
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
    scheme = "thinking" if thought and not (runs or calls or workers or summary or research) else "activity"
    arrow = "⌄" if expanded else "›"
    line = (f"<p style='margin-top:5px;margin-bottom:8px'><a href='{scheme}:{index}' "
            f"style='color:{color};text-decoration:none'>{escape(label)}&nbsp; "
            f"<b>{arrow}</b></a></p>")
    if not expanded:
        return line
    parts = [line]
    parts.extend(_delegation_html(workers, color))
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
        parts.append(_row(call["name"], call["status"], call.get("seconds", 0), run))
    for offset, run in enumerate(runs):
        if offset not in covered:
            parts.append(_row(run["name"], "completed", run.get("seconds", 0), run))
    return "".join(parts)
