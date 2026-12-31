# SPDX-License-Identifier: GPL-3.0-only
"""Operator-only chronology of one swarm. No entries are used as model context."""
from html import escape
from workspace_links import linked_text

from swarm_commands import display_argv
from chat_activity import terminal_mark
from session_activity import command_view


INLINE_TRACE_CHARS = 112


def thought_preview(text):
    # The optional collapsed view shows only a short trailing excerpt.
    tail = ' '.join(text[-(INLINE_TRACE_CHARS * 2):].split())
    if len(text) <= INLINE_TRACE_CHARS * 2 and len(tail) <= INLINE_TRACE_CHARS:
        return tail
    tail = tail[-(INLINE_TRACE_CHARS - 1):]
    boundary = tail.find(' ')
    return '…' + (tail[boundary + 1:] if 0 <= boundary < 18 else tail)


class SwarmTimeline:
    def __init__(self):
        self.tool_commands = {}
        self.entries = {}
        self.last_turn = {}
        self.recent_thought = {}
        self.thinking_turns = {}

    def observe(self, steps, commands, images, questions, browsers=()):
        for role, step in steps.items():
            if step.get('parent'):
                self.entries.setdefault(('deployment', role), None)
        for kind, rows in (('command', commands), ('image', images), ('question', questions), ('browser', browsers)):
            for i, row in enumerate(rows):
                self.entries.setdefault((kind, i), None)
                if kind == 'question' and row['status'] == 'answered':
                    self.entries.setdefault(('answer', i), None)

    def start_turn(self, role):
        turn = self.last_turn.get(role, 0) + 1
        self.last_turn[role] = turn
        self.entries['turn', (role, turn)] = None

    def keep_thinking(self, role, text):
        self.recent_thought[role] = thought_preview(text)
        self.thinking_turns.setdefault(role, set()).add(self.last_turn[role])


def lines(text):
    return escape(text.replace('\r\n', '\n').replace('\r', '\n')).replace('\n', '<br>')


def paragraphs(text, indent=0, *, reply_index=None):
    # Use real QTextDocument paragraphs for replies. Single newlines within
    # a paragraph still represent authored line breaks (including list items).
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    # Parse the full reply first, including fenced code spanning blank lines.
    parts = linked_text(text).split('\n\n')
    anchor = ""
    if reply_index is not None:
        anchor = f'<a name="reply-actions-{reply_index}"></a>'
        while len(parts) > 1 and not parts[-1].strip():
            parts.pop()
    return ''.join(f'<p style="white-space:pre-wrap; margin:2px 0 8px {indent}px">'
                   + (anchor if i == len(parts) - 1 else "") + part.replace("\n", "<br>") + "</p>"
                   for i, part in enumerate(parts))


def _command_block(row, number, index, indent, colors, expanded, *, finished=False):
    """Render the operator-visible process receipt. All output is escaped plain text."""
    status = row['status']
    authorization = row.get('authorization')
    state = {'pending': 'Awaiting your approval', 'running': 'Running', 'queued': 'Queued',
             'completed': 'Completed', 'cancelled': 'Cancelled', 'denied': 'Declined',
             'superseded': 'Superseded', 'failed': 'Failed'}.get(status, status.capitalize())
    if row.get('notes_phase') == 'share':
        state = {'pending': 'Awaiting sharing decision', 'denied': 'Kept local'}.get(status, state)
    command = display_argv(row['argv']) if row.get('argv') else ''
    output = row.get('output', '')
    if row.get('command') == 'personal_context':
        output = 'Saved-notes lookup shared with the requesting agent.' if status == 'completed' else ''
    # Leave reviews and streaming output visible. Once the turn finishes,
    # retain a compact command disclosure, including for one-line checks.
    receipt = command_view({"name": "run_command", "result": row}) if command and finished else None
    if receipt:
        command = receipt["text"]
        if command == "Hidden for privacy":
            output = ""
        if status == 'completed':
            state = receipt["program"]
    compact = finished and status == 'completed' and bool(command)
    anchor = f"receipt-{number}-{index}"
    parts = [f'<a name="{anchor}" href="receipt:{number}/{index}" style="text-decoration:none;color:{colors["muted"]}">'
             f'{terminal_mark(colors["muted"])} &nbsp; <b>{escape(row["role"])}</b> &nbsp; '
             f'{escape(state)} {"⌄" if expanded else "›"}</a>']
    if compact and not expanded:
        return f'<p style="margin:6px 0 6px {indent+18}px">{parts[0]}</p>'
    if authorization == 'hardware_for_run':
        parts.append('<small>Allowed for this goal</small>')
    if command:
        parts.append(f'<code style="color:{colors["heading"]}">{lines(command)}</code>')
    if output:
        preview = '\n'.join(output.splitlines()[:4])[:400]
        clipped = len(preview) < len(output.rstrip('\n'))
        visible = output if expanded or not clipped else preview + '…'
        parts.append(f'<code style="white-space:pre-wrap">{linked_text(visible.rstrip(chr(10)), plain=lines, verbatim=True)}</code>')
    else:
        clipped = False
        if status == 'completed':
            parts.append('<i>No output</i>')
    if row.get('error'):
        parts.append(lines(row['error']))
    if row.get('output_truncated'):
        parts.append('<small>Recorded output truncated</small>')
    if clipped and not compact:
        label = 'Show less' if expanded else 'Show full output'
        parts.append(f'<a href="receipt:{number}/{index}">{label}</a>')
    if row.get('returncode') is not None:
        parts.append(f'<small style="color:{colors["muted"]}">Exit {int(row["returncode"])}</small>')
    body = '<br>'.join(parts)
    return f'<p style="margin:10px 12px 10px {indent+18}px">{body}</p>'


def render_activity(run, timeline, live_thinking, colors, *, collapsed, recorded_thinking, expanded_receipts,
                    conversation_only=False, live_answers=None):
    """Keep each active role's text separate from the structural HTML."""
    steps = {step['id']: step for step in run['steps']}
    levels = {}
    for role, step in steps.items():
        levels[role] = levels.get(step.get('parent'), 0) + 1
    parts, thoughts = [], {}
    muted = colors['muted']
    quiet = colors['quiet']

    def inset(role):
        return min(levels[role] - 1, 3) * 14

    def title(role):
        return (f'<a style="text-decoration:none" href="swarm:{run["run_number"]}/{escape(role)}">'
                f'{escape(steps[role]["role"])}</a>')

    for kind, key in timeline.entries:
        if conversation_only and kind not in ('question', 'answer', 'command', 'browser'):
            continue
        if kind == 'deployment':
            step = steps[key]
            parent = step['parent']
            parts.append(f'<p style="margin:12px 0 2px {inset(parent)}px">{title(parent)} '
                         f'<span style="color:{muted}">deployed</span> {title(key)} '
                         f'<small>at Level {levels[key]}</small></p>')
            assignment = step['assignment']
            parts.append(paragraphs(assignment, inset(key)))
        elif kind == 'turn':
            role, turn = key
            step = steps[role]
            latest = timeline.last_turn[role] == turn
            if not latest:
                continue
            active = live_thinking(role)
            number = run['run_number']
            is_open = (number, role) not in collapsed
            if is_open:
                trace = recorded_thinking(number, role)
            else:
                trace = thought_preview(active) if active else timeline.recent_thought.get(role, '')
            pending = run.get('pending_question') or {}
            current_status = step['status']
            if run.get('command_review') and run['command_review']['agent'] == role:
                status = 'Awaiting your approval' if run['command_review']['status'] == 'pending' else 'Running command'
            elif run.get('image_review') and run['image_review']['agent'] == role:
                status = 'Awaiting an image'
            elif (run.get('browser_request') or {}).get('agent') == role:
                if not trace:
                    continue
                status = 'Using tab'
            elif pending.get('agent') == role:
                status = 'Awaiting your reply'
            elif step.get('sleeping'):
                status = 'Sleeping'
            elif not trace and any(row.get("agent") == role and row.get("status") == "running"
                                   for row in run.get("tool_history", ())):
                continue  # The live action is already attributed to this role.
            else:
                status = {'running': 'Working', 'waiting': 'Waiting for workers', 'pending': 'Queued'}.get(current_status, current_status.capitalize())
                if status == 'Working' and run['pattern'] != 'adaptive' and step.get('output'):
                    status = 'Writing'
            if not trace and current_status == 'waiting' and pending.get('agent') == role:
                continue
            final_role = 'lead' if run['pattern'] == 'adaptive' else 'editor'
            if current_status == 'completed' and role == final_role and not trace:
                continue
            if (run.get("_persistent") and status == "Working" and not trace
                    and len(steps) == 1 and not step.get("output")):
                continue
            label = ('<span style="font-size:17px;font-weight:600">Working</span>'
                     if status == "Working" else f'<small>{escape(status)}</small>')
            if trace:
                phase = 'Thinking' if active else 'Thoughts'
                turns = timeline.thinking_turns.get(role, set())
                count = len(turns) + int(bool(active) and turn not in turns)
                count_label = f' across {count} turns' if count > 1 else ''
                disclosure = '▾' if is_open else '▸'
                verb = 'Hide' if is_open else 'Show'
                hint = f'{verb} thinking from {escape(step["role"])}'
                label = (f'<a style="color:{muted};font-size:12px;text-decoration:none" href="trace:{number}/{escape(role)}" '
                         f'title="{hint}">{disclosure} {phase}{count_label}</a>')
            marker = ''
            if status == 'Working' and (active or not (trace or step.get('output'))):
                word = 'Thinking' if trace else 'Working'
                marker = f'<a name="busy-{word}"></a>'
            parts.append(f'<p style="margin:10px 0 2px {inset(role)}px">{marker}{title(role)} &nbsp; {label}</p>')
            if trace:
                anchor = f'thought-{number}-{role}'
                thoughts[anchor] = trace
                parts.append(f'<p style="margin:1px 4px 6px {inset(role)+12}px; color:{muted}">'
                             f'<a name="{anchor}"></a>…</p>')
            if current_status == 'waiting' and trace and pending.get('agent') != role:
                parts.append(f'<p style="margin:0 0 4px {inset(role)}px"><small>{escape(status)}</small></p>')
            if (current_status == 'running' or (current_status == 'completed' and role != final_role)) and step.get('output'):
                answer = step['output']
                # For the goal loop the previous action may still be in the step while it thinks again.
                if run['pattern'] != 'adaptive' and current_status == 'running' and live_answers is not None:
                    # Render links and emphasis once the complete reply has arrived.
                    anchor = f'answer-{number}-{role}'
                    live_answers[anchor] = answer
                    parts.append(f'<p style="white-space:pre-wrap; margin:2px 0 8px {inset(role)}px">'
                                 f'<a name="{anchor}"></a>…</p>')
                elif run['pattern'] != 'adaptive' or current_status == 'completed':
                    from glass_theme import theme
                    from reply_markup import reply_blocks
                    parts.append(reply_blocks(answer, linked_text, indent=inset(role), zoom=theme().zoom_percent))
        elif kind in ('question', 'answer'):
            row = run['question_history'][key]
            if kind == 'question':
                # The active card already contains the question. Keep it in
                # the transcript once answered, or when reviewing a prior run.
                if row["status"] != "pending" or conversation_only:
                    parts.append(f'<h4>{title(row["agent"])} asks</h4><p>{lines(row["question"])}</p>')
            else:
                parts.append(f'<h4 align="right">You</h4><p align="right">{lines(row["answer"])}</p>')
        elif kind == 'command':
            row = run['command_history'][key]
            number = run['run_number']
            parts.append(_command_block(row, number, key, inset(row['agent']), colors,
                                        (number, key) in expanded_receipts,
                                        finished=run.get("status") in ("completed", "cancelled", "limited", "failed")))
        elif kind == 'browser':
            row = run['browser_history'][key]
            role = row['agent']
            name = title(role)
            reading = row['action'] == 'read_tab'
            outcome = 'viewed the shared screenshot' if row.get('shared') == 'viewport' else 'read the shared page'
            pending = 'requested the active tab' if reading else 'requested a new tab'
            completed = outcome if reading else 'opened a tab'
            if row["action"] in ("point_tab", "click_tab", "scroll_tab"):
                pending = ("is waiting for click approval" if row["action"] == "click_tab"
                           and not run.get("full_access") else "is using the tab")
                completed = {"point_tab": "pointed to an element", "click_tab": "clicked an element",
                             "scroll_tab": "scrolled the page"}[row["action"]]
            message = {'pending': f'{name} {pending}', 'completed': f'{name} {completed}',
                       'denied': f'{name}’s browser request was declined', 'error': f'{name}’s browser request failed',
                       'cancelled': f'{name}’s browser request was cancelled'}.get(
                           row['status'], f'{name} {escape(row["status"])}')
            caption = escape((row.get('url') if row['action'] == 'open_url' else row.get('title')) or '')
            parts.append(f'<p style="margin:6px 0 7px {inset(role)+10}px">{message}' +
                         (f'<br><small>{caption}</small>' if caption else '') +
                         (f'<br><small>{escape(row["error"])}</small>' if row.get('error') else '') + '</p>')
        else:
            row = run['image_history'][key]
            role = row['agent']
            name = title(role)
            message = {'pending': f'{name} needs your approval to see an image',
                       'shared': f'You shared an image with {name}',
                       'denied': f'You declined {name}’s image request',
                       'cancelled': f'{name}’s image request was cancelled'}.get(
                           row['status'], f'{name}’s image request {escape(row["status"])}')
            parts.append(f'<p style="margin:5px 0 7px {inset(role)+10}px; color:{quiet}">{message}</p>')
    return ''.join(parts), thoughts
