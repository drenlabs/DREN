# SPDX-License-Identifier: GPL-3.0-only
"""Model clarifications pause one Chat request. Answers never enter Chat's action router."""
import json

from chat_diagnostics import ACCESS_FOLLOWUP, ACTION_FOLLOWUP
from local_tool_protocol import compact_tools
from turn_wait import OPEN_SLEEP
from question_card import QuestionCard
from question_options import OPTION_SCHEMA, question_text, validate_options


_ASK = {"type": "function", "function": {
    "name": "ask_user", "description": "Pause for one clarification. Optionally offer distinct, short answer choices.",
    "parameters": {"type": "object", "required": ["question"], "additionalProperties": False,
                   "properties": {"question": {"type": "string", "minLength": 1, "maxLength": 1000},
                                  "options": OPTION_SCHEMA}}}}
_OPEN, _CLOSE = "<dren_question>", "</dren_question>"
_GUIDANCE = ('If clarification is needed before using tools, reply solely with <dren_question>{"question":"…",'
             '"options":["A","B"]}</dren_question> (0–5 short choices). After a tool result, ask in plain text.')


def offer_question(prompt, messages, tools, native, custom_system=False):
    """The model decides whether to ask. No keyword is required in the user's task."""
    if (_OPEN in prompt or "<dren_tool_call>" in prompt or "<tool_call>" in prompt
            or any(item.get("attachments") or item.get("sources") for item in messages)):
        return False
    # Preserve direct follow-ups and custom system prompts verbatim. The model
    # can still return a complete question without further instructions.
    if ACCESS_FOLLOWUP.fullmatch(prompt) or ACTION_FOLLOWUP.fullmatch(prompt):
        return True
    if native and not compact_tools([*tools, _ASK]):
        tools.append(_ASK)
    elif custom_system:
        return True
    elif messages[0]["role"] == "system":
        messages[0] = {**messages[0], "content": messages[0]["content"] + "\n\n" + _GUIDANCE}
    else:
        messages.insert(0, {"role": "system", "content": _GUIDANCE})
    return True


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate fields in the question.")
    return obj


def visible_delta(pending, chunk):
    """Buffer the opening tag before it can reach the answer, including on cancellation."""
    if not pending or not (pending.get("allow_question") or pending.get("allow_sleep")):
        return chunk
    prefix = pending.pop("_question_prefix", "") + chunk
    clean = prefix.lstrip()
    tags = (_OPEN, OPEN_SLEEP) if pending.get("allow_sleep") else (_OPEN,)
    if clean.startswith(tags):
        pending["_question_prefix"] = next(tag for tag in tags if clean.startswith(tag))
    elif any(tag.startswith(clean) for tag in tags):
        pending["_question_prefix"] = prefix
    else:
        return prefix
    return ""


def _question(args):
    if not isinstance(args, dict) or set(args) - {"question", "options"}:
        raise ValueError("Invalid clarification fields.")
    question = args.get("question")
    if (not isinstance(question, str) or not 0 < len(question.strip()) <= 1000
            or not question.replace("\n", " ").isprintable()):
        raise ValueError("The model must ask a short, plain-text question.")
    return question.strip(), validate_options(args.get("options", []))


def _private_tab_status(run):
    """Only DREN-generated receipts without a path, page, text or error are trusted."""
    return (run.get("name") in ("open_file", "open_url") and run.get("arguments") == {}
            and "error" not in run and run.get("result") in (
                {"status": "opened"},  # Account transport
                {"status": "opened", "contents_shared": False},
                {"status": "not opened", "contents_shared": False}))


class ChatQuestions:
    @staticmethod
    def as_plain_text(text):
        """Render a blocked post-tool question as inert text, never as a new action."""
        frame = text.strip()
        if len(frame) <= 12000 and frame.startswith(_OPEN) and frame.endswith(_CLOSE):
            try:
                args = json.loads(frame[len(_OPEN):-len(_CLOSE)], object_pairs_hook=_unique)
                return question_text(*_question(args))
            except (ValueError, RecursionError):
                pass
        return text

    def __init__(self, page, layout):
        self.page = page
        self.card = QuestionCard(page)
        layout.addWidget(self.card)
        self.card.answered.connect(self.answer)
        self.card.custom_answer.connect(lambda answer: self.answer(answer, typed=True, inline=True))
        self.waiting = None
        self.draft = ""

    def focus(self):
        self.card.editor.setFocus()

    def clear(self, *, answered=False):
        if self.waiting is None:
            return
        self.waiting = None
        unfinished = "" if answered else self.card.editor.text()
        self.card.clear()
        prompt = self.page.prompt
        prompt.setPlaceholderText(self.placeholder)
        if self.draft or unfinished:
            prompt.setPlainText("\n".join(filter(None, (self.draft, prompt.toPlainText(), unfinished))))
            self.draft = ""

    def receive(self, event):
        """Only a complete assistant response on an eligible turn can ask."""
        page, pending = self.page, self.page.pending
        if not pending or event.get("cancelled"):
            return False
        calls = event.get("tool_calls") or []
        native = any(c["function"]["name"] == "ask_user" for c in calls)
        text = (event.get("text") or "").strip()
        if not native and (calls or not text.startswith(_OPEN) or not text.endswith(_CLOSE)):
            return False
        if (not pending.get("allow_question") or pending.get("receipt_only")
                or not all(_private_tab_status(run) for run in pending.get("tool_runs", ()))
                or pending.get("_memory_refs") or event.get("metrics", {}).get("hit_token_limit")):
            if native:
                page.on_error("The question tool is unavailable for this response.")
            return native
        try:
            if native:
                if len(calls) != 1 or not any(t["function"]["name"] == "ask_user" for t in pending["tools"]):
                    raise ValueError("Ask one question separately from other tools.")
                args = calls[0]["function"]["arguments"]
            else:
                if len(text) > 12000:
                    raise ValueError("The question was too long.")
                args = json.loads(text[len(_OPEN):-len(_CLOSE)], object_pairs_hook=_unique)
            question, choices = _question(args)
        except (ValueError, RecursionError):
            page.on_error("The model returned an invalid question. Retry to ask again.")
            return True
        self.waiting = pending
        pending.pop("_question_prefix", None)
        self.scope = (page.active_session_id, page.model_identity())
        self.native = calls if native else []
        self.question, self.choices = question, choices
        pending["round_metrics"].append(event.get("metrics", {}))
        page.tool_active = True
        page._queued_followup = None
        self.draft = page.prompt.toPlainText()
        self.placeholder = page.prompt.placeholderText()
        page.prompt.clear()
        page.prompt.setPlaceholderText("Your answer…")
        page.partial = ""
        self.card.set_question(question, choices, key=str(id(pending)))
        page.render_transcript()
        page.update_controls()
        if not choices or page.prompt.hasFocus():
            self.focus()
        return True

    def answer(self, answer, *, typed=False, inline=False):
        page, pending = self.page, self.waiting
        answer = answer.strip()
        if (not pending or pending is not page.pending or not answer or page._stopping
                or page.external_busy or page.client.busy or page.swarm_blocks_generation
                or (not typed and answer not in self.choices)):
            return
        if self.scope != (page.active_session_id, page.model_identity()) or not page.private_route_ok():
            page.stop()
            return
        # Keep the alternatives available for a later "what about the other one?"
        question = question_text(self.question, self.choices)
        if self.native:
            followup = [{"role": "assistant", "content": "", "tool_calls": self.native},
                        {"role": "tool", "tool_name": "ask_user",
                         "content": json.dumps({"answer": answer}, ensure_ascii=False)}]
        else:
            followup = [{"role": "assistant", "content": question}, {"role": "user", "content": answer}]
        profile = pending["profile"]
        transport = pending["transport"] + followup
        if (len(answer) > 64000 or page.tool_input_bytes(transport, pending["tools"]) >
                2 * (profile["context"] - profile["max_new_tokens"])):
            page.status.setText("Use a shorter answer to stay within the model context.")
            return
        if typed and not inline:
            page.prompt.clear()
        self.clear(answered=True)
        page.turns.append({"user": pending["prompt"], "assistant": question, "history": True,
                           "label": pending["model"], "thinking": page.current_thinking})
        if pending.get("selected_excerpt") and not pending.get("question_prompt"):
            page.turns[-1]["selected_excerpt"] = pending["selected_excerpt"]
            page.turns[-1]["_quote_identity"] = pending.get("_quote_identity")
        page.messages.extend([{"role": "user", "content": pending["prompt"]},
                              {"role": "assistant", "content": question}])
        pending.setdefault("question_prompt", pending["prompt"])
        pending.update(prompt=answer, transport=transport, requested_action="", thinking_prefix="")
        page.current_thinking = ""
        page.render_transcript()
        page.next_tool_call()
        page.update_controls()
