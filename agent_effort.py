# SPDX-License-Identifier: GPL-3.0-only
"""Permission boundary shared by model-requested research in Chat and Swarm."""
import json
import re
import unicodedata
from urllib.parse import urlsplit

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QLabel, QLineEdit, QHBoxLayout, QPushButton
from access_catalog import AUTO_RESEARCH
from popup_widgets import GlassDialog
from search_tools import requested_web_query


# These checks exclude private data and respect user opt-outs. They never
# select a provider, initiate research, or decide whether evidence is needed.
_ADDRESS = re.compile(r"\b(?:[\w-]+\.)+[a-z]{2,}\b|\b(?:\d{1,3}\.){3}\d{1,3}\b|://")
_PRIVATE_TASK = re.compile(
    r"\b(?:this chat|our conversation|previous message|did i (?:say|ask)|we (?:chose|agreed|decided)|"
    r"attached|attachment|working directory|(?:my|our) (?:files?|account|password|address|session|computer)|"
    r"(?:latest|recent|selected|open|this|current) (?:file|tab|folder|document|window|code|session))\b")
_NO_PAPERS = re.compile(
    r"\b(?:web only|(?:no|without|skip|avoid|don't (?:use|search|check|read)) (?:academic )?(?:papers|studies))\b")


def _subject(text):
    words = " ".join(text.casefold().replace("’", "'").split())
    return re.sub(r"^(?:(?:can|could|would|will) (?:you|u) )?(?:please )?", "", words)


def eligible(text):
    from swarm_engine import _is_social_message, requests_local_command
    if not isinstance(text, str) or not text.strip():
        return False
    text = text.strip()
    if (_is_social_message(text) or requests_local_command(text)
            or re.fullmatch(r"[\d\s+*/.()^=-]+", text)
            or re.search(r"(?i)<(?:dren_|tool_call)|\b(?:do not|don't|avoid|skip) (?:any )?(?:online|external|public) (?:search|sources|research)", text)):
        return False
    from device_tools import named_device_request
    if named_device_request(text):
        return False
    # A private note request must not become a public search query.
    if re.search(r"(?i)\b(?:context_tool|personal_context|shared_context|security_report|request_admin|install_package|curl|(?:my|our|saved|project|personal) (?:context|preferences|notes?|memory)|remember (?:that|my|this))\b", text):
        return False
    # Full access may send the whole prompt automatically. Keep conversational
    # requests about the person or their private notes out of public search.
    if re.search(
        r"(?i)(?:^(?:please )?(?:remember|forget)\b|\b(?:my name is|what (?:do|did|have) you "
        r"(?:know|remember|save|saved) about me|"
        r"(?:remember|forget) (?:i|me|what|our|the|this|about)|"
        r"(?:save|store|add|write|update|delete|record|keep) (?:this as )?"
        r"(?:(?:a|an|my|our|this|the) )?(?:(?:personal|private|project) )?"
        r"(?:notes?|preferences?|memory|context|that|this)|(?:in|to|from) (?:your )?memory)\b)",
        " ".join(text.split()),
    ):
        return False
    # Private material, local controls and opt-outs win over every positive cue.
    subject = _subject(text)
    if re.search(
        r"(?:file:|localhost\b|(?:^|\s)(?:/|~/|[a-z]:\\)|\S+@\S+|"
        r"(?:password|api[_ -]?key|secret|bearer|token)\s*[:=]|"
        r"\b(?:this|the current) (?:machine|laptop|computer|files?|desktop|terminal|tabs?|document|screen|browser)\b|"
        r"\b(?:(?:do not|don't|never) (?:browse|search|research|use (?:the )?(?:web|internet))|"
        r"(?:no|without) (?:web|internet|browsing|search|research))\b|\x60{3})", subject):
        return False
    # An explicit public website goes only to the direct reader. Ambiguous,
    # signed, private and multi-host URLs must never fall through to an index.
    if (_PRIVATE_TASK.search(subject) or re.match(r"^translate\b", subject)
            or re.search(r"\b(?:my|our) (?:last |previous )?(?:conversation|preferences|messages?)\b", subject)):
        return False
    if _ADDRESS.search(subject):
        from agent_research import requested_site
        return bool(requested_site(text))
    return True


def site_question(text):
    """Distinguish reading a named website from manipulating a browser tab."""
    from agent_research import requested_site
    return bool(requested_site(text) and eligible(text)
                and not re.fullmatch(r"(?i)(?:please )?(?:check|look at) (?:the )?(?:website|site)[,:]?\s+\S+[.!?]?", text.strip())
                and re.search(r"\b(?:read|check|inspect|review|summari[sz]e|look at|who|what|when|where|why|how|tell me|find)\b", text, re.I)
                and not re.search(r"\b(?:open|navigate|visit|browse|click|scroll|tap|hover|fill|download|cursor|tab|browser|log in|sign in)\b", text, re.I))


def research_permission(level, grants, *, separate_papers):
    """None means no Full access. An empty grant set explicitly denies search."""
    if grants is None:
        return "review"
    if "search_web" not in grants or (level == "max" and separate_papers and "search_papers" not in grants):
        return "blocked"
    return "automatic" if AUTO_RESEARCH in grants else "review"


def _proposed_query(text):
    # Keep the destination and question together for a direct read.
    query = text if _ADDRESS.search(text.casefold()) else requested_web_query(text) or text
    query = query.strip()
    if (len(query) > 400 or len(query.splitlines()) != 1
            or any(unicodedata.category(c).startswith("C") for c in query)):
        return ""
    return query


def model_sources(text, grants, *, separate_papers):
    """Return capabilities only. An empty grant set differs from a reviewed session."""
    from agent_research import requested_site
    from codex_account_chat import tool_demo_requested
    if (not eligible(text) or tool_demo_requested(text)
            or research_permission("high", grants, separate_papers=separate_papers) == "blocked"):
        return ()
    if requested_site(text):
        return ("site",) if site_question(text) else ()
    if (_NO_PAPERS.search(_subject(text)) or
            research_permission("max", grants, separate_papers=separate_papers) == "blocked"):
        return ("web",)
    return ("web", "papers")


def research_instructions(sources):
    if not sources:
        return ""
    if "site" in sources:
        return ("Use site to read the website named in this message before answering about it. "
                "Leave query empty. Do not infer its contents.")
    return ("Decide whether public evidence is needed. Answer directly for routine conversation or tasks. "
            "Use web for current or uncertain facts." +
            (" Use papers for studies when scientific evidence matters." if "papers" in sources else "") +
            " Use only public keywords from the latest user request. Never include personal or local details.")


OPEN = "<dren_research>"
CLOSE = "</dren_research>"


def chat_research_instructions(sources):
    """One alternative to a normal answer, shared with text-only providers."""
    example = {"source": sources[0], "query": "" if "site" in sources else "public keywords"}
    return (research_instructions(sources) +
            " To request evidence from DREN, return ONLY " + OPEN + json.dumps(example) + CLOSE +
            ". Available source values: " + ", ".join(sources) +
            ". This is an optional response format. Wait for results before citing sources.")


def visible_research_delta(pending, chunk):
    if not pending or not (pending.get("research_sources") or pending.get("research_report")):
        return chunk
    prefix = pending.pop("_research_prefix", "") + chunk
    clean = prefix.lstrip()
    if clean.startswith(OPEN) or OPEN.startswith(clean):
        pending["_research_prefix"] = OPEN if clean.startswith(OPEN) else prefix
        return ""
    return prefix


def parse_proposal(text):
    """Never treat quoted examples, mixed text or duplicate JSON fields as consent."""
    if not isinstance(text, str) or not text.lstrip().startswith(OPEN):
        return None
    text = text.strip()
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError()
        return dict(items)
    try:
        if len(text) > 2048 or not text.endswith(CLOSE):
            raise ValueError()
        fields = json.loads(text[len(OPEN):-len(CLOSE)], object_pairs_hook=unique)
        if (not isinstance(fields, dict) or set(fields) != {"source", "query"}
                or not all(isinstance(v, str) for v in fields.values())):
            raise ValueError()
    except (ValueError, RecursionError):
        raise ValueError("The model sent an incomplete research request. No search ran.") from None
    return fields["source"], fields["query"]


def _valid_search(value):
    return (isinstance(value, str) and 0 < len(value.strip()) <= 400 and not _ADDRESS.search(value)
            and not any(unicodedata.category(c).startswith("C") for c in value)
            and not re.search(r"(?i)@|\\|(?:^|\s)(?:/|~/)|\b(?:password|secret|token|bearer|api[_ -]?key)\s*[:=]", value))


def approve_model_research(parent, text, source, query, destination, grants, *, separate_papers, **options):
    """Bind one model proposal to the current request. Never send a conversation to an index."""
    from agent_research import requested_site
    if source not in model_sources(text, grants, separate_papers=separate_papers) or not isinstance(query, str):
        raise ValueError("This source is unavailable for this message. No search ran.")
    level = "max" if source == "papers" else "high"
    permission = research_permission(level, grants, separate_papers=separate_papers)
    if source == "site":
        site = requested_site(text)
        if not site or query.strip() not in ("", site, site.rstrip("/"), text):
            raise ValueError("The requested address differs from your message. No page was opened.")
        proposed = text.strip()
    else:
        proposed = query or requested_web_query(text) or text
        if not _valid_search(proposed):
            raise ValueError("Use a short public search query without private details, links or line breaks.")
        proposed = proposed.strip()
        # A grant to look up the current question does not grant permission
        # to publish a model-invented term from history, notes or a tool result.
        words = lambda s: set(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))
        if not words(proposed) or not words(proposed) <= words(text) or re.search(
                r"(?i)\b(?:my|our|mine|private|personal|confidential)\b", proposed):
            permission = "review"
    if permission == "review":
        proposed = review_query(parent, proposed, level, destination, **options)
        if proposed is None:
            return None
        if (source == "site" and proposed != text.strip()) or (source != "site" and not _valid_search(proposed)):
            raise ValueError("Invalid public research request.")
    return proposed, level


def review_query(parent, text, level, destination, *, local_turn=None, context_ceiling=None):
    """Only an approved opt-in may increase this local turn's disposable reply budget."""
    if level not in ("high", "max") or not isinstance(text, str) or not text.strip():
        return None
    from agent_research import requested_site
    site = requested_site(text)
    dialog = GlassDialog(parent)
    dialog.setObjectName("ResearchReview")
    dialog.setWindowTitle("Review website" if site else "Review public search")
    dialog.setMinimumWidth(360)
    dialog.resize(468, 202 if site else 250)
    body = dialog.backdrop_layout()
    body.setContentsMargins(22, 18, 22, 18)
    body.setSpacing(12)
    def line(value, style):
        label = QLabel()
        label.setObjectName(style)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        label.setText(value)
        body.addWidget(label)
    maximum = level == "max" and not site
    model = destination or "the selected model"
    entry = None
    if site:
        # The reviewed destination is fixed. Editing the text could turn a
        # single-site read into disclosure of the request to a public index.
        line(f"Read {urlsplit(site).hostname}", "SectionTitle")
        line(text, "Question")
        line(f"DREN will read up to two pages on this site and share excerpts with {model}.", "Muted")
    else:
        line("Check the web and research papers" if maximum else "Check the web", "SectionTitle")
        targets = "Mwmbl and Crossref" if maximum else "Mwmbl"
        line(f"Only the query below goes to {targets}. DREN will open up to {4 if maximum else 2} public pages "
             f"and share excerpts with {model}.", "Muted")
        entry = QLineEdit()
        entry.setAccessibleName("Public search query")
        entry.setMaxLength(400)
        entry.setPlaceholderText("Enter a short public query")
        entry.setText(_proposed_query(text))
        body.addWidget(entry)
        line("Leave out personal details. This search cannot run commands or open local files.", "SmallMuted")
    extra = None
    if local_turn:
        current = local_turn["max_new_tokens"]
        context = local_turn["context"]
        window = max(context, min(context_ceiling or context, 8192))
        suggested = min(4096, window // 2)
        if current < suggested and suggested >= 1024:
            extra = QCheckBox(f"Allow up to {suggested:,} tokens for this reply")
            extra.setObjectName("ResearchReplyAllowance")
            body.addWidget(extra)
            note = f"Thinking and the answer share your {current:,} tokens."
            if window > context:
                note += f" A {window:,}-token context uses more memory and may take longer."
            else:
                note += " A longer reply may take more time."
            line(note, "SmallMuted")
            dialog.resize(dialog.width(), 354)
    buttons = QHBoxLayout()
    buttons.addStretch()
    back, send = QPushButton("Cancel"), QPushButton("Read site" if site else "Start research")
    send.setObjectName("Primary")
    send.setMinimumWidth(112)
    for button in (back, send):
        buttons.addWidget(button)
    send.setDefault(True)
    def valid(value):
        return _valid_search(value)
    if entry is not None:
        send.setEnabled(valid(entry.text()))
        entry.textChanged.connect(lambda value: send.setEnabled(valid(value)))
        entry.setFocus()
        entry.selectAll()
    send.clicked.connect(dialog.accept)
    back.clicked.connect(dialog.reject)
    body.addLayout(buttons)
    try:
        if dialog.exec() != QDialog.Accepted or (entry is not None and not valid(entry.text())):
            return None
        if extra is not None and extra.isChecked():
            local_turn.update(max_new_tokens=suggested, context=window)
        return text if site else entry.text().strip()
    finally:
        dialog.deleteLater()
